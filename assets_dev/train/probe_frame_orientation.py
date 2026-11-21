"""Run fixed quarter-turn counterfactuals on DC238 before detection.

All IDs enter all three routes. No per-photo selection or changes to the app.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from band_net import BandNet, decode
from diagnose_transferred_stacks import ahash, classify, sha
from eval_real_judge import IMG, LABELS, load_oriented
from eval_reject_stages import conf_of
from freeze_dc238_regression import index, json_rows, outcome, write
from reader_crnn import CRNN, decode_greedy
from train_band import letterbox

HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def infer(frame, truth, detector, reader, device):
    padded, ratio, dx, dy = letterbox(frame, 640)
    obj, reg = detector(torch.from_numpy(padded).float().div(255)[None, None].to(device))
    boxes, scores = decode(obj.float(), reg.float(), detector.stride)
    box = boxes[0].cpu().tolist()
    x0, y0, x1, y1 = [(v - delta) / ratio for v, delta in zip(box, (dx, dy, dx, dy))]
    height, width = frame.shape
    fraction = (x1 - x0) * (y1 - y0) / (width * height)
    crop = frame[max(0, int(y0)):min(height, int(y1)), max(0, int(x0)):min(width, int(x1))]
    text, confidence, crop_hash = "", 0., None
    if crop.size:
        pixels = cv2.resize(crop, (144, 96))
        crop_hash = ahash(pixels)
        tensor = torch.from_numpy(pixels.astype(np.float32) / 255 - .5)[None, None].to(device)
        logits = reader(tensor).float().cpu()
        text, confidence = decode_greedy(logits)[0], conf_of(logits[0].numpy())
    score = scores[0].item()
    result = classify(truth, score, fraction, text, confidence, bool(crop.size))
    result.update(text=text, confidence=confidence, score=score, fraction=fraction,
                  box=[x0, y0, x1, y1], reader_input_sha256=crop_hash)
    result["outcome"] = outcome(result, truth["value"])
    return result


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    lock_path = args.run / "baseline-lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    truth = index(json_rows(LABELS))
    original = index(json.loads((args.run / "B640__B_best.json").read_text(encoding="utf-8")))
    if sha(LABELS) != lock["labels_sha256"] or len(truth) != len(original):
        raise ValueError("label table does not match frozen run")
    dp = HERE / "band_out/ps10b_det_neg25.pt"
    rp = HERE / "reader_out/ps10b_rdr/best.pt"
    expected = {c["sha256"] for c in lock["checkpoints"]}
    if not {sha(dp), sha(rp)} <= expected:
        raise ValueError("checkpoint does not match frozen run")
    device = lock["device"]
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    ck = torch.load(dp, map_location="cpu", weights_only=True)
    detector = BandNet(width=ck["width"], stride=ck["stride"]).to(device).eval()
    detector.load_state_dict(ck["model"])
    reader = CRNN().to(device).eval()
    reader.load_state_dict(torch.load(rp, map_location="cpu", weights_only=True)["model"])
    rows, totals, stages, events = [], defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for stem, base in sorted(original.items()):
        cid = "datacluster/" + stem
        gt = truth[cid]
        frame = load_oriented(stem)
        if ahash(frame) != lock["images"][stem]["gray_sha256"] or sha(IMG / (stem + ".jpg")) != lock["images"][stem]["file_sha256"]:
            raise ValueError(f"source changed: {cid}")
        variants = {}
        for route, turns in [("identity", 0), ("cw", -1), ("ccw", 1)]:
            rotated = np.ascontiguousarray(np.rot90(frame, turns))
            row = infer(rotated, gt, detector, reader, device)
            if route == "identity":
                for key in ("text", "stage", "value", "reader_input_sha256", "confidence"):
                    if row[key] != base[key]:
                        raise ValueError(f"identity differs from frozen run: {cid} {key}")
            variants[route] = row
            population = "labeled" if gt["value"] is not None else "unlabeled"
            groups = [population] + [k for k in ("rot90", "rot45", "faint") if gt.get(k) and population == "labeled"]
            for group in groups:
                bucket = group + "/" + route
                totals[bucket][row["outcome"]] += 1
                stages[bucket][row["stage"]] += 1
                events[bucket][variants["identity"]["outcome"] + "->" + row["outcome"]] += 1
        rows.append(dict(id=cid, gt=gt["value"], source_sha256=lock["images"][stem]["file_sha256"],
                         tags=[k for k in ("rot90", "rot45", "faint") if gt.get(k)], routes=variants))
    write(args.out / "rows.json", rows)
    write(args.out / "summary.json", dict(n=len(rows), counts=totals, stages=stages, paired=events,
          source_sha256=sha(Path(__file__)), baseline_lock_sha256=sha(lock_path),
          checkpoints=[sha(dp), sha(rp)], torch=torch.__version__, device=device,
          transform="np.rot90 on entire EXIF-oriented L before unchanged detector and reader"))
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
