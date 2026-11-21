"""Rotate only the fixed detector crop on DC238 rot90 photos; never rerun detection.

The baseline and three BF16 quarter-turn detector boxes/scores/fractions come
from frozen evaluation JSON. All 14 IDs enter identity/CW/CCW, including gates
that reject them. No GT-based orientation selection, training or app changes.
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

from diagnose_transferred_stacks import ahash, classify, sha
from eval_real_judge import IMG, LABELS, load_oriented
from eval_reject_stages import CONF_GATE, MIN_FRAC, READ_CONF, VLO, VHI, conf_of
from freeze_dc238_regression import json_rows
from reader_crnn import CRNN, decode_greedy

HERE = Path(__file__).resolve().parent
SEEDS = (20261121, 20261122, 20261123)
ROUTES = (("identity", 0), ("cw", -1), ("ccw", 1))


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


@torch.inference_mode()
def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "reader_inputs").mkdir()
    (args.out / "original_crops").mkdir()
    lock_path = args.run / "baseline-lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert sha(LABELS) == lock["labels_sha256"]
    labels = {r["id"]: r for r in json_rows(LABELS)}
    selected = sorted(k for k,r in labels.items() if r.get("rot90") and r.get("value") is not None)
    assert len(selected) == 14, "fixed diagnostic population changed"
    base_path = args.run / "B640__B_best.json"
    base = {"datacluster/" + r["id"]: r for r in json.loads(base_path.read_text(encoding="utf-8"))}
    reader_path = HERE / "reader_out/ps10b_rdr/best.pt"
    reader_hash = sha(reader_path)
    assert reader_hash in {r["sha256"] for r in lock["checkpoints"]}
    config_path = args.pilot / "inputs.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["autocast"] == "bfloat16" and config["reader_sha256"] == reader_hash
    inputs = [lock_path, LABELS, base_path, config_path, reader_path]
    sources = {str(HERE / name): sha(HERE / name) for name in
        ("probe_fixed_box_crop_orientation.py", "reader_crnn.py", "diagnose_transferred_stacks.py",
         "eval_real_judge.py", "eval_reject_stages.py", "freeze_dc238_regression.py")}
    detector_path = HERE / "band_out/ps10b_det_neg25.pt"
    detector_hash = sha(detector_path)
    assert detector_hash in {r["sha256"] for r in lock["checkpoints"]}
    inputs.append(detector_path)
    stacks = [("B640_Bbest", base, detector_hash)]
    for seed in SEEDS:
        path = args.pilot / f"quarter_turn_{seed}_eval.json"
        checkpoint = args.pilot / f"quarter_turn_{seed}.pt"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert sha(checkpoint) == data["checkpoint_sha256"]
        inputs += [path, checkpoint]
        stacks.append((f"quarter_turn_{seed}", data["rows"], data["checkpoint_sha256"]))
    input_hashes = {str(p.resolve()): sha(p) for p in inputs}
    device = args.device or lock["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("canonical CUDA unavailable; explicit --device cpu required for drift audit")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    reader = CRNN().to(device).eval()
    reader.load_state_dict(torch.load(reader_path, map_location="cpu", weights_only=True)["model"])
    frames, source_hashes = {}, {}
    for cid in selected:
        stem = cid.split("/", 1)[1]
        path = IMG / (stem + ".jpg")
        source_hashes[cid] = sha(path)
        assert source_hashes[cid] == lock["images"][stem]["file_sha256"]
        frames[cid] = load_oriented(stem)
        assert ahash(frames[cid]) == lock["images"][stem]["gray_sha256"]
    totals, transitions, all_rows, logits_saved, checks = defaultdict(Counter), defaultdict(Counter), [], {}, []
    for stack, saved, detector_hash in stacks:
        for index, cid in enumerate(selected):
            original = saved[cid]
            frame, gt = frames[cid], labels[cid]
            height, width = frame.shape
            x0,y0,x1,y1 = original["box"]
            bounds = [max(0,int(x0)),max(0,int(y0)),min(width,int(x1)),min(height,int(y1))]
            crop = frame[bounds[1]:bounds[3], bounds[0]:bounds[2]]
            original_crop_path = args.out / "original_crops" / f"{stack}_{index:02d}.png"
            if crop.size:
                assert cv2.imwrite(str(original_crop_path), crop)
            variants = {}
            for route, turns in ROUTES:
                text, confidence, pixels_hash = "", 0., None
                pixels_path = None
                if crop.size:
                    # Crucial order: original-frame crop -> integer transpose -> resize.
                    transposed = np.ascontiguousarray(np.rot90(crop, turns))
                    pixels = cv2.resize(transposed, (144,96), interpolation=cv2.INTER_LINEAR)
                    assert pixels.dtype == np.uint8 and pixels.shape == (96,144)
                    pixels_hash = ahash(pixels)
                    pixels_path = args.out / "reader_inputs" / f"{stack}_{index:02d}_{route}.png"
                    assert cv2.imwrite(str(pixels_path), pixels)
                    tensor = torch.from_numpy(pixels.astype(np.float32) / 255 - .5)[None,None].to(device)
                    logits = reader(tensor).float().cpu()
                    text = decode_greedy(logits)[0]
                    confidence = conf_of(logits[0].numpy())
                    logits_saved[f"{stack}_{index:02d}_{route}"] = logits.numpy()
                result = classify(gt, original["score"], original["fraction"], text, confidence, bool(crop.size))
                result.update(text=text, confidence=confidence, reader_input_sha256=pixels_hash,
                    reader_input_path=str(pixels_path.resolve()) if pixels_path else None,
                    reader_input_file_sha256=sha(pixels_path) if pixels_path else None)
                variants[route] = result
                totals[stack + "/" + route][result["outcome"]] += 1
                transitions[stack + "/" + route][variants["identity"]["outcome"] + "->" + result["outcome"]] += 1
            actual = variants["identity"]
            check = dict(stack=stack,id=cid,confidence_delta=actual["confidence"]-original["confidence"],
                exact_fields={k:actual[k]==original[k] for k in
                    ("text","confidence","stage","value","outcome","reader_input_sha256")})
            checks.append(check)
            all_rows.append(dict(stack=stack,id=cid,gt=gt["value"],source_sha256=source_hashes[cid],
                detector_checkpoint_sha256=detector_hash, fixed_detector_box=original["box"],
                fixed_score=original["score"], fixed_fraction=original["fraction"],
                original_crop_integer_bounds=bounds, original_crop_shape=list(crop.shape),
                original_crop_pixel_sha256=ahash(crop),
                original_crop_path=str(original_crop_path.resolve()) if crop.size else None,
                original_crop_file_sha256=sha(original_crop_path) if crop.size else None,
                routes=variants,identity_reproduction=check))
        print(json.dumps({"stack":stack,"counts":{route:dict(totals[stack+"/"+route]) for route,_ in ROUTES}}), flush=True)
    assert all(sum(v.values()) == 14 for v in totals.values()) and len(all_rows) == 56
    assert all(sha(p) == digest for p,digest in input_hashes.items())
    assert all(sha(p) == digest for p,digest in sources.items())
    identity_exact = all(all(c["exact_fields"].values()) for c in checks)
    report = dict(population_n=14,stacks=4,paired_rows=len(all_rows),reader_calls=sum(bool(r["original_crop_shape"][0]*r["original_crop_shape"][1]) for r in all_rows)*3,
        counts={k:dict(v) for k,v in totals.items()},paired_transitions={k:dict(v) for k,v in transitions.items()},
        identity_exact=identity_exact,identity_checks=checks,
        max_abs_identity_confidence_delta=max(abs(c["confidence_delta"]) for c in checks),
        input_hashes=input_hashes,source_hashes=sources,photo_hashes=source_hashes,
        reader_checkpoint_sha256=reader_hash,device=device,reader_batch=1,torch=torch.__version__,
        cv2=cv2.__version__,numpy=np.__version__,cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        thresholds=dict(detector=CONF_GATE,min_fraction=MIN_FRAC,reader=READ_CONF,value=[VLO,VHI]),
        order="fixed box in original EXIF L -> crop -> integer CW/CCW transpose -> 144x96 INTER_LINEAR -> uint8/255-.5 -> fixed Bbest",
        scope="14 existing development photos, fixed saved detector boxes; no direction selection, detector re-inference, training or app change")
    write(args.out / "rows.json", all_rows)
    write(args.out / "summary.json", report)
    np.savez_compressed(args.out / "reader_logits.npz", **logits_saved)
    if device == lock["device"] and not identity_exact:
        raise ValueError("canonical identity mismatch; see saved checks before interpreting rotations")
    print(json.dumps(dict(identity_exact=identity_exact,max_abs_identity_confidence_delta=report["max_abs_identity_confidence_delta"],out=str(args.out)),indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", type=Path, default=HERE / "_diag/stack_diagnosis_20261120_canonical")
    ap.add_argument("--pilot", type=Path, default=HERE / "_diag/orientation_detector_pilot_20261121_v3")
    ap.add_argument("--device", choices=("cuda","cpu"))
    run(ap.parse_args())
