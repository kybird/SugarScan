"""Frozen DC238 cross-stack inference. Never trains or overwrites prior outputs.

python -B assets_dev/train/diagnose_transferred_stacks.py --out <new-directory>
Uses canonical EXIF/gray loading, letterbox, decode and confidence functions.
Caches one immutable reader input per detector/image, shared by every reader.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import cv2
import numpy as np
import PIL
import torch

from band_net import BandNet, decode
from eval_real_judge import LABELS, IMG, load_oriented
from eval_reject_stages import CONF_GATE, MIN_FRAC, READ_CONF, VLO, VHI, conf_of
from reader_crnn import CRNN, decode_greedy
from train_band import letterbox

HERE = Path(__file__).resolve().parent
DETECTORS = (("B640", "ps10b_det_neg25", 640),
             ("C640", "ps10c_det_neg25", 640),
             ("D640", "ps10d_det640", 640),
             ("B416", "ps10b_det_neg25", 416),
             ("C416", "ps10c_det_neg25", 416))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def ahash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def classify(gt, score, fraction, text, confidence, crop_ok=True):
    """Mirror eval_real_judge stages without mixing blocked text with confirmation."""
    stage, value = "detector_gate", None
    if score >= CONF_GATE and fraction >= MIN_FRAC:
        stage = "reader"
        if crop_ok and text:
            stage = "value_gate"
            if text.isdigit() and VLO <= int(text) <= VHI:
                value = int(text)
                stage = "confidence_gate"
                if confidence >= READ_CONF:
                    stage = "confirmed"
    positive = gt["source"] == "human" and gt["value"] is not None
    if positive:
        outcome = ("correct" if value == gt["value"] else "wrong") if stage == "confirmed" else "unconfirmed"
    else:
        outcome = "false_confirm" if stage == "confirmed" else "rejected"
    return dict(stage=stage, value=value, positive=positive, outcome=outcome,
                raw_correct=positive and text.isdigit() and int(text) == gt["value"])


def checkpoint_meta(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    return {"path": str(path), "sha256": sha(path), "keys": list(c),
            "metadata": {k: v for k, v in c.items() if k not in ("model", "opt", "sched")},
            "scheduler": c.get("sched"),
            "optimizer_groups": [{k: v for k, v in g.items() if k != "params"}
                                 for g in c.get("opt", {}).get("param_groups", [])]}


def synthetic_diagnostics():
    manifest = {r["id"] + ".png": r for r in rows(HERE / "synth_coco/GEN9_READER/manifest.jsonl")}
    crops, detail = {}, {}
    for tag, name, _ in DETECTORS[:3]:
        path = HERE / "band_out" / (name + "_crops.jsonl")
        entries = rows(path)
        assert len(entries) == len({r["file_name"] for r in entries})
        assert {r["file_name"] for r in entries} == set(manifest)
        crops[tag] = {r["file_name"]: r for r in entries}
        counts = Counter()
        for r in entries:
            gt = manifest[r["file_name"]]
            kind = "positive" if gt["has_band"] else gt["neg_reason"]
            counts[kind + (":pred" if r["pred"] else ":null")] += 1
        detail[tag] = dict(path=str(path), sha256=sha(path), counts=dict(counts))
    pairs = {}
    for a, b in (("B640", "C640"), ("B640", "D640"), ("C640", "D640")):
        counts, deltas = Counter(), []
        for f in sorted(manifest):
            x, y = crops[a][f]["pred"], crops[b][f]["pred"]
            kind = "positive" if manifest[f]["has_band"] else "negative"
            status = "both" if x and y else "only_a" if x else "only_b" if y else "neither"
            counts[kind + ":" + status] += 1
            if x and y:
                counts[kind + ":identical"] += int(x == y)
                deltas.append(np.max(np.abs(np.array(x)-np.array(y))))
        pairs[a + "_" + b] = {"counts": dict(counts),
                               "max_coordinate_delta_px_p10_p50_p90": np.percentile(deltas, [10, 50, 90]).tolist()}
    return dict(scope="GEN9 training-input diagnostics, not independent accuracy", crops=detail, paired=pairs)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=1,
                    help="1 mirrors canonical per-image evaluation; larger is a numerical sensitivity probe")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(20261120)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gt_rows = rows(LABELS)
    keys = [r["id"].split("/", 1)[1] for r in gt_rows]
    assert len(keys) == len(set(keys)), "duplicate real-image ids"
    gt = dict(zip(keys, gt_rows))
    stems = sorted(gt)
    images = []
    inputs = {}
    for stem in stems:
        path = IMG / (stem + ".jpg")
        assert path.is_file(), str(path)
        im = load_oriented(stem)
        images.append(im)
        inputs[stem] = dict(file_sha256=sha(path), gray_sha256=ahash(im), shape=list(im.shape))
    reader_specs = [(f"{g}_{k}", HERE / f"reader_out/ps10{g.lower()}_rdr/{k}.pt")
                    for g in "BCD" for k in ("best", "last")]
    paths = {HERE / "band_out" / (name + ".pt") for _, name, _ in DETECTORS}
    paths.update(p for _, p in reader_specs)
    source_names = ("diagnose_transferred_stacks.py", "band_net.py", "train_band.py",
                    "reader_crnn.py", "eval_real_judge.py", "eval_reject_stages.py")
    lock = dict(scope="DC238 development re-evaluation; no training; no live/app preprocessing parity claim",
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                device=dev, python=platform.python_version(), torch=torch.__version__,
                cv2=cv2.__version__, numpy=np.__version__, pillow=PIL.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None,
                reader_batch=args.batch, cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                thresholds=dict(detector=CONF_GATE, min_fraction=MIN_FRAC, reader=READ_CONF, value=[VLO,VHI]),
                source_hashes={n: sha(HERE/n) for n in source_names}, labels_sha256=sha(LABELS),
                images=inputs, checkpoints=[checkpoint_meta(p) for p in sorted(paths)],
                unrecoverable=["original exact training CLI", "D training corpus B/C byte provenance", "original data visit order"])
    write(out / "baseline-lock.json", lock)
    write(out / "synthetic-input-diagnostics.json", synthetic_diagnostics())
    image_n = len(stems)
    detector_cache = {}
    for tag, name, size in DETECTORS:
        ck = torch.load(HERE/"band_out"/(name+".pt"), map_location="cpu", weights_only=True)
        model = BandNet(width=ck["width"], stride=ck.get("stride",16)).to(dev).eval()
        model.load_state_dict(ck["model"])
        cache, crops, valid = [], np.zeros((image_n,96,144),np.uint8), np.zeros(image_n,bool)
        with torch.inference_mode():
            for i, (stem, im) in enumerate(zip(stems, images)):
                lb, r, dx, dy = letterbox(im, size)
                tensor = torch.from_numpy(lb).float().div(255).unsqueeze(0).unsqueeze(0).to(dev)
                o, reg = model(tensor)
                boxes, scores = decode(o.float(),reg.float(),model.stride)
                b, score = boxes[0].cpu().numpy(), float(scores[0].cpu())
                p = [(float(b[0])-dx)/r,(float(b[1])-dy)/r,(float(b[2])-dx)/r,(float(b[3])-dy)/r]
                fraction = (p[2]-p[0])*(p[3]-p[1])/(im.shape[0]*im.shape[1])
                crop = im[max(0,int(p[1])):min(im.shape[0],int(p[3])),max(0,int(p[0])):min(im.shape[1],int(p[2]))]
                valid[i] = crop.size > 0
                if valid[i]: crops[i] = cv2.resize(crop,(144,96))
                cache.append(dict(id=stem,box=p,score=score,fraction=fraction,crop_ok=bool(valid[i]),
                                  reader_input_sha256=ahash(crops[i]) if valid[i] else None))
        detector_cache[tag] = (cache,crops,valid)
        write(out/(tag+"_detector.json"),cache)
        np.savez_compressed(out/(tag+"_reader_inputs.npz"),pixels=crops,valid=valid,ids=np.array(stems))
        print("detector cached",tag,image_n,flush=True)
        del model
    summaries = []
    for rtag,path in reader_specs:
        ck=torch.load(path,map_location="cpu",weights_only=True)
        model=CRNN().to(dev).eval(); model.load_state_dict(ck["model"])
        for dtag,(cache,crops,valid) in detector_cache.items():
            logits=np.zeros((image_n,36,11),np.float32)
            idx=np.flatnonzero(valid)
            with torch.inference_mode():
                for start in range(0,len(idx),args.batch):
                    ids=idx[start:start+args.batch]
                    x=torch.from_numpy(crops[ids].astype(np.float32)/255-.5).unsqueeze(1).to(dev)
                    result=model(x).float().cpu().numpy()
                    assert result.shape[1:]==(36,11), result.shape
                    logits[ids]=result
            predictions=[]; counts=Counter()
            for i,stem in enumerate(stems):
                text=decode_greedy(torch.from_numpy(logits[i:i+1]))[0] if valid[i] else ""
                conf=conf_of(logits[i]) if valid[i] else 0.
                item=dict(cache[i],text=text,confidence=conf,gt=gt[stem]["value"])
                item.update(classify(gt[stem],cache[i]["score"],cache[i]["fraction"],text,conf,bool(valid[i])))
                counts[item["outcome"]]+=1
                if item["positive"] and item["raw_correct"] and item["stage"]=="confidence_gate":counts["blocked_correct"]+=1
                predictions.append(item)
            name=dtag+"__"+rtag
            write(out/(name+".json"),predictions)
            np.savez_compressed(out/(name+"_logits.npz"),logits=logits,valid=valid,ids=np.array(stems))
            summaries.append(dict(detector=dtag,reader=rtag,counts=dict(counts)))
            print(name,dict(counts),flush=True)
        del model
    write(out/"summary.json",dict(image_n=image_n,positive_n=sum(r["source"]=="human" and r["value"] is not None for r in gt.values()),matrix=summaries))


if __name__ == "__main__":
    main()
