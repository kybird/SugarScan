"""Frozen-crop sensitivity, not a training or synthetic-improvement experiment.

python -B assets_dev/train/probe_reader_axes.py --cache <canonical-dir> --out <new-dir>
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from diagnose_transferred_stacks import classify
from eval_reject_stages import CONF_GATE, MIN_FRAC, conf_of
from reader_crnn import CRNN, decode_greedy

HERE = Path(__file__).resolve().parent
SPECS = [("baseline", "identity", 0)] + [
    (f"{kind}_{v}", kind, v) for kind, vals in (
        ("brightness", [-20, 20]), ("contrast", [.7, 1.3]),
        ("blur", [.6, 1.2]), ("resolution", [.5, .75]),
        ("rotation", [-3, 3]), ("crop_left", [.03]), ("crop_right", [.03]))
    for v in vals]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transform(a, kind, value):
    if kind == "identity":
        return a.copy()
    if kind == "brightness":
        return np.clip(a.astype(np.float32) + value, 0, 255).astype(np.uint8)
    if kind == "contrast":
        mean = float(a.mean())
        return np.clip(mean + (a.astype(np.float32)-mean)*value, 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(a, (0, 0), value)
    h, w = a.shape
    if kind == "resolution":
        return cv2.resize(cv2.resize(a, (round(w*value), round(h*value)),
                                    interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "rotation":
        mat = cv2.getRotationMatrix2D((w/2, h/2), value, 1)
        return cv2.warpAffine(a, mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=int(np.median(a)))
    cut = max(1, round(w*value))
    if kind == "crop_left":
        return cv2.resize(a[:, cut:], (w, h))
    if kind == "crop_right":
        return cv2.resize(a[:, :-cut], (w, h))
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, out = Path(args.cache).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cp = src/"B640_reader_inputs.npz"
    pp = src/"B640__B_best.json"
    ck = HERE/"reader_out/ps10b_rdr/best.pt"
    z = np.load(cp)
    originals = json.loads(pp.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in originals}
    ids = list(map(str, z["ids"]))
    assert len(ids) == len(set(ids)) == len(originals)
    old = [by_id[i] for i in ids]
    valid = z["valid"]
    eligible = [i for i,r in enumerate(old) if valid[i] and r["score"] >= CONF_GATE and r["fraction"] >= MIN_FRAC]
    for i in eligible:
        assert hashlib.sha256(z["pixels"][i].tobytes()).hexdigest() == old[i]["reader_input_sha256"]
    torch.manual_seed(20261120)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CRNN().to(dev).eval()
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["model"])
    config = dict(source_sha256=sha(__file__), input_sha256=sha(cp), predictions_sha256=sha(pp),
                  model_sha256=sha(ck), specs=SPECS, reader_eligible=len(eligible),
                  image_n=len(ids), positive_n=sum(r["positive"] for r in old),
                  torch=torch.__version__, cv2=cv2.__version__, numpy=np.__version__, device=dev,
                  scope="Reader-input sensitivity after a frozen detector gate; not field rates, synthetic deficits or retraining gains.")
    (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    all_rows, summaries, base = {}, [], None
    for name, kind, value in SPECS:
        result = [dict(r) for r in old]
        logits = np.zeros((len(ids), 36, 11), np.float32)
        with torch.inference_mode():
            for i in eligible:
                pixels = transform(z["pixels"][i], kind, value)
                t = torch.from_numpy(pixels.astype(np.float32)/255-.5)[None,None].to(dev)
                raw = model(t).cpu()
                text = decode_greedy(raw)[0]
                conf = conf_of(raw[0].numpy())
                r = result[i]
                gt = {"source": "human", "value": r["gt"] if r["positive"] else None}
                r.update(text=text, confidence=conf, **classify(gt,r["score"],r["fraction"],text,conf,r["crop_ok"]))
                r["transformed_input_sha256"] = hashlib.sha256(pixels.tobytes()).hexdigest()
                logits[i] = raw[0].numpy()
        if base is None:
            base = result
            changes = [ids[i] for i in eligible if result[i]["text"] != old[i]["text"] or result[i]["outcome"] != old[i]["outcome"]]
            config["baseline_recheck_different_ids"] = changes
            config["baseline_recheck_max_conf_difference"] = max(abs(result[i]["confidence"]-old[i]["confidence"]) for i in eligible)
            assert not changes, "Baseline changed; preserve output and diagnose before comparing axes"
        transitions = Counter()
        events = []
        counts = Counter(r["outcome"] for r in result)
        for i in eligible:
            a,b = base[i],result[i]
            if a["outcome"] != b["outcome"] or a["text"] != b["text"]:
                transitions[a["outcome"]+"->"+b["outcome"]] += 1
                events.append({"id":ids[i],"baseline":a,"variant":b})
        sums = dict(name=name, kind=kind, value=value, counts=dict(counts), transitions=dict(transitions),
                    changed_ids=len(events), content_preservation=("needs_review" if kind in ("rotation","crop_left","crop_right") else "photometric_or_resolution_probe"))
        summaries.append(sums)
        all_rows[name] = result
        (out/(name+".json")).write_text(json.dumps({"summary":sums,"events":events,"rows":result},indent=2),encoding="utf-8")
        np.savez_compressed(out/(name+"_logits.npz"), logits=logits,ids=np.array(ids),eligible=np.array(eligible))
        print(name,dict(counts),"changed",len(events),flush=True)
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    (out/"summary.json").write_text(json.dumps(summaries,indent=2),encoding="utf-8")
    examples = out/"examples"
    examples.mkdir()
    for name,kind,value in SPECS[1:]:
        rows = all_rows[name]
        selected = [i for i in eligible if base[i]["positive"] and rows[i]["outcome"] != base[i]["outcome"]][:8]
        for n,i in enumerate(selected):
            im = np.hstack([z["pixels"][i],transform(z["pixels"][i],kind,value)])
            cv2.imwrite(str(examples/f"{name}_{n:02d}.png"),im)
    lines=["| Probe | Correct | Wrong | Unconfirmed | Trap | Changed IDs |", "|---|---:|---:|---:|---:|---:|"]
    for s in summaries:
        c=s["counts"]
        lines.append("| "+" | ".join([s["name"]]+[str(c.get(k,0)) for k in ("correct","wrong","unconfirmed","false_confirm")]+[str(s["changed_ids"])])+" |")
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
