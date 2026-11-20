"""Read-only corpus/crop/checkpoint inventory for planning; no inference/training.

Run from repository root: python -B assets_dev/train/inspect_synth_transfer.py
Output is stdout JSON. Redirect to a NEW file to preserve earlier evidence.
"""
import collections
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def records(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = {"scope": "metadata only; no OCR inference, visual legibility or training claims",
           "corpora": {}, "checkpoints": {}, "crops": {}}
    manifests = {}
    for name in ("GEN10B_TRAIN", "GEN9_READER"):
        root = ROOT / "synth_coco" / name
        mp = root / "manifest.jsonl"
        rows = records(mp)
        assert len(rows) == len({r["id"] for r in rows}), "duplicate manifest ids"
        manifests[name] = {r["id"] + ".png": r for r in rows}
        pos = [r for r in rows if r["has_band"]]
        outside = [r["id"] for r in pos if r.get("digit_box") and (
            r["digit_box"][0] < 0 or r["digit_box"][1] < 0 or
            r["digit_box"][2] > r["w"]-1 or r["digit_box"][3] > r["h"]-1)]
        out["corpora"][name] = {
            "manifest_sha256": sha(mp), "rows": len(rows), "positives": len(pos),
            "negative_reasons": dict(collections.Counter(r["neg_reason"] for r in rows if not r["has_band"])),
            "profiles": dict(collections.Counter(r["profile"] for r in pos)),
            "digit_box_outside_frame_ids": outside,
            "missing_clip_shot_on_positives": sum("clip_shot" not in r for r in pos)}
    readers = []
    for name in ("ps10b_det_neg25", "ps10d_det640"):
        readers.append(ROOT / "band_out" / (name + ".pt"))
        path = ROOT / "band_out" / (name + "_crops.jsonl")
        rows = records(path)
        assert len(rows) == len({r["file_name"] for r in rows}), "duplicate crop ids"
        manifest = manifests["GEN9_READER"]
        assert {r["file_name"] for r in rows} == set(manifest), "crop coverage differs"
        counts = collections.Counter()
        for r in rows:
            m = manifest[r["file_name"]]
            group = "positive" if m["has_band"] else m["neg_reason"]
            counts[group + (":pred" if r["pred"] else ":null")] += 1
        out["crops"][name] = {"sha256": sha(path), "rows": len(rows), "by_manifest": dict(counts)}
    a, b = [records(ROOT / "band_out" / (n + "_crops.jsonl")) for n in ("ps10b_det_neg25", "ps10d_det640")]
    b = {r["file_name"]: r for r in b}
    paired = collections.Counter()
    for r in a:
        s = b[r["file_name"]]
        key = "positive" if manifests["GEN9_READER"][r["file_name"]]["has_band"] else "negative"
        key += ":both_pred" if r["pred"] and s["pred"] else ":some_null"
        paired[key] += 1
        if r["pred"] and s["pred"] and r["pred"] == s["pred"]:
            paired[key + ":equal_coordinates"] += 1
    out["paired_crops"] = dict(paired)
    for name in ("ps10b_rdr", "ps10d_rdr"):
        readers.extend(ROOT / "reader_out" / name / f for f in ("best.pt", "last.pt"))
    for path in readers:
        c = torch.load(path, map_location="cpu", weights_only=True)
        out["checkpoints"][str(path.relative_to(ROOT))] = {
            "sha256": sha(path), "keys": list(c),
            "metadata": {k: v for k, v in c.items() if k not in ("model", "opt", "sched", "state_dict")},
            "scheduler": c.get("sched"),
            "optimizer_groups": [{k: v for k, v in g.items() if k != "params"}
                                 for g in c.get("opt", {}).get("param_groups", [])]}
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
