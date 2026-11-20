"""Summarize a preserved diagnose_transferred_stacks run and export review inputs.

python -B assets_dev/train/summarize_stack_diagnosis.py --run <directory>
Writes only new summary/review files; refuses to replace an existing review folder.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    root = args.run.resolve()
    summary = read(root/"summary.json")
    assert summary["image_n"] == 238 and summary["positive_n"] == 207
    review = root / "review"
    review.mkdir(exist_ok=False)
    base = {r["id"]: r for r in read(root/"B640__B_best.json")}
    cache = np.load(root/"B640_reader_inputs.npz")
    crop_index = {str(s): i for i,s in enumerate(cache["ids"])}
    candidates = {}
    for row in summary["matrix"]:
        tag = row["detector"] + "__" + row["reader"]
        detail = read(root/(tag+".json"))
        assert sum(r["positive"] for r in detail) == 207
        assert sum(not r["positive"] for r in detail) == 31
        c = row["counts"]
        assert sum(c.get(k,0) for k in ("correct","wrong","unconfirmed")) == 207
        assert sum(c.get(k,0) for k in ("false_confirm","rejected")) == 31
        transitions = []
        for r in detail:
            b = base[r["id"]]
            if (b["outcome"],b["text"],b["stage"]) != (r["outcome"],r["text"],r["stage"]):
                transitions.append(dict(id=r["id"],gt=r["gt"],positive=r["positive"],
                    baseline={k:b[k] for k in ("outcome","text","confidence","stage","reader_input_sha256")},
                    candidate={k:r[k] for k in ("outcome","text","confidence","stage","reader_input_sha256")}))
        candidates[tag] = transitions
    write(review/"paired-transitions.json", candidates)
    queue = []
    for stem,b in base.items():
        if b["positive"]:
            category = "wrong_confirmed" if b["outcome"] == "wrong" else "correct_blocked" if b["raw_correct"] and b["stage"] == "confidence_gate" else "detector_rejected" if b["stage"] == "detector_gate" else "reader_value_failed" if b["outcome"] != "correct" else None
        else:
            category = "trap_confirmed" if b["outcome"] == "false_confirm" else None
        if category is None:
            continue
        i = crop_index[stem]
        filename = f"{len(queue):03d}_{category}.png"
        if cache["valid"][i]:
            assert hashlib.sha256(cache["pixels"][i].tobytes()).hexdigest() == b["reader_input_sha256"]
            assert cv2.imwrite(str(review/filename),cache["pixels"][i])
        queue.append(dict(b,category=category,crop_path=str(review/filename) if cache["valid"][i] else None,
                          source_image=str(Path(__file__).resolve().parent.parent/"upstream/datacluster-glucometer-ocr/glucometer_images"/(stem+".jpg")),
                          review_status="unreviewed",suspected_axes=[]))
    write(review/"visual-review-queue.json", queue)
    lines = ["| Detector | Reader | Correct /207 | Wrong /207 | Unconfirmed /207 | Trap /31 | Correct blocked |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary["matrix"]:
        c = row["counts"]
        values=[row["detector"],row["reader"]]+[str(c.get(k,0)) for k in ("correct","wrong","unconfirmed","false_confirm","blocked_correct")]
        lines.append("| " + " | ".join(values) + " |")
    (review/"matrix.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))
    print("Review queue",len(queue),"rows; classifications are model stages, not visual diagnoses.")


if __name__ == "__main__":
    main()
