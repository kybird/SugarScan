"""Audit DC238 label snapshots and measure overlap with the frozen B640 boxes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from audit_dc238_band_scale import DC_IMG, HERE, area, containment, measure_real, read, sha


def load_labels(raw):
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    indexed = {row["id"]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError("duplicate label ID")
    return indexed


def compare_snapshot(name, raw, current):
    other = load_labels(raw)
    shared = sorted(current.keys() & other.keys())
    fields = ("source", "value", "quad", "ow", "oh")
    changes = {
        field: [identifier for identifier in shared if current[identifier].get(field) != other[identifier].get(field)]
        for field in fields
    }
    return dict(name=name, sha256=hashlib.sha256(raw).hexdigest(), n=len(other), shared=len(shared),
                shared_human_boxes=sum(current[i].get("quad") is not None and other[i].get("quad") is not None
                                       for i in shared),
                ids_added=sorted(current.keys()-other.keys()), ids_missing=sorted(other.keys()-current.keys()),
                changes=changes)


def label_history(labels):
    relative = "assets_dev/train/dc238_labels.jsonl"
    root = HERE.parents[1]
    current = load_labels(labels.read_bytes())
    backup = labels.with_name("dc238_labels.bak.jsonl")
    snapshots = [compare_snapshot(backup.name, backup.read_bytes(), current)]
    revisions = subprocess.check_output(["git", "log", "--format=%H", "--", relative], cwd=root, text=True)
    for revision in revisions.splitlines():
        raw = subprocess.check_output(["git", "show", f"{revision}:{relative}"], cwd=root)
        snapshots.append(compare_snapshot(revision, raw, current))
    return snapshots


def scaled_box(box, frame_wh, scale):
    x0, y0, x1, y1 = box
    width, height = frame_wh
    dx = (x1-x0)*(scale-1)/2
    dy = (y1-y0)*(scale-1)/2
    return [max(0, x0-dx), max(0, y0-dy), min(width, x1+dx), min(height, y1+dy)]


def overlap(pred, human):
    pred_area = area(pred)
    human_area = area(human)
    if pred_area <= 0 or human_area <= 0:
        raise ValueError("nonpositive band box area")
    human_coverage = containment(pred, human)
    intersection = human_coverage*human_area
    return dict(intersection_px2=intersection, iou=intersection/(pred_area+human_area-intersection),
                human_coverage=human_coverage, prediction_coverage=intersection/pred_area)


def summarize(rows):
    return {field: dict(zip(("p10", "median", "p90"),
                            np.quantile([row[field] for row in rows],[.1,.5,.9]).tolist()))
            for field in ("iou","human_coverage","prediction_coverage")}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--photo-lock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels = HERE/"dc238_labels.jsonl"
    frame = args.canonical/"baseline-lock.json"
    predictions = args.canonical/"B640__B_best.json"
    photo_lock = read(args.photo_lock)
    bindings = dict(labels_sha256=sha(labels), baseline_lock_sha256=sha(frame),
                    baseline_predictions_sha256=sha(predictions))
    if any(photo_lock[key] != value for key, value in bindings.items()):
        raise ValueError("frozen snapshot hash mismatch")
    frame_lock = read(frame)
    limit = photo_lock["thresholds"]["min_fraction"]
    if limit != frame_lock["thresholds"]["min_fraction"]:
        raise ValueError("frozen area gates differ")
    prediction_rows = read(predictions)
    rows = measure_real(list(load_labels(labels.read_bytes()).values()),prediction_rows,frame_lock,photo_lock,DC_IMG)
    for row in rows:
        pred, human = row["prediction_aabb"],row["human_aabb"]
        if pred[0] >= pred[2] or pred[1] >= pred[3]:
            raise ValueError(f"inverted prediction box: {row['id']}")
        row.update(overlap(pred,human))
    subset = [row for row in rows if row["prediction_fraction"] < limit]
    sensitivity = []
    for scale in (.9,.95,1.,1.05,1.1):
        crossing = []
        under = []
        subset_under = []
        for row in rows:
            width,height = row["frame_wh"]
            changed_box = scaled_box(row["human_aabb"],row["frame_wh"],scale)
            below = area(changed_box)/(width*height)<limit
            if below:
                under.append(row["id"])
                if row["prediction_fraction"]<limit:
                    subset_under.append(row["id"])
            if below != (row["human_fraction"]<limit):
                crossing.append(row["id"])
        sensitivity.append(dict(linear_scale=scale, human_below=len(under), subset_human_below=len(subset_under),
                                crossing_ids=crossing, subset_human_below_ids=subset_under))
    history = label_history(labels)
    summary = dict(verified_originals=len(prediction_rows), labeled_boxes=len(rows), area_gate=limit,
                   overlap_all=summarize(rows), subset_n=len(subset), overlap_subset=summarize(subset),
                   geometry="AABB in EXIF display pixels; raw predicted box, same convention as area gate",
                   sensitivity_assumption="hypothetical centered linear rescale of human AABB clipped to frame",
                   history=[dict(name=x["name"],n=x["n"],shared=x["shared"],
                                 shared_human_boxes=x["shared_human_boxes"],
                                 changed={k:len(v) for k,v in x["changes"].items()}) for x in history])
    result = dict(summary=summary, snapshot_history=history, sensitivity=sensitivity, rows=rows,
                  hash_bindings=dict(**bindings, photo_lock_sha256=sha(args.photo_lock),
                                     script_sha256=sha(Path(__file__)),
                                     reused_scale_audit_sha256=sha(HERE/"audit_dc238_band_scale.py")))
    with args.out.open("x",encoding="utf-8") as output:
        json.dump(result,output,indent=2,ensure_ascii=False)
    print(json.dumps(summary,indent=2))
    print([(x["linear_scale"],x["human_below"],x["subset_human_below"],len(x["crossing_ids"]))
           for x in sensitivity])


if __name__ == "__main__":
    main()
