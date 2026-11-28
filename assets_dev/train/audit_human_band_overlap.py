"""Audit DC238 annotation snapshots, single-box overlaps and boundary sensitivity."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from audit_dc238_band_scale import DC_IMG, HERE, area, measure_real, read, sha

LABEL_PATH = "assets_dev/train/dc238_labels.jsonl"
REVISIONS = ("d0ae59d", "e370520", "85b2219", "0f87cb0")


def parse_labels(data):
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    by_id = {row["id"]:row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate snapshot label IDs")
    return by_id


def compare_snapshot(data, current, frames):
    source = parse_labels(data)
    shared = sorted(set(source) & set(current))
    fixed_fields = ("source", "value", "quad", "ow", "oh")
    changes = {field:[i for i in shared if source[i].get(field)!=current[i].get(field)] for field in fixed_fields}
    for identifier in shared:
        if identifier not in frames:
            continue
        row = source[identifier]
        if "ow" in row or "oh" in row:
            if [row.get("ow"),row.get("oh")]!=frames[identifier]["frame_wh"]:
                raise ValueError(f"historical frame metadata differs: {identifier}")
    dual_human_boxes = sum(source[i]["source"]==current[i]["source"]=="human" and
                           bool(source[i].get("quad")) and bool(current[i].get("quad")) for i in shared)
    return dict(rows=len(source),sha256=hashlib.sha256(data).hexdigest(),shared=len(shared),
                snapshot_only=sorted(set(source)-set(current)),current_only=sorted(set(current)-set(source)),
                dual_human_boxes=dual_human_boxes,field_change_counts={k:len(v) for k,v in changes.items()},
                changed_ids=changes)


def overlap(pred, human):
    inter = [max(pred[0],human[0]),max(pred[1],human[1]),min(pred[2],human[2]),min(pred[3],human[3])]
    intersection = max(0,inter[2]-inter[0])*max(0,inter[3]-inter[1])
    p_area, h_area = area(pred), area(human)
    return dict(intersection_box=inter if intersection else None,intersection_pixels=intersection,
                intersection_over_human=intersection/h_area,intersection_over_prediction=intersection/p_area,
                iou=intersection/(p_area+h_area-intersection))


def distributions(rows):
    keys = ("intersection_pixels","intersection_over_human","intersection_over_prediction","iou")
    return {key:dict(zip(("p10","p50","p90"),np.quantile([r["overlap"][key] for r in rows],
                                                        [.1,.5,.9]).tolist())) for key in keys}


def boundary(rows, limit, scale):
    original = {row["id"]:row["human_fraction"] < limit for row in rows}
    changed = []
    below = 0
    for row in rows:
        a = row["human_aabb"]
        width, height = row["frame_wh"]
        cx, cy = (a[0]+a[2])/2, (a[1]+a[3])/2
        half_w = (a[2]-a[0])*scale**.5/2
        half_h = (a[3]-a[1])*scale**.5/2
        adjusted = [max(0,cx-half_w),max(0,cy-half_h),min(width,cx+half_w),min(height,cy+half_h)]
        fraction = area(adjusted)/(width*height)
        is_below = fraction<limit
        below += is_below
        if is_below != original[row["id"]]:
            changed.append(dict(id=row["id"],original_fraction=row["human_fraction"],new_fraction=fraction,
                                now_below=is_below))
    return dict(area_multiplier_before_clipping=scale,below=below,at_or_above=len(rows)-below,changed=changed)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--photo-lock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    labels = HERE/"dc238_labels.jsonl"
    backup = HERE/"dc238_labels.bak.jsonl"
    frame = args.canonical/"baseline-lock.json"
    predictions = args.canonical/"B640__B_best.json"
    photos = read(args.photo_lock)
    bindings = {"labels_sha256":sha(labels),"baseline_lock_sha256":sha(frame),
                "baseline_predictions_sha256":sha(predictions)}
    if any(photos[k]!=value for k,value in bindings.items()):
        raise ValueError("frozen references changed")
    canonical = read(frame)
    gates = photos["thresholds"]
    if canonical["thresholds"]!=gates:
        raise ValueError("frozen thresholds differ")
    by_id = parse_labels(labels.read_bytes())
    pred_rows = read(predictions)
    rows = measure_real(list(by_id.values()),pred_rows,canonical,photos,DC_IMG)
    pred_index = {row["id"]:row for row in pred_rows}
    for row in rows:
        row["overlap"] = overlap(row["prediction_aabb"],row["human_aabb"])
        row["outcome"] = pred_index[row["id"].split("/",1)[1]]["outcome"]
    frames = {row["id"]:row for row in rows}
    snapshot_bytes = {"working_backup":backup.read_bytes()}
    for revision in REVISIONS:
        snapshot_bytes[revision] = subprocess.check_output(["git","show",f"{revision}:{LABEL_PATH}"],
                                                           cwd=HERE.parents[1])
    snapshots = {name:compare_snapshot(data,by_id,frames) for name,data in snapshot_bytes.items()}
    small = [row for row in rows if row["prediction_fraction"] < gates["min_fraction"]]
    blocks = {
        "all":rows,
        "pred_area_failed_human_below":[row for row in small if row["human_fraction"]<gates["min_fraction"]],
        "pred_area_failed_human_at_or_above":[row for row in small if row["human_fraction"]>=gates["min_fraction"]],
    }
    measurements = {key:dict(n=len(items),quantiles=distributions(items),
                             zero_intersection=sum(r["overlap"]["intersection_pixels"]==0 for r in items),
                             outcomes=Counter(r["outcome"] for r in items)) for key,items in blocks.items()}
    sensitivity = [boundary(small,gates["min_fraction"],factor) for factor in (.8,.9,1.,1.1,1.2)]
    report = dict(bindings=bindings,photo_lock_sha256=sha(args.photo_lock),script_sha256=sha(Path(__file__)),
                  snapshots=snapshots,measurements=measurements,area_sensitivity=sensitivity,
                  area_failed_rows=small,labeled_rows=rows)
    with args.out.open("x",encoding="utf-8") as output:
        json.dump(report,output,indent=2,ensure_ascii=False)
    print(json.dumps(dict(snapshots={k:v["field_change_counts"] for k,v in snapshots.items()},
                          measurements=measurements,
                          sensitivity=[dict(below=r["below"],above=r["at_or_above"],changed=len(r["changed"]))
                                       for r in sensitivity]),indent=2))


if __name__ == "__main__":
    main()
