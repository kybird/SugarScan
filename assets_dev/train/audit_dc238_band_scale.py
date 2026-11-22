"""Compare DC238 human band AABBs with GEN10B training boxes in whole-frame pixels."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DC_IMG = HERE.parent / "upstream" / "datacluster-glucometer-ocr" / "glucometer_images"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def containment(pred, gt):
    width = max(0., min(pred[2], gt[2]) - max(pred[0], gt[0]))
    height = max(0., min(pred[3], gt[3]) - max(pred[1], gt[1]))
    return width * height / area(gt)


def describe(values, limit):
    keys = ["min", "p10", "median", "p90", "max"]
    return dict(n=len(values), below_gate=sum(v < limit for v in values),
                area_fraction=dict(zip(keys, np.quantile(values, [0,.1,.5,.9,1]).tolist())))


def measure_real(labels, predictions, frame_lock, photo_lock, image_dir):
    groups = {row["id"].split("/", 1)[1]: row for row in labels}
    photos = {row["id"].split("/", 1)[1]: row for row in photo_lock["photos"]}
    ids = set(groups)
    if ids != set(photos) or ids != set(frame_lock["images"]) or ids != {r["id"] for r in predictions}:
        raise ValueError("frozen DC238 membership differs")
    measured = []
    for prediction in predictions:
        identifier = prediction["id"]
        label, photo, frame = groups[identifier], photos[identifier], frame_lock["images"][identifier]
        source = image_dir / (identifier + ".jpg")
        if sha(source) != frame["file_sha256"] or frame["file_sha256"] != photo["image_sha256"]:
            raise ValueError(f"original image hash changed: {identifier}")
        with Image.open(source) as jpg:
            width, height = jpg.size
            orientation = jpg.getexif().get(274, 1)
        if orientation in (5, 6, 7, 8):
            width, height = height, width
        if [height,width] != frame["shape"]:
            raise ValueError(f"EXIF display dimensions differ: {identifier}")
        target = label["value"]
        positive = label["source"] == "human" and target is not None
        if target != photo["gt"] or target != prediction["gt"] or positive != prediction["positive"]:
            raise ValueError(f"GT identity differs: {identifier}")
        if not positive:
            continue
        has_dimensions = "ow" in label or "oh" in label
        if has_dimensions and (label.get("ow"), label.get("oh")) != (width,height):
            raise ValueError(f"human box frame differs: {identifier}")
        quad = np.asarray(label["quad"],dtype=float)
        gt = np.r_[quad.min(axis=0), quad.max(axis=0)].tolist()
        pred = prediction["box"]
        if not (quad.shape == (4,2) and np.isfinite(quad).all() and
                0 <= gt[0] < gt[2] <= width and 0 <= gt[1] < gt[3] <= height):
            raise ValueError(f"human band geometry invalid: {identifier}")
        pred_frac = area(pred) / (width*height)
        if not math.isclose(pred_frac,prediction["fraction"],rel_tol=1e-12):
            raise ValueError(f"frozen prediction area changed: {identifier}")
        measured.append(dict(id=label["id"], gt=target, frame_wh=[width,height], exif_orientation=orientation,
                             label_dimensions_present=has_dimensions, human_aabb=gt, prediction_aabb=pred,
                             human_fraction=area(gt)/(width*height), prediction_fraction=pred_frac,
                             human_box_inclusion=containment(pred,gt), detector_score=prediction["score"],
                             reader_raw_correct=prediction["raw_correct"]))
    return measured


def frozen_gate_sweep(rows, gates):
    score_min = gates["detector"]
    confidence_min = gates["reader"]
    value_min, value_max = gates["value"]

    def outcome(row, minimum_fraction):
        if row["crop_ok"] and (not isinstance(row["text"],str) or
                               not isinstance(row["confidence"],(int,float)) or not row["reader_input_sha256"]):
            raise ValueError(f"frozen reader output missing: {row['id']}")
        accepted = (row["crop_ok"] and row["score"] >= score_min and row["fraction"] >= minimum_fraction and
                    row["confidence"] >= confidence_min and row["text"].isdigit() and
                    value_min <= int(row["text"]) <= value_max)
        if not row["positive"]:
            return "unlabeled_confirmed" if accepted else "unlabeled_unconfirmed"
        if not accepted:
            return "unconfirmed"
        return "correct" if int(row["text"]) == row["gt"] else "wrong"

    original = [outcome(row,gates["min_fraction"]) for row in rows]
    aliases = {"false_confirm":"unlabeled_confirmed", "rejected":"unlabeled_unconfirmed"}
    if any(value != aliases.get(row["outcome"],row["outcome"]) for row,value in zip(rows,original)):
        raise ValueError("area gate baseline failed exact replay")
    arms = []
    for fraction in [gates["min_fraction"], .01, 0.]:
        variants = [outcome(row,fraction) for row in rows]
        changes = [dict(id=row["id"],gt=row["gt"],prediction=row["text"],confidence=row["confidence"],
                        before=before,after=after) for row,before,after in zip(rows,original,variants)
                   if before != after]
        arms.append(dict(minimum_box_fraction=fraction, counts=Counter(variants),
                         new_outcomes=Counter(row["after"] for row in changes),changes=changes))
    return dict(valid_reader_crops=sum(row["crop_ok"] for row in rows), arms=arms)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--photo-lock", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    photos = read(args.photo_lock)
    labels = HERE / "dc238_labels.jsonl"
    frame = args.canonical / "baseline-lock.json"
    predictions = args.canonical / "B640__B_best.json"
    bindings = {"labels_sha256":sha(labels), "baseline_lock_sha256":sha(frame),
                "baseline_predictions_sha256":sha(predictions)}
    if any(photos[key] != value for key,value in bindings.items()):
        raise ValueError("frozen label/model data hashes differ")
    canonical = read(frame)
    limit = photos["thresholds"]["min_fraction"]
    if limit != canonical["thresholds"]["min_fraction"]:
        raise ValueError("frozen area gates differ")
    gt = [json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines() if line.strip()]
    predictions_rows = read(predictions)
    measured = measure_real(gt,predictions_rows,canonical,photos,DC_IMG)
    sweep = frozen_gate_sweep(predictions_rows,photos["thresholds"])
    small = [row for row in measured if row["prediction_fraction"] < limit]
    for row in small:
        row["human_also_below_gate"] = row["human_fraction"] < limit
    coco = read(args.coco)
    frames = {row["id"]:row for row in coco["images"]}
    synthetic = [ann["bbox"][2]*ann["bbox"][3]/(frames[ann["image_id"]]["width"]*frames[ann["image_id"]]["height"])
                 for ann in coco["annotations"]]
    summary = dict(
        formula="axis-aligned band box area / EXIF-oriented whole frame area",
        note="human and synthetic band regions may have different margins",
        area_gate=limit, real=describe([r["human_fraction"] for r in measured],limit),
        synth=describe(synthetic,limit), verified_originals=len(gt),
        human_label_dimension_metadata=sum(r["label_dimensions_present"] for r in measured),
        small_gate=dict(n=len(small), groups=Counter("human_below" if r["human_also_below_gate"] else "human_at_or_above"
                                                  for r in small),
                        zero_overlap=sum(r["human_box_inclusion"] == 0 for r in small),
                        inclusion_below_half=sum(r["human_box_inclusion"] < .5 for r in small),
                        reader_already_raw_correct=sum(r["reader_raw_correct"] for r in small)),
        hash_bindings=dict(**bindings, coco_sha256=sha(args.coco), photo_lock_sha256=sha(args.photo_lock),
                           script_sha256=sha(Path(__file__))),
    )
    with args.out.open("x",encoding="utf-8") as output:
        json.dump(dict(summary=summary, area_gate_failure_rows=small, labeled_rows=measured,
                       frozen_gate_sweep=sweep),
                  output,indent=2,ensure_ascii=False)
    print(json.dumps(summary,indent=2))
    print(json.dumps([dict(minimum_box_fraction=arm["minimum_box_fraction"],counts=arm["counts"],
                           new_outcomes=arm["new_outcomes"]) for arm in sweep["arms"]],indent=2))


if __name__ == "__main__":
    main()
