"""Export the exact GEN9 crops accepted by individual blind review."""
import argparse
from collections import Counter
import json
from pathlib import Path

from certified_reader_inputs import digest


def export(adjudication, out):
    report = json.loads(adjudication.read_text(encoding="utf-8"))
    rows = report["targets"]
    if Counter(r["reader_target_kind"] for r in rows) != report["counts"]:
        raise ValueError("adjudication counts differ from targets")
    groups = {}
    by_split = {"train": [], "val": []}
    for row in rows:
        split = row["split"]
        if groups.setdefault(row["scene_group_id"], split) != split:
            raise ValueError("scene group crosses train and validation")
        kind = row["reader_target_kind"]
        positive_source = row["source_negative_name"] is None
        kind_map = {None: "glucose", "off_lcd": "off_lcd", "no_device": "no_device"}
        if (kind == "blank" and positive_source) or (kind == "numeric" and not positive_source):
            raise ValueError("review and source context disagree")
        target = dict(id=row["id"], scene_group_id=row["scene_group_id"], split=split,
                      target_schema_version=2, content_kind=kind_map[row["source_negative_name"]],
                      digit_band_present=None, detector_target="ignore",
                      reader_target_kind=kind, reader_label=row["reader_label"],
                      legibility="readable" if kind == "numeric" else "unknown",
                      actual_pred_box=row["actual_pred_box"])
        evidence = dict(method="sealed_individual_gen9_crop_review_v1", review_status="accepted",
                        reason="no_target_sequence_in_final_crop" if kind == "blank" else row["reason"],
                        crop_state="selected", image_path=row["source_path"],
                        image_sha256=row["source_sha256"], crop_path=row["crop_path"], crop_sha256=row["crop_sha256"],
                        tensor_path=row["tensor_path"], tensor_file_sha256=row["tensor_file_sha256"],
                        tensor_sha256=row["tensor_sha256"], public_token=row["token"])
        target["target_evidence"] = evidence
        by_split[split].append(target)
    out.mkdir(parents=True, exist_ok=False)
    for split, targets in by_split.items():
        root = out / split
        root.mkdir()
        path = root / "bound_targets_v2.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in targets), encoding="utf-8")
        counts = dict(Counter(row["reader_target_kind"] for row in targets))
        info = dict(rows=len(targets), split=split, bound_targets_sha256=digest(path), counts=counts,
                    method="sealed_individual_gen9_crop_review_v1", review_seals=report["review_seals"],
                    upstream_adjudication_sha256=digest(adjudication))
        (root / "adjudication.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(split, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--adjudication", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    export(args.adjudication, args.out)
