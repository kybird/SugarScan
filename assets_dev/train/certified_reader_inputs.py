"""Materialize only adjudicated, hash-bound reader tensors."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from synth_integrity import _target_checks


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bound_reader_set(root, height, width):
    targets = root / "bound_targets_v2.jsonl"
    report = json.loads((root/"adjudication.json").read_text(encoding="utf-8"))
    if report["bound_targets_sha256"] != digest(targets):
        raise ValueError("bound reader targets changed after adjudication")
    rows = [json.loads(line) for line in targets.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != report["rows"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("bound reader set count or ID mismatch")
    individual_review = report.get("method") == "sealed_individual_gen9_crop_review_v1"
    if individual_review and (not report["review_seals"] or any(
            digest(Path(seal["path"])) != seal["sha256"] for seal in report["review_seals"])):
        raise ValueError("individual review seals are missing or changed")
    items, tensors = [], {}
    for row in rows:
        errors = []
        _target_checks(row, errors)
        if row.get("target_schema_version") != 2 or errors:
            raise ValueError(f"invalid bound reader row {row['id']}: {errors}")
        kind = row["reader_target_kind"]
        if kind == "ignore":
            continue
        ev = row["target_evidence"]
        if individual_review:
            if ev["method"] != report["method"] or ev["review_status"] != "accepted" or row["split"] != report["split"]:
                raise ValueError(f"invalid individual review binding: {row['id']}")
        elif kind == "numeric" and (row["layer"] not in report["approved_layers"] or
                                  row["cohort_status"] != "approved_layer" or
                                  not ev["certificate_valid"]):
            raise ValueError(f"unapproved numeric target: {row['id']}")
        for name in ("image", "crop", "tensor"):
            path = Path(ev[name+"_path"])
            hash_key = "tensor_file_sha256" if name == "tensor" else name+"_sha256"
            if digest(path) != ev[hash_key]:
                raise ValueError(f"changed {name}: {row['id']}")
        crop = cv2.imread(ev["crop_path"], cv2.IMREAD_UNCHANGED)
        tensor = np.load(ev["tensor_path"], allow_pickle=False)
        if crop is None or crop.dtype != np.uint8 or crop.shape != (height, width):
            raise ValueError("unexpected approved crop format")
        if tensor.shape != (1,1,height,width) or tensor.dtype != np.float32:
            raise ValueError("unexpected approved tensor format")
        if hashlib.sha256(tensor.tobytes()).hexdigest() != ev["tensor_sha256"] or not np.array_equal(
                tensor[0,0], crop.astype(np.float32)/255-.5):
            raise ValueError("approved crop and training tensor differ")
        name = row["id"]+".png"
        items.append((name, row["actual_pred_box"], row["reader_label"]))
        tensors[name] = tensor[0]
    if not items:
        raise ValueError("bound reader set contains no approved inputs")
    return items, tensors, len(rows)-len(items), report["bound_targets_sha256"]
