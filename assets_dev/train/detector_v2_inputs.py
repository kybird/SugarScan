"""Strict detector-only projection of stored v2 targets, without legacy fallback."""
import hashlib
import json
from pathlib import Path

import cv2

from synth_integrity import _finite_box, _target_checks


def load_detector_targets(root, images, split):
    """Return filename -> (target kind, bound xyxy box), or None for legacy.

    All rows, including ignored rows, are ID/PNG/shape-bound before selection.
    COCO annotations never override a present v2 detector target.
    """
    root = Path(root).resolve()
    sidecar = root / "targets_v2.jsonl"
    if not sidecar.exists():
        # A versioned manifest cannot silently fall through to legacy labels.
        manifest = root / "manifest.jsonl"
        if manifest.exists():
            for line in manifest.read_text(encoding="utf-8").splitlines():
                if line.strip() and json.loads(line).get("target_schema_version") is not None:
                    raise ValueError("versioned detector manifest requires targets_v2.jsonl")
        return None
    rows = {}
    for line in sidecar.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in rows:
            raise ValueError("v2 detector target has absent or duplicate id")
        rows[identifier] = row
    if not rows:
        raise ValueError("empty v2 detector targets")
    files, image_ids, result = set(), set(), {}
    for image in images:
        filename = image["file_name"]
        if (not isinstance(filename,str) or Path(filename).name != filename or
                "/" in filename or "\\" in filename or not filename.endswith(".png")):
            raise ValueError("v2 detector image must be a local PNG basename")
        if filename in files or image["id"] in image_ids:
            raise ValueError("duplicate COCO image id or filename")
        files.add(filename); image_ids.add(image["id"])
        identifier = filename[:-4]
        if identifier not in rows:
            raise ValueError(f"missing v2 detector target: {identifier}")
        row = rows[identifier]
        errors = []
        _target_checks(row,errors)
        if row.get("target_schema_version") != 2 or errors:
            raise ValueError(f"invalid v2 detector target {identifier}: {errors}")
        path = root / split / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["target_evidence"]["image_sha256"]:
            raise ValueError(f"v2 detector PNG hash mismatch: {identifier}")
        pixels = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if pixels is None:
            raise ValueError(f"cannot decode v2 detector PNG: {identifier}")
        h,w = pixels.shape
        if (any(type(row.get(k)) is not int for k in ("w","h")) or
                (row["w"],row["h"]) != (w,h) or
                any(k in image and image[k] != v for k,v in (("width",w),("height",h)))):
            raise ValueError(f"v2 detector actual image dimensions mismatch: {identifier}")
        kind = row["detector_target"]
        box = row.get("box")
        if kind == "positive":
            if not _finite_box(box) or not (0 <= box[0] < box[2] <= w-1+.11 and
                                           0 <= box[1] < box[3] <= h-1+.11):
                raise ValueError(f"v2 detector positive bound box invalid: {identifier}")
            box = list(box)
        else:
            box = None
        result[filename] = (kind,box)
    if {filename[:-4] for filename in files} != set(rows):
        raise ValueError("extra/stale v2 detector target ids")
    return result
