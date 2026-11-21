"""Independent stored-corpus checks; no generator geometry functions are imported.

Legacy data receives structural checks, never automatic semantic relabeling.
Pixel readability cannot be certified by this module. Coverage is explicit.
"""
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import cv2


def _finite_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in box)
            and box[2] > box[0] and box[3] > box[1])


def _numeric(label):
    return isinstance(label, str) and bool(label) and label.isascii() and label.isdigit()


def _target_checks(row, errors):
    rid = row.get("id", "<missing>")
    def bad(reason):
        errors.append(f"{rid}: {reason}")
    if row.get("target_schema_version") != 2:
        return
    dt, rt = row.get("detector_target"), row.get("reader_target_kind")
    if dt not in {"positive", "negative", "ignore"}:
        bad("invalid detector_target")
    if rt not in {"numeric", "blank", "ignore"}:
        bad("invalid reader_target_kind")
    if row.get("content_kind") not in {"glucose", "code", "off_lcd", "no_device", "special", "unknown"}:
        bad("invalid content_kind")
    if row.get("digit_band_present") is not None and type(row.get("digit_band_present")) is not bool:
        bad("invalid digit_band_present")
    if "digit_band_present" not in row:
        bad("missing digit_band_present")
    leg = row.get("legibility")
    if leg not in {"readable", "unreadable", "unknown"}:
        bad("invalid legibility")
    if rt == "numeric" and (not _numeric(row.get("reader_label")) or leg != "readable"):
        bad("numeric reader target requires readable complete numeric label")
    if rt == "blank" and row.get("reader_label") != "":
        bad("blank reader target requires empty string")
    if rt == "ignore" and row.get("reader_label", "MISSING") is not None:
        bad("ignore reader target requires null label")
    if rt == "blank" and row.get("content_kind") in {"code", "special", "unknown"}:
        bad("context-only or unknown crop must not become blank")
    ev = row.get("target_evidence")
    if not isinstance(ev, dict) or not ev.get("method") or not ev.get("reason"):
        bad("v2 target requires evidence method and reason")
    else:
        keys = ["image_sha256"]
        unselected = (rt == "ignore" and ev.get("crop_state") == "not_selected"
                      and ev.get("crop_sha256") is None)
        if not unselected:
            keys.append("crop_sha256")
        for key in keys:
            value = ev.get(key)
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                bad(f"invalid evidence {key}")
        if rt == "blank" and ev.get("reason") != "no_target_sequence_in_final_crop":
            bad("blank requires explicit final-crop absence evidence")
    if dt == "positive" and not _finite_box(row.get("box")):
        bad("positive detector target requires final-image box")


def validate_rows(rows):
    errors, warnings = [], []
    ids = [r.get("id") for r in rows]
    for rid, count in Counter(ids).items():
        if count != 1:
            errors.append(f"duplicate manifest id: {rid}")
    if not rows:
        errors.append("empty manifest")
    groups = defaultdict(Counter)
    for row in rows:
        rid = row.get("id")
        if not isinstance(rid, str) or not rid or "/" in rid or "\\" in rid or rid in {".", ".."}:
            errors.append(f"invalid manifest id: {rid!r}")
        dims_ok = all(isinstance(row.get(k), int) and not isinstance(row[k], bool) and row[k] > 1 for k in ("w", "h"))
        if not dims_ok:
            errors.append(f"{rid}: invalid image dimensions")
        box = row.get("box")
        v2 = row.get("target_schema_version") == 2
        if row.get("target_schema_version") not in (None, 2):
            errors.append(f"{rid}: unsupported target_schema_version")
        positive = row.get("detector_target") == "positive" if v2 else row.get("has_band", 1) == 1
        if not v2:
            if "has_band" in row and (type(row["has_band"]) is not int or row["has_band"] not in (0, 1)):
                errors.append(f"{rid}: has_band must be integer 0 or 1")
            kind = row.get("scene_kind")
            if kind is not None and kind not in {"positive", "negative"}:
                errors.append(f"{rid}: invalid scene_kind")
            if kind == "positive" and row.get("has_band") != 1:
                errors.append(f"{rid}: positive scene/has_band conflict")
            if kind == "negative" and row.get("has_band") != 0:
                errors.append(f"{rid}: negative scene/has_band conflict")
            if positive:
                if not _numeric(row.get("label")):
                    errors.append(f"{rid}: positive label must be numeric string")
            elif box is not None or row.get("label") is not None or not row.get("neg_reason"):
                errors.append(f"{rid}: negative row requires null box/label and reason")
        if positive or box is not None:
            if not _finite_box(box):
                errors.append(f"{rid}: invalid/nonfinite box")
            elif dims_ok and not (0 <= box[0] < box[2] <= row["w"]-1 + .11
                                  and 0 <= box[1] < box[3] <= row["h"]-1 + .11):
                errors.append(f"{rid}: box outside final image")
        db = row.get("digit_box")
        if db is not None and not _finite_box(db):
            errors.append(f"{rid}: invalid/nonfinite digit_box")
        elif db is not None and dims_ok and (db[0] < 0 or db[1] < 0 or db[2] > row["w"]-1 or db[3] > row["h"]-1):
            warnings.append(f"{rid}: digit field outside final image; readability not certified")
        if row.get("scene_group_id"):
            groups[row["scene_group_id"]][rid.rsplit("_", 1)[-1]] += 1
        _target_checks(row, errors)
    for gid, kinds in groups.items():
        if not (kinds["pos"] == kinds["neg"] == kinds["off"] == 1):
            errors.append(f"{gid}: expected exactly one pos/neg/off variant")
    return errors, warnings


def merge_diagnostics(directory, rows, path):
    """Explicit diagnostic-only reader; never called by training datasets.

    Sidecar geometry stays outside the training manifest. Bind every diagnostic
    row to stored image bytes before using its named pre-camera coordinates.
    Other diagnostic metadata is preserved under _diagnostics, never promoted
    into training target fields.
    """
    root = Path(directory)
    image_dir = root / "train2017" if (root / "train2017").is_dir() else root / "images"
    entries = [json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    by = {r["id"]: r for r in rows}
    diag_by = {}
    for item in entries:
        rid = item.get("id")
        if rid not in by or rid in diag_by:
            raise ValueError(f"unknown/duplicate diagnostic id: {rid}")
        expected = hashlib.sha256((image_dir / (rid + ".png")).read_bytes()).hexdigest()
        if item.get("image_sha256") != expected:
            raise ValueError(f"{rid}: diagnostic image hash mismatch")
        if not isinstance(item.get("coordinate_frames", {}), dict):
            raise ValueError(f"{rid}: invalid diagnostic coordinate_frames")
        rects, quad, glass = item.get("rects"), item.get("quad_panel"), item.get("glass_rect_panel")
        if rects is not None and (not isinstance(rects, list) or any(
                not isinstance(r, list) or len(r) != 5 or not _finite_box(r[:4]) or not isinstance(r[4], str) for r in rects)):
            raise ValueError(f"{rid}: invalid diagnostic rects")
        if quad is not None and (not isinstance(quad, list) or len(quad) != 4 or any(
                not isinstance(p, list) or len(p) != 2 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in p) for p in quad)):
            raise ValueError(f"{rid}: invalid diagnostic quad_panel")
        if glass is not None and not _finite_box(glass):
            raise ValueError(f"{rid}: invalid diagnostic glass_rect_panel")
        diag_by[rid] = item
    result = []
    for row in rows:
        merged = dict(row)
        diag = diag_by.get(row["id"])
        if diag:
            for key in ("rects", "quad_panel", "glass_rect_panel", "coordinate_frames"):
                if key in diag:
                    merged[key] = diag[key]
            merged["_diagnostics"] = diag
        result.append(merged)
    return result


def validate_corpus(directory, image_limit=None):
    """All rows/COCO checked; image_limit bounds decoding only, never hidden."""
    root = Path(directory)
    rows = [json.loads(s) for s in (root / "manifest.jsonl").read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    errors, warnings = validate_rows(rows)
    manifest = {r["id"]: r for r in rows if isinstance(r.get("id"), str)}
    image_dir = root / "train2017" if (root / "train2017").is_dir() else root / "images"
    expected = {rid + ".png" for rid in manifest}
    actual = {p.name for p in image_dir.iterdir() if p.is_file()} if image_dir.is_dir() else set()
    if actual != expected:
        errors.append(f"image files differ: missing={len(expected-actual)} extra={len(actual-expected)}")
    inspected = 0
    image_hashes = {}
    names = sorted(expected & actual)
    if image_limit is not None:
        if image_limit < 0:
            raise ValueError("image_limit must be nonnegative")
        names = names[:image_limit]
    for fname in names:
        path = image_dir / fname
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        inspected += 1
        row = manifest[fname[:-4]]
        if im is None:
            errors.append(f"{fname}: image decode failed")
        elif im.shape[:2] != (row["h"], row["w"]):
            errors.append(f"{fname}: actual dimensions differ from manifest")
        if row.get("target_schema_version") == 2:
            image_hashes[fname] = hashlib.sha256(path.read_bytes()).hexdigest()
            ev = row.get("target_evidence", {})
            if isinstance(ev, dict) and ev.get("image_sha256") != image_hashes[fname]:
                errors.append(f"{fname}: evidence image hash mismatch")
    ann_path = root / "annotations/instances_train2017.json"
    coco_checked = ann_path.is_file()
    if coco_checked:
        coco = json.loads(ann_path.read_text(encoding="utf-8-sig"))
        images, anns = coco.get("images", []), coco.get("annotations", [])
        cats = coco.get("categories", [])
        if len(cats) != 1:
            errors.append("COCO must declare exactly one category")
        category = cats[0].get("id") if len(cats) == 1 else None
        if len({im.get("id") for im in images}) != len(images):
            errors.append("duplicate COCO image id")
        if len({im.get("file_name") for im in images}) != len(images):
            errors.append("duplicate COCO filename")
        if {im.get("file_name") for im in images} != expected:
            errors.append("COCO filenames differ from manifest")
        if len({a.get("id") for a in anns}) != len(anns):
            errors.append("duplicate COCO annotation id")
        by = defaultdict(list)
        image_ids = {im.get("id") for im in images}
        for ann in anns:
            by[ann.get("image_id")].append(ann)
            if ann.get("image_id") not in image_ids:
                errors.append("COCO annotation references unknown image")
        for im in images:
            fname = im.get("file_name", "")
            row = manifest.get(fname[:-4])
            if row is None:
                continue
            if (im.get("width"), im.get("height")) != (row["w"], row["h"]):
                errors.append(f"{fname}: COCO/manifest dimensions differ")
            positive = row.get("detector_target") == "positive" if row.get("target_schema_version") == 2 else row.get("has_band", 1) == 1
            items = by[im.get("id")]
            if len(items) != int(positive):
                errors.append(f"{fname}: wrong annotation count for detector target")
            for ann in items:
                b = ann.get("bbox")
                finite = isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in b)
                if not finite or b[2] <= 1 or b[3] <= 1:
                    errors.append(f"{fname}: invalid/nonfinite/tiny COCO bbox")
                    continue
                if b[0] < 0 or b[1] < 0 or b[0]+b[2] > row["w"]+.01 or b[1]+b[3] > row["h"]+.01:
                    errors.append(f"{fname}: COCO bbox outside image")
                box = row.get("box")
                if _finite_box(box) and any(abs(x-y) > .021 for x, y in zip((b[0], b[1], b[0]+b[2], b[1]+b[3]), box)):
                    errors.append(f"{fname}: COCO bbox differs from manifest box")
                if ann.get("category_id") != category:
                    errors.append(f"{fname}: unknown annotation category")
                area = ann.get("area")
                if not isinstance(area, (int, float)) or not math.isfinite(area) or abs(area-b[2]*b[3]) > .02:
                    errors.append(f"{fname}: COCO area differs from bbox")
    return {"pass": not errors, "errors": errors, "warnings": warnings,
            "rows_checked": len(rows), "images_decoded": inspected,
            "images_total": len(expected), "coco_checked": coco_checked,
            "semantic_status": "v2 evidence schema checked; legacy readability unreviewed",
            "crop_evidence_pixels_checked": False}
