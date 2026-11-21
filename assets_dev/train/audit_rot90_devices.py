"""Bind visual device-name review of DC238 rot90 photos to frozen route results.

No inference or GT edits. Device names must be entered only after looking at the
original photos and must not be inferred from colors or recognition outcomes.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
PHOTO = HERE.parent / "upstream/datacluster-glucometer-ocr/glucometer_images"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(run, orientation, out):
    lock = json.loads((run / "baseline-lock.json").read_text(encoding="utf-8"))
    rows = json.loads((orientation / "rows.json").read_text(encoding="utf-8"))
    ids = json.loads((orientation / "rot90_devices_index.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows}
    assert set(ids) == {r["id"] for r in rows if "rot90" in r["tags"]}
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for index, identifier in enumerate(ids):
        row = by_id[identifier]
        stem = identifier.split("/", 1)[1]
        path = PHOTO / (stem + ".jpg")
        assert sha(path) == row["source_sha256"] == lock["images"][stem]["file_sha256"]
        with Image.open(path) as im:
            display = ImageOps.exif_transpose(im).convert("RGB")
            dimensions = list(display.size)
            display.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            display.save(out / f"full_frame_{index:02d}.jpg", quality=95)
        cases.append(dict(index=index, id=identifier, source_path=str(path.resolve()),
            source_sha256=row["source_sha256"], oriented_dimensions=dimensions,
            gt=row["gt"], routes=row["routes"], review_status="pending"))
    result = dict(lock_path=str((run / "baseline-lock.json").resolve()),
        lock_sha256=sha(run / "baseline-lock.json"),
        orientation_rows_path=str((orientation / "rows.json").resolve()),
        orientation_rows_sha256=sha(orientation / "rows.json"),
        cases=cases)
    (out / "cases.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"photos": len(cases), "out": str(out)}, indent=2))


def detail(out, index, box, turns):
    case = json.loads((out / "cases.json").read_text(encoding="utf-8"))["cases"][index]
    assert sha(case["source_path"]) == case["source_sha256"]
    with Image.open(case["source_path"]) as im:
        display = ImageOps.exif_transpose(im).convert("RGB")
        bounds = [round(x * (display.width if i % 2 == 0 else display.height)) for i, x in enumerate(box)]
        crop = display.crop(bounds)
        if turns:
            crop = crop.rotate(turns * 90, expand=True)
        crop.save(out / f"print_detail_{index:02d}.png")
    evidence = dict(index=index, source_sha256=case["source_sha256"], box_normalized=box,
        pixel_box=bounds, visual_ccw_quarter_turns=turns,
        note="Manual printed-name evidence only; no model coordinates or OCR used")
    (out / f"print_detail_{index:02d}.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


def verify(out, review_path):
    bundle = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    review = json.loads(review_path.read_text(encoding="utf-8"))
    assert sha(bundle["lock_path"]) == bundle["lock_sha256"]
    assert sha(bundle["orientation_rows_path"]) == bundle["orientation_rows_sha256"]
    assert review["baseline_lock_sha256"] == bundle["lock_sha256"]
    assert review["orientation_rows_sha256"] == bundle["orientation_rows_sha256"]
    assert len(bundle["cases"]) == len(review["cases"])
    totals = defaultdict(Counter)
    transitions = defaultdict(Counter)
    for case, human in zip(bundle["cases"], review["cases"]):
        assert case["id"] == human["id"] and case["source_sha256"] == human["source_sha256"] == sha(case["source_path"])
        assert case["routes"] == human["routes"]
        assert human["printed_evidence"] and human["device_family"]
        ev = json.loads((out / f"print_detail_{case['index']:02d}.json").read_text(encoding="utf-8"))
        assert human["manual_print_selection"] == ev
        assert human["print_detail_sha256"] == sha(out / f"print_detail_{case['index']:02d}.png")
        assert ev["source_sha256"] == case["source_sha256"]
        with Image.open(case["source_path"]) as im, Image.open(out / f"print_detail_{case['index']:02d}.png") as saved:
            crop = ImageOps.exif_transpose(im).convert("RGB").crop(ev["pixel_box"])
            if ev["visual_ccw_quarter_turns"]:
                crop = crop.rotate(ev["visual_ccw_quarter_turns"] * 90, expand=True)
            assert crop.size == saved.size and crop.tobytes() == saved.tobytes()
        family = human["device_family"]
        for route, result in case["routes"].items():
            totals[family + "/" + route][result["outcome"]] += 1
            transitions[family + "/" + route][case["routes"]["identity"]["outcome"] + "->" + result["outcome"]] += 1
    report = dict(photos=len(bundle["cases"]), family_counts=dict(Counter(c["device_family"] for c in review["cases"])),
        paired_outcomes={k:dict(v) for k,v in totals.items()}, transitions={k:dict(v) for k,v in transitions.items()},
        source_route_and_detail_bindings="PASS", review_sha256=sha(review_path))
    (out / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


def replay(out, review_path):
    review = json.loads(review_path.read_text(encoding="utf-8"))
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases) == len(review["cases"])
    for case, human in zip(cases, review["cases"]):
        assert case["id"] == human["id"] and case["source_sha256"] == human["source_sha256"]
        ev = human["manual_print_selection"]
        detail(out, case["index"], ev["box_normalized"], ev["visual_ccw_quarter_turns"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", type=Path, default=HERE / "_diag/stack_diagnosis_20261120_canonical")
    ap.add_argument("--orientation", type=Path, default=HERE / "_diag/frame_orientation_20261121")
    ap.add_argument("--detail", type=int)
    ap.add_argument("--box", nargs=4, type=float)
    ap.add_argument("--visual-turns", type=int, default=0)
    ap.add_argument("--verify", type=Path)
    ap.add_argument("--replay-review", type=Path)
    args = ap.parse_args()
    if args.verify:
        verify(args.out, args.verify)
    elif args.replay_review:
        replay(args.out, args.replay_review)
    elif args.detail is not None:
        assert args.box and 0 <= args.box[0] < args.box[2] <= 1 and 0 <= args.box[1] < args.box[3] <= 1
        detail(args.out, args.detail, args.box, args.visual_turns)
    else:
        prepare(args.run, args.orientation, args.out)
