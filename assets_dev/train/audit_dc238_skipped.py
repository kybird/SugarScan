"""Prepare full-frame evidence for rows marked skipped, without model outputs.

This script reads labels and source photos only. It never changes GT or performs
OCR inference. Visual judgments are separate sidecar evidence, not replacement GT.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    labels = ROOT / "dc238_labels.jsonl"
    rows = [json.loads(s) for s in labels.read_text(encoding="utf-8").splitlines() if s.strip()]
    rows = sorted((r for r in rows if r.get("value") is None and r.get("source") == "skipped"), key=lambda r: r["id"])
    source = ROOT.parent / "upstream/datacluster-glucometer-ocr/glucometer_images"
    cases = []
    for index, row in enumerate(rows):
        path = source / (row["id"].split("/", 1)[1] + ".jpg")
        assert path.is_file()
        with Image.open(path) as im:
            oriented = ImageOps.exif_transpose(im)
            cases.append(dict(index=index, id=row["id"], image_path=str(path),
                image_sha256=sha(path), original_label=row, width=oriented.width, height=oriented.height,
                exif_orientation=im.getexif().get(274, 1), review_status="pending"))
    for start in range(0, len(cases), 6):
        sheet = Image.new("RGB", (1000, 1500), "white")
        draw = ImageDraw.Draw(sheet)
        for i, case in enumerate(cases[start:start+6]):
            with Image.open(case["image_path"]) as im:
                display = ImageOps.exif_transpose(im).convert("RGB")
                display.thumbnail((490, 470), Image.Resampling.LANCZOS)
                x, y = (i % 2) * 500, (i // 2) * 500
                draw.text((x+5, y+4), f"#{case['index']:02d} {case['id'][-35:]}", fill="black")
                sheet.paste(display, (x+(500-display.width)//2, y+26+(470-display.height)//2))
        sheet.save(out / f"full_sheet_{start//6}.png")
    (out / "cases.json").write_text(json.dumps(dict(label_path=str(labels), label_sha256=sha(labels),
        method="original full frames only; no detector/reader outputs read by this script", cases=cases),
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"n": len(cases), "label_sha256": sha(labels), "out": str(out)}, indent=2))


def detail(out, index, box):
    record = json.loads((out / "cases.json").read_text(encoding="utf-8"))["cases"][index]
    assert sha(Path(record["image_path"])) == record["image_sha256"]
    with Image.open(record["image_path"]) as im:
        image = ImageOps.exif_transpose(im).convert("RGB")
        bounds = [round(x * image.width) if i % 2 == 0 else round(x * image.height) for i, x in enumerate(box)]
        crop = image.crop(bounds)
        crop.save(out / f"manual_detail_{index:02d}.png")
        evidence = {"index": index, "normalized_box": box, "pixel_box": bounds,
                    "selection": "manual full-frame visual inspection, no model box",
                    "source_sha256": record["image_sha256"]}
        (out / f"manual_detail_{index:02d}.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")


def verify(out):
    """Verify evidence bindings and summarize human annotations, without OCR."""
    bundle = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    assert sha(Path(bundle["label_path"])) == bundle["label_sha256"], "original label file changed"
    review = json.loads((out / "visual_review.json").read_text(encoding="utf-8"))
    assert review["original_label_sha256"] == bundle["label_sha256"]
    cases, annotations = bundle["cases"], review["cases"]
    assert len(cases) == len(annotations) == len({c["id"] for c in cases})
    for case, annotation in zip(cases, annotations):
        assert case["id"] == annotation["id"] and case["index"] == annotation["index"]
        assert case["image_sha256"] == annotation["image_sha256"] == sha(Path(case["image_path"]))
        assert annotation["gt_change_approved"] is False
        detail_record = json.loads((out / f"manual_detail_{case['index']:02d}.json").read_text(encoding="utf-8"))
        assert detail_record["source_sha256"] == case["image_sha256"]
        with Image.open(case["image_path"]) as image, Image.open(out / f"manual_detail_{case['index']:02d}.png") as saved:
            expected = ImageOps.exif_transpose(image).convert("RGB").crop(detail_record["pixel_box"])
            assert expected.size == saved.size and expected.tobytes() == saved.tobytes()
    result = dict(n=len(cases), source_and_label_hashes_unchanged=True,
        original_pixel_details_match=True, gt_changes_approved=0,
        categories=dict(sorted(Counter(c["category"] for c in annotations).items())))
    (out / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def details_from(out, review_path):
    """Replay saved human detail selections; never infer a crop from a model."""
    review = json.loads(review_path.read_text(encoding="utf-8"))
    cases = json.loads((out / "cases.json").read_text(encoding="utf-8"))["cases"]
    assert len(cases) == len(review["cases"])
    for case, annotation in zip(cases, review["cases"]):
        assert case["id"] == annotation["id"] and case["image_sha256"] == annotation["image_sha256"]
        detail(out, case["index"], annotation["manual_box_normalized"])
    (out / "visual_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--detail", type=int)
    ap.add_argument("--box", type=float, nargs=4)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--details-from", type=Path, help="Replay recorded human detail boxes from a review JSON")
    args = ap.parse_args()
    if args.verify:
        verify(args.out.resolve())
    elif args.details_from:
        details_from(args.out.resolve(), args.details_from.resolve())
    elif args.detail is None:
        prepare(args.out.resolve())
    else:
        assert args.box and 0 <= args.box[0] < args.box[2] <= 1 and 0 <= args.box[1] < args.box[3] <= 1
        detail(args.out.resolve(), args.detail, args.box)
