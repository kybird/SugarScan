"""Compare DC238 and GEN10B with the existing band p95-p5 luminance ruler."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from audit_dc238_band_scale import DC_IMG, area, read, sha
from measure_polarity import polarity_of

HERE = Path(__file__).resolve().parent
VARIANTS = ("nominal", "inset", "left", "right", "up", "down")
PERTURBATION = .05
SCALE_CUTS = (0., .02, .04, .08, .12, 1.)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def variants(box):
    x0, y0, x1, y1 = box
    dx, dy = (x1-x0)*PERTURBATION, (y1-y0)*PERTURBATION
    return {
        "nominal": box,
        "inset": (x0+dx, y0+dy, x1-dx, y1-dy),
        "left": (x0-dx, y0, x1-dx, y1),
        "right": (x0+dx, y0, x1+dx, y1),
        "up": (x0, y0-dy, x1, y1-dy),
        "down": (x0, y0+dy, x1, y1+dy),
    }


def measure(task):
    identifier, image, frame_wh, box, expected_file_sha, expected_gray_sha = task
    encoded = image.read_bytes()
    file_sha = sha_bytes(encoded)
    if expected_file_sha is not None and file_sha != expected_file_sha:
        raise ValueError(f"frozen JPEG hash differs: {identifier}")
    with Image.open(BytesIO(encoded)) as opened:
        gray = np.asarray(ImageOps.exif_transpose(opened).convert("L"))
    height, width = gray.shape
    if list(frame_wh) != [width, height]:
        raise ValueError(f"display geometry differs: {identifier}")
    if expected_gray_sha is not None and sha_bytes(gray.tobytes()) != expected_gray_sha:
        raise ValueError(f"frozen grayscale differs: {identifier}")
    if not all(np.isfinite(box)) or box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"invalid band box: {identifier}")
    scales = np.asarray((width, height, width, height), dtype=float)
    values, clipped = {}, []
    for name, crop in variants(box).items():
        fraction = np.asarray(crop) / scales
        if min(fraction) < 0 or max(fraction) > 1:
            clipped.append(name)
        result = polarity_of(gray, fraction)
        values[name] = result[1] if result is not None else None
    return dict(id=identifier, image_sha256=file_sha, frame_wh=frame_wh, aabb=box,
                nominal_area_fraction=area(box)/(width*height), clipped_variants=clipped,
                p95_minus_p05=values)


def quantiles(values):
    return dict(zip(("p10", "median", "p90"), np.quantile(values,[.1,.5,.9]).tolist())) if values else None


def summarize(rows):
    nominal = [row["p95_minus_p05"]["nominal"] for row in rows
               if row["p95_minus_p05"]["nominal"] is not None]
    complete = [row["p95_minus_p05"] for row in rows
                if all(value is not None for value in row["p95_minus_p05"].values())]
    bands = {}
    for low, high in zip(SCALE_CUTS,SCALE_CUTS[1:]):
        values = [row["p95_minus_p05"]["nominal"] for row in rows
                  if low <= row["nominal_area_fraction"] < high
                  and row["p95_minus_p05"]["nominal"] is not None]
        bands[f"{low:g}..{high:g}"] = dict(n=len(values), nominal=quantiles(values))
    return dict(planned=len(rows), nominal_n=len(nominal), nominal=quantiles(nominal),
                by_area_fraction=bands, complete_pairs=len(complete),
                clipped_by_variant=Counter(name for row in rows for name in row["clipped_variants"]),
                sensitivity={name:dict(values=quantiles([row[name] for row in complete]),
                    paired_delta=quantiles([row[name]-row["nominal"] for row in complete]),
                    absolute_paired_delta=quantiles([abs(row[name]-row["nominal"]) for row in complete]))
                    for name in VARIANTS},
                maximum_change=quantiles([max(abs(v-row["nominal"]) for v in row.values()) for row in complete]))


def real_tasks(scale, canonical, photo_lock):
    locks = read(canonical)
    photos = read(photo_lock)
    labels = HERE/"dc238_labels.jsonl"
    if (sha(canonical)!=photos["baseline_lock_sha256"]
            or sha(labels)!=photos["labels_sha256"]
            or scale["summary"]["hash_bindings"]["labels_sha256"]!=sha(labels)
            or scale["summary"]["hash_bindings"]["baseline_lock_sha256"]!=sha(canonical)):
        raise ValueError("the scale audit and frozen photo/label bindings differ")
    photo_by_id = {p["id"]:p for p in photos["photos"]}
    label_rows = (json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines() if line.strip())
    human = {p["id"]:p for p in label_rows
             if p["source"]=="human" and p["value"] is not None}
    if set(human)!={row["id"] for row in scale["labeled_rows"]}:
        raise ValueError("DC238 positive IDs differ")
    for row in scale["labeled_rows"]:
        identifier = row["id"]
        stem = identifier.split("/",1)[1]
        frame = locks["images"][stem]
        photo = photo_by_id[identifier]
        quad = np.asarray(human[identifier]["quad"])
        bounds = np.r_[quad.min(axis=0),quad.max(axis=0)].tolist()
        if (bounds!=row["human_aabb"] or frame["file_sha256"]!=photo["image_sha256"]
                or frame["shape"][::-1]!=row["frame_wh"]):
            raise ValueError(f"DC238 row differs from coordinate and image bindings: {identifier}")
        yield identifier, DC_IMG/(stem+".jpg"), row["frame_wh"], bounds, frame["file_sha256"], frame["gray_sha256"]


def synth_tasks(coco):
    inventory = read(coco)
    image_by_id = {row["id"]:row for row in inventory["images"]}
    for annotation in inventory["annotations"]:
        row = image_by_id[annotation["image_id"]]
        x, y, w, h = annotation["bbox"]
        identifier = row["file_name"]
        yield identifier,coco.parent.parent/"train2017"/identifier,[row["width"],row["height"]],(x,y,x+w,y+h),None,None


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--scale-audit", type=Path, required=True)
    parser.add_argument("--baseline-lock", type=Path, required=True)
    parser.add_argument("--photo-lock", type=Path, required=True)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    tasks = {"dc238":list(real_tasks(read(args.scale_audit),args.baseline_lock,args.photo_lock)),
             "gen10b":list(synth_tasks(args.coco))}
    for name, group in tasks.items():
        if len({task[0] for task in group})!=len(group):
            raise ValueError(f"duplicated band image in {name}")
    inputs = {**{k:sha(p) for k,p in vars(args).items() if isinstance(p,Path) and k!="out"},
              "ruler":sha(HERE/"measure_polarity.py"),"script":sha(Path(__file__))}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = {name:list(pool.map(measure,group)) for name,group in tasks.items()}
    summary = {name:summarize(group) for name,group in rows.items()}
    output = dict(summary=summary, rows=rows, input_sha256=inputs,
                  decode="PIL ImageOps.exif_transpose + convert L; native pixels without resize or normalization",
                  axis="measure_polarity.polarity_of p95-p5 only", relative_perturbation=PERTURBATION)
    with args.out.open("x",encoding="utf-8") as path:
        json.dump(output,path,indent=2,ensure_ascii=False)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
