"""Generate paired GEN10B frames at the measured low band luminance range."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from audit_band_tone_gap import measure, sha_bytes, summarize
from audit_dc238_band_scale import read, sha


def sample_frames(audit, corpus, count, target):
    catalog = {}
    for line in (corpus/"manifest.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            catalog[row["id"]+".png"] = row
    # Hash order fixes selection independently of decoder or model behavior.
    potential = sorted(audit["rows"]["gen10b"],key=lambda row:sha_bytes(row["id"].encode()))
    selected, profiles = [],set()
    for row in potential:
        if not .04 <= row["nominal_area_fraction"] < .08 or "nominal" in row["clipped_variants"]:
            continue
        if row["p95_minus_p05"]["nominal"] < 2*target:
            continue
        source = catalog[row["id"]]
        if source["has_band"]!=1 or source["profile"] in profiles:
            continue
        profiles.add(source["profile"])
        selected.append((row,source))
        if len(selected)==count:
            return selected
    raise ValueError(f"only {len(selected)} eligible distinct profiles")


def population(readings):
    return summarize([row["metrics"] for row in readings])


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--tone-audit", required=True,type=Path)
    parser.add_argument("--corpus", required=True,type=Path)
    parser.add_argument("--out", required=True,type=Path)
    parser.add_argument("--pairs", type=int,default=8)
    args = parser.parse_args()
    if args.pairs<1:
        raise ValueError("at least one pair is required")
    audit = read(args.tone_audit)
    annotation = args.corpus/"annotations/instances_train2017.json"
    if sha(annotation)!=audit["input_sha256"]["coco"]:
        raise ValueError("source corpus annotations do not match the completed tone audit")
    target = round(audit["summary"]["dc238"]["nominal"]["p10"])
    selected = sample_frames(audit,args.corpus,args.pairs,target)
    args.out.mkdir(parents=True,exist_ok=False)
    treatment = {"control":[],"low_tone":[]}
    for number,(row,source) in enumerate(selected):
        encoded = (args.corpus/"train2017"/row["id"]).read_bytes()
        if sha_bytes(encoded)!=row["image_sha256"]:
            raise ValueError(f"source PNG differs: {row['id']}")
        with Image.open(BytesIO(encoded)) as opened:
            original = np.asarray(ImageOps.exif_transpose(opened).convert("L"))
        width,height = row["frame_wh"]
        if original.shape!=(height,width):
            raise ValueError(f"source PNG geometry differs: {row['id']}")
        band = row["aabb"]
        x0,y0 = np.floor(band[:2]).astype(int)
        x1,y1 = np.ceil(band[2:]).astype(int)
        anchor = float(np.median(original[y0:y1,x0:x1]))
        alpha = target / row["p95_minus_p05"]["nominal"]
        table = np.rint(anchor+alpha*(np.arange(256)-anchor)).astype(np.uint8)
        if not np.all(np.diff(table.astype(int))>=0):
            raise ValueError("unintended non-monotonic pixel map")
        changed = table[original]
        for name,pixels in (("control",original),("low_tone",changed)):
            path = args.out/f"pair_{number:02d}_{name}.png"
            Image.fromarray(pixels).save(path)
            with Image.open(path) as saved:
                decoded = np.asarray(saved)
            if not np.array_equal(decoded,pixels):
                raise ValueError("PNG encoding changed pixel coordinates or values")
            metrics = measure((path.stem,path,row["frame_wh"],band,None,None))
            expected = target if name=="low_tone" else row["p95_minus_p05"]["nominal"]
            tolerance = 1.000001 if name=="low_tone" else 0
            actual = metrics["p95_minus_p05"]["nominal"]
            if actual is None or abs(actual-expected)>tolerance:
                raise ValueError(f"band luminance not reproduced: {path}")
            treatment[name].append(dict(pair=number, image=path.name, metrics=metrics, profile=source["profile"],
                source_id=row["id"], scene_group_id=source["scene_group_id"], source_sha256=row["image_sha256"],
                source_number=source["label"], anchor=anchor, alpha=alpha if name=="low_tone" else 1.,
                decoded_pixel_sha256=sha_bytes(decoded.tobytes()), detector_target="ignore", reader_target_kind="ignore",
                reader_label=None))
    result = dict(target=target, pairs=args.pairs, source_audit_sha256=sha(args.tone_audit),
                  source_manifest_sha256=sha(args.corpus/"manifest.jsonl"), coco_sha256=sha(annotation),
                  source_ruler_sha256=sha(Path(__file__).with_name("audit_band_tone_gap.py")),
                  script_sha256=sha(Path(__file__)), geometry_policy="same raster and coordinates, pointwise LUT only",
                  measurements={name:population(rows) for name,rows in treatment.items()}, rows=treatment)
    (args.out/"result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(dict(pairs=args.pairs,target=target,
                          ranges={name:[row["metrics"]["p95_minus_p05"]["nominal"] for row in rows]
                                  for name,rows in treatment.items()}),indent=2))


if __name__=="__main__":
    main()
