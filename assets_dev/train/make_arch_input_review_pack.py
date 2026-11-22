"""판독 구조 후보 입력 예시 큐 — A 전체 프레임 / B 영역 크롭 (2026-11-22).

카드 "전체 장면에서 읽는 구조와 영역을 거치는 구조를 명세한다". Codex
눈검용: A 시점(전체 프레임 축소)과 B 시점(밴드 AABB 여백 0/15/40% 크롭)을
같은 장면에서 나란히 둔다. 문맥 보존 판정은 Codex 가 한다.

사용:
  python -B assets_dev/train/make_arch_input_review_pack.py \
      --out assets_dev/train/_diag/arch_input_review_20261122
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
DC_IMG = HERE.parent / "upstream" / "datacluster-glucometer-ocr" / "glucometer_images"
TONE = HERE / "_diag" / "dc238_gen10b_band_tone_20261122.json"
GEN10B = HERE / "synth_coco" / "GEN10B_TRAIN" / "train2017"
ROW_H = 240
rng = random.Random(2026112214)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def gray(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("L")


def thumb(im, h):
    im = im.copy()
    im.thumbnail((2400, h))
    return im.convert("RGB")


def crop_margin(im, box, m, frame_wh):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    dx, dy = w * m, h * m
    fw, fh = frame_wh if frame_wh else im.size
    return im.crop((max(0, int(x0 - dx)), max(0, int(y0 - dy)),
                    min(fw, int(x1 + dx)), min(fh, int(y1 + dy))))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tone = json.loads(TONE.read_text(encoding="utf-8"))
    dc_rows = sorted((tone["rows"]["dc238"]), key=lambda r: r["id"])
    picks = [dc_rows[0], dc_rows[len(dc_rows) // 2], dc_rows[-1]] + \
            sorted(tone["rows"]["gen10b"], key=lambda r: r["id"])[3:5]
    args.out.mkdir(parents=True, exist_ok=False)
    public, sealed, sheet_rows = [], [], []
    for r in picks:
        corpus = "dc238" if r["id"].startswith("datacluster/") else "gen10b"
        path = (DC_IMG / f"{r['id'].split('/', 1)[1]}.jpg") if corpus == "dc238" else (GEN10B / r["id"])
        im = gray(path)
        views = {"A_full": thumb(im, ROW_H - 30)}
        for m, name in ((0.0, "B_crop_m0"), (0.15, "B_crop_m15"), (0.40, "B_crop_m40")):
            c = crop_margin(im, r["aabb"], m, r["frame_wh"])
            views[name] = thumb(c, ROW_H - 30)
        anon = f"a{len(sealed) + 1:03d}"
        for name, v in views.items():
            png = args.out / f"{anon}_{name}.png"
            v.save(png)
            public.append(dict(anon_id=f"{anon}_{name}", png=png.name, sha256=sha256(png)))
        sealed.append(dict(anon=anon, corpus=corpus, id=r["id"],
                           band_area_fraction=r["nominal_area_fraction"],
                           tone=r["p95_minus_p05"]["nominal"]))
        sheet_rows.append((anon, views))
    order = list(range(len(sheet_rows)))
    rng.shuffle(order)
    labels = ["A_full", "B_crop_m0", "B_crop_m15", "B_crop_m40"]
    sheet = Image.new("RGB", (4 * 640 + 20, ROW_H * len(sheet_rows) + 30), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), "A full-frame view vs B region crops (margin 0/15/40) — shuffled scenes", fill="black")
    y = 30
    for i in order:
        anon, views = sheet_rows[i]
        for k, name in enumerate(labels):
            sheet.paste(views[name], (10 + k * 640, y + 25))
            draw.text((12 + k * 640, y + 4), f"{anon}:{name}", fill="red")
        y += ROW_H
    sheet.save(args.out / "contact_sheet.png")
    (args.out / "manifest_public.json").write_text(
        json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "manifest_sealed.json").write_text(
        json.dumps(dict(pairs=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(out=str(args.out), scenes=len(sealed),
                          sealed_sha256=sha256(args.out / "manifest_sealed.json")), indent=2))


if __name__ == "__main__":
    main()
