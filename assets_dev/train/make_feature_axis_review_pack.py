"""특징 축 검수 큐 — 실촬·합성 대표/극단층 접촉시트 (2026-11-22).

카드 "실촬과 합성의 특징 차이를 같은 자로 잰다". 측정은 동결 자의 결과
(dc238_gen10b_band_tone_20261122.json 등)를 그대로 쓰고, 이 자는 Codex
눈검(반사·그림자·가림·획 형태 분리)용 재료만 낸다. 시각 판정은 이 자가
대행하지 않는다(glm53-sugarscan-redesign-handoff 시각 검수 구간).

선정 규칙(전수 규칙, chosen example 아님):
- tone 축: 코퍼스별 nominal p95−p5 정렬에서 하위 30·중앙 10·상위 10
- size 축: 코퍼스별 밴드 면적비 최소 10장(전체 프레임 축소본, 무표시)
- orientation 축: 사람 rot90 태그 14장+rot45 10장 전부(전체 프레임 축소본)
- stroke 축: 동결 개발 평가의 오답 확정 4장 크롭(기존 보존판 재사용)
crop 은 밴드 AABB 를 EXIF 표시 좌표계에서 잘라 여백 15%·높이 200px 로
맞춘다. 변환은 이 파일에 적은 대로만 적용한다.

사용:
  python -B assets_dev/train/make_feature_axis_review_pack.py \
      --tone assets_dev/train/_diag/dc238_gen10b_band_tone_20261122.json \
      --photo-lock assets_dev/train/_diag/frozen_dc238_20261121/photo-lock.json \
      --canonical assets_dev/train/_diag/stack_diagnosis_20261120_canonical \
      --out assets_dev/train/_diag/feature_axis_review_20261122
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
DC_IMG = HERE.parent / "upstream" / "datacluster-glucometer-ocr" / "glucometer_images"
GEN10B = HERE / "synth_coco" / "GEN10B_TRAIN" / "train2017"
ROW_H = 220
rng = random.Random(20261122)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def image_path(corpus, ident):
    if corpus == "dc238":
        stem = ident.split("/", 1)[1] if "/" in ident else ident
        return DC_IMG / f"{stem}.jpg"
    return GEN10B / ident


def load_display_gray(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("L")


def band_crop(row, margin=0.15, height=ROW_H - 30):
    x0, y0, x1, y1 = row["aabb"]
    w, h = x1 - x0, y1 - y0
    dx, dy = w * margin, h * margin
    im = load_display_gray(image_path(row["_corpus"], row["id"]))
    fw, fh = im.size
    box = (max(0, int(x0 - dx)), max(0, int(y0 - dy)),
           min(fw, int(x1 + dx)), min(fh, int(y1 + dy)))
    crop = im.crop(box)
    crop.thumbnail((1800, height))
    return crop.convert("RGB")


def frame_thumb(corpus, ident, height=ROW_H - 30):
    im = load_display_gray(image_path(corpus, ident))
    im = im.resize((max(1, int(im.width * height / im.height)), height))
    return im.convert("RGB")


def mid_slice(items, count):
    n = len(items)
    start = (n - count) // 2
    return items[start:start + count]


def sheet(rows_images, labels, title, out_png):
    width = max(im.width for im in rows_images) + 20
    sheet = Image.new("RGB", (width, ROW_H * len(rows_images) + 30), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), title, fill="black")
    y = 30
    for im, label in zip(rows_images, labels):
        sheet.paste(im, (10, y + 22))
        draw.text((12, y + 4), label, fill="red")
        y += ROW_H
    sheet.save(out_png)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--tone", type=Path, required=True)
    ap.add_argument("--photo-lock", type=Path, required=True)
    ap.add_argument("--canonical", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tone = json.loads(args.tone.read_text(encoding="utf-8"))
    lock = json.loads(args.photo_lock.read_text(encoding="utf-8"))
    canonical = json.loads((args.canonical / "B640__B_best.json").read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=False)

    public, sealed, entries = [], [], []

    def add(anon, png_path, facts):
        public.append(dict(anon_id=anon, png=png_path.name,
                           sha256=sha256(png_path)))
        sealed.append(dict(anon=anon, **facts))

    # tone 축: 코퍼스별 하위 30 / 중앙 10 / 상위 10
    tone_rows = []
    for corpus in ("dc238", "gen10b"):
        for r in tone["rows"][corpus]:
            r = dict(r)
            r["_corpus"] = corpus
            tone_rows.append(r)
    tone_imgs, tone_labels = [], []
    tiers = []
    for corpus in ("dc238", "gen10b"):
        rows = sorted((r for r in tone_rows if r["_corpus"] == corpus),
                      key=lambda r: r["p95_minus_p05"]["nominal"])
        tiers += [(f"tone-low-{corpus}", rows[:30]), (f"tone-mid-{corpus}", mid_slice(rows, 10)),
                  (f"tone-high-{corpus}", rows[-10:])]
    # size 축: 면적비 최소 10장(전체 프레임)
    for corpus in ("dc238", "gen10b"):
        rows = sorted((r for r in tone_rows if r["_corpus"] == corpus),
                      key=lambda r: r["nominal_area_fraction"])
        tiers.append((f"size-smallest-{corpus}", rows[:10]))
    size_specs = {name for name, _ in tiers if name.startswith("size-")}

    for tier_name, rows in tiers:
        for r in rows:
            anon = f"v{len(entries) + 1:04d}"
            png = args.out / f"{anon}.png"
            if tier_name in size_specs:
                img = frame_thumb(r["_corpus"], r["id"])
            else:
                img = band_crop(r)
            img.save(png)
            add(anon, png, dict(tier=tier_name, corpus=r["_corpus"], id=r["id"],
                                tone_p95_minus_p05=r["p95_minus_p05"]["nominal"],
                                band_area_fraction=r["nominal_area_fraction"],
                                aabb=r["aabb"], image_sha256=r["image_sha256"]))
            entries.append((tier_name, anon))

    # orientation 축: 사람 rot90/rot45 태그 전체 프레임
    rot_rows = [p for p in lock["photos"]
                if set(p.get("human_tags", [])) & {"rot90", "rot45"}]
    for p in rot_rows:
        stem = p["id"].split("/", 1)[1]
        anon = f"v{len(entries) + 1:04d}"
        png = args.out / f"{anon}.png"
        frame_thumb("dc238", stem).save(png)
        add(anon, png, dict(tier="orientation-tagged", corpus="dc238", id=stem,
                            human_tags=p.get("human_tags", []),
                            image_sha256=p["image_sha256"]))
        entries.append(("orientation-tagged", anon))

    # stroke 축: 동결 평가의 오답 확정 크롭(기존 보존판 재사용 — visual-review-queue 위치로 매핑)
    queue = json.loads((args.canonical / "review" / "visual-review-queue.json").read_text(encoding="utf-8"))
    wrong_pngs = {q["id"]: (args.canonical / "review" / f"{i:03d}_{q['category']}.png")
                  for i, q in enumerate(queue) if q.get("category") == "wrong_confirmed"}
    for r in (x for x in canonical if x.get("positive") and x.get("outcome") == "wrong"):
        review_png = wrong_pngs.get(r["id"])
        if review_png is None or not review_png.exists():
            raise ValueError(f"wrong-confirmed review png missing for {r['id']}")
        anon = f"v{len(entries) + 1:04d}"
        png = args.out / f"{anon}.png"
        with Image.open(review_png) as im:
            im.convert("RGB").save(png)
        add(anon, png, dict(tier="stroke-wrong-confirmed", corpus="dc238", id=r["id"],
                            text=r.get("text"), gt=r.get("gt"),
                            source_png=str(review_png)))
        entries.append(("stroke-wrong-confirmed", anon))

    # 접촉시트(축별, 무작위 순서 — 코퍼스·층을 눈으로 구분할 수 없게)
    order = list(range(len(entries)))
    rng.shuffle(order)
    for axis in ("tone", "size", "orientation", "stroke"):
        picked = [i for i in order if entries[i][0].startswith(axis)]
        imgs, labels = [], []
        for i in picked:
            anon = entries[i][1]
            with Image.open(args.out / f"{anon}.png") as im:
                imgs.append(im.convert("RGB").copy())
            labels.append(anon)
        sheet(imgs, labels, f"{axis} axis — shuffled anonymized, {len(imgs)} rows",
              args.out / f"sheet_{axis}.png")

    (args.out / "manifest_public.json").write_text(
        json.dumps(dict(rows=public,
                        note="무표시 원본 크롭/축소본. 박스 좌표는 봉인 파일에만."),
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "manifest_sealed.json").write_text(
        json.dumps(dict(selection_rule="tone: per-corpus sort by nominal p95-p5, "
                                       "bottom30/mid10/top10; size: smallest area-fraction 10; "
                                       "orientation: all human rot90/rot45; stroke: 4 wrong-confirmed",
                        pairs=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(out=str(args.out), rows=len(entries),
                          tiers={k: sum(1 for t, _ in entries if t.startswith(k))
                                 for k in ("tone", "size", "orientation", "stroke")},
                          sealed_sha256=sha256(args.out / "manifest_sealed.json")),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
