"""단일 변화 축 짝 시각 검수 팩 (2026-11-22).

prepare_axis_single_change_pairs.py 의 48짝을 Codex 눈검용 접촉시트로
낸다(왼쪽 대조·오른쪽 변형, 익명). 시각 판정(숫자 획 보존·특징 재현)은
Codex 소관이다. 봉인 manifest 에만 실 장면·축·실현값을 둔다.

사용:
  python -B assets_dev/train/make_axis_pair_review_pack.py \
      --pairs assets_dev/train/_diag/axis_single_change_pairs_20261122/pairs.json \
      --out assets_dev/train/_diag/axis_single_change_pairs_20261122/review
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw

ROW_H = 230
rng = random.Random(20261122)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    with Image.open(path) as im:
        return im.convert("L").copy()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.pairs.read_text(encoding="utf-8"))
    root = args.pairs.parent
    rows = list(data["rows"])
    order = list(range(len(rows)))
    rng.shuffle(order)
    args.out.mkdir(parents=True, exist_ok=False)
    public, sealed = [], []
    sheet_rows = []
    for k, i in enumerate(order, 1):
        r = rows[i]
        anon = f"p{k:03d}"
        a = load(root / r["control_png"])
        b = load(root / r["variant_png"])
        for side, im in (("a", a), ("b", b)):
            im.thumbnail((940, ROW_H - 30))
            png = args.out / f"{anon}{side}.png"
            im.save(png)
            public.append(dict(anon_id=f"{anon}{side}", png=png.name, sha256=sha256(png)))
        sealed.append(dict(anon=anon, pair=r["pair"], axis=r["axis"],
                           realized=r["realized"], band_tone_control=r["band_tone_control"],
                           band_tone_variant=r["band_tone_variant"],
                           control_sha256=r["control_sha256"],
                           variant_sha256=r["variant_sha256"]))
        sheet_rows.append((anon, a, b))
    sheet = Image.new("RGB", (1900, ROW_H * len(sheet_rows) + 30), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), f"single-change axis pairs — left control / right variant, {len(sheet_rows)} rows (shuffled)",
              fill="black")
    y = 30
    for anon, a, b in sheet_rows:
        sheet.paste(a, (10, y + 25))
        sheet.paste(b, (955, y + 25))
        draw.text((12, y + 4), anon, fill="red")
        draw.text((957, y + 4), anon, fill="red")
        y += ROW_H
    sheet.save(args.out / "contact_sheet.png")
    (args.out / "manifest_public.json").write_text(
        json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "manifest_sealed.json").write_text(
        json.dumps(dict(pairs=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(out=str(args.out), rows=len(rows),
                          sealed_sha256=sha256(args.out / "manifest_sealed.json")), indent=2))


if __name__ == "__main__":
    main()
