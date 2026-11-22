"""처음부터 학습 데이터 사전 승인 큐 — 익명 컷 (2026-11-22).

카드 "처음부터 학습할 합성 데이터와 검증 데이터를 검수한다". 훈련 승인 전
Codex 눈검용: 숫자 크롭(글자 증거)과 off_lcd/no_device 프레임(빈/문맥 증거)
샘플을 익명으로 낸다. 선정 규칙은 전수 규칙이다 — train 타깃에서 값 문자열
정렬 후 등간격 12개, 음성 train 행은 등간격 12개(종류 균형). 판정은 Codex.

사용:
  python -B assets_dev/train/make_fromscratch_review_pack.py \
      --audit assets_dev/train/_diag/fromscratch_data_20261122/fromscratch_audit.json \
      --out assets_dev/train/_diag/fromscratch_data_20261122/review
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROW_H = 220
rng = random.Random(2026112216)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def corpus_dir(name):
    return {"GEN10B": "GEN10B_TRAIN", "GEN10C": "GEN10C_TRAIN", "GEN9": "GEN9_READER"}[name]


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.audit.read_text(encoding="utf-8"))
    rows = data["targets"]
    train_pos = sorted((t for t in rows if t["split"] == "train"
                        and t["reader_target_kind"] == "numeric"),
                       key=lambda t: (t["reader_label"], t["id"]))
    pick_pos = [train_pos[i] for i in range(0, len(train_pos), max(1, len(train_pos) // 12))][:12]
    neg = sorted((t for t in rows if t["split"] == "train"
                  and t["reader_target_kind"] == "ignore"), key=lambda t: t["id"])
    step = max(1, len(neg) // 12)
    pick_neg = [neg[i] for i in range(0, len(neg), step)][:12]
    args.out.mkdir(parents=True, exist_ok=False)
    public, sealed, sheet_rows = [], [], []
    for k, t in enumerate(pick_pos + pick_neg, 1):
        corpus, rid = t["id"].split(":", 1)
        png = HERE / "synth_coco" / corpus_dir(corpus) / "train2017" / f"{rid}.png"
        im = Image.open(png).convert("L")
        if t["reader_target_kind"] == "numeric":
            x0, y0, x1, y1 = [int(round(v)) for v in t["box"]]
            crop = im.crop((max(0, x0 - 10), max(0, y0 - 8), x1 + 10, y1 + 8))
        else:
            crop = im.copy()
        crop.thumbnail((1800, ROW_H - 30))
        anon = f"r{k:03d}"
        out_png = args.out / f"{anon}.png"
        crop.convert("RGB").save(out_png)
        public.append(dict(anon_id=anon, png=out_png.name, sha256=sha256(out_png)))
        sealed.append(dict(anon=anon, id=t["id"], split=t["split"],
                           kind=t["reader_target_kind"], content_kind=t["content_kind"],
                           label=t["reader_label"], group=t["scene_group_id"]))
        sheet_rows.append((anon, crop.convert("RGB")))
    order = list(range(len(sheet_rows)))
    rng.shuffle(order)
    sheet = Image.new("RGB", (1830, ROW_H * len(sheet_rows) + 30), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), f"from-scratch data pre-approval cuts — {len(sheet_rows)} rows (shuffled)", fill="black")
    y = 30
    for i in order:
        anon, im = sheet_rows[i]
        sheet.paste(im, (10, y + 25))
        draw.text((12, y + 4), anon, fill="red")
        y += ROW_H
    sheet.save(args.out / "contact_sheet.png")
    (args.out / "manifest_public.json").write_text(
        json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "manifest_sealed.json").write_text(
        json.dumps(dict(selection_rule="train positives sorted by (label,id) 등간격 12 + "
                                       "train ignore rows 등간격 12; 판정=글자·빈/문맥 증거",
                        pairs=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(out=str(args.out), rows=len(sheet_rows),
                          sealed_sha256=sha256(args.out / "manifest_sealed.json")), indent=2))


if __name__ == "__main__":
    main()
