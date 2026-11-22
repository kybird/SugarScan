"""동일 촬영 후보 큐 — 시각 검수용 팩 생성 (2026-11-22).

freeze_real_photo_groups.py 의 dhash 결과에서 시각 검수 대상층만 뽑아
익명 접촉시트·공개 manifest·봉인 sidecar 를 만든다. 시각 판정(동일 촬영
여부)은 Codex 가 하며 이 자는 재료만 낸다(glm53-sugarscan-redesign-handoff).

선정 규칙(전수 규칙이며 chosen example 이 아니다):
  - 층 A: 해밍 0 쌍 중 원본 SHA 가 다른 쌍(정확 재다운로드 중복 제외) 전부
  - 층 B: DC238 내 해밍 ≤2 쌍 전부(코퍼스가 작아 그대로 다 넣는다)
  -Datumo 해밍 1~2 쌍(1,073)은 접촉시트에 넣지 않고 목록만 queue_le2_datumo.json

사용:
  python -B assets_dev/train/make_same_shoot_review_pack.py \
      --freeze assets_dev/train/_diag/real_photo_groups_freeze_20261122_v2/groups_freeze.json \
      --out assets_dev/train/_diag/real_photo_groups_freeze_20261122_v2/review
"""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
DC_IMG = HERE.parent / "upstream" / "datacluster-glucometer-ocr" / "glucometer_images"
DATUMO = HERE.parent / "upstream" / "datumo"
ROW_H = 240


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def load_display(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def path_of(row):
    return (DC_IMG / f"{row['id']}.jpg") if row["corpus"] == "dc238" else (
        DATUMO / "extracted" / "TILDE" / f"{row['id']}.jpg")


def fit(im, box_w, box_h):
    im.thumbnail((box_w, box_h))
    return im


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--freeze", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    rows = {r["id"]: r for r in freeze["rows"]}
    queue = freeze["queue_le4"]
    exact = set()
    by_sha = {}
    for r in freeze["rows"]:
        by_sha.setdefault(r["sha256"], []).append(r["id"])
    for ids in by_sha.values():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                exact.add((ids[i], ids[j]))

    def is_exact(p):
        key = (min(p["id_a"], p["id_b"]), max(p["id_a"], p["id_b"]))
        return key in exact

    tier_a = [p for p in queue if p["hamming"] == 0 and not is_exact(p)]
    tier_b = [p for p in queue if p["hamming"] <= 2 and
              p["corpus_a"] == "dc238" and p["corpus_b"] == "dc238" and p["hamming"] > 0]
    datumo_le2 = [p for p in queue if 0 < p["hamming"] <= 2 and p["corpus_a"] == "datumo"
                  and p["corpus_b"] == "datumo" and not is_exact(p)]
    sheet_pairs = tier_a + tier_b

    args.out.mkdir(parents=True, exist_ok=False)
    public, sealed = [], []
    sheet_rows = []
    for k, p in enumerate(sorted(sheet_pairs, key=lambda x: (x["corpus_a"], x["id_a"], x["id_b"])), 1):
        anon = f"q{k:03d}"
        a, b = rows[p["id_a"]], rows[p["id_b"]]
        for side, r in (("a", a), ("b", b)):
            png = args.out / f"{anon}{side}.png"
            img = fit(load_display(path_of(r)), 960, ROW_H - 20)
            img.save(png)
            public.append(dict(anon_id=f"{anon}{side}", png=str(png.relative_to(args.out.parent)),
                                sha256=sha256(png)))
        sealed.append(dict(anon=anon, hamming=p["hamming"],
                           id_a=a["id"], id_b=b["id"], corpus=a["corpus"],
                           sha_a=a["sha256"], sha_b=b["sha256"],
                           gt_a=a["gt_value"], gt_b=b["gt_value"],
                           session_a=a["session_key"], session_b=b["session_key"],
                           device_a=a["device_key"], device_b=b["device_key"]))
        sheet_rows.append((anon, p, a, b))

    (args.out / "manifest_public.json").write_text(
        json.dumps(dict(tier_a="ham0 non-exact pairs", tier_b="dc238 ham 1-2 pairs",
                        rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "manifest_sealed.json").write_text(
        json.dumps(dict(tiers=dict(A=len(tier_a), B=len(tier_b)),
                        selection_rule="tierA=ham0 non-exact; tierB=dc238 ham<=2 non-zero; "
                                       "datumo ham1-2 list-only",
                        pairs=sealed), ensure_ascii=False, indent=2),
        encoding="utf-8")
    (args.out / "queue_le2_datumo.json").write_text(
        json.dumps(datumo_le2, ensure_ascii=False, indent=2), encoding="utf-8")

    sheet = Image.new("RGB", (1960, ROW_H * len(sheet_rows) + 30), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), f"same-shoot candidates — tierA ham0 non-exact {len(tier_a)} + "
                      f"tierB dc238 ham<=2 {len(tier_b)} | dhash 9x8 | display-oriented", fill="black")
    y = 30
    for anon, p, a, b in sheet_rows:
        for x, r in ((0, a), (990, b)):
            img = fit(load_display(path_of(r)), 960, ROW_H - 30)
            sheet.paste(img, (x, y + 25))
        draw.text((4, y + 4), f"{anon} ham={p['hamming']}", fill="red")
        draw.text((994, y + 4), f"{anon} ham={p['hamming']}", fill="red")
        y += ROW_H
    sheet.save(args.out / "contact_sheet.png")

    print(json.dumps(dict(out=str(args.out), tier_a=len(tier_a), tier_b=len(tier_b),
                          datumo_le2_list=len(datumo_le2),
                          sheet=str(args.out / "contact_sheet.png"),
                          sealed_sha256=sha256(args.out / "manifest_sealed.json"),
                          freeze_script_sha256=freeze["hash_bindings"]["script_sha256"]),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
