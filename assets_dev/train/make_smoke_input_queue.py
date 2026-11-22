"""경로 점검 학습 입력 큐 — 모델이 실제로 본 배치 (2026-11-22).

카드 "두 판독 구조의 학습과 평가 연결을 시험한다". Codex 눈검용: 두 후보가
실제로 소비한 배치 입력(장면 letterbox 416 프레임 양·음 + 승인 11행
144x96)을 모델 입력 그대로(역정규화 PNG) 익명으로 낸다. 선정 규칙:
AuditedScenes 의 pos/neg 첫 6행씩 + 11행 전부. 판정은 Codex.

사용:
  python -B assets_dev/train/make_smoke_input_queue.py \
      --audit assets_dev/train/_diag/fromscratch_data_20261122_v3/fromscratch_audit.json \
      --out assets_dev/train/_diag/candidate_paths_smoke_20261122/input_queue
"""
import argparse
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
from candidate_paths_smoke import (AuditedScenes, SEED, load_first_batch,  # noqa: E402
                                   CTX_DIRS, load_display)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    scenes = AuditedScenes(audit)
    first_batch, _ = load_first_batch(HERE / "_diag" / "fromscratch_data_20261122_v3" / "first_batch_queue")
    args.out.mkdir(parents=True, exist_ok=False)
    public, sealed, rows = [], [], []
    picks = scenes.pos[:6] + scenes.neg[:6]
    for it in picks:
        img = (it["x"][0].numpy() * 255).round().astype(np.uint8)
        anon = f"s{len(sealed)+1:03d}"
        png = args.out / f"{anon}.png"
        cv2.imwrite(str(png), img)
        public.append(dict(anon_id=anon, png=png.name, sha256=sha256(png)))
        sealed.append(dict(anon=anon, kind="scene_frame_416", id=it["id"], positive=it["positive"]))
        rows.append((anon, img))
    for fb in first_batch:
        img = ((fb["tensor"][0].numpy() + 0.5) * 255).round().astype(np.uint8)
        anon = f"s{len(sealed)+1:03d}"
        png = args.out / f"{anon}.png"
        cv2.imwrite(str(png), img)
        public.append(dict(anon_id=anon, png=png.name, sha256=sha256(png)))
        sealed.append(dict(anon=anon, kind="approved_crop_144x96", id=fb["id"]))
        rows.append((anon, img))
    rng = random.Random(SEED)
    order = list(range(len(rows)))
    rng.shuffle(order)
    H = 200
    sheet = Image.new("RGB", (700, H * len(rows) + 30), "white")
    d = ImageDraw.Draw(sheet)
    d.text((8, 6), f"actual training inputs — {len(rows)} rows (shuffled)", fill="black")
    y = 30
    for i in order:
        anon, img = rows[i]
        im = Image.fromarray(img)
        im.thumbnail((660, H - 30))
        sheet.paste(im, (10, y + 25))
        d.text((12, y + 4), anon, fill="red")
        y += H
    sheet.save(args.out / "contact_sheet.png")
    (args.out / "manifest_public.json").write_text(
        json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "manifest_sealed.json").write_text(
        json.dumps(dict(pairs=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(out=str(args.out), rows=len(rows),
                          sealed_sha256=sha256(args.out / "manifest_sealed.json")), indent=2))


if __name__ == "__main__":
    main()
