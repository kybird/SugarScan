"""첫 학습 배치 재요청 큐 — 로더 경로 확정 크롭 11건 (2026-11-22).

카드 "처음부터 학습할 합성 데이터와 검증 데이터를 검수한다" 재작업.
2026-11-22 Codex 판정: "실제 학습에 넘길 소규모 첫 배치는 로더 적용 후 확정
크롭/텐서의 무표시 PNG 를 해시 연결해 재요청." 이 자는 사람 전사 확인 11행의
BandCrops 실경로 크롭(±2px 패드·int 절단·144×96)을 무표시 PNG 로 내고
봉인 manifest 에 원 id·크롭/텐서 SHA·전사 검수 해시를 묶는다.

사용:
  python -B assets_dev/train/make_first_batch_queue.py \
      --audit assets_dev/train/_diag/fromscratch_data_20261122_v3/fromscratch_audit.json \
      --out assets_dev/train/_diag/fromscratch_data_20261122_v3/first_batch_queue
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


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
    data = json.loads(args.audit.read_text(encoding="utf-8"))
    numeric = [t for t in data["targets"] if t["reader_target_kind"] == "numeric"]
    if len(numeric) != 11:
        raise ValueError(f"expected 11 confirmed numeric rows, got {len(numeric)}")
    args.out.mkdir(parents=True, exist_ok=False)
    public, sealed = [], []
    for k, t in enumerate(numeric, 1):
        corpus, rid = t["id"].split(":", 1)
        d = {"GEN10B": "GEN10B_TRAIN", "GEN10C": "GEN10C_TRAIN", "GEN9": "GEN9_READER"}[corpus]
        png = HERE / "synth_coco" / d / "train2017" / f"{rid}.png"
        im = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
        x0, y0, x1, y1 = (int(v) for v in t["gt_source_box"])
        PX0, PY0 = max(0, int(x0 - 2.0)), max(0, int(y0 - 2.0))
        PX1, PY1 = min(im.shape[1], int(x1 + 2.0) + 1), min(im.shape[0], int(y1 + 2.0) + 1)
        crop = im[PY0:PY1, PX0:PX1]
        tensor = cv2.resize(crop, (144, 96)).astype(np.float32) / 255.0 - 0.5
        crop_sha = hashlib.sha256(np.ascontiguousarray(crop).tobytes()).hexdigest()
        tensor_sha = hashlib.sha256(np.ascontiguousarray(tensor).tobytes()).hexdigest()
        if crop_sha != t["target_evidence"]["crop_sha256"] or tensor_sha != t["target_evidence"]["tensor_sha256"]:
            raise ValueError(f"loader-path crop hash drift: {t['id']}")
        anon = f"b{k:02d}"
        out_png = args.out / f"{anon}.png"
        cv2.imwrite(str(out_png), cv2.resize(crop, (144, 96)))
        public.append(dict(anon_id=anon, png=out_png.name, sha256=sha256(out_png)))
        sealed.append(dict(anon=anon, id=t["id"], group=t["scene_group_id"],
                           label=t["reader_label"], crop_sha256=crop_sha,
                           tensor_sha256=tensor_sha,
                           review_sha256=t["target_evidence"]["review_sha256"]))
    (args.out / "manifest_public.json").write_text(
        json.dumps(dict(rows=public, note="BandCrops 실경로 확정 크롭 144x96 무표시"), ensure_ascii=False, indent=2),
        encoding="utf-8")
    (args.out / "manifest_sealed.json").write_text(
        json.dumps(dict(pairs=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(out=str(args.out), rows=len(sealed),
                          sealed_sha256=sha256(args.out / "manifest_sealed.json")), indent=2))


if __name__ == "__main__":
    main()
