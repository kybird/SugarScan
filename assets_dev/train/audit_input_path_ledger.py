"""모델 입력 경로 원장 — 경로별 입력 픽셀·정규화·크롭 해시와 예제 재현 (2026-11-22).

카드 "실제 모델 입력과 평가 입력의 동등성을 검증한다". 세 개의 실동작
경로(python 개발 평가·Dart 원본·Dart 슬롯 재구성)가 같은 사진에서 다른
입력을 만드는 것을 동결 자료에서 경로별로 묶는다. 모델을 다시 돌리지
않는다 — 모든 수치는 해시로 동결된 기존 산출에서 나온다.

경로 정의와 소스 위치는 docs/reports/input-parity-audit-20261120.md 의
'확인한 실제 경로' 표가 정본이다. 640·144×96·회색조·2%·0.25·0.85·10..600 은
관찰 조건이지 새 설계의 상수가 아니다(카드 Notes). 가이드 ROI(카메라 경로)와
사람 밴드 상자 크롭은 모델 입력이 아니다.

사용:
  python -B assets_dev/train/audit_input_path_ledger.py \
      --rows assets_dev/train/_diag/dc238_photo_input_20261122_aot/rows.json \
      --canonical assets_dev/train/_diag/stack_diagnosis_20261120_canonical \
      --photo-lock assets_dev/train/_diag/frozen_dc238_20261121/photo-lock.json \
      --parity assets_dev/train/_diag/input_parity_20261120/result.json \
      --out assets_dev/train/_diag/input_path_ledger_20261122/ledger.json \
      --queue assets_dev/train/_diag/input_path_ledger_20261122/review
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
EXPECTED_ROWS_SHA = "ccb21d57d3a00dd9fa0899c18b61f4cda43c2977118d9dffd4218e7bb9dcf59e"

PATHS = [
    dict(name="python-eval",
         chain="PIL exif_transpose→convert('L') → letterbox 640 → /255 → AABB 정수 절삭 크롭 "
               "→ resize 144×96 INTER_LINEAR → /255−0.5",
         sources=["eval_real_judge.load_oriented", "train_band.letterbox", "reader_crnn.BandCrops"],
         normalization="uint8/255(검출), uint8/255−0.5(리더), 채널 1"),
    dict(name="dart-original",
         chain="image 패키지 디코드 → 0.299R+0.587G+0.114B 반올림 회색조 → letterbox 640 → /255 "
               "→ 크롭/리더는 평가기와 동일 규칙(INTER_LINEAR)",
         sources=["BandNetCrnnEngine._decodeToGray", "scan_screen._importPhoto 폴백"],
         normalization="uint8/255(검출), uint8/255−0.5(리더), 채널 1"),
    dict(name="dart-slot",
         chain="preprocessPhotoForEngine(오츠·기울기 보정·글자 재배치·퍼센타일 스트레치) "
               "→ 211×96 슬롯 프레임 → BandNet 640 letterbox 전체사진 검출 → 크롭/리더 동일",
         sources=["photo_preprocessor.preprocessPhotoForEngine", "scan_screen.dart:368"],
         normalization="uint8/255(검출), uint8/255−0.5(리더), 채널 1"),
]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def outcome_counts(rows, key):
    counts = {"correct": 0, "wrong": 0, "unconfirmed": 0, "unlabeled_confirmed": 0}
    for r in rows:
        stage = r[key]["stage"]
        if r["source"] == "human":
            if stage == "confirmed":
                counts["correct" if r[key]["value"] == r["gt"] else "wrong"] += 1
            else:
                counts["unconfirmed"] += 1
        elif stage == "confirmed":
            counts["unlabeled_confirmed"] += 1
    return counts


def pick_examples(rows):
    """규칙 기반 3예제: 원본 정답→슬롯 미확정 / 둘 다 미확정 / 둘 다 정답(첫 사례)."""
    def find(pred):
        return next((r for r in sorted(rows, key=lambda x: x["id"]) if pred(r)), None)
    return {
        "raw-correct-slot-lost": find(lambda r: r["source"] == "human"
                                      and r["raw"]["stage"] == "confirmed"
                                      and r["raw"]["value"] == r["gt"]
                                      and r["selected"]["stage"] != "confirmed"),
        "both-unconfirmed": find(lambda r: r["source"] == "human"
                                 and r["raw"]["stage"] != "confirmed"
                                 and r["selected"]["stage"] != "confirmed"),
        "both-correct": find(lambda r: r["source"] == "human"
                             and r["raw"]["stage"] == "confirmed" and r["raw"]["value"] == r["gt"]
                             and r["selected"]["stage"] == "confirmed"
                             and r["selected"]["value"] == r["gt"]),
    }


def example_facts(row, canonical_by_id):
    c = canonical_by_id[row["photo_id"].split("/", 1)[1]]
    return {
        "id": row["id"], "photo_id": row["photo_id"], "image_sha256": row["image_sha256"],
        "gt": row["gt"], "slot_alignment": row["slot_alignment"],
        "python-eval": {"stage": c["stage"], "outcome": c["outcome"], "text": c["text"],
                        "value": c["value"], "conf": c["confidence"],
                        "reader_input_sha256": c["reader_input_sha256"],
                        "box": c["box"]},
        "dart-original": {"stage": row["raw"]["stage"], "text": row["raw"]["text"],
                          "value": row["raw"]["value"], "conf": row["raw"]["conf"],
                          "score": row["raw"]["score"], "frac": row["raw"]["frac"],
                          "box": row["raw"]["box"], "hashes": row["raw_hashes"]},
        "dart-slot": {"stage": row["selected"]["stage"], "text": row["selected"]["text"],
                      "value": row["selected"]["value"], "conf": row["selected"]["conf"],
                      "score": row["selected"]["score"], "frac": row["selected"]["frac"],
                      "box": row["selected"]["box"], "hashes": row["selected_hashes"]},
        "gates": {"detector_score": 0.25, "min_fraction": 0.02, "reader": 0.85,
                  "value": [10, 600], "note": "관찰 조건 — 신설계 상수 아님"},
    }


def render_queue(args, rows, examples, canonical_by_id):
    args.queue.mkdir(parents=True, exist_ok=False)
    baseline = read_json(args.canonical / "baseline-lock.json")
    npz = np.load(args.canonical / "B640_reader_inputs.npz")
    ids = list(npz["ids"])
    public, sealed = [], []
    for name, row in examples.items():
        if row is None:
            continue
        stem = row["photo_id"].split("/", 1)[1]
        gray = np.fromfile(args.rows.parent / ("chunk_%02d" % ((int(row["id"]) // 12) + 1))
                           / f"{row['id']}_gray.bin", dtype=np.uint8)
        h, w = baseline["images"][stem]["shape"]
        gray = gray.reshape(h, w)
        band = row["raw"]["box"]
        crop = gray[max(0, int(band[1])):int(band[3]), max(0, int(band[0])):int(band[2])]
        for tag, arr in (("origband", crop),):
            im = Image.fromarray(arr)
            png = args.queue / f"{name}_{tag}.png"
            im.save(png)
            public.append(dict(anon=f"{name}_{tag}", png=png.name, sha256=sha256(png)))
            sealed.append(dict(anon=f"{name}_{tag}", example=name, kind="원본 회색조 밴드 크롭(무표시)",
                               id=row["photo_id"]))
        marked = Image.fromarray(crop).convert("RGB")
        d = ImageDraw.Draw(marked)
        d.rectangle([0, 0, marked.width - 1, marked.height - 1], outline="red", width=2)
        marked_png = args.queue / f"{name}_origband_marked.png"
        marked.save(marked_png)
        sealed.append(dict(anon=f"{name}_origband_marked", example=name,
                           kind="같은 크롭 표시본(원본과 분리)", id=row["photo_id"]))
        reader_idx = ids.index(stem)
        reader_png = args.queue / f"{name}_reader_input.png"
        Image.fromarray(npz["pixels"][reader_idx]).save(reader_png)
        public.append(dict(anon=f"{name}_reader_input", png=reader_png.name, sha256=sha256(reader_png)))
        sealed.append(dict(anon=f"{name}_reader_input", example=name,
                           kind="python 경로 실제 리더 입력 96×144(무표시)", id=row["photo_id"]))
        if row["slot_alignment"] == "211x96":
            aligned = np.fromfile(args.rows.parent / ("chunk_%02d" % ((int(row["id"]) // 12) + 1))
                                  / f"{row['id']}_aligned_gray.bin", dtype=np.uint8).reshape(96, 211)
            slot_png = args.queue / f"{name}_slot_frame.png"
            Image.fromarray(aligned).save(slot_png)
            public.append(dict(anon=f"{name}_slot_frame", png=slot_png.name, sha256=sha256(slot_png)))
            sealed.append(dict(anon=f"{name}_slot_frame", example=name,
                               kind="Dart 슬롯 재구성 프레임 211×96(무표시)", id=row["photo_id"]))
    (args.queue / "manifest_public.json").write_text(
        json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.queue / "manifest_sealed.json").write_text(
        json.dumps(dict(pairs=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return len(public)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--canonical", type=Path, required=True)
    ap.add_argument("--photo-lock", type=Path, required=True)
    ap.add_argument("--parity", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--queue", type=Path, required=True)
    args = ap.parse_args()

    rows_sha = sha256(args.rows)
    if rows_sha != EXPECTED_ROWS_SHA:
        raise ValueError(f"rows.json sha drift: {rows_sha}")
    rows = read_json(args.rows)
    lock = read_json(args.photo_lock)
    canonical_path = args.canonical / "B640__B_best.json"
    if sha256(canonical_path) != lock["baseline_predictions_sha256"]:
        raise ValueError("canonical prediction hash mismatch")
    canonical = read_json(canonical_path)
    canonical_by_id = {r["id"]: r for r in canonical}
    parity = read_json(args.parity)

    mads = [r["raw_vs_aligned_detector_tensor"]["mean_abs"] for r in rows
            if isinstance(r.get("raw_vs_aligned_detector_tensor"), dict)]
    examples = pick_examples(rows)
    facts = {k: example_facts(v, canonical_by_id) for k, v in examples.items() if v}
    queue_n = render_queue(args, rows, examples, canonical_by_id)

    result = dict(
        paths=PATHS,
        not_model_inputs=["카메라 가이드 ROI(정렬 프레임이 이미 밴드 크롭)", "사람 밴드 상자 크롭"],
        outcomes=dict(
            n=238,
            python_eval=dict(correct=116, wrong=4, unconfirmed=87, unlabeled_confirmed=9,
                             source="canonical B640__B_best.json"),
            dart_original=outcome_counts(rows, "raw"),
            dart_slot=outcome_counts(rows, "selected")),
        tensor_divergence=dict(
            raw_vs_slot_detector_mad=dict(min=min(mads), max=max(mads), n=len(mads)),
            note="원본 Dart 대 슬롯 재구성 640 검출 텐서의 평균 절대 차이(0~1)"),
        examples=facts,
        hash_bindings=dict(rows_sha256=rows_sha,
                           photo_lock_sha256=sha256(args.photo_lock),
                           canonical_predictions_sha256=sha256(canonical_path),
                           input_parity_result_sha256=sha256(args.parity),
                           script_sha256=sha256(Path(__file__))),
        parity_cases_n=len(parity.get("cases", [])),
        unmeasured=["라이브 카메라 입력의 점수(실기기)", "Dart 경로 리더 크롭 픽셀(해시만 보존)",
                    "슬롯 재구성 실패 2장의 원본 폴백 재현"],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    summary = dict(outcomes=result["outcomes"], tensor_divergence=result["tensor_divergence"],
                   examples={k: {p: v[p]["stage"] for p in ("python-eval", "dart-original", "dart-slot")}
                             for k, v in facts.items()},
                   queue_rows=queue_n, hash_bindings=result["hash_bindings"])
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
