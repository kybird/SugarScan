"""DC238 판독 채점 계약 재채점 — 같은 입력에 계약 판정을 다시 적용한다(2026-11-22).

계약 정의(지원 단위·값·입력 경로·분모·판정·거절 유형)의 정본은
docs/reports/dc238-scoring-contract-20261122.md.

이 자는 모델을 다시 돌리지 않는다. 동결 실행(stack_diagnosis_20261120_canonical)
의 원시 필드(검출 점수·면적·크롭 유효·리더 문자열·확신도)를 photo-lock 해시로
묶어 확인한 뒤, 계약 판정 함수(diagnose_transferred_stacks.classify)를 다시
적용해 저장 판정(stage·outcome)과 대조한다. 분모는 값 라벨 양성 207장 전부 —
검출 실패와 미확정을 빼지 않는다. 무라벨 31장은 음성 정답으로 세지 않고
별도 버킷(확정·미확정)으로만 보고한다 — 무라벨은 확인된 음성이 아니라
혼합 맥락이라 '명시 음성 오확정'로 부르지 않는다(2026-11-22 Codex QA 정정).

사용:
  python -B assets_dev/train/score_dc238_contract.py \
      --canonical assets_dev/train/_diag/stack_diagnosis_20261120_canonical \
      --photo-lock assets_dev/train/_diag/frozen_dc238_20261121/photo-lock.json \
      --out assets_dev/train/_diag/dc238_contract_freeze_20261122/contract_score.json
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from diagnose_transferred_stacks import classify
from eval_real_judge import IMG, LABELS
from eval_reject_stages import CONF_GATE, MIN_FRAC, READ_CONF, VLO, VHI

HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_labels(raw):
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    indexed = {row["id"].split("/", 1)[1]: row for row in rows}
    if len(rows) != len(indexed):
        raise ValueError("duplicate label ID")
    return indexed


def gate_reason(score, fraction):
    reasons = []
    if score < CONF_GATE:
        reasons.append("score")
    if fraction < MIN_FRAC:
        reasons.append("area")
    return "+".join(reasons)


def contract_verdict(positive, stage, value, gt_value, score, fraction, crop_ok, text):
    """계약 문서의 판정 이름. classify() 의 stage/outcome 을 이름만 바꾼다.

    무라벨(값 라벨 없음)은 '무라벨 확정/무라벨 미확정'로만 부른다 — 확인된
    음성이 아니라 혼합 맥락이다(무라벨 31장 중 mmol/L 표시 13·단위 보류 2·
    설정 표시 7·CODE 3·오류 1·888 1·000 1·온도계 1·보류 2,
    docs/reports/dc238-skipped-context-audit-20261121.md). '명시 음성 오확정'은
    이 집합에서 산정하지 않는다(2026-11-22 Codex QA 정정).
    """
    if positive:
        if stage == "confirmed":
            return "정답 확정" if value == gt_value else "오답 확정"
        if stage == "detector_gate":
            return f"미확정(검출:{gate_reason(score, fraction)})"
        if stage == "reader":
            return "미확정(판독:crop)" if not crop_ok else "미확정(판독:빈출력)"
        if stage == "value_gate":
            return "미확정(값 파싱)"
        return "미확정(확신도)"
    return "무라벨 확정" if stage == "confirmed" else f"무라벨 미확정({stage})"


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--photo-lock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    lock_path = args.canonical / "baseline-lock.json"
    pred_path = args.canonical / "B640__B_best.json"
    photo_lock = read_json(args.photo_lock)
    bindings = {
        "labels": (sha(LABELS), photo_lock["labels_sha256"]),
        "baseline_lock": (sha(lock_path), photo_lock["baseline_lock_sha256"]),
        "baseline_predictions": (sha(pred_path), photo_lock["baseline_predictions_sha256"]),
    }
    mismatched = {k: v for k, v in bindings.items() if v[0] != v[1]}
    if mismatched:
        raise ValueError(f"frozen snapshot hash mismatch: {sorted(mismatched)}")

    frame_lock = read_json(lock_path)
    thresholds = {"detector": CONF_GATE, "min_fraction": MIN_FRAC,
                  "reader": READ_CONF, "value": [VLO, VHI]}
    if any(photo_lock["thresholds"][k] != v for k, v in thresholds.items()):
        raise ValueError("photo-lock thresholds differ from eval_reject_stages")
    if frame_lock["thresholds"] != photo_lock["thresholds"]:
        raise ValueError("frozen thresholds differ between locks")

    labels = load_labels(LABELS.read_bytes())
    predictions = read_json(pred_path)
    photos = {p["id"].split("/", 1)[1]: p for p in photo_lock["photos"]}
    ids = sorted(labels)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate id")
    if set(ids) != {r["id"] for r in predictions} or set(ids) != set(photos):
        raise ValueError("id sets differ between labels, predictions and photo-lock")

    image_hashes = {}
    for stem in ids:
        path = IMG / f"{stem}.jpg"
        digest = sha(path)
        if digest != photos[stem]["image_sha256"]:
            raise ValueError(f"photo image hash mismatch: {stem}")
        if digest != frame_lock["images"][stem]["file_sha256"]:
            raise ValueError(f"baseline-lock image hash mismatch: {stem}")
        image_hashes[stem] = digest

    gt_values = [labels[i]["value"] for i in ids if labels[i]["value"] is not None]
    if not all(isinstance(v, int) and VLO <= v <= VHI for v in gt_values):
        raise ValueError("label value outside contract range")

    rows, disagreements = [], []
    for row in predictions:
        stem = row["id"]
        label = labels[stem]
        derived = classify(label, row["score"], row["fraction"], row["text"],
                           row["confidence"], bool(row["crop_ok"]))
        for field in ("stage", "outcome", "value", "positive", "raw_correct"):
            if derived[field] != row[field]:
                disagreements.append({"id": stem, "field": field,
                                      "stored": row[field], "derived": derived[field]})
        rows.append({
            "id": stem, "image_sha256": image_hashes[stem],
            "gt_value": label["value"], "label_source": label["source"],
            "positive": derived["positive"],
            "detector_score": row["score"], "detector_fraction": row["fraction"],
            "score_pass": row["score"] >= CONF_GATE,
            "area_pass": row["fraction"] >= MIN_FRAC,
            "crop_ok": bool(row["crop_ok"]), "reader_text": row["text"],
            "reader_confidence": row["confidence"],
            "reader_input_sha256": row.get("reader_input_sha256"),
            "stage": derived["stage"], "outcome": derived["outcome"],
            "stored_stage": row["stage"], "stored_outcome": row["outcome"],
            "verdict": contract_verdict(derived["positive"], derived["stage"],
                                        derived["value"], label["value"], row["score"],
                                        row["fraction"], bool(row["crop_ok"]), row["text"]),
        })

    positives = [r for r in rows if r["positive"]]
    negatives = [r for r in rows if not r["positive"]]
    positive_verdicts = Counter(r["verdict"] for r in positives)
    negative_verdicts = Counter(r["verdict"] for r in negatives)
    required = math.ceil(.99 * len(positives))
    correct = positive_verdicts["정답 확정"]
    wrong = positive_verdicts["오답 확정"]
    unconfirmed = {k: v for k, v in positive_verdicts.items() if k.startswith("미확정")}

    result = {
        "contract_scope": "integer mg/dL photos; DC238 dev freeze; no live/mmolL claim",
        "denominator": {
            "positives": len(positives), "included": ["detector_fail", "unconfirmed", "wrong"],
            "unlabeled_bucket": len(negatives),
            "unlabeled_not_counted_as_negative_correct": True,
        },
        "target": {"pct": 0.99, "required_correct": required, "current_correct": correct,
                   "shortfall": max(0, required - correct), "wrong_confirmed": wrong},
        "positive_verdicts": dict(sorted(positive_verdicts.items())),
        "unconfirmed_breakdown": dict(sorted(unconfirmed.items())),
        "negative_verdicts": dict(sorted(negative_verdicts.items())),
        "stage_crosscheck": {"rows": len(rows), "disagreements": disagreements},
        "thresholds": thresholds,
        "unit_scope": "scoring scope is the mg/dL integer labels (207); DC238 also "
                      "contains mmol/L decimal displays among the 31 unlabeled photos "
                      "(13 visually confirmed, dc238-skipped-context-audit-20261121); "
                      "unit-confirmation accuracy is not computed in this set",
        "unlabeled_bucket_note": "무라벨 확정/미확정은 관찰 버킷이다. 명시 음성 "
                                 "오확정 건수는 이 집합에서 산정하지 않는다",
        "hash_bindings": {
            "labels_sha256": bindings["labels"][0],
            "baseline_lock_sha256": bindings["baseline_lock"][0],
            "baseline_predictions_sha256": bindings["baseline_predictions"][0],
            "photo_lock_sha256": sha(args.photo_lock),
            "script_sha256": sha(Path(__file__)),
            "classify_source_sha256": sha(HERE / "diagnose_transferred_stacks.py"),
            "gate_constants_sha256": sha(HERE / "eval_reject_stages.py"),
            "image_sha256": image_hashes,
        },
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    summary = {k: v for k, v in result.items() if k not in ("rows", "hash_bindings")}
    summary["hash_bindings"] = {k: v for k, v in result["hash_bindings"].items()
                                if k != "image_sha256"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
