"""실촬 LCD 방향 층화 — 출처 등급 분리 (2026-11-22).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다"(2026-11-22 18:07
지시 1). 기존 LCD 코너/방향 데이터의 좌표계·출처를 확인하고 표시 방향
절대각 기준으로 0~30/30~45/45~60/60~90/90+(하한 포함) 층화한다.

출처 등급(등급 없는 각도는 층화에 쓰지 않는다):
- verified_axis: 사람이 그린 축정렬 밴드 쿼드(DC238 207·Datumo 350) —
  쿼드 네 모서리가 축정렬이면 표시 방향 절대각 0° 의 증거.
- verified_tag: 사람 rot45(약 45°)·rot90 태그(DC238) — 측정각이 아니라
  태그층으로만 기록(tag~45/tag~90).
- predicted_quad: gmscreen_quads.jsonl — score 가 붙은 예측 쿼드(폐기
  계열 모델). 좌표계는 사람 밴드 상자 350개와의 포함 검사로 검증한 부분만
  보조 자료로 사용, 층화 정본에서 제외.
- unknown: 그 외 전부(층화 없음 — 0~30 으로 가정 금지).
축정렬 상자(box)에서 각도를 계산하지 않는다(지시). 쿼드 상위 모서리
각도는 투영·원근을 포함하므로 센서 롤과 다르다(보고에 명시).

사용:
  python -B assets_dev/train/stratify_real_orientation.py \
      --out assets_dev/train/_diag/real_orientation_strata_20261122.json
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DC_IMG = HERE.parent / "upstream" / "datacluster-glucometer-ocr" / "glucometer_images"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quad_axis_aligned(q, tol=1e-6):
    xs = sorted(c[0] for c in q)
    ys = sorted(c[1] for c in q)
    return abs(q[0][1] - q[1][1]) < tol and abs(q[0][0] - q[3][0]) < tol


def top_edge_angle(q):
    """TL→TR 상위 모서리 각도(도, 표시 좌표 y 아래방향 기준 절대각)."""
    (x0, y0), (x1, y1) = q[0], q[1]
    return abs(math.degrees(math.atan2(y1 - y0, x1 - x0)))


def stratum(a):
    for lo, hi in ((0, 30), (30, 45), (45, 60), (60, 90)):
        if lo <= a < hi:
            return f"{lo}~{hi}"
    return "90+"


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    photo_lock = json.loads((HERE / "_diag" / "frozen_dc238_20261121" / "photo-lock.json").read_text(encoding="utf-8"))
    tags = {p["id"].split("/", 1)[1]: p.get("human_tags", []) for p in photo_lock["photos"]}
    dc_labels = [json.loads(l) for l in (HERE / "dc238_labels.jsonl").read_bytes().decode("utf-8-sig").splitlines() if l.strip()]
    gms = {r["id"]: r for r in [json.loads(l) for l in (HERE / "gmscreen_quads.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
    bands = [json.loads(l) for l in (HERE / "band_boxes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    freeze = json.loads((HERE / "_diag" / "real_photo_groups_freeze_20261122_v2" / "groups_freeze.json").read_text(encoding="utf-8"))

    # 좌표계 검증: 사람 밴드 상자(350)가 예측 GM 쿼드 안에 들어가는 비율
    contained = total = 0
    mism = []
    for b in bands:
        gq = gms.get(b["id"])
        if gq is None:
            continue
        total += 1
        qs = gq["quad"]
        xs = [c[0] for c in qs]
        ys = [c[1] for c in qs]
        bx = b["quad"]
        bx0, by0 = min(c[0] for c in bx), min(c[1] for c in bx)
        bx1, by1 = max(c[0] for c in bx), max(c[1] for c in bx)
        if min(xs) - 2 <= bx0 and bx1 <= max(xs) + 2 and min(ys) - 2 <= by0 and by1 <= max(ys) + 2:
            contained += 1
        else:
            mism.append(b["id"])
    frame_check = dict(band_boxes_with_quad=total, contained=contained,
                       contain_rate=round(contained / max(1, total), 4),
                       mismatch_ids=mism[:10],
                       note="예측 GM 쿼드 좌표계가 사람 밴드 상자와 같은 프레임인지 포함 검사")

    # DC238 층화
    dc_rows = []
    for r in dc_labels:
        stem = r["id"].split("/", 1)[1]
        t = tags.get(stem, [])
        grade, strata, angle = "unknown", ["unknown"], None
        if r.get("quad") is not None:
            if quad_axis_aligned(r["quad"]):
                grade, angle = "verified_axis", 0.0
        if "rot90" in t:
            grade, strata = "verified_tag", ["tag~90"]
        elif "rot45" in t:
            grade, strata = "verified_tag", ["tag~45"]
        elif grade == "verified_axis":
            strata = [stratum(angle)]
        dc_rows.append(dict(id=r["id"], corpus="dc238", grade=grade, angle=angle, strata=strata, tags=t))

    # Datumo 층화 — 사람 밴드쿼드 350만 정본(축정렬=0°), 예측 쿼드는 보조
    dt_rows = []
    human_band_ids = {b["id"] for b in bands}
    dt_denom = [r for r in freeze["rows"] if r["corpus"] == "datumo" and r["gt_status"] == "human"]
    dt_index = {r["id"]: r for r in dt_denom}
    for b in bands:
        gid = dt_index.get(b["id"])
        if gid is None:
            continue
        grade, angle = "unknown", None
        if quad_axis_aligned(b["quad"]):
            grade, angle = "verified_axis", 0.0
        gq = gms.get(b["id"])
        pred_angle = top_edge_angle(gq["quad"]) if gq else None
        dt_rows.append(dict(id=b["id"], corpus="datumo", grade=grade, angle=angle,
                            strata=[stratum(angle)] if grade == "verified_axis" else ["unknown"],
                            predicted_quad_angle=round(pred_angle, 2) if pred_angle is not None else None,
                            predicted_quad_stratum=stratum(pred_angle) if pred_angle is not None else None))
    unknown_dt = len(dt_denom) - len(dt_rows)

    # 합성 코퍼스 롤(보조 — 이미 잰 자)
    corpus_roll = None
    cr_path = HERE / "_diag" / "frame_orientation_20261121" / "corpus-roll.json"
    if cr_path.exists():
        corpus_roll = json.loads(cr_path.read_text(encoding="utf-8"))

    summary = dict(
        dc238=dict(n=len(dc_rows), strata=dict(Counter(s for r in dc_rows for s in r["strata"])),
                   grades=dict(Counter(r["grade"] for r in dc_rows))),
        datumo=dict(denominator_2507=len(dt_denom), people_band_quads=len(dt_rows),
                    strata_verified=dict(Counter(s for r in dt_rows for s in r["strata"])),
                    predicted_quad_strata_보조=dict(Counter(r["predicted_quad_stratum"] for r in dt_rows
                                                            if r["predicted_quad_stratum"])),
                    unknown_rest=unknown_dt,
                    note=f"사람 밴드쿼드 {len(dt_rows)}장만 정본 — 나머지 {unknown_dt}장 unknown(예측 쿼드는 보조)"),
        coordinate_frame_check=frame_check,
        caveats="쿼드 상위 모서리 각도는 투영·원경/원근 포함(센서 롤과 다름). 축정렬 상자(box)에서 "
                "각도를 계산하지 않았다. rot45/rot90 태그는 측정각이 아니다. 태그·예측 외 각도 불명 전부 unknown.",
        synth_corpus_roll_reference=str(corpus_roll)[:0] or ("frame_orientation_20261121/corpus-roll.json" if corpus_roll else "없음"),
        hash_bindings=dict(script_sha256=sha256(Path(__file__)),
                           photo_lock_sha256=sha256(HERE / "_diag" / "frozen_dc238_20261121" / "photo-lock.json"),
                           gmscreen_quads_sha256=sha256(HERE / "gmscreen_quads.jsonl"),
                           band_boxes_sha256=sha256(HERE / "band_boxes.jsonl")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(summary=summary, dc238_rows=dc_rows, datumo_rows=dt_rows), f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
