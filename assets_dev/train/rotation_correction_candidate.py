"""회전 보정 후보 짝비교 — 원본 대 기울기 사전 추정 역회전 (2026-11-22).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" AC#4(2026-11-22
18:07 지시). 대조=원본 프레임, 처치=숫자줄 기울기 사전 추정→패딩 역회전→
같은 판독기(A 자아 경로 점검 체크포인트). 규칙:

- 방향 추정은 원본 픽셀 신호뿐(넉넉한 밝은 LCD 후보 영역의 그래디언트 방향
  히스토그램 최고봉 — measure_e2e_tilt 의 자 재사용, 모듈로 180° 한계 명시).
  정답 각도·GT 쿼드·판독 최고 확신으로 방향을 고르지 않는다.
- 작은 각도는 그대로 전달(임계 미만 회전 생략). 추정 불가·양 봉 충돌은
  미확정. 원본과 보정의 확정 값이 다르면 보류(conflict) — 어느 쪽도 채택
  하지 않는다.
- 층화: real_orientation_strata(verified_axis 0~30·tag~45·tag~90·unknown)
  기준 — 30도 미만·이상·불명 실촬 성적·새 오확정·잘린 획(텍스트 단계 변화)
  를 보고한다. 성적은 경로 점검 기록.

사용:
  python -B -u assets_dev/train/rotation_correction_candidate.py \
      --ckpt assets_dev/train/_diag/candidate_paths_smoke_20261122_v2 \
      --out assets_dev/train/_diag/rotation_correction_20261123
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from candidate_paths_smoke import (CandidateA, frame_tensor, classify_v2,
                                   ctc_conf, greedy, GATE_SCORE, GATE_AREA, READ_CONF)
from eval_real_judge import IMG as DC_IMG

HERE = Path(__file__).resolve().parent
SMALL_ANGLE = 2.0          # 도 — 이하는 그대로 전달
PEAK_CONFLICT = 25.0       # 도 — 두 봉이 이보다 가까우면 방향 불명 아님(별도 처리)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_display(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def generous_lcd_region(gray):
    """넉넉한 LCD 후보 영역 — 밝은 큰 성분의 외접 상자(원본 픽셀 신호만)."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((th > 0).astype(np.uint8), 8)
    best, best_score = None, -1
    H, W = gray.shape
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        score = area * (1.0 if 0.5 < w / h < 4.0 else 0.3)   # 패널 비율 가중
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    x, y, w, h, _ = stats[best]
    m = int(0.1 * max(w, h))
    return (max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m))


def stroke_tilt(crop):
    """그래디언트 방향 히스토그램 최고봉(도, -90~90). measure_e2e_tilt 재사용."""
    if crop is None or min(crop.shape) < 24:
        return None, None
    g = crop.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0
    m = mag > np.percentile(mag, 90)
    if m.sum() < 200:
        return None, None
    hist, edges = np.histogram(ang[m], bins=180, range=(0, 180))
    hist = np.convolve(hist, np.ones(5) / 5, mode="same")
    order = np.argsort(hist)[::-1]
    p1 = edges[order[0]] + 0.5
    p2_i = next(i for i in order if abs(((edges[i] - edges[order[0]] + 90) % 180) - 90) > 10)
    p2 = edges[p2_i] + 0.5
    peak = p1 if p1 <= 90 else p1 - 180
    second_ratio = float(hist[p2_i] / max(1, hist[order[0]]))
    return float(peak), second_ratio


def run_a(model, gray, device):
    x, r, dx, dy = frame_tensor(gray)
    with torch.no_grad():
        seq, gate = model(x.unsqueeze(0).to(device))
        score = float(torch.sigmoid(gate))
        text = greedy(seq[0].cpu().numpy())
        conf = ctc_conf(seq[0])
    return score, text, conf


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CandidateA().to(device).eval()
    model.load_state_dict(torch.load(args.ckpt / "a_last.pt", map_location=device)["model"])
    strata = json.loads((HERE / "_diag" / "real_orientation_strata_20261122.json").read_text(encoding="utf-8"))
    strat_of = {r["id"].split("/", 1)[1]: r["strata"][0] for r in strata["dc238_rows"]}
    dc_labels = [json.loads(l) for l in (HERE / "dc238_labels.jsonl").read_bytes().decode("utf-8-sig").splitlines() if l.strip()]

    rows = []
    for r in dc_labels:
        stem = r["id"].split("/", 1)[1]
        gray = load_display(DC_IMG / f"{stem}.jpg")
        s0, t0, c0 = run_a(model, gray, device)
        label = dict(source="human" if r["value"] is not None else "skipped", value=r["value"])
        base = classify_v2(s0, 1.0, t0, c0, label)
        # 처치: 기울기 사전 추정 → 역회전
        reg = generous_lcd_region(gray)
        tilt, second = stroke_tilt(gray[reg[1]:reg[3], reg[0]:reg[2]]) if reg else (None, None)
        est_state, s1, t1, c1 = "estimate_failed", s0, t0, c0
        corrected_angle = 0.0
        if tilt is not None:
            if abs(tilt) < SMALL_ANGLE:
                est_state = "small_angle_passthrough"
            elif second > 0.85:
                est_state = "ambiguous_two_peaks"      # 방향 불명 — 보류
            else:
                corrected_angle = -tilt
                M = cv2.getRotationMatrix2D((gray.shape[1] / 2, gray.shape[0] / 2), tilt, 1.0)
                rotated = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]),
                                         flags=cv2.INTER_LINEAR,
                                         borderValue=float(np.median(gray)))
                s1, t1, c1 = run_a(model, rotated, device)
                est_state = "corrected"
        corr = classify_v2(s1, 1.0, t1, c1, label)
        # 충돌 보류: 양쪽 모두 확정인데 값이 다르면 어느 쪽도 채택하지 않는다
        conflict = (base["stage"] == "confirmed" and corr["stage"] == "confirmed"
                    and base["value"] != corr["value"])
        rows.append(dict(id=stem, stratum=strat_of.get(stem, "unknown"),
                         estimate=dict(state=est_state, tilt=tilt, second_peak_ratio=second,
                                       applied_deg=round(corrected_angle, 2)),
                         original=dict(text=t0, conf=round(c0, 4), outcome=base["outcome"], stage=base["stage"]),
                         corrected=dict(text=t1, conf=round(c1, 4), outcome=corr["outcome"], stage=corr["stage"]),
                         conflict_heldback=bool(conflict),
                         gt=r["value"]))
    # 층별 요약
    by = defaultdict(lambda: Counter())
    for row in rows:
        st = row["stratum"]
        if row["conflict_heldback"]:
            by[st]["conflict_heldback"] += 1
        else:
            by[st][f"orig_{row['original']['outcome']}"] += 1
            by[st][f"corr_{row['corrected']['outcome']}"] += 1
            if row["original"]["outcome"] == "correct" and row["corrected"]["outcome"] != "correct":
                by[st]["lost_correct"] += 1
            if row["corrected"]["outcome"] == "correct" and row["original"]["outcome"] != "correct":
                by[st]["gained_correct"] += 1
            if row["corrected"]["outcome"] in ("wrong", "unlabeled_confirmed"):
                by[st]["new_false_confirm"] += 1
        if row["estimate"]["state"] == "corrected" and row["corrected"]["text"] and not row["original"]["text"]:
            by[st]["text_appeared_after_correction"] += 1
    est_states = Counter(r["estimate"]["state"] for r in rows)
    summary = dict(n=len(rows), strata={k: dict(v) for k, v in by.items()},
                   estimate_states=dict(est_states),
                   applied_tilt_distribution=dict(
                       n=sum(1 for r in rows if r["estimate"]["state"] == "corrected"),
                       abs_median=float(np.median([abs(r["estimate"]["tilt"]) for r in rows
                                                   if r["estimate"]["state"] == "corrected"])) if est_states.get("corrected") else None),
                   rules="방향=원본 픽셀 신호만·GT/확신 금지·작은 각도 통과·추정불가·양봉충돌·확정값 충돌 보류·모듈로180 한계(90도 층 불해석)",
                   checkpoints=dict(a_last_sha256=sha256(args.ckpt / "a_last.pt")),
                   note="경로 점검 체크포인트(120 update) — 성능 해석 금지",
                   hash_bindings=dict(script_sha256=sha256(Path(__file__))))
    (args.out / "rotation_pairs.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
