"""59차 — 밴드 내부의 휘도 대비가 검출 위치 점수·순위에 미치는 영향 (2026-11-27, 무학습 A/B/C).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-27 00:12 RESUMED(원문):
"59차 단일 축은 밴드 내부의 휘도 대비다. 58차에서 바깥 윤곽을 제거해도 혈당 위치의 낮은 점수가 남았다. 동일 REF/416/고정 위치·기하에서
밴드 내 픽셀의 대비만 바꾼 진단이 이전에 있으면 재사용한다. 없으면 58차 봉인 36장과 저장 416 A 및 출력을 그대로 사용한다. B/C는 같은
원본 입력, 밴드 직사각형 안에서만 상수 중앙값 m을 중심으로 대비 배율 각각 1.25와 0.80을 적용한다. 정확히 밴드 안쪽 4px 경계에서 0→1
거리 블렌드, 그 바깥과 letterbox는 비트 동일. m은 각 A 밴드의 중앙값으로 고정하고 양 팔에 동일 적용. 범위 밖 값을 0/255 클립한 비율을
저장, 어느 팔이든 밴드 5% 초과면 해당 장면은 본 짝 분석에서 세 팔 같이 빠지며 별도 보고한다. 수치/학습 문턱을 보고 배율·표본을 바꾸지
않는다. A 재추론 금지, B/C 각 1회. 같은 사진의 밴드 대비 통계(p90−p10, Laplacian은 보조)와 변화 지도, 유효 셀 존재·최고 유효 점수·잘못된
셀 최고와 IoU≥.5 top1/관문을 적는다. 58차의 바깥 흐림 팔과 합성하지 않는다. 목표 위치의 점수와 순위가 동시에 변하는지 분리한다. 대표 판
최대 6장, 리뷰어가 눈검. GT는 진단용 입력 경계 및 채점만, 배포 경로 아님. 학습·앱·커밋·푸시 없음. 착수 note 후 결과 handoff 한 번."

재사용 판정(2026-11-27 00:16): 25차 REF 선택자를 쓰는 스크립트 40개 가운데 밴드 안 대비만 바꾸는 진단은 없다(54차 좌우 대비 감쇠·36차
저대비는 합성 생성·학습 데이터 축이다) → 없음 분기: 58차 봉인 36장과 그 A 입력·출력.

A 재추론은 하지 않는다. A 입력은 58차 와 같은 코드 경로로 다시 만들어 58차 저장 기록에 묶는다 — 판 6장은 저장 입력 PNG 와 픽셀 비교,
36장은 letterbox 파라미터·영상 영역·밴드 좌표·코드 해시 대조(58차 에서 이 경로의 입력 동일성 36/36 비트 동일을 확인했다).

사용(assets_dev/train, melotts python -B -u):
  band_contrast_59.py --selftest
  band_contrast_59.py --seal --contour58 _diag/contour58_20261126 --out <새 폴더> [--smoke]
  band_contrast_59.py --run  --contour58 _diag/contour58_20261126 --heat47 _diag/heatmap_47_b_20261126 --rank25 _diag/rank_ab_20261125
      --pool _diag/scale_pool_20261123 --scoregap57 _diag/scoregap57_20261126 --out <봉인 파일이 있는 그 폴더> [--smoke]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import contour_outside_58 as c58
import score_gap_57 as s57
from contour_outside_58 import DOMAINS, classify, full_metrics, hf_maps, u8_to_x
from score_gap_57 import sha_file, write_json
from candidate_paths_smoke import IN_SIZE, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
K_B, K_C = 1.25, 0.80                     # 지시값 — 고정
K = {"b": K_B, "c": K_C}
ARM_NAME = {"a": "A 원본", "b": "B ×1.25", "c": "C ×0.80"}
BLEND_IN = 4.0                            # 밴드 안쪽 0→1 블렌드 폭(px) — 지시값
CLIP_MAX = 0.05                           # 클립 비율 제외 문턱(밴드 대비) — 지시값
PANELS_PER_DOMAIN, MAX_PANELS = 2, 6
C58_JSON_PREFIX = "e2d291be6631794a"      # 58차 정본 contour58.json sha 접두(58차 결과 note 기록값)


# ── 변형·통계 ─────────────────────────────────────────────────────────────
def band_weights(band, shape):
    """밴드 직사각형(416 좌표) 안쪽 픽셀과 대비 가중치. 픽셀 좌표는 정수 인덱스 — 사각형 엄격 안쪽(d_in>0) 이 밴드 픽셀.
    가중치 = 밴드 안쪽 거리(네 변까지 거리의 최솟값)/4, 경계에서 0 → 4px 안쪽부터 1."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    d_in = np.minimum(np.minimum(xx - band[0], band[2] - xx), np.minimum(yy - band[1], band[3] - yy))
    inside = d_in > 0
    return inside, np.clip(d_in / BLEND_IN, 0.0, 1.0) * inside


def contrast_transform(u8, band, k, m=None):
    """밴드 안에서만 v' = v + w·(k−1)(v−m), 0/255 클립 뒤 반올림(numpy rint). m 은 A 밴드 픽셀의 중앙값(양 팔 공통).
    밴드 밖·letterbox 는 원본 비트 그대로. 클립 비율 = 클립·반올림 전 값이 0 미만·255 초과인 밴드 픽셀 / 밴드 픽셀."""
    inside, w = band_weights(band, u8.shape)
    assert inside.any(), "밴드 픽셀이 없다"
    m = float(np.median(u8[inside])) if m is None else float(m)
    u = u8.astype(np.float64)
    pre = u + w * ((k - 1.0) * (u - m))
    out = np.rint(np.clip(pre, 0.0, 255.0)).astype(np.uint8)
    out[~inside] = u8[~inside]
    clip = ((pre < 0.0) | (pre > 255.0)) & inside
    full = inside & (w >= 1.0)
    return out, dict(m=m, inside=inside, w=w, n_band=int(inside.sum()), n_full=int(full.sum()),
                     n_clip_band=int(clip.sum()), n_clip_full=int((clip & full).sum()),
                     clip_frac_band=float(clip.sum() / inside.sum()), clip_frac_full=float((clip & full).sum() / max(1, full.sum())),
                     clip_lo=int((pre < 0.0)[inside].sum()), clip_hi=int((pre > 255.0)[inside].sum()))


def band_stats(u8, st, img_rect):
    """같은 사진·같은 밴드 픽셀 집합의 대비 통계 — p90−p10(본), |라플라시안| 평균(보조, 네 이웃이 영상 안인 픽셀만)."""
    v = u8[st["inside"]].astype(np.float64)
    lap, valid = hf_maps(u8, img_rect)
    m_ = st["inside"] & valid
    p10, p90 = float(np.percentile(v, 10)), float(np.percentile(v, 90))
    return dict(p10=p10, p90=p90, p90_p10=p90 - p10, mean=float(v.mean()), lap=float(lap[m_].mean()) if m_.any() else None)


def selftest():
    """변형·통계의 분기 전부를 합성 배열로 점검한다(모델 없음)."""
    rng = np.random.default_rng(5901)
    S = 96
    band = [20.3, 24.7, 70.9, 56.2]                                       # 정수 아닌 경계
    res = {}
    # (1) 밴드 픽셀 집합·가중치 — 엄격 안쪽, 경계 0, 1px 0.25, 4px 부터 1, 밖 0
    inside, w = band_weights(band, (S, S))
    xs = [x for x in range(S) if band[0] < x < band[2]]
    ys = [y for y in range(S) if band[1] < y < band[3]]
    assert inside.sum() == len(xs) * len(ys) and inside[min(ys), min(xs)] and not inside[min(ys), min(xs) - 1] and not inside[min(ys) - 1, min(xs)]
    assert w[min(ys) + 4, 40] == 1.0 and w[min(ys) + 3, 40] < 1.0 and abs(w[min(ys), 40] - (min(ys) - band[1]) / 4.0) < 1e-12 and not w[~inside].any()
    assert abs(w[40, min(xs)] - (min(xs) - band[0]) / 4.0) < 1e-12
    res["weights"] = dict(n_band=int(inside.sum()), w_first_row=float(w[min(ys), 40]), w_first_col=float(w[40, min(xs)]), w_row_plus3=float(w[min(ys) + 3, 40]))
    # (2) 상수 밴드 — 변화 0 (m 이 그 값)
    u = rng.integers(0, 256, (S, S), dtype=np.uint8)
    u[inside] = 77
    b, sb = contrast_transform(u, band, K_B)
    assert np.array_equal(b, u) and sb["m"] == 77.0 and sb["clip_frac_band"] == 0.0
    res["constant"] = "ok"
    # (3) k=1 — 원본과 비트 동일 / 밖 비트 동일 / 안쪽 4px 이내는 섞임·그 안쪽은 식 그대로
    u = rng.integers(0, 256, (S, S), dtype=np.uint8)
    b1, _ = contrast_transform(u, band, 1.0)
    assert np.array_equal(b1, u)
    m = float(np.median(u[inside]))
    bb, sb = contrast_transform(u, band, K_B, m)
    cc, sc = contrast_transform(u, band, K_C, m)
    uf = u.astype(np.float64)
    for out, st, k in ((bb, sb, K_B), (cc, sc, K_C)):
        assert np.array_equal(out[~st["inside"]], u[~st["inside"]]) and st["m"] == m
        full = st["w"] >= 1.0
        assert np.array_equal(out[full], np.rint(np.clip(uf[full] + (k - 1.0) * (uf[full] - m), 0, 255)).astype(np.uint8))
        zone = st["inside"] & (st["w"] > 0) & (st["w"] < 1.0)
        lo = np.minimum(uf[zone], uf[zone] + (k - 1.0) * (uf[zone] - m))
        hi = np.maximum(uf[zone], uf[zone] + (k - 1.0) * (uf[zone] - m))
        assert zone.any() and ((out[zone] >= np.floor(lo)) & (out[zone] <= np.ceil(hi))).all()
    assert (bb[inside] != cc[inside]).mean() > 0.9 and sb["n_full"] > 0
    res["formula"] = dict(n_band=sb["n_band"], n_full=sb["n_full"], changed_b=float((bb[inside] != u[inside]).mean()))
    # (4) m 은 A 밴드 픽셀의 중앙값이고 양 팔에 같다 — B 의 밴드 중앙값은 m 을 유지한다(단조 변환, 클립 없음)
    assert sb["m"] == sc["m"] == float(np.median(u[inside])) and abs(float(np.median(bb[inside])) - m) <= 1.0 and abs(float(np.median(cc[inside])) - m) <= 1.0
    res["median"] = dict(m=sb["m"], median_b=float(np.median(bb[inside])), median_c=float(np.median(cc[inside])))
    # (5) 클립 비율 — 밴드 절반 255·절반 200(m=227.5): B(×1.25) 는 255 픽셀이 모두 클립(손셈과 같다), C(×0.80) 은 0
    idx = np.flatnonzero(inside.ravel())
    u = np.zeros((S, S), np.uint8)
    u.ravel()[idx] = 200
    u.ravel()[idx[: len(idx) // 2]] = 255
    bb, sb = contrast_transform(u, band, K_B)
    cc, sc = contrast_transform(u, band, K_C)
    pre = u.astype(np.float64) + sb["w"] * 0.25 * (u.astype(np.float64) - sb["m"])
    hand = int((((pre < 0) | (pre > 255)) & sb["inside"]).sum())
    assert sb["m"] == 227.5 and sb["n_clip_band"] == hand == len(idx) // 2 and sb["clip_hi"] == hand and sb["clip_lo"] == 0
    assert 0 < sb["n_clip_full"] < hand and abs(sb["clip_frac_band"] - 0.5) < 1e-9 and sc["n_clip_band"] == 0
    full_b, full_c = sb["w"] >= 1.0, sc["w"] >= 1.0                     # 가중치 1 구간: B 255→261.875(클립)·200→193.125, C 255→249.5·200→205.5
    assert bb[full_b].max() == 255 and bb[full_b].min() == 193 and cc[full_c].min() == 206 and cc[full_c].max() == 250 and cc.min() == 0 and cc.max() == 255
    assert np.array_equal(np.flatnonzero((pre > 255) & sb["inside"]), np.flatnonzero((u.ravel() == 255)))   # 클립 픽셀 = 255 픽셀 그 자체
    res["clip"] = dict(n_band=sb["n_band"], clip_b=sb["n_clip_band"], clip_full_b=sb["n_clip_full"], frac_b=round(sb["clip_frac_band"], 4), frac_c=sc["clip_frac_band"])
    # (6) 대비 통계 — 클립·반올림이 없는 조건에서 p90−p10 은 배율만큼 커진다
    u = rng.integers(80, 160, (S, S), dtype=np.uint8)
    bb, sb = contrast_transform(u, band, K_B)
    cc, _ = contrast_transform(u, band, K_C)
    sa, s_b, s_c = band_stats(u, sb, (0, 0, S, S)), band_stats(bb, sb, (0, 0, S, S)), band_stats(cc, sb, (0, 0, S, S))
    assert abs(s_b["p90_p10"] / sa["p90_p10"] - K_B) <= 0.06 and abs(s_c["p90_p10"] / sa["p90_p10"] - K_C) <= 0.06
    res["stats"] = dict(a=round(sa["p90_p10"], 2), b=round(s_b["p90_p10"], 2), c=round(s_c["p90_p10"], 2), lap=[round(sa["lap"], 2), round(s_b["lap"], 2), round(s_c["lap"], 2)])
    # (7) 아주 얇은 밴드(짧은 변 < 8px) — 가중치가 1 에 못 미쳐도 돈다
    u = rng.integers(0, 256, (S, S), dtype=np.uint8)
    b, st = contrast_transform(u, [10.0, 10.0, 80.0, 16.0], K_B)       # x 11..79(69) · y 11..15(5) — 최대 안쪽 거리 3
    assert st["n_band"] == 69 * 5 and st["n_full"] == 0 and st["w"].max() == 0.75 and np.array_equal(b[~st["inside"]], u[~st["inside"]])
    res["thin_band"] = dict(n_band=st["n_band"], w_max=float(st["w"].max()))
    print("selftest", json.dumps(res, ensure_ascii=False), flush=True)
    return res


# ── 봉인·지표 ────────────────────────────────────────────────────────────
def score_rank_class(a, x):
    """목표 위치(최고 유효 셀)의 점수 변화와 순위 변화를 가른다 — 둘 다·점수만·순위만·둘 다 아님."""
    if a["best_valid_score"] is None or x["best_valid_score"] is None:
        return "no_target"
    sc, rk = x["best_valid_score"] != a["best_valid_score"], x["best_valid_rank"] != a["best_valid_rank"]
    return "both" if sc and rk else "score_only" if sc else "rank_only" if rk else "neither"


def cell_facts(heat, size, lb, hb, cell):
    """고정한 셀의 점수·순위(전체 2,704 셀 열지도 순서)."""
    import heatmap_map_47 as h47
    if cell is None:
        return dict(score=None, rank=None)
    mp = h47.cell_maps(heat, size, lb, hb)
    x, y = int(cell[0]), int(cell[1])
    return dict(score=float(heat[y, x]), rank=int(mp["rank"][y, x]))


def sign(v):
    med = float(np.median(v)) if len(v) else None
    return dict(up=sum(1 for x in v if x > 0), down=sum(1 for x in v if x < 0), same=sum(1 for x in v if x == 0),
                median=med, min=min(v) if v else None, max=max(v) if v else None, max_abs=max(abs(x) for x in v) if v else None)


def summarize(rs):
    med = lambda v: float(np.median(v)) if len(v) else None
    has = {arm: [r for r in rs if r[arm]["iou50_cells"] > 0] for arm in ("a", "b", "c")}
    out = dict(n=len(rs),
               has_valid={arm: len(has[arm]) for arm in has},
               top1_valid={arm: sum(r[arm]["top1_valid"] for r in rs) for arm in has},
               gate_pass_valid={arm: sum(r[arm]["gate_pass_valid"] for r in rs) for arm in has},
               any_gate={arm: sum(r[arm]["any_gate"] for r in rs) for arm in has},
               wrong_location_higher={arm: sum(r[arm]["wrong_location_higher"] for r in has[arm]) for arm in has},
               best_valid_median={arm: med([r[arm]["best_valid_score"] for r in has[arm]]) for arm in has},
               best_valid_rank_median={arm: med([r[arm]["best_valid_rank"] for r in has[arm]]) for arm in has},
               best_wrong_median={arm: med([r[arm]["best_wrong_score"] for r in rs if r[arm]["best_wrong_score"] is not None]) for arm in has},
               contrast=dict(p90_p10_median={arm: med([r["stats"][arm]["p90_p10"] for r in rs]) for arm in has},
                             ratio_median={arm: med([r["stats"][arm]["p90_p10"] / r["stats"]["a"]["p90_p10"] for r in rs if r["stats"]["a"]["p90_p10"] > 0]) for arm in ("b", "c")},
                             ratio_min={arm: min(r["stats"][arm]["p90_p10"] / r["stats"]["a"]["p90_p10"] for r in rs if r["stats"]["a"]["p90_p10"] > 0) for arm in ("b", "c")},
                             lap_median={arm: med([r["stats"][arm]["lap"] for r in rs if r["stats"][arm]["lap"] is not None]) for arm in has}),
               m_median=med([r["m"] for r in rs]), n_band_median=med([r["n_band"] for r in rs]),
               clip_frac_band_max={arm: max(r["clip"][arm]["frac_band"] for r in rs) for arm in ("b", "c")},
               scenes_contrast_up={arm: sum(1 for r in rs if r["stats"][arm]["p90_p10"] > r["stats"]["a"]["p90_p10"]) for arm in ("b", "c")},
               scenes_contrast_down={arm: sum(1 for r in rs if r["stats"][arm]["p90_p10"] < r["stats"]["a"]["p90_p10"]) for arm in ("b", "c")})
    for arm in ("b", "c"):
        both = [r for r in rs if r["a"]["best_valid_score"] is not None and r[arm]["best_valid_score"] is not None]
        out[f"{arm}_vs_a"] = dict(
            change=dict(sorted(Counter(r["cmp"][arm]["change"] for r in rs).items())),
            top1_cell_same=sum(r["cmp"][arm]["flips"]["top1_cell_same"] for r in rs),
            flips={k: sum(r["cmp"][arm]["flips"][k] for r in rs) for k in ("valid_appears", "valid_lost", "gate_on", "gate_off", "wrong_higher_on", "wrong_higher_off")},
            score_rank=dict(sorted(Counter(r["cmp"][arm]["score_rank"] for r in rs).items())),
            delta=dict(best_valid=sign([r["delta"][arm]["best_valid"] for r in both]),
                       best_valid_rank=dict(ahead=sum(1 for r in both if r["delta"][arm]["best_valid_rank"] < 0), back=sum(1 for r in both if r["delta"][arm]["best_valid_rank"] > 0), same=sum(1 for r in both if r["delta"][arm]["best_valid_rank"] == 0)),
                       best_wrong=sign([r["delta"][arm]["best_wrong"] for r in rs if r["delta"][arm]["best_wrong"] is not None]),
                       top1=sign([r["delta"][arm]["top1"] for r in rs]),
                       target_score=sign([r["delta"][arm]["target_score"] for r in rs if r["delta"][arm]["target_score"] is not None]),
                       target_rank=dict(ahead=sum(1 for r in rs if r["delta"][arm]["target_rank"] is not None and r["delta"][arm]["target_rank"] < 0),
                                        back=sum(1 for r in rs if r["delta"][arm]["target_rank"] is not None and r["delta"][arm]["target_rank"] > 0),
                                        same=sum(1 for r in rs if r["delta"][arm]["target_rank"] == 0))))
    return out


def to416(box, lb):
    """원본 좌표 상자(global_best.box·cell_maps 의 X0..Y1) → 416 좌표(57·58차 판과 같은 변환)."""
    return [box[0] * lb["r"] + lb["dx"], box[1] * lb["r"] + lb["dy"], box[2] * lb["r"] + lb["dx"], box[3] * lb["r"] + lb["dy"]]


def cell_centre416(cell):
    return ((cell[0] + .5) / 52.0 * IN_SIZE, (cell[1] + .5) / 52.0 * IN_SIZE)


def log_scale(v):
    """판용 표시 척도 — log10: 1e-12 → 0, 1 → 1 (12 decade). 배경 셀 점수의 중앙값이 약 1e-10 인 저장 열지도 분포에서 구조가 보이는 바닥이다
    (눈검 전용 표시 척도, 수치 아님 — 수치는 전부 저장 행에서 읽는다)."""
    return np.clip((np.log10(np.clip(np.asarray(v, dtype=np.float64), 1e-12, None)) + 12.0) / 12.0, 0.0, 1.0)


def make_panel(n, sc, row, hb_heat, hc_heat, out, smoke):
    """한 장판. 윗줄 A|B|C 실제 입력+상자(2배), 가운데 열지도 A|B|C|Δ(B−A)|Δ(C−A)(1배), 아래 밴드 주변 확대. ASCII 라벨만.
    hb_heat·hc_heat = 이 장면의 B·C 열지도(52×52)."""
    S, GAP = 2, 8
    HEAD, ZH = 150, 200
    W = IN_SIZE * S
    f_big, f_small = s57.font(18), s57.font(13)
    WHITE, GREY, CYAN, RED, GREEN, YELLOW = (255, 255, 255), (170, 170, 170), (0, 230, 255), (255, 60, 60), (60, 255, 90), (255, 230, 0)
    tf = lambda v: "T" if v else "F"
    band4 = sc["g_lb"]
    BL = lambda b, s: [b[0] * s, b[1] * s, b[2] * s, b[3] * s]
    G = sc["heat_a"].shape[0]

    def boxes416(m):
        """상자(원본 좌표)를 416 로 옮기고 그 셀 중심을 담는지 단언한다 — 그림을 기록에 묶는다(58차 의 좌표계 실수 방지)."""
        cx, cy = cell_centre416(m["global_best"]["cell"])
        x0, y0, x1, y1 = to416(m["global_best"]["box"], sc["lb"])
        assert x0 <= cx <= x1 and y0 <= cy <= y1, ("최상위 상자가 자기 셀 중심을 담지 않는다", m["global_best"])
        out_ = [("top1", to416(m["global_best"]["box"], sc["lb"]), RED)]
        if m["best_valid_box"] is not None:
            cx, cy = cell_centre416(m["best_valid_cell"])
            x0, y0, x1, y1 = to416(m["best_valid_box"], sc["lb"])
            assert x0 <= cx <= x1 and y0 <= cy <= y1, ("유효 셀 상자가 자기 셀 중심을 담지 않는다", m["best_valid_cell"])
            out_.append(("valid", to416(m["best_valid_box"], sc["lb"]), GREEN))
        return out_

    def tile(u8, m):
        im = Image.fromarray(u8).convert("RGB").resize((W, W), Image.NEAREST)
        d = ImageDraw.Draw(im)
        d.rectangle(BL(band4, S), outline=CYAN, width=2)
        for _n, b, col in boxes416(m):
            d.rectangle(BL(b, S), outline=col, width=2)
        return im

    def heat_tile(heat, m):
        im = Image.fromarray(np.rint(log_scale(heat.astype(np.float64)) * 255).astype(np.uint8)).convert("RGB").resize((IN_SIZE, IN_SIZE), Image.NEAREST)
        d = ImageDraw.Draw(im)
        d.rectangle(BL(band4, 1), outline=CYAN, width=1)
        boxes416(m)                                                   # 상자-셀 중심 단언(열지도 판에는 셀 중심 네모만 그린다)
        cx, cy = cell_centre416(m["global_best"]["cell"])
        d.rectangle([cx - 7, cy - 7, cx + 7, cy + 7], outline=RED, width=2)
        if m["best_valid_cell"] is not None:
            cx, cy = cell_centre416(m["best_valid_cell"])
            d.rectangle([cx - 12, cy - 12, cx + 12, cy + 12], outline=GREEN, width=2)
        return im

    def delta_tile(dlt):
        t = log_scale(np.abs(dlt))
        r = np.where(dlt > 0, 64 + 191 * t, 64 * (1 - t))
        b = np.where(dlt < 0, 64 + 191 * t, 64 * (1 - t))
        im = Image.fromarray(np.stack([r, 64 * (1 - t), b], -1).astype(np.uint8)).convert("RGB").resize((IN_SIZE, IN_SIZE), Image.NEAREST)
        assert im.size == (IN_SIZE, IN_SIZE), "변화 지도 타일은 416×416 이어야 한다(셀 8px) — 52×52 로 붙으면 캔버스색으로 보인다"
        d = ImageDraw.Draw(im)
        d.rectangle(BL(band4, 1), outline=YELLOW, width=1)
        return im
    y1_ = HEAD + W + GAP
    zy = y1_ + IN_SIZE + GAP
    canvas = Image.new("RGB", (3 * W + 2 * GAP, zy + ZH + 24), (16, 16, 16))
    for i, arm in enumerate(("a", "b", "c")):
        canvas.paste(tile(sc["u8"] if arm == "a" else sc[arm]["u8"], row[arm]), (i * (W + GAP), HEAD))
    tiles = [heat_tile(sc["heat_a"], row["a"]), heat_tile(hb_heat, row["b"]), heat_tile(hc_heat, row["c"]),
             delta_tile(hb_heat.astype(np.float64) - sc["heat_a"].astype(np.float64)), delta_tile(hc_heat.astype(np.float64) - sc["heat_a"].astype(np.float64))]
    for i, t in enumerate(tiles):
        canvas.paste(t, (i * (IN_SIZE + GAP), y1_))
    x0_, y0_ = int(max(0, np.floor(band4[0]) - 40)), int(max(0, np.floor(band4[1]) - 40))
    x1_, y1b = int(min(IN_SIZE, np.ceil(band4[2]) + 40)), int(min(IN_SIZE, np.ceil(band4[3]) + 40))
    zx = 0
    for u8 in (sc["u8"], sc["b"]["u8"], sc["c"]["u8"]):
        c = u8[y0_:y1b, x0_:x1_]
        z = Image.fromarray(c).convert("RGB").resize((max(1, int(round(c.shape[1] * ZH / c.shape[0]))), ZH), Image.NEAREST)
        canvas.paste(z, (zx, zy))
        zx += z.width + GAP
    d = ImageDraw.Draw(canvas)
    st, cl, cp = row["stats"], row["clip"], row["cmp"]
    arm = lambda m: (f"top1 score {m['global_best']['score']:.4f} IoU {m['global_best']['iou']:.2f} valid {tf(m['top1_valid'])} | best valid "
                     f"{'n/a' if m['best_valid_score'] is None else format(m['best_valid_score'], '.4g')} rank {m['best_valid_rank']} | gate on a valid cell {tf(m['gate_pass_valid'])} | wrong location higher {tf(m['wrong_location_higher'])}")
    d.text((10, 4), f"59 {'SMOKE ' if smoke else ''}p{n}  {row['domain']}  key ...{row['key'][-10:]}  | band short {row['short416']:.1f}px(416) aspect {row['ar']:.2f} cell {row['cell']} | m {row['m']:.1f} | band px {row['n_band']}", fill=WHITE, font=f_big)
    d.text((10, 30), f"band p90-p10: A {st['a']['p90_p10']:.1f} | B {st['b']['p90_p10']:.1f} (x{cp['b']['contrast_ratio']:.3f}) | C {st['c']['p90_p10']:.1f} (x{cp['c']['contrast_ratio']:.3f}) | lap A {st['a']['lap']:.1f} B {st['b']['lap']:.1f} C {st['c']['lap']:.1f} | clip frac band B {cl['b']['frac_band']:.4f} C {cl['c']['frac_band']:.4f}{'  [EXCLUDED: clip > 5%]' if row['excluded'] else ''}", fill=WHITE, font=f_small)
    d.text((10, 52), f"A  {arm(row['a'])}", fill=WHITE, font=f_small)
    d.text((10, 72), f"B  {arm(row['b'])}", fill=WHITE, font=f_small)
    d.text((10, 92), f"C  {arm(row['c'])}", fill=WHITE, font=f_small)
    f1 = lambda v: "n/a" if v is None else format(v, ".1f")
    f3 = lambda v: "n/a" if v is None else format(v, ".3f")
    fe = lambda v: "n/a" if v is None else format(v, "+.2e")
    fi = lambda v: "n/a" if v is None else format(v, "+d")
    for i, a_ in enumerate(("b", "c")):
        x, dl = cp[a_], row["delta"][a_]
        d.text((10 + i * 1250, 112), f"{a_.upper()} vs A: {x['change']} | score/rank {x['score_rank']} | d best valid {fe(dl['best_valid'])} | d rank {fi(dl['best_valid_rank'])}", fill=WHITE, font=f_small)
    for i, t in enumerate(("A  actual input (x1.00)", "B  contrast x1.25", "C  contrast x0.80")):
        d.text((i * (W + GAP) + 10, 132), t, fill=CYAN, font=f_small)
    d.text((10, zy + ZH + 4), "top: boxes cyan band | red top-1 box | green best valid-cell box. middle: cell maps on a log10 display scale (1e-12 = dark, 1 = bright) - grey = score | red square top-1 cell, green square best valid cell | delta tiles: red + / blue -, same log10 scale of |d|. bottom: zoom around the band, unannotated (A | B | C)", fill=GREY, font=f_small)
    for arm, name in (("a", "A"), ("b", "B"), ("c", "C")):
        Image.fromarray(sc["u8"] if arm == "a" else sc[arm]["u8"]).save(out / "panels" / f"p{n}_{name}_input_416.png")
    png = out / "panels" / f"p{n}_{row['domain']}.png"
    canvas.save(png)
    return dict(panel=png.name, png_sha256=sha_file(png), domain=row["domain"], key=row["key"], cell=row["cell"], excluded=row["excluded"],
                inputs={name: dict(file=f"p{n}_{name}_input_416.png", sha256=sha_file(out / "panels" / f"p{n}_{name}_input_416.png")) for name in ("A", "B", "C")})


# ── 봉인 ─────────────────────────────────────────────────────────────────
def seal(args):
    """실행 전 봉인 — 장면 키·변형·클립 규칙·수집 규약. 모델을 부르지 않는다."""
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    p58 = json.loads((args.contour58 / "prereg58.json").read_text(encoding="utf-8"))
    assert bool(p58["smoke"]) == bool(args.smoke), "연기 검사 표시가 58차 봉인과 다르다"
    scenes = [dict(domain=d, key=s["key"], cell=s["cell"], short416=s["short416"], ar=s["ar"]) for d in DOMAINS for s in p58["domains"][d]["selected"]]
    seal_ = dict(
        round="59차", sealed_at=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.smoke), inference_done_before_seal=False,
        source58=dict(dir=args.contour58.name, prereg58_sha256=sha_file(args.contour58 / "prereg58.json"), n=len(scenes)),
        scenes=scenes,
        transform=dict(
            input="58차 A 의 변형 전 416 uint8 입력 그대로(58차 바깥 흐림 팔과 합성하지 않는다)",
            band="사람/합성 GT 밴드를 letterbox(416) 좌표로 옮긴 직사각형 — 밴드 픽셀 = 정수 인덱스가 사각형 엄격 안쪽인 픽셀",
            m="각 장면 A 밴드 픽셀의 중앙값(float) — 양 팔에 동일",
            arms="B: v' = v + w·(1.25−1)(v−m), C: v' = v + w·(0.80−1)(v−m)",
            blend="w = 밴드 안쪽 거리(네 변까지 거리의 최솟값)/4 — 경계 0 → 4px 안쪽부터 1",
            clip="0/255 클립 뒤 numpy rint(짝수 반올림) → uint8",
            identity="밴드 밖·letterbox 는 원본 비트 그대로 — 어긋나면 관문 실패",
            k_b=K_B, k_c=K_C, blend_px=BLEND_IN),
        clip_rule=dict(
            definition="클립 비율 = 클립·반올림 전 값이 0 미만 또는 255 초과인 밴드 픽셀 수 / 밴드 픽셀 수 (가중치 1 구역만의 비율도 저장)",
            threshold=CLIP_MAX,
            exclusion="B 또는 C 의 클립 비율이 5% 초과면 그 장면은 짝 분석에서 세 팔(A·B·C) 같이 빼고 별도 표에 둔다",
            inference_for_excluded="제외 장면도 B/C 를 각 1회 추론한다(수치를 본 뒤 다시 추론하지 않기 위해) — 짝 분석 표에는 넣지 않는다"),
        collection=dict(
            per_arm="유효(IoU≥.50) 셀 존재·최고 유효 점수·그 순위·잘못된 셀 최고 점수·그 순위·최상위 셀(점수·IoU·유효 여부)·기존 관문(0.25/0.02) 유효 셀 통과 — contour_outside_58.full_metrics 그대로",
            target="목표 위치 = A 의 최고 유효 셀(고정). 그 셀의 점수·순위를 세 팔에 적는다. '최고 유효 점수가 바뀌는가'×'최고 유효 순위가 바뀌는가' — 둘 다·점수만·순위만·둘 다 아님",
            contrast="같은 밴드 픽셀 집합의 p90−p10(본)·|라플라시안| 평균(보조) 를 A/B/C 에 적고 B/A·C/A 비를 둔다",
            change_maps="셀별 점수 차 지도(B−A, C−A; 52×52)를 npz 로 저장하고 판에 같은 척도로 그린다",
            top1="최상위 변화 분류·뒤집힘(유효 생김/사라짐·관문 켜짐/꺼짐·잘못된 위치가 더 높음 켜짐/꺼짐) — 58차 와 같은 정의",
            comparison="B 대 A, C 대 A (58차 흐림 팔과는 비교하지 않는다)"),
        a_reinference="금지 — A 값은 57/47차 저장 출력, A 입력은 58차 와 같은 코드 경로로 다시 만들어 58차 저장 기록(판 6장 입력 PNG·36장 기하·코드 해시)에 묶는다",
        inference="B 1회·C 1회(장면당) — 저장 파일이 있으면 재사용해 모델을 부르지 않는다",
        panels=dict(rule="도메인별 봉인 순서 앞 2장(제외 장면은 건너뜀) → 최대 6판. 윗줄 A|B|C 실제 입력+상자, 가운데 열지도 A|B|C|Δ(B−A)|Δ(C−A)(표시는 log10 척도 1e-12→검정·1→흰색, 변화 지도는 빨강 +·파랑 −), 아래 밴드 주변 확대. ASCII 라벨", per_domain=PANELS_PER_DOMAIN, max=MAX_PANELS))
    (out / "prereg59.json").write_text(json.dumps(seal_, ensure_ascii=False, indent=2), encoding="utf-8")
    print("sealed", out / "prereg59.json", sha_file(out / "prereg59.json")[:16], "| smoke", bool(args.smoke), "|", seal_["sealed_at"], "| scenes", len(scenes), flush=True)
    print("  ", [(s["domain"], s["cell"], s["key"][-8:]) for s in scenes], flush=True)


# ── 실행 ─────────────────────────────────────────────────────────────────
def run(args):
    for a in ("contour58", "heat47", "rank25", "pool", "scoregap57", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    seal_path = out / "prereg59.json"
    assert seal_path.is_file(), "봉인(prereg59.json)이 있는 폴더를 --out 으로 준다 — 봉인 없이는 추론하지 않는다"
    pre = json.loads(seal_path.read_text(encoding="utf-8"))
    assert pre["inference_done_before_seal"] is False
    assert bool(pre["smoke"]) == bool(args.smoke), "봉인의 연기 검사 표시와 --smoke 이 같아야 한다"
    smoke = bool(args.smoke)
    seal_sha = sha_file(seal_path)
    (out / "panels").mkdir(exist_ok=True)
    t0 = time.perf_counter()
    import diagnose_w_3seed as d3
    import score_w_real as sw
    import compare_scale_2k as cs
    import heatmap_map_47 as h47
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d3.DEVICE = dev
    sel_path = args.rank25 / "ckpt" / "SEL_rank_B_4000.pt"

    # ── 0) 파일·코드 관문 ──
    c58_path = sorted(args.contour58.glob("contour58*.json"))
    assert len(c58_path) == 1, c58_path
    j58 = json.loads(c58_path[0].read_text(encoding="utf-8"))
    hb58 = j58["hash_bindings"]
    h47j = json.loads((args.heat47 / "heatmap47.json").read_text(encoding="utf-8"))
    gate = dict(
        c58_json_sha_prefix_ok=(sha_file(c58_path[0]).startswith(C58_JSON_PREFIX) if not smoke else None),
        prereg58_sha_ok=sha_file(args.contour58 / "prereg58.json") == hb58["prereg58_sha256"] == pre["source58"]["prereg58_sha256"],
        rows_ab58_sha_ok=sha_file(args.contour58 / "rows_ab.jsonl") == hb58["rows_ab_sha256"],
        heat_b58_sha_ok=sha_file(args.contour58 / "heat_b.npz") == hb58["heat_b_sha256"],
        heat47_rows_sha_ok=sha_file(args.heat47 / "rows_raw.jsonl") == h47j["hash_bindings"]["rows_raw_sha256"],
        heat47_npz_sha_ok=sha_file(args.heat47 / "heat_raw.npz") == h47j["hash_bindings"]["raw_npz_sha256"],
        heat_synth_sha_ok=sha_file(args.scoregap57 / "heat_synth.npz") == hb58["heat_synth_sha256"],
        pool_json_sha_ok=sha_file(args.pool / "pool.json") == hb58["pool_json_sha256"],
        code_train_band_sha_ok=sha_file(HERE / "train_band.py") == hb58["train_band_py_sha256"],
        code_cps_sha_ok=sha_file(HERE / "candidate_paths_smoke.py") == hb58["candidate_paths_smoke_py_sha256"],
        code_score_gap_57_sha_ok=sha_file(HERE / "score_gap_57.py") == hb58["score_gap_57_py_sha256"],
        code_heatmap_map_47_sha_ok=sha_file(HERE / "heatmap_map_47.py") == hb58["heatmap_map_47_py_sha256"],
        code_contour_outside_58_sha_ok=sha_file(HERE / "contour_outside_58.py") == hb58["script_sha256"],
        ref_ckpt_sha256=sha_file(sel_path))
    gate["ref_ckpt_sha_ok"] = gate["ref_ckpt_sha256"].startswith("7310365c")
    write_json(out / "gate.json", gate)

    # ── 1) 저장 행 적재 ──
    rows47 = h47.lines(args.heat47 / "rows_raw.jsonl")
    z = np.load(args.heat47 / "heat_raw.npz")
    assert len(rows47) == 553 and [str(v) for v in z["ids"]] == [r["id"] for r in rows47]
    k47 = {str(i): k for k, i in enumerate(z["ids"])}
    real57 = json.loads((args.scoregap57 / "rows_real.json").read_text(encoding="utf-8"))
    syn57 = json.loads((args.scoregap57 / "rows_synth.json").read_text(encoding="utf-8"))
    zs = np.load(args.scoregap57 / "heat_synth.npz")
    seeds_s = [int(v) for v in zs["seeds"]]
    assert seeds_s == [r["seed"] for r in syn57] and [r["id"] for r in real57] == [r["id"] for r in rows47]
    rows58 = {r["key"]: r for r in (json.loads(l) for l in (args.contour58 / "rows_ab.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    man58 = {m["key"]: m for m in j58["panels"]["manifest"]}
    pool = cs.Pool(args.pool)
    by_seed = {r["seed"]: r for r in pool.rows}
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _c, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745, (len(photos), bool(mism), bool(missing))
    by_id = {p["id"]: p for p in photos}

    # ── 2) 58차 봉인 장면의 A 입력·출력 — 58차 와 같은 코드 경로(재추론 없음) ──
    scenes = []
    for s in pre["scenes"]:
        if s["domain"] == "synth":
            pr = by_seed[int(s["key"])]
            k = seeds_s.index(int(s["key"]))
            u8 = np.ascontiguousarray(pool.frames_u8[pr["i"]])
            lb_img, r_, dx_, dy_ = letterbox(pool.gray(pr["i"]), IN_SIZE)
            assert np.array_equal(lb_img, u8), ("풀 프레임과 letterbox(회색) 이 다름", s["key"])
            lb = {a_: pr["letterbox"][a_] for a_ in ("r", "dx", "dy")}
            assert (r_, dx_, dy_) == (lb["r"], lb["dx"], lb["dy"])
            hb = [float(v) for v in pr["gt_box_orig"]]
            disp = pool.gray(pr["i"]).shape[:2]
            heat_a, size_a = np.asarray(zs["obj"][k], dtype=np.float32), zs["sz"][k].astype(np.float32)
        else:
            k = k47[s["key"]]
            r47, p = rows47[k], by_id[s["key"]]
            arr, _meta = sw.load_display(p["path"])
            u8, r_, dx_, dy_ = letterbox(arr, IN_SIZE)
            assert dict(r=r_, dx=dx_, dy=dy_) == r47["letterbox"], ("letterbox 파라미터가 47차와 다름", s["key"])
            assert tuple(int(v) for v in arr.shape[:2]) == tuple(r47["disp"])
            lb, hb, disp = r47["letterbox"], [float(v) for v in r47["hb"]], arr.shape[:2]
            heat_a, size_a = z["heat"][k], z["size"][k]
        nw, nh = int(round(disp[1] * lb["r"])), int(round(disp[0] * lb["r"]))
        g_lb = [hb[0] * lb["r"] + lb["dx"], hb[1] * lb["r"] + lb["dy"], hb[2] * lb["r"] + lb["dx"], hb[3] * lb["r"] + lb["dy"]]
        scenes.append(dict(domain=s["domain"], key=s["key"], cell=s["cell"], k=k, u8=u8, lb=lb, hb=hb, img_rect=(int(lb["dx"]), int(lb["dy"]), nw, nh), g_lb=g_lb, heat_a=heat_a, size_a=size_a))
    assert not sw.verify_images([by_id[sc["key"]] for sc in scenes if sc["domain"] != "synth"]), "사진 SHA 불일치"
    assert [sc["key"] for sc in scenes] == list(rows58), "장면 순서가 58차 행과 다르다"

    # ── 3) A 를 58차 저장 기록에 묶는다(재추론 없음) ──
    n_png = 0
    F = ("best_valid_score", "best_valid_rank", "best_wrong_score", "top1_valid", "top1_index", "gate_pass_valid", "wrong_location_higher", "any_gate", "iou50_cells")
    for sc in scenes:
        r58 = rows58[sc["key"]]
        assert r58["domain"] == sc["domain"] and r58["cell"] == sc["cell"], sc["key"]
        assert list(sc["img_rect"]) == r58["img_rect"] and [round(v, 3) for v in sc["g_lb"]] == r58["g_lb416"], ("기하 기록이 58차 행과 다름", sc["key"])
        if sc["key"] in man58:
            stored = np.asarray(Image.open(args.contour58 / "panels" / man58[sc["key"]]["A_input"]).convert("L"))
            assert np.array_equal(stored, sc["u8"]) and hashlib.sha256(sc["u8"].tobytes()).hexdigest() == man58[sc["key"]]["A_input_sha256_bytes"], ("58차 저장 입력 PNG 와 다름", sc["key"])
            n_png += 1
        a = full_metrics(sc["heat_a"], sc["size_a"], sc["lb"], sc["hb"])
        s57row = syn57[sc["k"]] if sc["domain"] == "synth" else real57[sc["k"]]
        assert all(a[f] == s57row[f] for f in ("best_valid_score", "gate_pass_valid", "wrong_location_higher", "any_gate", "iou50_cells")) and a["global_best"] == s57row["global_best"], ("A 값이 57차 행과 다름", sc["key"])
        assert all(a[f] == r58["a"][f] for f in F) and a["global_best"] == r58["a"]["global_best"] and a["best_valid_cell"] == r58["a"]["best_valid_cell"], ("A 값이 58차 행과 다름", sc["key"])
    assert n_png == len(man58) and n_png > 0, (n_png, len(man58))
    gate["a_bound_to_58"] = dict(scenes=len(scenes), input_png_pixel_identical=n_png, geometry_identical=len(scenes), a_values_equal_57_and_58=len(scenes), a_model_calls=0)
    print("A bound to 58 (no inference):", gate["a_bound_to_58"], flush=True)

    # ── 4) B/C 변형 + 비트 동일 관문 + 클립 비율(모델 호출 전) ──
    for sc in scenes:
        inside, _w = band_weights(sc["g_lb"], sc["u8"].shape)
        m = float(np.median(sc["u8"][inside]))
        letter = ~c58.image_mask(sc["img_rect"], sc["u8"].shape)
        sc.update(m=m, inside=inside, stats_a=band_stats(sc["u8"], dict(inside=inside), sc["img_rect"]), letter=letter)
        for arm in ("b", "c"):
            u8x, st = contrast_transform(sc["u8"], sc["g_lb"], K[arm], m)
            ok_out = bool(np.array_equal(u8x[~st["inside"]], sc["u8"][~st["inside"]]))
            ok_letter = bool(np.array_equal(u8x[letter], sc["u8"][letter]))
            sc[arm] = dict(u8=u8x, st=st, stats=band_stats(u8x, st, sc["img_rect"]), ok_out=ok_out, ok_letter=ok_letter)
        sc["excluded"] = any(sc[arm]["st"]["clip_frac_band"] > CLIP_MAX for arm in ("b", "c"))
    gate["bit_identity"] = dict(n=len(scenes), outside_all=all(sc[arm]["ok_out"] for sc in scenes for arm in ("b", "c")),
                                letterbox_all=all(sc[arm]["ok_letter"] for sc in scenes for arm in ("b", "c")))
    excl = [sc for sc in scenes if sc["excluded"]]
    gate["clip"] = dict(threshold=CLIP_MAX, excluded_n=len(excl), excluded=[dict(domain=sc["domain"], key=sc["key"], b=sc["b"]["st"]["clip_frac_band"], c=sc["c"]["st"]["clip_frac_band"]) for sc in excl])
    gate["passed"] = all(v for k_, v in gate.items() if k_.endswith("_ok") and v is not None) and gate["bit_identity"]["outside_all"] and gate["bit_identity"]["letterbox_all"]
    write_json(out / "gate.json", gate)
    print("bit identity:", gate["bit_identity"], "| clip excluded:", gate["clip"]["excluded_n"], gate["clip"]["excluded"], flush=True)
    assert gate["passed"], ("관문 미통과 — B/C 를 추론하지 않는다", gate)

    # ── 5) B·C 추론 — 팔마다 1회(저장 파일이 있으면 모델을 부르지 않는다). A 는 추론하지 않는다 ──
    sel, heats, inference = None, {}, {}
    keys = [sc["key"] for sc in scenes]
    for arm in ("b", "c"):
        path = out / f"heat_{arm}.npz"
        if path.is_file():
            zX = np.load(path)
            assert [str(v) for v in zX["keys"]] == keys and str(zX["seal_sha"][()]) == seal_sha, "저장된 열지도가 봉인과 다르다"
            heats[arm] = (list(zX["heat"]), list(zX["size"]))
            inference[arm] = dict(ran_this_execution=False, reused=path.name, n=len(scenes), sha256=sha_file(path))
            continue
        sel = sel or d3.load_sel(sel_path)
        H, Sz = [], []
        try:
            with torch.no_grad():
                for sc in scenes:
                    o, s_ = sel(u8_to_x(sc[arm]["u8"]).to(dev))
                    H.append(torch.sigmoid(o[0, 0]).cpu().numpy().astype(np.float32))
                    Sz.append((torch.sigmoid(s_[0]).cpu().numpy() * IN_SIZE).astype(np.float32))
        finally:
            if len(H) == len(scenes):
                np.savez_compressed(path, heat=np.stack(H), size=np.stack(Sz), keys=np.array(keys), seal_sha=np.array(seal_sha))
        heats[arm] = (H, Sz)
        inference[arm] = dict(ran_this_execution=True, n=len(scenes), sha256=sha_file(path))
        print(f"arm {arm} inferred once:", inference[arm], flush=True)

    # ── 6) 행·변화 지도 ──
    dd = lambda x, y: None if x is None or y is None else y - x
    rows = []
    for j, sc in enumerate(scenes):
        arms = dict(a=full_metrics(sc["heat_a"], sc["size_a"], sc["lb"], sc["hb"]))
        for arm in ("b", "c"):
            arms[arm] = full_metrics(heats[arm][0][j], heats[arm][1][j], sc["lb"], sc["hb"])
        target = arms["a"]["best_valid_cell"]
        tfct = dict(a=cell_facts(sc["heat_a"], sc["size_a"], sc["lb"], sc["hb"], target))
        for arm in ("b", "c"):
            tfct[arm] = cell_facts(heats[arm][0][j], heats[arm][1][j], sc["lb"], sc["hb"], target)
        cmp_, delta = {}, {}
        for arm in ("b", "c"):
            cls, flips = classify(arms["a"], arms[arm])
            a0 = sc["stats_a"]["p90_p10"]
            cmp_[arm] = dict(change=cls, flips=flips, score_rank=score_rank_class(arms["a"], arms[arm]),
                             contrast_ratio=(sc[arm]["stats"]["p90_p10"] / a0) if a0 > 0 else None)
            delta[arm] = dict(best_valid=dd(arms["a"]["best_valid_score"], arms[arm]["best_valid_score"]),
                              best_wrong=dd(arms["a"]["best_wrong_score"], arms[arm]["best_wrong_score"]),
                              top1=arms[arm]["global_best"]["score"] - arms["a"]["global_best"]["score"],
                              best_valid_rank=dd(arms["a"]["best_valid_rank"], arms[arm]["best_valid_rank"]),
                              target_score=dd(tfct["a"]["score"], tfct[arm]["score"]), target_rank=dd(tfct["a"]["rank"], tfct[arm]["rank"]))
        rows.append(dict(domain=sc["domain"], key=sc["key"], cell=sc["cell"], short416=arms["a"]["short416"], ar=arms["a"]["ar"],
                         band416=[round(v, 3) for v in sc["g_lb"]], img_rect=list(sc["img_rect"]), m=sc["m"], n_band=int(sc["inside"].sum()),
                         excluded=sc["excluded"], exclude_arms=[arm for arm in ("b", "c") if sc[arm]["st"]["clip_frac_band"] > CLIP_MAX],
                         clip={arm: dict(frac_band=sc[arm]["st"]["clip_frac_band"], frac_full=sc[arm]["st"]["clip_frac_full"], n_clip=sc[arm]["st"]["n_clip_band"],
                                         n_clip_lo=sc[arm]["st"]["clip_lo"], n_clip_hi=sc[arm]["st"]["clip_hi"]) for arm in ("b", "c")},
                         stats=dict(a=sc["stats_a"], b=sc["b"]["stats"], c=sc["c"]["stats"]),
                         target_cell=target, target=tfct, cmp=cmp_, delta=delta, **arms))
    with open(out / "rows_abc.jsonl", "w", encoding="utf-8") as f:
        for r_ in rows:
            f.write(json.dumps(vpc_jsonable(r_), ensure_ascii=False) + "\n")
    np.savez_compressed(out / "delta_maps.npz",
                        delta_b=np.stack([heats["b"][0][j].astype(np.float64) - sc["heat_a"].astype(np.float64) for j, sc in enumerate(scenes)]),
                        delta_c=np.stack([heats["c"][0][j].astype(np.float64) - sc["heat_a"].astype(np.float64) for j, sc in enumerate(scenes)]),
                        keys=np.array(keys), seal_sha=np.array(seal_sha))

    # ── 7) 판 ≤6 — 도메인별 봉인 순서 앞 2장(제외 장면은 건너뜀) ──
    man, n = [], 0
    for d_ in DOMAINS:
        for r_ in [r_ for r_ in rows if r_["domain"] == d_ and not r_["excluded"]][:PANELS_PER_DOMAIN]:
            if n >= MAX_PANELS:
                break
            n += 1
            j = keys.index(r_["key"])
            man.append(make_panel(n, scenes[j], r_, heats["b"][0][j], heats["c"][0][j], out, smoke))
    (out / "panels" / "manifest.json").write_text(json.dumps(dict(n=len(man), rows=man), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 8) 요약 ──
    inc = [r_ for r_ in rows if not r_["excluded"]]
    doms = {d_: summarize([r_ for r_ in inc if r_["domain"] == d_]) for d_ in DOMAINS}
    real_inc = [r_ for r_ in inc if r_["domain"] != "synth"]
    res = dict(
        scope="59차 — 밴드 내부 휘도 대비(밴드 중앙값 m 기준 B ×1.25·C ×0.80, 밴드 안쪽 4px 블렌드)가 25차 REF 의 목표 위치 점수·순위에 미치는 영향. "
              "무학습 — A 는 57/47차 저장 출력(재추론 없음), B/C 는 58차 A 입력에 변형만 해 각 1회 추론. 58차 바깥 흐림 팔과는 합성하지 않았다. GT 는 진단용 — 배포 경로 아니다.",
        smoke=smoke, device=dev,
        seal=dict(path="prereg59.json", sha256=seal_sha, sealed_at=pre["sealed_at"], transform=pre["transform"], clip_rule=pre["clip_rule"], collection=pre["collection"]),
        gate=gate, inference=inference, model_calls=dict(a=0, **{arm: (inference[arm]["n"] if inference[arm]["ran_this_execution"] else 0) for arm in ("b", "c")}),
        excluded=dict(n=len(rows) - len(inc), rule=pre["clip_rule"]["exclusion"], rows=[dict(domain=r_["domain"], key=r_["key"], exclude_arms=r_["exclude_arms"], clip=r_["clip"], m=r_["m"],
                     stats=r_["stats"], a=dict(top1_valid=r_["a"]["top1_valid"], best_valid_score=r_["a"]["best_valid_score"], gate_pass_valid=r_["a"]["gate_pass_valid"]),
                     b=dict(top1_valid=r_["b"]["top1_valid"], best_valid_score=r_["b"]["best_valid_score"], gate_pass_valid=r_["b"]["gate_pass_valid"]),
                     c=dict(top1_valid=r_["c"]["top1_valid"], best_valid_score=r_["c"]["best_valid_score"], gate_pass_valid=r_["c"]["gate_pass_valid"])) for r_ in rows if r_["excluded"]]),
        domains=doms, real=summarize(real_inc) if real_inc else None, all=summarize(inc) if inc else None, n_included=len(inc),
        panels=dict(n=len(man), manifest=man, rule=pre["panels"]["rule"]),
        limits=["도메인당 12장(58차 봉인·hash 오름차순·기하 층화)이다 — 도메인 전체 분포가 아니다.",
                "GT 밴드로 변형 영역을 정했다 — 실경로에서는 GT 를 모른다. 배포 방법이 아니라 개입 효과의 관측이다.",
                "배율 1.25/0.80·블렌드 4px·클립 5% 는 지시값 하나다 — 다른 배율의 곡선이 아니다.",
                "IoU≥0.50 은 4자리 반올림값 기준(37·47·57·58차와 같다). 순위는 전체 2,704 셀 열지도 순서(동점은 행 우선)다.",
                "A 입력은 재추론 없이 58차 저장 기록에 묶었다(판 장면 6장은 저장 입력 PNG 와 픽셀 동일, 36장은 기하·코드 해시 대조)."],
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), prereg59_sha256=seal_sha, rows_abc_sha256=sha_file(out / "rows_abc.jsonl"),
                           delta_maps_sha256=sha_file(out / "delta_maps.npz"), heat_b_sha256=inference["b"]["sha256"], heat_c_sha256=inference["c"]["sha256"],
                           heat47_npz_sha256=sha_file(args.heat47 / "heat_raw.npz"), heat_synth_sha256=sha_file(args.scoregap57 / "heat_synth.npz"),
                           c58_json_sha256=sha_file(c58_path[0]), c58_rows_ab_sha256=sha_file(args.contour58 / "rows_ab.jsonl"),
                           ref_ckpt_sha256=gate["ref_ckpt_sha256"], contour_outside_58_py_sha256=sha_file(HERE / "contour_outside_58.py")),
        environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__), seconds=None)
    assert len(rows) == len(scenes) == len(pre["scenes"]) and len(inc) + res["excluded"]["n"] == len(rows)
    for d_, v in doms.items():
        assert v["n"] == sum(1 for r_ in inc if r_["domain"] == d_)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / ("contrast59_smoke.json" if smoke else "contrast59.json"), res)
    for tag, v in list(doms.items()) + [("real", res["real"])]:
        print(f"== {tag}: n {v['n']} | top1 valid A/B/C {v['top1_valid']['a']}/{v['top1_valid']['b']}/{v['top1_valid']['c']} | gate(valid) {v['gate_pass_valid']['a']}/{v['gate_pass_valid']['b']}/{v['gate_pass_valid']['c']} | wrong-higher {v['wrong_location_higher']['a']}/{v['wrong_location_higher']['b']}/{v['wrong_location_higher']['c']}")
        print(f"   best valid median A/B/C {v['best_valid_median']['a']}/{v['best_valid_median']['b']}/{v['best_valid_median']['c']} | rank median {v['best_valid_rank_median']['a']}/{v['best_valid_rank_median']['b']}/{v['best_valid_rank_median']['c']}")
        print(f"   contrast p90-p10 median A/B/C {v['contrast']['p90_p10_median']['a']}/{v['contrast']['p90_p10_median']['b']}/{v['contrast']['p90_p10_median']['c']} | ratio B {v['contrast']['ratio_median']['b']} C {v['contrast']['ratio_median']['c']} | m {v['m_median']}")
        for arm in ("b", "c"):
            x = v[f"{arm}_vs_a"]
            print(f"   {arm} vs A: change {x['change']} | score/rank {x['score_rank']} | flips {x['flips']}")
            print(f"      d best valid {x['delta']['best_valid']} | d rank {x['delta']['best_valid_rank']} | d best wrong {x['delta']['best_wrong']} | d target score {x['delta']['target_score']} | d target rank {x['delta']['target_rank']}")
    print("clip max B/C:", res["all"]["clip_frac_band_max"] if res["all"] else None, "| excluded", res["excluded"]["n"], flush=True)
    print("panels", [(m["panel"], m["domain"]) for m in man], flush=True)
    print("out", out / ("contrast59_smoke.json" if smoke else "contrast59.json"), sha_file(out / ("contrast59_smoke.json" if smoke else "contrast59.json"))[:16], "| seconds", res["seconds"], flush=True)


def vpc_jsonable(r_):
    import verify_path_contract_32 as vpc
    return vpc.jsonable(r_)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true", help="변형·통계 셀프테스트(모델 없음)")
    ap.add_argument("--seal", action="store_true", help="실행 전 봉인 — 장면 키·변형·클립·수집 규약")
    ap.add_argument("--run", action="store_true", help="봉인된 폴더에서 관문→A 기록 묶기→변형→B/C 각 1회 추론→저장·판")
    ap.add_argument("--smoke", action="store_true", help="연기 검사(58차 연기 봉인 장면, 결과 파일 이름이 다르다)")
    for a in ("contour58", "heat47", "rank25", "pool", "scoregap57", "out"):
        ap.add_argument(f"--{a}", type=Path)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    assert args.out is not None and args.contour58 is not None, "--out·--contour58 이 필요하다"
    args.contour58 = args.contour58.resolve()
    if args.seal:
        seal(args)
        return
    if args.run:
        for a in ("heat47", "rank25", "pool", "scoregap57"):
            assert getattr(args, a) is not None, f"--{a} 이 필요하다"
        run(args)
        return
    ap.error("--selftest | --seal | --run 중 하나를 고른다")


if __name__ == "__main__":
    main()
