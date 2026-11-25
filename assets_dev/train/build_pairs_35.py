"""35차 — 목표 생성 합성 원천으로 만드는 쌍 데이터: 계획·생성 (2026-11-25, 생성·QA만, 학습 없음).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 09:23 판정(원문):
"34차는 실패 원인 진단으로 승인, 학습 입력은 승인하지 않는다. … main val 71과 정상 저대비 val 0은 부족하다.
정상 원천 한 장을 최대 66쌍에 재사용했고 B75 화면 접촉률도 정상과 절단이 크게 다르다. 정상 렌더 6장만
반복해서 128쌍 채우는 처리 금지. 35차: 기존 풀은 회귀/후보 원료로만. 새 합성 원천을 필요한 값·층에 목표
생성한다. 두 자리 정상과 보이는 두 숫자가 같은 3자리 절단을 같은 분할에서 쌍으로 만들고, train >=512·
val >=128 main 쌍 목표에서 각 split의 정상/절단 원천 장면은 클래스별 한 쌍에 한 번만 카운트한다. 부족하면
분모/부족한 층/어떤 값과 원천을 추가해야 하는지 보고. 정상과 절단 모두 여백·중심 jitter 후보를 생성하고
동일한 A 크기·중심·주변 분포를 대상으로 매칭한다. A 저장 픽셀 범위에서 정상 모든 획 완전, main 대상 자리
0px·나머지 두 자리 완전, partial 대상 0<px<full·나머지 완전을 다시 검사. B75는 전체 획 보존. B50/B75는 같은
A에 대해 저장하며 B75=B50이면 배율 차이 없음으로 따로 집계하고 억지로 다른 값을 만들지 말 것. 보이는 값
정확 일치 후, 프레임 크기 대비 A 폭/높이·정규화 중심, 프로필(또는 사전에 기록한 동일 LCD 계열)·극성·
저대비·표시 각도층, B50/B75 화면 접촉쌍과 클립량·날짜/시간/단위 존재가 함께 맞는 후보를 우선. 사용하지
않은 원천·불일치값·층별 실패 수를 표로 낸다. 두 split 각각 양 클래스의 저대비, 30–<45°, ≥45°를 목표
생성·분리 집계. 기존 기본 생성값을 바꿀 필요 없이 별도 실행 옵션/진단 변환 사용. 각도는 33차의 프레임
클립 전 밴드 변으로 재고, 원천 밴드가 프레임 밖으로 나가 획 원본 보존 미확인인 경우는 두 클래스 모두
제외하고 사유 집계. 고각도에서 가운데 획까지 잘린 경우는 일반 2자리 쌍을 억지로 만들지 말고 스트레스만.
34차 임의 crop에 남아 있는 바이어스와 새 데이터의 분포를 전/후로 보고."

분배치 변수 분포·단일 변수 AUC·큐는 qa_pairs_35.py 가 받는다.

계획 우선(메모리 plan-first-corpus-generation): 설계축(보이는 값·프로필·극성·대비·각도층·시드)을 plan.jsonl
로 먼저 굳히고, 렌더는 계획 행 + 행별 파생 rng 의 순수 함수다. 행 단위로 pairs_<split>.jsonl 에 붙이며
--resume 은 끝난 행을 건너뛴다.

합성기 주입구 — 기본 생성값은 바꾸지 않는다:
- 값·프로필: `render_panel(int 값, rng, profile=프로파일 딕셔너리, scene="device")`.
- 대비·극성: `trait=dict(c_deg=…, inverted=…)` — 렌더마다 뽑지 않고 계획 행에서 읽는 기존 인터페이스.
- 카메라 롤(30–45°·≥45° 층만): `synth.CAM_ROLL_MAX`(기본 25)를 렌더 중에만 일시 바꾸고 복원한다 —
  저장소의 `generate_scene_groups(roll_max=…)` 와 같은 방식. 층 판정은 렌더 뒤 **프레임 클립 전 밴드 변**
  각도(33차 동차변환)로 하므로 목표 층에 안 들어간 장면은 재시도한다.

쌍 한 개 = 절단 장면 1(3자리, 끝자리 하나를 잘라 없앰) ↔ 정상 장면 1(같은 보이는 값의 2자리). 원천 장면은
한 쌍에 한 번만 쓴다(재사용 0). 정상 후보는 쌍마다 2장면을 렌더하고 매칭 비용이 가장 작은 쪽을 쓴다.
A(좁은 뷰)는 두 클래스 모두 "남는 두 숫자 + 작은 여백"이다 — 2자리 값은 15개 프로필 전부 우측 정렬이라
좌절단 A(자리 1·2)와 정상 A 가 같은 모양이고, 우절단 A(자리 0·1)는 빈 슬롯 쪽을 A 경계로 잘라낸다.
- main 절단 A: v3 픽셀 경계 계약(좌절단 x0 = sb0[2]+2, 우절단 x1 = sb2[0]−3) + 인접 자리와의 틈 안에서만
  여유. 절단 경로는 고정이고 반대쪽 가장자리·위아래 여백과 세로 중심을 흔든다.
- partial 절단 A: 29차 절단 상자(x0 = sb0[2]−2, x1 = sb2[0]+2) — 끝자리 획 일부가 남는다.
- 정상 A: 두 숫자 가로 범위 + 좌우·위아래 여백(JIT_MARGIN 까지) + 세로 중심 흔들림.

각도가 커지면 인접 슬롯 bbox 가 가로로 겹쳐 수직 절단 경로가 가운데 숫자의 획도 자른다 — 그런 장면은
쌍으로 묶지 않고 실패 사유로 남긴다(스트레스).
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np

import synth_panel as synth
import pilot_two_view_v3_32 as v3
import pilot_two_view_xexp_33 as p33
import verify_path_contract_32 as vpc
from candidate_paths_smoke import crop_loader_path, crop_pixel_range

HERE = Path(__file__).resolve().parent
PROFILE = {p["id"]: p for p in synth.TRAIN_PROFILES}
PIDS = sorted(PROFILE)
SEED_BASE, ATTEMPT_STEP, PLAN_SEED = 20263500000, 1000000, 202635000
OPT_MAIN, OPT_CMP, FY = 0.75, 0.50, 0.25                 # 08:36 판정: 0.75 주 후보·0.50 비교군·y 각 변 0.25
TARGET = dict(train=512, val=128)
ANGLE_CELLS, CONTRAST_CELLS = ("<30", "30-45", ">=45"), ("normal", "lowc")
# 후보 쌍 수(분할 × 각도층 × 대비층) — train 파일럿 뒤 동결. 목표를 넘기는 여유분이다.
QUOTA = {"train": {("<30", "normal"): 1000, ("<30", "lowc"): 280, ("30-45", "normal"): 80, ("30-45", "lowc"): 80,
                   (">=45", "normal"): 80, (">=45", "lowc"): 80},
         "val": {("<30", "normal"): 340, ("<30", "lowc"): 100, ("30-45", "normal"): 24, ("30-45", "lowc"): 24,
                 (">=45", "normal"): 24, (">=45", "lowc"): 24}}
PARTIAL_QUOTA = {"train": {"normal": 72, "lowc": 24}, "val": {"normal": 18, "lowc": 6}}     # <30 셀에서만
ROLL = {"<30": None, "30-45": 90.0, ">=45": 90.0}
MAX_ATTEMPTS = 12                                        # 고각도 셀에서 목표 층에 들어갈 때까지의 최대 렌더 수
LOWC_RANGE, NORMC_RANGE = (0.15, 0.40), (0.40, 1.0)      # 합성기의 저대비/본체 구간 그대로
N_NORMAL_CAND, K_JITTER = 3, 8                        # 쌍마다 받아들일 정상 후보 장면 수, 장면당 A 지터 후보 수
MAX_NORMAL_RENDERS = 40                                # 정상 후보를 거절 샘플링으로 모을 때의 최대 렌더 수
                                                      # (우절단은 정상 밴드가 한 슬롯 오른쪽에 와야 해 받아들임이 드물다 — train 파일럿 2 에서 16→40)
CENTER_TOL = 0.10                                      # 정상 장면의 기준 A 중심이 절단 장면과 허용되는 차이(프레임 비율)
JIT_MARGIN, JIT_SHIFT = 0.15, 0.08
TH = dict(log_w=0.20, log_h=0.20, cx=0.10, cy=0.10)      # A 크기·중심 차이의 상한 — train 파일럿 뒤 동결
AUX_KEYS = ("time", "date", "unit")
SIDES4 = ("left", "top", "right", "bottom")


def ang_stratum(a):
    return "<30" if a < 30 else ("30-45" if a < 45 else ">=45")


def clip_box(box, shape):
    return [max(0, box[0]), max(0, box[1]), min(shape[1], box[2]), min(shape[0], box[3])]


def render_targeted(seed, value, profile_id, c_deg, inverted, roll_max, zoom=None):
    """기본값 파일 변경 없음 — 렌더 중에만 일시 설정하고 복원한다(34차 render_scene 과 같은 장면 조리:
    STROKE_IDS·PROCEDURAL_BG·DISTRACT_LAYER·DISTRACT_FAMILY). value 는 정수(합성기가 value−95 산술을 한다)."""
    old = (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY, synth.CAM_ROLL_MAX)
    try:
        synth.STROKE_IDS = True
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        if roll_max is not None:
            synth.CAM_ROLL_MAX = float(roll_max)
        o = synth.render_panel(int(value), random.Random(seed), profile=PROFILE[profile_id], scene="device",
                               trait=dict(c_deg=float(c_deg), inverted=bool(inverted)),
                               render_options=None if zoom is None else dict(zoom_range=(float(zoom), float(zoom))))
    finally:
        (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY, synth.CAM_ROLL_MAX) = old
    return o


def band_angle(q):
    """프레임 클립 전 밴드 쿼드 윗변의 기울기(도, 0~90)."""
    a = abs(float(np.degrees(np.arctan2(q[1][1] - q[0][1], q[1][0] - q[0][0]))))
    return a if a <= 90 else 180 - a


def prep(o):
    """장면 한 개의 원료 — 슬롯·획·클립 전 밴드 쿼드·각도·프레임 이탈·유리·보조 줄 마스크."""
    gray = np.ascontiguousarray(o["panel"])
    Hm, e1, e2, clipped = p33.panel_to_image(o)
    assert max(e1, e2) < 0.05, ("패널→이미지 동차변환 재현 오차", e1, e2)
    q = cv2.perspectiveTransform(np.asarray(o["quad_panel"], np.float32).reshape(4, 1, 2), Hm).reshape(4, 2)
    H, W = gray.shape
    sc = dict(gray=gray, slots=v3.ordered_slots(o), sp=o["stroke_plane"], quad_unclipped=q, band=v3.quad_aabb(q),
              angle=band_angle(q), exported_clipped=bool(clipped), glass=np.asarray(o["glass_quad"], np.float32),
              out_of_frame=bool((q[:, 0].min() < 0) or (q[:, 1].min() < 0) or (q[:, 0].max() > W - 1) or (q[:, 1].max() > H - 1)),
              gray_sha256=hashlib.sha256(gray.tobytes()).hexdigest(), profile=o["profile"],
              inverted=bool(o["inverted"]), c_deg=float(o["c_deg"]), requested_zoom=float(o["camera_diagnostic"]["requested_zoom"]))
    if sc["slots"] is not None:
        fp = v3.full_px(sc["sp"], sc["slots"])
        sc["fp"] = [fp[s["idx"]] for s in sc["slots"]]
        union = np.zeros(gray.shape, np.uint8)
        masks = []
        for kind, poly in p33.aux_quads(o, Hm):
            m = np.zeros(gray.shape, np.uint8)
            cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
            masks.append((kind, m))
            union |= m
        sc["aux"], sc["aux_union"] = masks, union
    return sc


def contact(clipped_px, box, shape):
    """넓은 상자가 프레임에 닿은 변 — 클립된 변, 또는 클립 없이 가장자리에 붙은 변."""
    H, W = shape
    return [s for s, hit in (("left", clipped_px["left"] > 0 or box[0] <= 0.5), ("top", clipped_px["top"] > 0 or box[1] <= 0.5),
                             ("right", clipped_px["right"] > 0 or box[2] >= W - 0.5), ("bottom", clipped_px["bottom"] > 0 or box[3] >= H - 0.5)) if hit]


def area_frac(poly, rng_px):
    """poly(볼록) ∩ 픽셀 범위 사각형 의 면적 비율."""
    PX0, PY0, PX1, PY1 = rng_px
    rect = np.float32([[PX0, PY0], [PX1, PY0], [PX1, PY1], [PX0, PY1]]).reshape(-1, 1, 2)
    a, _ = cv2.intersectConvexConvex(np.asarray(poly, np.float32).reshape(-1, 1, 2), rect)
    return float(a) / float((PX1 - PX0) * (PY1 - PY0))


def aux_keys(sc, rng_px):
    """픽셀 범위 안에 든 보조 줄 종류 — time/date/unit 세 범주."""
    PX0, PY0, PX1, PY1 = rng_px
    kinds = [k for k, m in sc["aux"] if m[PY0:PY1, PX0:PX1].any()]
    return {key: any(key in k for k in kinds) for key in AUX_KEYS}


def view_candidate(sc, cls, target, keep, box, why=None):
    """A 상자 하나의 후보. 획 조건은 저장 픽셀 범위(crop_pixel_range)로 판정한다.
    절단 뷰는 B75 에 원값 전체 획이 들어와야 한다(33차 strong 조건) — B75 는 A 의 각 변을 0.75배 늘린 상자라
    잘린 숫자가 그 폭을 넘으면 다 담지 못한다. why 는 탈락 사유 카운터(선택)."""
    shape = sc["gray"].shape
    nr = crop_pixel_range(shape, box)
    if nr is None:
        return None
    ns, fp = v3.slot_px_in_range(sc["sp"], sc["slots"], nr), sc["fp"]
    ok = all(ns[i] == fp[i] > 0 for i in keep)
    if cls == "main":
        ok = ok and ns[target] == 0
    elif cls == "partial":
        ok = ok and 0 < ns[target] < fp[target]
    if not ok:
        if why is not None:
            why["a_strokes"] += 1
        return None
    PX0, PY0, PX1, PY1 = nr
    area = float((PX1 - PX0) * (PY1 - PY0))
    c = dict(box=list(box), rng=list(nr), ns=[ns[i] for i in range(len(ns))], fp=list(fp),
             aw=(PX1 - PX0) / shape[1], ah=(PY1 - PY0) / shape[0], cx=(PX0 + PX1) / 2 / shape[1], cy=(PY0 + PY1) / 2 / shape[0],
             area_rel=area / (shape[0] * shape[1]), lcd=area_frac(sc["glass"], nr),
             aux_frac=float(sc["aux_union"][PY0:PY1, PX0:PX1].mean()), aux=aux_keys(sc, nr))
    for name, f in (("b75", OPT_MAIN), ("b50", OPT_CMP)):
        nominal, wide = p33.expand_xy(box, f, FY, shape)
        wr = crop_pixel_range(shape, wide)
        if wr is None:
            return None
        ci = p33.clip_info(nominal, wide, box, shape)
        c[name] = dict(box=list(wide), nominal=list(nominal), rng=list(wr), clip_px=ci["clipped_px"],
                       clip_norm=sum(ci["clipped_px"].values()) / (shape[0] + shape[1]), contact=contact(ci["clipped_px"], wide, shape),
                       lcd=area_frac(sc["glass"], wr), aux_frac=float(sc["aux_union"][wr[1]:wr[3], wr[0]:wr[2]].mean()), aux=aux_keys(sc, wr))
        if name == "b75" and cls != "normal":
            ws75 = v3.slot_px_in_range(sc["sp"], sc["slots"], wr)
            if any(ws75[i] != fp[i] for i in range(len(fp))):
                if why is not None:
                    why["b75_incomplete"] += 1
                return None
    return c


def two_digit_extent(slots, cls, side):
    """A 의 가로 기준 — 남는 두 자리의 범위."""
    if cls == "normal" or side == "right":
        return slots[0]["bbox"][0], slots[1]["bbox"][2]
    return slots[1]["bbox"][0], slots[2]["bbox"][2]


def candidates(sc, cls, side, rng, K=K_JITTER, why=None):
    """장면 하나의 A 지터 후보 K개(획 조건을 만족하는 것만). 매 후보 난수 5개를 소비한다(재현)."""
    slots, shape = sc["slots"], sc["gray"].shape
    if slots is None or len(slots) != (2 if cls == "normal" else 3):
        return []
    if why is None:
        why = Counter()
    target = None if cls == "normal" else (0 if side == "left" else 2)
    keep = [i for i in range(len(slots)) if i != target]
    x_lo, x_hi = two_digit_extent(slots, cls, side)
    w2, h = x_hi - x_lo, sc["band"][3] - sc["band"][1]
    if w2 <= 0 or h <= 0:
        return []
    out = []
    for _ in range(K):
        ml, mr = rng.uniform(0, JIT_MARGIN) * w2, rng.uniform(0, JIT_MARGIN) * w2
        my, dy, slack = rng.uniform(0, JIT_MARGIN) * h, rng.uniform(-JIT_SHIFT, JIT_SHIFT) * h, rng.uniform(0, 1.0)
        y0, y1 = sc["band"][1] - my + dy, sc["band"][3] + my + dy
        if cls == "normal":
            x0, x1 = x_lo - ml, x_hi + mr
        elif side == "left":
            gap = max(0.0, slots[1]["bbox"][0] - slots[0]["bbox"][2]) if cls == "main" else 0.0
            x0, x1 = slots[0]["bbox"][2] + (2.0 if cls == "main" else -2.0) + slack * gap, x_hi + mr
        else:
            gap = max(0.0, slots[1]["bbox"][2] - slots[2]["bbox"][0]) if cls == "main" else 0.0
            x0, x1 = x_lo - ml, slots[2]["bbox"][0] + (-3.0 if cls == "main" else 2.0) - slack * gap
        c = view_candidate(sc, cls, target, keep, clip_box([x0, y0, x1, y1], shape), why)
        if c is not None:
            out.append(c)
    return out


def finalize(sc, c):
    """고른 후보의 텐서(A·B75·B50) SHA 와 넓은 뷰의 슬롯 획 픽셀을 저장 범위로 다시 잰다."""
    gray = sc["gray"]
    assert crop_pixel_range(gray.shape, c["box"]) == tuple(c["rng"])
    c["a_sha"] = p33.tensor_sha(crop_loader_path(gray, c["box"]))
    for name in ("b75", "b50"):
        assert crop_pixel_range(gray.shape, c[name]["box"]) == tuple(c[name]["rng"])
        c[name]["sha"] = p33.tensor_sha(crop_loader_path(gray, c[name]["box"]))
        ws = v3.slot_px_in_range(sc["sp"], sc["slots"], tuple(c[name]["rng"]))
        c[name]["ws"] = [ws[i] for i in range(len(ws))]
    return c


def base_center(sc, cls, side):
    """지터 없는 기준 A(남는 두 숫자의 가로 범위 × 밴드 세로 범위)의 중심 — 프레임 비율."""
    x_lo, x_hi = two_digit_extent(sc["slots"], cls, side)
    shape = sc["gray"].shape
    return ((x_lo + x_hi) / 2 / shape[1], (sc["band"][1] + sc["band"][3]) / 2 / shape[0])


def overlap_px(slots):
    """인접 슬롯 bbox 의 가로 겹침(음수 = 겹침): (자리0|자리1, 자리1|자리2)."""
    return (slots[1]["bbox"][0] - slots[0]["bbox"][2], slots[2]["bbox"][0] - slots[1]["bbox"][2])


def match(cut_c, normals, th):
    """A 크기·중심 상한 안에서 매칭 비용이 가장 작은 (절단 후보, 정상 후보) — 사전 등록 규칙.
    반환 (상한 안 최적|None, 상한과 무관한 최적|None)."""
    best, best_any = None, None
    for ci, c in enumerate(cut_c):
        for j, nsc in enumerate(normals):
            for ni, n in enumerate(nsc["c"]):
                d = dict(log_w=abs(math.log(c["aw"] / n["aw"])), log_h=abs(math.log(c["ah"] / n["ah"])),
                         cx=abs(c["cx"] - n["cx"]), cy=abs(c["cy"] - n["cy"]))
                cost = (d["log_w"] / 0.1 + d["log_h"] / 0.1 + d["cx"] / 0.05 + d["cy"] / 0.05
                        + 1.0 * (c["b75"]["contact"] != n["b75"]["contact"]) + 0.5 * (c["b50"]["contact"] != n["b50"]["contact"])
                        + 0.5 * abs(c["b75"]["clip_norm"] - n["b75"]["clip_norm"]) / 0.05
                        + 0.5 * sum(c["b75"]["aux"][k] != n["b75"]["aux"][k] for k in AUX_KEYS)
                        + 0.2 * abs(c["lcd"] - n["lcd"]) / 0.1)
                key = (round(cost, 9), j, ci, ni)
                hit = dict(key=key, ci=ci, j=j, ni=ni, cost=cost, d=d)
                if best_any is None or key < best_any["key"]:
                    best_any = hit
                if any(d[k] > th[k] for k in TH):
                    continue
                if best is None or key < best["key"]:
                    best = hit
    return best, best_any


def render_cell(row, seed0, value, zoom=None):
    """한 역할(절단/정상 후보)의 장면을 목표 각도층에 들어갈 때까지 렌더한다. 반환 (scene|None, 사용 시드, 시도 기록).
    안쪽 재시도의 시드는 seed0 + a·ATTEMPT_STEP (a < MAX_ATTEMPTS) — 바깥 시도는 그보다 넓은 간격으로 시드를
    줘야 겹치지 않는다(make_pair 의 정상 후보 루프)."""
    roll, tried = ROLL[row["angle_cell"]], []
    n_try = MAX_ATTEMPTS if roll is not None else 1
    for a in range(n_try):
        seed = seed0 + a * ATTEMPT_STEP
        sc = prep(render_targeted(seed, value, row["profile"], row["c_deg"], row["inverted"], roll, zoom))
        sc["seed"] = seed
        tried.append(dict(seed=seed, angle=round(sc["angle"], 2), stratum=ang_stratum(sc["angle"]), out_of_frame=sc["out_of_frame"]))
        if roll is not None and ang_stratum(sc["angle"]) != row["angle_cell"]:
            continue
        return sc, seed, tried
    return None, None, tried


def pub(sc, c, cls, target):
    """JSON 기록 — 상자는 반올림하지 않는다(다시 읽어 같은 픽셀 범위가 나와야 한다)."""
    return dict(seed=sc["seed"], gray_sha256=sc["gray_sha256"], profile=sc["profile"], inverted=sc["inverted"], c_deg=sc["c_deg"],
                angle=round(sc["angle"], 3), exported_clipped=sc["exported_clipped"], out_of_frame=sc["out_of_frame"],
                band=list(map(float, sc["band"])), slots_bbox=[s["bbox"] for s in sc["slots"]], cls=cls,
                target_slot=target, label=("complete" if cls == "normal" else "incomplete"),
                box=c["box"], rng=c["rng"], a_sha=c["a_sha"], ns=c["ns"], fp=c["fp"],
                aw=c["aw"], ah=c["ah"], cx=c["cx"], cy=c["cy"], area_rel=c["area_rel"], lcd=c["lcd"], aux_frac=c["aux_frac"], aux=c["aux"],
                b75=dict(box=c["b75"]["box"], rng=c["b75"]["rng"], sha=c["b75"]["sha"], ws=c["b75"]["ws"], clip_px=c["b75"]["clip_px"],
                         clip_norm=c["b75"]["clip_norm"], contact=c["b75"]["contact"], lcd=c["b75"]["lcd"], aux_frac=c["b75"]["aux_frac"], aux=c["b75"]["aux"]),
                b50=dict(box=c["b50"]["box"], rng=c["b50"]["rng"], sha=c["b50"]["sha"], ws=c["b50"]["ws"], clip_px=c["b50"]["clip_px"],
                         clip_norm=c["b50"]["clip_norm"], contact=c["b50"]["contact"], aux=c["b50"]["aux"]))


def make_pair(row, th):
    """계획 행 하나 → 쌍 기록(성공 또는 실패 사유)."""
    rec = dict(row, status=None, reason=None)
    # 1) 절단 장면
    cut, cut_seed, tried = render_cell(row, row["seed_cut"], row["value_cut"])
    rec["cut_tries"] = tried
    if cut is None:
        rec.update(status="fail", reason="cut_stratum_miss")
        return rec
    if cut["slots"] is None or len(cut["slots"]) != 3:
        rec.update(status="fail", reason="cut_scene_unavailable")
        return rec
    if cut["out_of_frame"]:
        rec.update(status="fail", reason="band_out_of_frame_cut", cut_angle=round(cut["angle"], 3))
        return rec
    ov = overlap_px(cut["slots"])
    need = 0.0 if row["kind"] == "main" else -4.0
    sides = [s for s in ("left", "right") if (ov[0] if s == "left" else ov[1]) >= need]
    if not sides:
        rec.update(status="fail", reason="middle_digit_sliced_both_sides", cut_seed=cut_seed, cut_angle=round(cut["angle"], 3), overlap_px=[round(v, 2) for v in ov])
        return rec
    side = sides[0]
    visible = int(str(row["value_cut"])[1:] if side == "left" else str(row["value_cut"])[:2])
    why_cut = Counter()
    cut_c = candidates(cut, row["kind"], side, random.Random(f"{cut_seed}:{side}:{row['kind']}:jit"), why=why_cut)
    if not cut_c:
        # B75 미완만 남은 경우 = 33차 의 ignore(잘린 숫자가 B75 폭을 넘는다). 그 밖은 A 획 조건 불충족.
        rec.update(status="fail", reason="b75_incomplete" if why_cut["b75_incomplete"] and not why_cut["a_strokes"] else "cut_no_valid_view",
                   cut_seed=cut_seed, side=side, cut_angle=round(cut["angle"], 3), why=dict(why_cut))
        return rec
    # 2) 정상 후보 — 줌은 절단 장면의 요청 줌으로 묶고(렌더 옵션 zoom_range), 위치는 거절 샘플링으로 묶는다:
    #    지터 없는 기준 A 의 중심이 절단 장면과 CENTER_TOL 안에 드는 장면만 후보. N_NORMAL_CAND 장 모이면 멈춘다.
    #    렌더됐지만 받아들여지지 않은 장면은 normal_tries 에 사유와 함께 남는다(사용하지 않은 원천 표).
    c0 = base_center(cut, row["kind"], side)
    normals, norm_tries = [], []
    for a in range(MAX_NORMAL_RENDERS):
        if len(normals) >= N_NORMAL_CAND:
            break
        seed = row["seed_norm"] + a * ATTEMPT_STEP * (MAX_ATTEMPTS + 1)     # 바깥 시도 간격 > 안쪽 재시도 범위 → 시드 겹침 없음
        sc, used, tried = render_cell(row, seed, visible, cut["requested_zoom"])
        for t in tried:
            t["why"] = "stratum_miss"
        if sc is not None:
            assert sc["seed"] == tried[-1]["seed"]          # 돌려받은 장면은 마지막 시도와 같은 시드 (층 재시도가 시드를 바꾼다)
            center = base_center(sc, "normal", None) if sc["slots"] is not None and len(sc["slots"]) == 2 else None
            why = ("out_of_frame" if sc["out_of_frame"] else "slots" if center is None else
                   "center" if abs(center[0] - c0[0]) > CENTER_TOL or abs(center[1] - c0[1]) > CENTER_TOL else None)
            tried[-1].update(why=why, center=None if center is None else [round(v, 4) for v in center], requested_zoom=sc["requested_zoom"])
        norm_tries += tried
        if sc is None or tried[-1]["why"] is not None:
            continue
        cc = candidates(sc, "normal", None, random.Random(f"{seed}:normal:jit"))
        if not cc:
            tried[-1]["why"] = "jitter"
            continue
        normals.append(dict(sc=sc, c=cc, j=len(normals)))
    rec["normal_tries"] = norm_tries
    if not normals:
        rec.update(status="fail", reason="no_normal_candidate", cut_seed=cut_seed, side=side, visible=visible)
        return rec
    # 3) 매칭 — 저장 범위로 재검사하고 텐서 SHA 를 붙인다
    best, best_any = match(cut_c, normals, th)
    if best is None:
        rec.update(status="fail", reason="unmatched_layout", cut_seed=cut_seed, side=side, visible=visible,
                   normal_seeds=[n["sc"]["seed"] for n in normals], n_cut_cand=len(cut_c), n_normal_cand=sum(len(n["c"]) for n in normals),
                   best_any={k: round(v, 5) for k, v in best_any["d"].items()} if best_any else None)
        return rec
    c, n = finalize(cut, cut_c[best["ci"]]), finalize(normals[best["j"]]["sc"], normals[best["j"]]["c"][best["ni"]])
    target = 0 if side == "left" else 2
    # 재검사(저장 픽셀 범위): 절단 쪽 B75 는 원값 전체 획 보존. B50 은 같은 A 에 대해 저장만 한다(온전 요구 없음 — 09:23 판정).
    assert all(c["b75"]["ws"][i] == c["fp"][i] > 0 for i in range(3))
    assert all(n["b75"]["ws"][i] == n["fp"][i] > 0 for i in range(2)) and all(n["b50"]["ws"][i] == n["fp"][i] for i in range(2))   # 정상은 A 가 모든 획이므로 B50·B75 도 온전
    rec.update(status="ok", side=side, visible=visible, target=target,
               cut=pub(cut, c, row["kind"], target), normal=pub(normals[best["j"]]["sc"], n, "normal", None),
               match=dict(cost=round(best["cost"], 6), **{k: round(v, 6) for k, v in best["d"].items()}, normal_cand_index=best["j"],
                          cut_jitter_index=best["ci"], normal_jitter_index=best["ni"]),
               b75_eq_b50=dict(cut=c["b75"]["sha"] == c["b50"]["sha"], normal=n["b75"]["sha"] == n["b50"]["sha"]),
               unused_normal_seeds=[x["sc"]["seed"] for k, x in enumerate(normals) if k != best["j"]],
               zoom=dict(cut=cut["requested_zoom"], normal=normals[best["j"]]["sc"]["requested_zoom"]),
               cell_measured=dict(cut=ang_stratum(cut["angle"]), normal=ang_stratum(normals[best["j"]]["sc"]["angle"]),
                                  lowc=bool(row["c_deg"] < p33.LOWC)))
    return rec


def build_plan():
    """계획 행 전체 — 설계축만 담는다(세부 지터는 행별 파생 rng)."""
    rows, prng, idx = [], random.Random(PLAN_SEED), 0
    for sp in ("train", "val"):
        k = 0
        for kind, quota in (("main", QUOTA[sp]), ("partial", PARTIAL_QUOTA[sp])):
            for cell, n in quota.items():
                ac, cc = cell if kind == "main" else ("<30", cell)
                for i in range(n):
                    v, d = 10 + (k * 7) % 90, 1 + (k * 3) % 5
                    rows.append(dict(pair_id=f"{sp}:{kind}:{ac}:{cc}:{i:04d}", split=sp, kind=kind, angle_cell=ac, contrast_cell=cc,
                                     value_cut=int(d * 100 + v), profile=PIDS[k % len(PIDS)], inverted=bool(k % 2 == 0),
                                     c_deg=round(prng.uniform(*LOWC_RANGE) if cc == "lowc" else prng.uniform(*NORMC_RANGE), 4),
                                     seed_cut=SEED_BASE + idx * 10, seed_norm=SEED_BASE + idx * 10 + 1))
                    idx, k = idx + 1, k + 1
    return rows


def self_test():
    """작은 단위 증명 — 계획 결정성·값 타입·각도층 경계·A 기준·매칭 상한·재시도 시드 겹침 없음."""
    assert build_plan() == build_plan()
    rows = build_plan()
    assert all(isinstance(r["value_cut"], int) and 110 <= r["value_cut"] <= 599 for r in rows)
    assert all(isinstance(r["seed_norm"], int) and r["seed_norm"] == r["seed_cut"] + 1 for r in rows)
    seeds = set()
    for r in rows:                                          # 한 행이 쓸 수 있는 시드 전부(절단 재시도·정상 바깥/안쪽 시도)가 전 계획에서 유일
        for a in range(MAX_ATTEMPTS):
            assert r["seed_cut"] + a * ATTEMPT_STEP not in seeds
            seeds.add(r["seed_cut"] + a * ATTEMPT_STEP)
        for o in range(MAX_NORMAL_RENDERS):
            for a in range(MAX_ATTEMPTS):
                s = r["seed_norm"] + o * ATTEMPT_STEP * (MAX_ATTEMPTS + 1) + a * ATTEMPT_STEP
                assert s not in seeds, (r["pair_id"], o, a)
                seeds.add(s)
    assert len({r["pair_id"] for r in rows}) == len(rows) and len({r["seed_cut"] for r in rows}) == len(rows)
    assert [ang_stratum(a) for a in (0, 29.999, 30, 44.999, 45, 90)] == ["<30", "<30", "30-45", "30-45", ">=45", ">=45"]
    slots = [dict(bbox=[100.0, 200.0, 160.0, 300.0]), dict(bbox=[180.0, 200.0, 240.0, 300.0]), dict(bbox=[260.0, 200.0, 320.0, 300.0])]
    assert two_digit_extent(slots, "main", "left") == (180.0, 320.0) and two_digit_extent(slots, "main", "right") == (100.0, 240.0)
    assert two_digit_extent(slots[:2], "normal", None) == (100.0, 240.0) and overlap_px(slots) == (20.0, 20.0)
    # 매칭 규칙: 상한 안이면 비용 최소 조합, 상한 밖은 탈락
    def cand(**kw):
        c = dict(aw=0.30, ah=0.50, cx=0.50, cy=0.50, lcd=0.80,
                 b75=dict(contact=["left"], clip_norm=0.0, aux=dict(time=False, date=False, unit=True)),
                 b50=dict(contact=[]))
        c.update(kw)
        return c
    same = match([cand()], [dict(c=[cand()])], TH)[0]
    assert same is not None and same["cost"] == 0.0, same                      # 같은 배치는 비용 0
    one = match([cand()], [dict(c=[cand(b50=dict(contact=["top"]))])], TH)[0]
    assert one is not None and abs(one["cost"] - 0.5) < 1e-9, one              # B50 접촉만 다르면 0.5
    wider = match([cand()], [dict(c=[cand(aw=0.30 * math.exp(0.05))])], TH)[0]
    assert wider is not None and abs(wider["cost"] - 0.5) < 1e-9, wider        # 폭 5% 차이는 0.05/0.1 = 0.5
    assert match([cand()], [dict(c=[cand(cx=0.5 + TH["cx"] + 1e-6)])], TH)[0] is None    # 상한 밖은 매칭 안 됨
    return dict(plan_rows=len(rows), by_split=dict(Counter(r["split"] for r in rows)), by_cell=dict(Counter(f"{r['split']}:{r['kind']}:{r['angle_cell']}:{r['contrast_cell']}" for r in rows)))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=("plan", "generate"), required=True)
    ap.add_argument("--split", choices=("train", "val"))
    ap.add_argument("--limit", type=int, default=0, help="앞에서부터 N행만(파일럿)")
    ap.add_argument("--every", type=int, default=1, help="N행마다 1행(파일럿 — 모든 셀을 고르게)")
    ap.add_argument("--start", type=int, default=0, help="앞의 N행을 건너뜀(파일럿 — 특정 셀 구간만)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--heartbeat", type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    t0 = time.perf_counter()
    st = self_test()
    print("self_test", json.dumps(st, ensure_ascii=False), flush=True)
    if args.stage == "plan":
        out.mkdir(parents=True, exist_ok=False)
        rows = build_plan()
        with (out / "plan.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta = dict(scope="35차 목표 생성 계획 — 설계축(보이는 값·프로필·극성·대비·각도층·시드)", seed=PLAN_SEED, count=len(rows),
                    quota={sp: {f"{a}:{c}": n for (a, c), n in q.items()} for sp, q in QUOTA.items()}, partial_quota=PARTIAL_QUOTA,
                    seed_base=SEED_BASE, attempt_step=ATTEMPT_STEP,
                    plan_sha256=hashlib.sha256((out / "plan.jsonl").read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), environment=dict(python=platform.python_version(), opencv=cv2.__version__))
        (out / "plan_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(dict(rows=len(rows), plan_sha256=meta["plan_sha256"]), ensure_ascii=False), flush=True)
        return
    assert args.split
    plan = [json.loads(l) for l in (out / "plan.jsonl").read_text(encoding="utf-8").splitlines()]
    th = json.loads((out / "prereg_35.json").read_text(encoding="utf-8"))["thresholds"] if (out / "prereg_35.json").exists() else dict(TH)
    assert th == TH, ("동결된 문턱과 코드 상수가 다르다", th, TH)
    assert not (args.split == "val" and not (out / "prereg_35.json").exists()), "val 은 prereg_35.json 동결 뒤에만"
    plan = [r for r in plan if r["split"] == args.split][args.start:: args.every]
    if args.limit:
        plan = plan[: args.limit]
    path = out / f"pairs_{args.split}.jsonl"
    done = set()
    if args.resume and path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        good = []
        for l in lines:
            try:
                good.append(json.loads(l))
            except json.JSONDecodeError:
                break
        done = {r["pair_id"] for r in good}
    with path.open("a", encoding="utf-8") as f:
        for n, row in enumerate(plan, 1):
            if row["pair_id"] in done:
                continue
            f.write(json.dumps(vpc.jsonable(make_pair(row, TH)), ensure_ascii=False) + "\n")
            f.flush()
            if args.heartbeat and n % 20 == 0:
                with args.heartbeat.open("a", encoding="utf-8") as h:
                    h.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} 35ch: {args.split} {n}/{len(plan)}\n")
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    summ = dict(split=args.split, rows=len(recs), ok=sum(1 for r in recs if r["status"] == "ok"),
                fail=dict(Counter(r["reason"] for r in recs if r["status"] == "fail")),
                by_cell=dict(Counter(f"{r['kind']}:{r['angle_cell']}:{r['contrast_cell']}" for r in recs if r["status"] == "ok")),
                seconds=round(time.perf_counter() - t0, 1))
    print(json.dumps(summ, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
