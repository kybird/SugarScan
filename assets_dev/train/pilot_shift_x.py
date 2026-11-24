"""숫자 줄 가로 위치 가설의 무학습 파일럿 — 카메라 합성의 가로 이동 레버 (2026-11-24, 19차).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-24 20:41 판정:
"다음 실험은 줌보다 프레임 내부 숫자줄 가로 위치 A/B의 무학습 파일럿을 먼저 … 훈련 seed 풀에서
가로형 중심 왼쪽 32장·세로형 대조 32장 고정, val/독립 시드 금지. opts를 쓰는 현재 카메라 합성/좌표
함수에서 전체 기기와 마스크를 함께 가로로 이동하는 단일 레버를 찾고, 처치가 실제 416 letterbox 에서
+0.08 프레임 폭(약 33px, 위치 가설용 미리 정한 값)을 목표로 하게 한다. A는 기존, B는 좌/우 여백이
허용할 때 가로형에만 +0.08, 세로형은 동일 A/B 처리로 음성 대조 … 목표 이동 때문에 잘린 쌍은 성공으로
세지 말고 분모와 이유를 남긴다. 참조 pixels 정합, 12 익명 쌍과 그리드 증거를 갖춰 handoff. 이번에는
재학습 없이 처치 렌더의 품질/불변성 검증만. 해당 가로 이동이 정상적 샘플로 구현 불가하면 기존 합성
생성단의 가설과 코드 제약을 proof와 함께 올리고 임의 우회하지 않는다."

레버(2026-11-24 확인): 기존 render_options 허용 키 여섯 개(zoom_range·allow_clip_shot·min_band_frac·
pose_scale·shared_numeric_layout·isolated_optics)에는 가로 이동이 없다. 화면 안 가로 위치 _off_fx 는
_zoom_mat(비포즈 경로)에만 들어가고, 포즈 경로 _mats 는 캔버스 중심 기준이라 쓰지 않는다. 그래서
synth_panel.render_panel 의 옵션 shift_x_frac(기본 꺼짐)을 더했다 — 최종 카메라 행렬에 정수 가로
이동(긴 변의 비율)을 합성한다. 이 스크립트는 그것이 다른 경로를 바꾸지 않는지(무간섭)와 기존 레버가
포즈 장면에 불활성인지(프로브)를 잰 뒤 파일럿을 돌린다. 학습은 하지 않는다.

하는 일:
probe      학습 seed 64장: CAM_OFFCENTER 0.75(현행) 과 0.0 으로 각각 렌더 — 픽셀이 같으면 _off_fx 가 그
           장면에 쓰이지 않은 것이다.
identity   풀 1,865 시드를 옵션 없이 다시 그려 풀 파일의 원본 회색·416 입력과 전부 대조(무간섭).
census     가로형 후보 전부(학습 분할, 숫자 줄 중심 x ≤ 0.40)의 A 렌더에서 기기 여백을 본다 — 오른쪽
           여백이 이동 폭보다 작은 장면은 +0.08 을 줄 수 없다(보충 측정, 파일럿 분모와 별개).
pilot      학습 분할에서 가로형 32장 + 세로형 32장을 고정 규칙으로 고른다.
           가로형: A = 현행, B = shift_x_frac 0.08. 세로형(음성 대조): B = shift_x_frac 0.0 — A 와
           같아야 한다. 짝마다 프레임 크기·이동량·유리/숫자 줄의 프레임 안 여부·활성 획 보존·상대 기하·
           참조 픽셀 정합(원본·416 입력)·방해물(같은 캔버스가 함께 움직였는지)·배경·노출 변화를 기록한다.
lowc       저대비(c_deg < 0.40) 가로형 장면 보충 8개 — 같은 시드를 두 번 본다. (1) 현행 조리법: LOWC_GRAIN 은
           꺼져 있다(풀 조리법이 그렇다 — identity 1,865/1,865). (2) LOWC_GRAIN 을 켠 프로브: 센서 잡음은 프레임
           좌표라 기기와 함께 움직이지 않는다(코드 제약) — σ√2 로 나눈 z 로 본다. 파일럿 32쌍 분모와 별개다.
grid       12 익명 쌍(가로형 처치 6·가로형 잘림 3·세로형 대조 3)의 그림 — [A | B | B 를 되돌린 뒤 A 차이].

사용(assets_dev/train, melotts):
  python -B -u pilot_shift_x.py --pool _diag/scale_pool_20261123 --out _diag/pilot_shift_x_<날짜>
"""
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import shutil

import cv2
import numpy as np

import synth_panel as sp
import train_band

HERE = Path(__file__).resolve().parent
IN_SIZE = 416
SHIFT = 0.08                                   # 위치 가설용 미리 정한 값(Codex 2026-11-24 20:41) — 실촬 중앙값이 아니다
WIDE_PROFILES = ("onetouch_ultramini", "wide_unknown")
N_PROBE, N_PER_ARM, N_LOWC, GRID_SEED = 64, 32, 8, 20261207
GRID = dict(treated=6, not_ok=3, control=3)
_SPY = dict(calls=0, canvas_sha256=None)
_DRAW_DISTRACTORS = sp.draw_distractors


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _spy_draw_distractors(W, H, drng, family):
    """render_panel 의 draw_distractors 호출을 지나가 보기만 한다 — 호출 수와 마지막으로 그린 캔버스의 해시.
    워프 뒤 방해물이 거의 안 보이면 render_panel 이 다시 그린다(synth_panel 재출출 루프). A 와 B 의
    호출 수·마지막 캔버스 해시가 같아야 '같은 방해물이 함께 움직였'다고 할 수 있다. 난수는 건드리지 않는다."""
    out = _DRAW_DISTRACTORS(W, H, drng, family)
    _SPY["calls"] += 1
    _SPY["canvas_sha256"] = hashlib.sha256(np.ascontiguousarray(out[0]).tobytes()).hexdigest()
    return out


def render_seed(seed, options=None, lowc_grain=None):
    """certify_glyph_masks.render_cert 와 같은 렌더(STROKE_IDS·기기 장면)에 render_options 만 더한다.
    옵션은 난수를 쓰지 않으므로 같은 시드의 랜수 흐름은 그대로다. lowc_grain 은 코드 제약 프로브에서만
    켠다(현 W 풀 조리법은 꺼져 있다 — 아래 identity 1,865/1,865 이 그 증거다)."""
    sp.STROKE_IDS = True
    old = sp.PROCEDURAL_BG, sp.DISTRACT_LAYER, sp.DISTRACT_FAMILY, sp.LOWC_GRAIN
    try:
        sp.PROCEDURAL_BG, sp.DISTRACT_LAYER = True, True
        sp.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(sp.DISTRACTOR_FAMILIES)
        if lowc_grain is not None:
            sp.LOWC_GRAIN = bool(lowc_grain)
        on = bool(sp.LOWC_GRAIN)
        rng = random.Random(seed)
        _SPY.update(calls=0, canvas_sha256=None)
        out = dict(sp.render_panel(sp.sample_value(rng), rng, scene="device", render_options=options))
    finally:
        sp.PROCEDURAL_BG, sp.DISTRACT_LAYER, sp.DISTRACT_FAMILY, sp.LOWC_GRAIN = old
        sp.STROKE_IDS = False
    out["distractor_spy"] = dict(calls=_SPY["calls"], canvas_sha256=_SPY["canvas_sha256"])
    out["lowc_grain_on"] = on
    return out


def centre(q):
    q = np.asarray(q, np.float64)
    return float(q[:, 0].mean()), float(q[:, 1].mean())


def area(q):
    q = np.asarray(q, np.float64)
    return float(abs(np.dot(q[:, 0], np.roll(q[:, 1], -1)) - np.dot(q[:, 1], np.roll(q[:, 0], -1))) / 2)


def box_corners(box, dx=0.0):
    return np.array([[box[0] + dx, box[1]], [box[2] + dx, box[1]], [box[2] + dx, box[3]], [box[0] + dx, box[3]]], np.float64)


def inside(q, W, H):
    q = np.asarray(q, np.float64)
    return bool(q[:, 0].min() >= 0 and q[:, 0].max() <= W - 1 and q[:, 1].min() >= 0 and q[:, 1].max() <= H - 1)


def lb_box(box, r, W, H):
    """원본 캔버스 상자 → letterbox 416 상자(train_band.letterbox 의 정방향 매핑)."""
    nh, nw = int(round(H * r)), int(round(W * r))
    dy, dx = (IN_SIZE - nh) // 2, (IN_SIZE - nw) // 2
    return [box[0] * r + dx, box[1] * r + dy, box[2] * r + dx, box[3] * r + dy]


def _init():
    cv2.setNumThreads(1)
    sp.draw_distractors = _spy_draw_distractors


def probe_one(seed):
    cv2.setNumThreads(1)
    sp.draw_distractors = _spy_draw_distractors
    old = sp.CAM_OFFCENTER
    try:
        sp.CAM_OFFCENTER = 0.75
        a = render_seed(seed)
        sp.CAM_OFFCENTER = 0.0
        b = render_seed(seed)
    finally:
        sp.CAM_OFFCENTER = old
    pa, pb = np.asarray(a["panel"]), np.asarray(b["panel"])
    same = bool(pa.shape == pb.shape and pa.tobytes() == pb.tobytes())
    return dict(seed=seed, same=same, diff_px=(0 if same else int((pa != pb).sum())), W=int(a["W"]), H=int(a["H"]),
                profile=a["profile"], zoom=round(float(a["camera_diagnostic"]["requested_zoom"]), 4), c_deg=round(float(a["c_deg"]), 4))


def identity_one(args):
    i, seed, g_ref, f_ref = args
    cv2.setNumThreads(1)
    o = render_seed(seed)
    gray = np.ascontiguousarray(o["panel"])
    lb, _r, _dx, _dy = train_band.letterbox(gray, IN_SIZE)
    return dict(i=i, seed=seed, gray_same=bool(gray.shape == g_ref.shape and gray.tobytes() == np.ascontiguousarray(g_ref).tobytes()),
                frame_same=bool(lb.tobytes() == np.ascontiguousarray(f_ref).tobytes()))


def margin_one(seed):
    """A(현행) 한 장면의 기기 여백. 오른쪽 여백이 이동 폭보다 작으면 +SHIFT 은 몸통을 프레임 밖으로 민다."""
    cv2.setNumThreads(1)
    o = render_seed(seed)
    ca = np.asarray(o["cover"], np.uint8) > 0
    W, H = int(o["W"]), int(o["H"])
    cols, rows = np.where(ca.any(axis=0))[0], np.where(ca.any(axis=1))[0]
    dx = int(round(SHIFT * max(W, H)))
    r = min(IN_SIZE / H, IN_SIZE / W)
    nh, nw = int(round(H * r)), int(round(W * r))
    da = o["digit_box"]
    return dict(seed=seed, profile=o["profile"], W=W, H=H, left=float(cols.min()), right=float(W - 1 - cols.max()),
                top=float(rows.min()), bottom=float(H - 1 - rows.max()), c_deg=round(float(o["c_deg"]), 4),
                zoom=round(float(o["camera_diagnostic"]["requested_zoom"]), 4),
                letterbox_digit_cx=round(((da[0] + da[2]) / 2 * r + (IN_SIZE - nw) // 2) / IN_SIZE, 4),
                shift_px=dx, margin_allows=bool(W - 1 - cols.max() >= dx))


def draw(lb, o, r, pad_x, pad_y):
    im = cv2.cvtColor(lb, cv2.COLOR_GRAY2BGR)
    gq = (np.asarray(o["glass_quad"], np.float64) * r + np.float64([pad_x, pad_y])).astype(np.int32)
    cv2.polylines(im, [gq], True, (0, 200, 0), 1)                 # 유리 = 초록
    d = lb_box(o["digit_box"], r, int(o["W"]), int(o["H"]))
    cv2.rectangle(im, (int(round(d[0])), int(round(d[1]))), (int(round(d[2])), int(round(d[3]))), (0, 0, 255), 1)   # 숫자 줄 = 빨강
    cv2.line(im, (IN_SIZE // 2, 0), (IN_SIZE // 2, IN_SIZE - 1), (170, 170, 170), 1)          # 화면 중심
    return im


def pair_one(args):
    seed, treat, bdir, anon, group, lowc_grain = args
    cv2.setNumThreads(1)
    opt = {"shift_x_frac": SHIFT if treat else 0.0}
    a, b = render_seed(seed, lowc_grain=lowc_grain), render_seed(seed, opt, lowc_grain=lowc_grain)
    W, H = int(a["W"]), int(a["H"])
    dx = int(b["camera_diagnostic"]["shift_x_px"])
    assert dx == (int(round(SHIFT * max(W, H))) if treat else 0), (seed, dx)
    ca, cb = np.asarray(a["cover"], np.uint8), np.asarray(b["cover"], np.uint8)
    ga, gb = np.asarray(a["panel"]), np.asarray(b["panel"])
    r = min(IN_SIZE / H, IN_SIZE / W)
    nh, nw = int(round(H * r)), int(round(W * r))
    pad_x, pad_y = (IN_SIZE - nw) // 2, (IN_SIZE - nh) // 2
    da, db = a["digit_box"], b["digit_box"]
    gq_a, gq_b = np.asarray(a["glass_quad"], np.float64), np.asarray(b["glass_quad"], np.float64)
    sa, sb = np.asarray(a["stroke_plane"]), np.asarray(b["stroke_plane"])
    ids = lambda s: sorted(int(v) for v in np.unique(s) if v)
    reg_same = [e["ids"] for e in a["stroke_registry"]] == [e["ids"] for e in b["stroke_registry"]]
    rec = dict(anon=anon, seed=seed, treat=treat, group=group, profile=a["profile"], c_deg=round(float(a["c_deg"]), 4), lowc_grain_on=a["lowc_grain_on"], W=W, H=H,
               frame_same=bool((W, H) == (int(b["W"]), int(b["H"]))),
               shift_x_px_native=dx, shift_x_px_letterbox=round(dx * r, 2), letterbox_r=round(r, 5),
               recipe_same=bool(a["c_deg"] == b["c_deg"] and a["camera_diagnostic"]["requested_zoom"] == b["camera_diagnostic"]["requested_zoom"]
                                and a["rects"] == b["rects"] and reg_same and a["label"] == b["label"] and a["inverted"] == b["inverted"]),
               distractor_calls_a=int(a["distractor_spy"]["calls"]), distractor_calls_b=int(b["distractor_spy"]["calls"]),
               distractor_canvas_same=bool(a["distractor_spy"]["canvas_sha256"] == b["distractor_spy"]["canvas_sha256"]),
               digit_centre_dx_native=round((db[0] + db[2]) / 2 - (da[0] + da[2]) / 2, 2),
               glass_centre_dx_native=round(centre(gq_b)[0] - centre(gq_a)[0], 2), glass_centre_dy_native=round(centre(gq_b)[1] - centre(gq_a)[1], 3),
               glass_area_ratio=(round(area(gq_b) / area(gq_a), 5) if area(gq_a) else None),
               letterbox_digit_cx_a=round(((da[0] + da[2]) / 2 * r + pad_x) / IN_SIZE, 4),
               letterbox_digit_cx_b=round(((db[0] + db[2]) / 2 * r + pad_x) / IN_SIZE, 4),
               glass_inside_a=inside(gq_a, W, H), glass_inside_b=inside(gq_b, W, H),
               glass_overflow_px_b=float(max(0.0, -gq_b[:, 0].min()) + max(0.0, gq_b[:, 0].max() - (W - 1))),
               digit_box_unclipped_inside_b=inside(box_corners(da, dx), W, H) if dx else inside(box_corners(da), W, H),
               digit_right_overflow_px_b=float(max(0.0, da[2] + dx - (W - 1))),
               stroke_px_a=int((sa > 0).sum()), stroke_px_b=int((sb > 0).sum()), stroke_ids_a=ids(sa), stroke_ids_b=ids(sb))
    rec["stroke_kept"] = (round(rec["stroke_px_b"] / rec["stroke_px_a"], 4) if rec["stroke_px_a"] else None)
    rec["stroke_ids_same"] = rec["stroke_ids_a"] == rec["stroke_ids_b"]
    la, _, _, _ = train_band.letterbox(np.ascontiguousarray(ga), IN_SIZE)
    lb, _, _, _ = train_band.letterbox(np.ascontiguousarray(gb), IN_SIZE)
    if dx and W > dx:
        # 참조 픽셀 정합 — B[x+dx] 가 A[x] 와 같은가(기기 내부, 경계와 프레임 위아래에서 2px 안쪽).
        # 저대비 장면의 센서 잡음(synth_panel LOWC_GRAIN, σ = 5 + (0.40 − c_deg)·38)은 프레임 좌표로
        # 생성돼 기기와 함께 움직이지 않는다 — 잡음 장면은 차이를 σ√2 로 나눠 본다.
        grain = bool(a["lowc_grain_on"] and a["c_deg"] < 0.40)
        sigma = 5.0 + (0.40 - a["c_deg"]) * 38.0
        core_full = cv2.erode((ca > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        core = core_full[:, :W - dx]
        core[:2, :] = False
        core[-2:, :] = False
        fdiff = np.abs(gb[:, dx:].astype(np.int16) - ga[:, :W - dx].astype(np.int16))
        diff = fdiff[core]
        full = (ca > 0)[:, :W - dx]
        ring = full & ~core                                   # 기기 가장자리 2px 고리 — 반투명 커버리지에 제자리 배경이 섞이는 띠
        rec.update(device_full_px=int(full.sum()), device_border_ring_max_abs_diff=(int(fdiff[ring].max()) if ring.any() else None),
                   device_border_ring_share_gt1=(round(float((fdiff[ring] > 1).mean()), 4) if ring.any() else None),
                   glyph_plane_check_a=round(float(a["glyph_plane_check"]), 4), glyph_plane_check_b=round(float(b["glyph_plane_check"]), 4))
        rec.update(grain=grain, grain_sigma=(round(sigma, 2) if grain else None), device_core_px=int(core.sum()),
                   device_core_max_abs_diff=(int(diff.max()) if diff.size else None),
                   device_core_mean_abs_diff=(round(float(diff.mean()), 4) if diff.size else None),
                   device_core_share_diff_gt1=(round(float((diff > 1).mean()), 5) if diff.size else None),
                   device_core_z_max=(round(float(diff.max() / (sigma * 2 ** 0.5)), 2) if grain and diff.size else None),
                   device_core_share_z_gt4=(round(float((diff > 4 * sigma * 2 ** 0.5).mean()), 6) if grain and diff.size else None))
        # 자가검사 점수를 유리 사각형 그대로(옮기지 않고) 계산하면 얼마인지 — 코드 제약 ③ 의 증거. 옮긴 것은 기록값과
        # 같아야 한다. 잡음 장면은 기록값이 잡음을 더하기 **전** 이미지에서 나므로(synth_panel gpc_stage) 최종 이미지로
        # 다시 계산해도 비교할 수 없다 — 잡음 장면은 재지 않는다.
        _gr = [float(v) for v in b["glass_rect_panel"]]
        if not grain:
            rec["glyph_plane_check_b_unshifted_rect"] = round(float(sp.glyph_plane_score(np.asarray(b["panel"]), np.asarray(b["quad"]), np.asarray(b["glyph_warped"]), tuple(_gr))), 4)
            assert round(float(sp.glyph_plane_score(np.asarray(b["panel"]), np.asarray(b["quad"]), np.asarray(b["glyph_warped"]),
                                                    (_gr[0] + dx, _gr[1], _gr[2] + dx, _gr[3]))), 4) == rec["glyph_plane_check_b"], anon
        if not grain and diff.size and int(diff.max()) > 0:    # 완전 일치가 아닌 짝은 어디서 달랐는지 좌표(A 프레임)를 남긴다
            ys_d, xs_d = np.where(core & (fdiff > 0))
            rec["device_core_diff_n"] = int(len(xs_d))
            rec["device_core_diff_pixels"] = [dict(x=int(x), y=int(y), a=int(ga[y, x]), b=int(gb[y, x + dx]), d=int(fdiff[y, x]))
                                              for y, x in zip(ys_d[:8], xs_d[:8])]
            # 같은 기기 픽셀을 두 번 더 밀어(C = 2dx) 그린 것과 B 를 맞춰 본다 — B 와 C 가 같고 A 만 다르면 차이는
            # 이동 때문이 아니라 A 프레임의 그 자리(테두리) 때문이다.
            c = render_seed(seed, {"shift_x_frac": 2 * dx / max(W, H)}, lowc_grain=lowc_grain)
            gc = np.asarray(c["panel"])
            assert int(c["camera_diagnostic"]["shift_x_px"]) == 2 * dx
            rec["device_core_diff_third_render"] = dict(
                shift_px=2 * dx, diff_n=int(len(xs_d)),
                b_equals_c_all=bool(all(int(gc[y, x + 2 * dx]) == int(gb[y, x + dx]) for y, x in zip(ys_d, xs_d))),
                all_on_frame_edge=bool(all(x in (0, W - 1) for x in xs_d)))
        # 모델 입력(416 letterbox)에서의 처치 — 원본 이동은 416 에서 33.43px 이라 위상이 0.43px 바뀐다. 정수 33px 로
        # 맞춘 뒤 남는 차이는 그 위상 차이다(기기 내부). 원본 해상도의 완전 일치와 따로 적는다.
        s4 = int(round(dx * r))
        c4 = np.zeros((IN_SIZE, IN_SIZE), bool)
        c4[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(core_full.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        m4 = c4[:, :IN_SIZE - s4]
        d4 = np.abs(lb[:, s4:].astype(np.int16) - la[:, :IN_SIZE - s4].astype(np.int16))[m4]
        rec.update(input416_shift_px=round(dx * r, 2), input416_shift_px_rounded=s4, input416_core_px=int(m4.sum()),
                   input416_core_mean_abs_diff=(round(float(d4.mean()), 3) if d4.size else None),
                   input416_core_max_abs_diff=(int(d4.max()) if d4.size else None))
        # 배경: 워프 뒤 깔리는 절차 배경은 프레임 좌표 그대로다. 방해물 층(neg_frame − 순수 배경)은 기기와
        # 같은 행렬로 워프돼 함께 움직인다 — 같은 좌표에서 neg_frame 이 다른 픽셀이 그 자리다.
        both_bg = (ca == 0) & (cb == 0)
        nf_a = np.asarray(a["neg_frame"]) if a.get("neg_frame") is not None else None
        nf_b = np.asarray(b["neg_frame"]) if b.get("neg_frame") is not None else None
        if nf_a is not None and nf_b is not None:
            moved = np.abs(nf_b.astype(np.int16) - nf_a.astype(np.int16)) > 1
            rec.update(distractor_moved_px=int(moved.sum()), distractor_moved_share=round(float(moved.mean()), 4))
            pure = both_bg & ~moved
        else:
            pure = both_bg
        dsame = np.abs(gb.astype(np.int16) - ga.astype(np.int16))[pure]
        exposed = (ca > 0) & (cb == 0)                               # A 에서 기기였는데 B 에서 배경이 드러난 자리(기기 왼쪽)
        covered = (ca == 0) & (cb > 0)                               # 배경 → 기기: 기기 오른쪽에서 기기가 덮은 띠
        rec.update(background_px=int(both_bg.sum()), pure_background_px=int(pure.sum()),
                   pure_background_max_abs_diff=(int(dsame.max()) if dsame.size else None),
                   device_area_a=int((ca > 0).sum()), device_area_b=int((cb > 0).sum()),
                   device_area_lost_px=int(max(0, int((ca > 0).sum()) - int((cb > 0).sum()))),       # 프레임 밖으로 밀린 기기 픽셀
                   device_body_entered_px=int(max(0, int((cb > 0).sum()) - int((ca > 0).sum()))),    # 프레임 밖 몸통이 새로 들어온 픽셀
                   device_covered_px=int(covered.sum()), exposed_px=int(exposed.sum()),
                   margin_allows_shift=bool(W - 1 - np.where(ca.any(axis=0))[0].max() >= dx),
                   device_right_margin_a=float(W - 1 - np.where(ca.any(axis=0))[0].max()), device_left_margin_a=float(np.where(ca.any(axis=0))[0].min()),
                   exposed_mean_a=(round(float(ga[exposed].mean()), 2) if exposed.any() else None),
                   exposed_mean_b=(round(float(gb[exposed].mean()), 2) if exposed.any() else None),
                   background_mean_a=(round(float(ga[both_bg].mean()), 2) if both_bg.any() else None),
                   background_mean_b=(round(float(gb[both_bg].mean()), 2) if both_bg.any() else None))
    if not treat:
        rec["pixel_identical"] = bool(np.array_equal(ga, gb) and np.array_equal(ca, cb) and np.array_equal(sa, sb)
                                      and np.array_equal(np.asarray(a["quad"]), np.asarray(b["quad"])) and np.array_equal(gq_a, gq_b)
                                      and a["digit_box"] == b["digit_box"] and a["glyph_plane_check"] == b["glyph_plane_check"])
    ia, ib = draw(la, a, r, pad_x, pad_y), draw(lb, b, r, pad_x, pad_y)
    # 3열 — 기기 영역을 **원본 해상도**에서 같은 기기 상대 좌표로 잘라 비교한다: B 의 창을 dx 만큼 옮긴다.
    # 정수 이동이라 기기가 함께 움직였으면 기기 안은 차이 0, 그 주변(제자리인 절차 배경·방해물)만 다르다.
    if treat:
        ys_, xs_ = np.where(ca > 0)
        x0, x1 = int(xs_.min()), int(xs_.max()) + 1
        y0, y1 = max(0, int(ys_.min()) - 24), min(H, int(ys_.max()) + 24)
        xl = max(0, x0 - 24)                                   # 왼쪽 끝을 먼저 잘라 두 창에 같은 값을 쓴다 — B 쪽에서 따로 자르면(dx 를 더한
        wa = ga[y0:y1, xl:x1]                                  # 뒤 0 으로 클램프) 기기가 왼쪽 테두리에 닿은 장면은 두 창이 어긋나 기기 안이 밝게 보인다
        wb = gb[y0:y1, xl + dx:min(W, x1 + dx)]
        n_ = min(wa.shape[1], wb.shape[1])
        dnat = cv2.absdiff(wa[:, :n_], wb[:, :n_])
        dmax = int(dnat.max())
        cw = core[y0:y1, xl:xl + n_]                           # 그림과 기록이 같은 픽셀을 보고 있는지 — 3열 안의 기기 내부 최댓값
        rec["grid_panel_core_max"] = (int(dnat[cw].max()) if cw.any() else None)
        assert rec["grid_panel_core_max"] == rec.get("device_core_max_abs_diff"), (anon, rec["grid_panel_core_max"], rec.get("device_core_max_abs_diff"))
    else:
        dnat = cv2.absdiff(ga, gb)
        dmax = int(dnat.max())
    sc_ = min(IN_SIZE / dnat.shape[0], IN_SIZE / dnat.shape[1])
    dsz = (max(1, int(round(dnat.shape[1] * sc_))), max(1, int(round(dnat.shape[0] * sc_))))
    dsmall = cv2.resize(dnat, dsz, interpolation=cv2.INTER_AREA)
    idiff = np.zeros((IN_SIZE, IN_SIZE, 3), np.uint8)
    idiff[(IN_SIZE - dsz[1]) // 2:(IN_SIZE - dsz[1]) // 2 + dsz[1], (IN_SIZE - dsz[0]) // 2:(IN_SIZE - dsz[0]) // 2 + dsz[0]] =         cv2.applyColorMap(cv2.convertScaleAbs(dsmall, alpha=8), cv2.COLORMAP_INFERNO)
    rec["native_crop_diff_max"] = dmax
    rec["native_crop_diff_share_gt1"] = round(float((dnat > 1).mean()), 5)
    tiles = []
    for im, txt in ((ia, f"{anon} A"), (ib, f"{anon} B (+{SHIFT} = {dx}px)" if treat else f"{anon} B (0.0)"),
                    (idiff, (f"native device window, x8 | max {dmax} | inside device max {rec.get('device_core_max_abs_diff')}" if treat
                              else f"native full frame, x8, max {dmax}"))):
        t = cv2.copyMakeBorder(im, 18, 0, 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        cv2.putText(t, txt, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    sep = np.full((IN_SIZE + 18, 4, 3), 90, np.uint8)
    row = np.hstack([tiles[0], sep, tiles[1], sep, tiles[2]])
    if not cv2.imwrite(str(Path(bdir) / f"{anon}.png"), row):
        raise RuntimeError(f"imwrite failed: {anon}")
    return rec


def q(vals, ps=(5, 50, 95)):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    return dict(n=int(len(v)), **{f"p{p}": round(float(np.percentile(v, p)), 3) for p in ps}) if len(v) else dict(n=0)


def outcome(r):
    if not r["treat"]:
        return "control_identical" if r["pixel_identical"] else "CONTROL_DIFFERS"
    if not r["glass_inside_b"]:
        return "clipped_glass"
    if not r["digit_box_unclipped_inside_b"] or not r["stroke_ids_same"] or (r["stroke_kept"] or 0) < 0.999:
        return "clipped_digits"
    if r.get("device_area_lost_px", 0) > 0:                       # 몸체라도 프레임 밖으로 밀렸으면 whole-device 는 아니다
        return "body_clipped"
    if not r.get("device_core_px"):
        return "no_device_core"
    if r["grain"]:
        if (r.get("device_core_share_z_gt4") or 0) > 1e-4:
            return "pixel_mismatch"
    elif r["device_core_max_abs_diff"] > 2:
        return "pixel_mismatch"
    return "treated_ok"


def arm_summary(T):
    """처치 팔(또는 보충 팔) 하나의 요약. T 는 처치 짝의 기록."""
    ok = [r for r in T if r["outcome"] == "treated_ok"]
    ng = [r for r in T if not r.get("grain")]
    return dict(
        n=len(T), outcomes=dict(Counter(r["outcome"] for r in T)), outcomes_nongrain=dict(Counter(r["outcome"] for r in ng)),
        letterbox_digit_cx_a=q([r["letterbox_digit_cx_a"] for r in T]), letterbox_digit_cx_b=q([r["letterbox_digit_cx_b"] for r in T]),
        letterbox_digit_cx_b_treated_ok=q([r["letterbox_digit_cx_b"] for r in ok]),
        shift_x_px_letterbox=q([r["shift_x_px_letterbox"] for r in T]),
        glass_centre_dx_native=q([r["glass_centre_dx_native"] for r in T]), digit_centre_dx_native=q([r["digit_centre_dx_native"] for r in T]),
        glass_area_ratio=q([r["glass_area_ratio"] for r in T], (5, 50, 95)), recipe_same=f"{sum(r['recipe_same'] for r in T)}/{len(T)}",
        stroke_ids_same=f"{sum(r['stroke_ids_same'] for r in T)}/{len(T)}", stroke_kept=q([r["stroke_kept"] for r in T]),
        grain_scenes=f"{sum(r.get('grain', False) for r in T)}/{len(T)}",
        device_core_exact=f"{sum(1 for r in T if r.get('device_core_max_abs_diff') == 0)}/{len(T)}",
        device_core_max_abs_diff_nongrain=q([r.get("device_core_max_abs_diff") for r in ng], (50, 95, 100)),
        device_border_ring_max_abs_diff=q([r.get("device_border_ring_max_abs_diff") for r in T], (50, 95, 100)),
        device_border_ring_share_gt1=q([r.get("device_border_ring_share_gt1") for r in T]),
        glyph_plane_check_a=q([r.get("glyph_plane_check_a") for r in T], (5, 50, 95)),
        glyph_plane_check_b=q([r.get("glyph_plane_check_b") for r in T], (5, 50, 95)),
        glyph_plane_check_b_unshifted_rect=q([r.get("glyph_plane_check_b_unshifted_rect") for r in T], (5, 50, 95)),
        device_core_share_diff_gt1_nongrain=q([r.get("device_core_share_diff_gt1") for r in ng]),
        device_core_z_max_grain=q([r.get("device_core_z_max") for r in T if r.get("grain")], (50, 95, 100)),
        device_core_share_z_gt4_grain=q([r.get("device_core_share_z_gt4") for r in T if r.get("grain")]),
        input416_shift_px=q([r.get("input416_shift_px") for r in T]),
        input416_core_mean_abs_diff=q([r.get("input416_core_mean_abs_diff") for r in T], (5, 50, 95, 100)),
        input416_core_max_abs_diff=q([r.get("input416_core_max_abs_diff") for r in T], (5, 50, 95, 100)),
        pure_background_max_abs_diff=q([r.get("pure_background_max_abs_diff") for r in T], (50, 95, 100)),
        native_crop_diff_max=q([r.get("native_crop_diff_max") for r in T], (50, 95, 100)),
        device_right_margin_a=q([r.get("device_right_margin_a") for r in T]), device_left_margin_a=q([r.get("device_left_margin_a") for r in T]),
        margin_allows_dx=f"{sum(1 for r in T if r.get('margin_allows_shift'))}/{len(T)}",
        distractor_moved_share=q([r.get("distractor_moved_share") for r in T]),
        distractor_canvas_same=f"{sum(1 for r in T if r.get('distractor_canvas_same'))}/{len(T)}",
        exposed_px=q([r.get("exposed_px") for r in T]), device_area_lost_px=q([r.get("device_area_lost_px") for r in T]),
        device_covered_px=q([r.get("device_covered_px") for r in T]), device_body_entered_px=q([r.get("device_body_entered_px") for r in T]),
        exposed_mean_a=q([r.get("exposed_mean_a") for r in T]), exposed_mean_b=q([r.get("exposed_mean_b") for r in T]),
        background_mean_a=q([r.get("background_mean_a") for r in T]), background_mean_b=q([r.get("background_mean_b") for r in T]),
        not_ok=[dict(anon=r["anon"], outcome=r["outcome"], glass_overflow_px_b=r["glass_overflow_px_b"], digit_right_overflow_px_b=r["digit_right_overflow_px_b"],
                     stroke_kept=r["stroke_kept"], device_area_lost_px=r.get("device_area_lost_px"),
                     device_area_lost_share=(round(r["device_area_lost_px"] / r["device_area_a"], 4) if r.get("device_area_a") else None),
                     device_right_margin_a=r.get("device_right_margin_a"), device_left_margin_a=r.get("device_left_margin_a"),
                     letterbox_digit_cx_b=r["letterbox_digit_cx_b"]) for r in T if r["outcome"] != "treated_ok"])


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-identity", action="store_true", help="검사용: 1,865장 무간섭 대조를 건너뛴다")
    ap.add_argument("--skip-census", action="store_true", help="검사용: 가로형 후보 전체 여백 조사를 건너뛴다")
    ap.add_argument("--per-arm", type=int, default=N_PER_ARM, help="검사용: 팔당 장면 수(보고는 기본값 32)")
    ap.add_argument("--probe", type=int, default=N_PROBE, help="검사용: 프로브 장면 수(보고는 기본값 64)")
    ap.add_argument("--lowc-n", type=int, default=N_LOWC, help="검사용: 저대비 보충 장면 수(보고는 기본값 8)")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pool_dir = args.pool.resolve()
    pool = json.loads((pool_dir / "pool.json").read_text(encoding="utf-8"))["rows"]
    nproc = max(1, min(12, (mp.cpu_count() or 2) - 4))
    res = dict(scope="숫자 줄 가로 위치 가설 무학습 파일럿 — 카메라 합성 가로 이동 레버", shift=SHIFT,
               lever=dict(option="shift_x_frac", default=0.0, where="synth_panel.render_panel — 최종 카메라 행렬(Mk)에 정수 가로 이동 합성",
                          existing_allow_list_before=["zoom_range", "allow_clip_shot", "min_band_frac", "pose_scale", "shared_numeric_layout", "isolated_optics"],
                          off_fx_note="_off_fx(CAM_OFFCENTER)는 _zoom_mat(비포즈 경로)에만 들어간다. 포즈 경로 _mats 는 중심 기준이라 쓰지 않는다."))
    train = [p for p in pool if p["split"] == "train"]
    val = {p["seed"] for p in pool if p["split"] == "val"}
    assert len(train) + len(val) == len(pool), (len(train), len(val), len(pool))

    def evenly(cands, k):
        return [cands[int(i)] for i in np.linspace(0, len(cands) - 1, k).round().astype(int)] if k else []
    wide_c = sorted((p for p in train if p["profile"] in WIDE_PROFILES
                     and (p["gt_box_letterbox"][0] + p["gt_box_letterbox"][2]) / 2 / IN_SIZE <= 0.40), key=lambda p: p["seed"])
    port_c = sorted((p for p in train if p["profile"] not in WIDE_PROFILES), key=lambda p: p["seed"])
    lowc_c = [p for p in wide_c if float(p["c_deg"]) < 0.40]
    wide, port, lowc = evenly(wide_c, args.per_arm), evenly(port_c, args.per_arm), evenly(lowc_c, args.lowc_n)
    assert not ({p["seed"] for p in wide + port + lowc} & val), "val 시드가 섞였다"
    res["selection"] = dict(train_rows=len(train), val_rows=len(val), wide_candidates=len(wide_c), portrait_candidates=len(port_c),
                            lowc_candidates=len(lowc_c), wide_n=len(wide), portrait_n=len(port), lowc_n=len(lowc), per_arm=args.per_arm,
                            probe_n=args.probe, identity_skipped=bool(args.skip_identity), census_skipped=bool(args.skip_census),
                            rule="학습 분할에서 조건을 만족하는 행을 seed 오름차순으로 늘어놓고 앞뒤를 포함해 균등 간격으로 고른다. "
                                 "가로형 = 가로 프로파일이면서 숫자 줄 중심 x ≤ 0.40, 세로형 = 가로 프로파일 제외 전체, "
                                 "저대비 보충 = 가로형 중 c_deg < 0.40. 보충은 같은 장면을 두 번 본다: 현행 조리법(LOWC_GRAIN 꺼짐)과 "
                                 "LOWC_GRAIN 을 켠 프로브(센서 잡음은 프레임 좌표라 기기와 함께 움직이지 않는다는 코드 제약의 증거용).")
    with mp.Pool(nproc, initializer=_init) as wk:
        probe = wk.map(probe_one, evenly(sorted(p["seed"] for p in train), args.probe), chunksize=2)
    res["probe_offcenter"] = dict(n=len(probe), pixel_identical=sum(r["same"] for r in probe), differs=[r for r in probe if not r["same"]][:8],
                                  note="CAM_OFFCENTER 0.75(현행)과 0.0 으로 렌더했을 때 픽셀이 같으면 _off_fx 가 그 장면에 쓰이지 않았다는 뜻이다(포즈 경로).")
    print("probe", json.dumps(res["probe_offcenter"])[:600], flush=True)
    if not args.skip_identity:
        grays, frames = np.load(pool_dir / "pool_grays.npz"), np.load(pool_dir / "pool_inputs.npz")["frames_u8"]
        with mp.Pool(nproc, initializer=_init) as wk:
            ident = wk.map(identity_one, [(p["i"], p["seed"], grays[f"g{p['i']:04d}"], frames[p["i"]]) for p in pool], chunksize=8)
        res["identity_without_option"] = dict(scenes=len(ident), gray_same_as_pool=sum(r["gray_same"] for r in ident),
                                              frame_same_as_pool=sum(r["frame_same"] for r in ident),
                                              mismatches=[r for r in ident if not (r["gray_same"] and r["frame_same"])][:8])
        print("identity", json.dumps(res["identity_without_option"])[:300], flush=True)
    if not args.skip_census:
        with mp.Pool(nproc, initializer=_init) as wk:
            mc = wk.map(margin_one, [p["seed"] for p in wide_c], chunksize=8)
        res["margin_census"] = dict(
            n=len(mc), shift_px=sorted({m["shift_px"] for m in mc}),
            right_margin=q([m["right"] for m in mc], (5, 25, 50, 75, 95)), left_margin=q([m["left"] for m in mc], (5, 25, 50, 75, 95)),
            allows_shift=f"{sum(m['margin_allows'] for m in mc)}/{len(mc)}",
            allows_shift_by_profile={k: f"{sum(m['margin_allows'] for m in mc if m['profile'] == k)}/{sum(1 for m in mc if m['profile'] == k)}"
                                     for k in WIDE_PROFILES},
            touches_right_edge=sum(1 for m in mc if m["right"] < 1), touches_left_edge=sum(1 for m in mc if m["left"] < 1),
            note="가로형 후보 전부의 A(현행) 렌더에서 본 기기 여백. 오른쪽 여백 < 이동 폭(72px) 이면 +0.08 이 몸통을 자른다.",
            rows=sorted(mc, key=lambda m: m["seed"]))
        cs = res["margin_census"]
        print("census", {k: cs[k] for k in ("n", "right_margin", "allows_shift", "allows_shift_by_profile", "touches_right_edge")}, flush=True)
    bdir = out / "_tmp_rows"
    bdir.mkdir()
    jobs = [(p["seed"], True, str(bdir), None, "wide", None) for p in wide] + \
           [(p["seed"], False, str(bdir), None, "portrait", None) for p in port] + \
           [(p["seed"], True, str(bdir), f"l{n:02d}", "lowc", None) for n, p in enumerate(lowc, 1)] + \
           [(p["seed"], True, str(bdir), f"q{n:02d}", "lowc_grain_on", True) for n, p in enumerate(lowc, 1)]
    order = list(range(len(wide) + len(port)))
    random.Random(GRID_SEED).shuffle(order)
    anon = {j: f"p{n:02d}" for n, j in enumerate(order, 1)}
    jobs = [(s, t, d, anon[j] if a is None else a, g, lg) for j, (s, t, d, a, g, lg) in enumerate(jobs)]
    with mp.Pool(nproc, initializer=_init) as wk:
        recs = wk.map(pair_one, jobs, chunksize=1)
    for r in recs:
        r["outcome"] = outcome(r)
    recs.sort(key=lambda r: r["anon"])
    treated = [r for r in recs if r["group"] == "wide"]
    ctrl = [r for r in recs if r["group"] == "portrait"]
    lrec = [r for r in recs if r["group"] == "lowc"]
    qrec = [r for r in recs if r["group"] == "lowc_grain_on"]
    res["pilot"] = dict(wide=arm_summary(treated),
                        portrait_control=dict(n=len(ctrl), pixel_identical=f"{sum(r['pixel_identical'] for r in ctrl)}/{len(ctrl)}",
                                              recipe_same=f"{sum(r['recipe_same'] for r in ctrl)}/{len(ctrl)}", letterbox_digit_cx_a=q([r["letterbox_digit_cx_a"] for r in ctrl])))
    res["lowc_supplement"] = arm_summary(lrec) if lrec else dict(n=0)
    res["grain_constraint_probe"] = arm_summary(qrec) if qrec else dict(n=0)
    res["grain_constraint_probe"]["note"] = ("같은 저대비 장면에 LOWC_GRAIN 을 켜고 A·B 를 그렸다. 잡음은 프레임 좌표로 생성되므로 기기가 옮겨도 "
                                             "제자리에 남는다 — 기기 내부 차이는 σ√2 의 가우시안이어야 하고 z>4 비율로 본다. 현 W 풀 조리법에는 없는 설정이다.")
    res["pairs"] = recs
    qdir = out / "grid"
    qdir.mkdir()
    pick = [r for r in treated if r["outcome"] == "treated_ok"][:GRID["treated"]] + [r for r in treated if r["outcome"] != "treated_ok"][:GRID["not_ok"]] + ctrl[:GRID["control"]]
    public, sealed = [], []

    def emit(r, dir_, grp, pub, seal):
        im = cv2.imread(str(bdir / f"{r['anon']}.png"))
        if not cv2.imwrite(str(dir_ / f"{r['anon']}.png"), im):
            raise RuntimeError("imwrite failed")
        pub.append(dict(anon_id=r["anon"], png=f"{r['anon']}.png", sha256=sha_file(dir_ / f"{r['anon']}.png"), group=grp))
        seal.append(dict(anon=r["anon"], seed=r["seed"], profile=r["profile"], outcome=r["outcome"], c_deg=r["c_deg"], lowc_grain_on=r["lowc_grain_on"]))
        return im
    rows_img = []
    for r in pick:
        grp = "portrait_control" if not r["treat"] else ("wide_treated_ok" if r["outcome"] == "treated_ok" else "wide_not_ok")
        rows_img.append(np.vstack([emit(r, qdir, grp, public, sealed), np.full((6, IN_SIZE * 3 + 8, 3), 30, np.uint8)]))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    grid = np.vstack(rows_img)
    cv2.imwrite(str(out / "grid_pairs.png"), cv2.resize(grid, (1800, int(round(grid.shape[0] * 1800 / grid.shape[1]))), interpolation=cv2.INTER_AREA))
    pub2, seal2 = [], []
    gdir = out / "grid_supplement_lowc"
    gdir.mkdir()
    for r in lrec + qrec:
        emit(r, gdir, r["group"], pub2, seal2)
    if lrec or qrec:
        (gdir / "manifest_public.json").write_text(json.dumps(dict(rows=pub2), ensure_ascii=False, indent=2), encoding="utf-8")
        (gdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=seal2), ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(bdir)
    res["grid"] = dict(pairs=len(public), groups=dict(Counter(p["group"] for p in public)), grid_sha256=sha_file(out / "grid_pairs.png"),
                       public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                       supplement_pairs=len(pub2),
                       supplement_public_sha256=(sha_file(gdir / "manifest_public.json") if (lrec or qrec) else None),
                       supplement_sealed_sha256=(sha_file(gdir / "manifest_sealed.json") if (lrec or qrec) else None),
                       legend="한 줄 = 한 쌍. [A 416 입력 | B 416 입력 | 원본 해상도에서 기기 창을 같은 기기 상대 좌표로 잘라 비교한 차이(×8)]. 초록 = 유리 쿼드, 빨강 = 숫자 줄 상자, 회색 세로선 = 화면 중심. 처치(가로 +0.08 = 원본 72px = 416 에서 33.4px)는 가로형과 저대비 보충에만 있다. 3열에서 기기 안이 검정이면 기기가 그대로 옮겨진 것이고, 밝은 곳은 제자리에 남은 배경·함께 움직인 방해물의 자리다.")
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), synth_panel_sha256=sha_file(HERE / "synth_panel.py"),
                                pool_json_sha256=sha_file(pool_dir / "pool.json"), pool_grays_sha256=sha_file(pool_dir / "pool_grays.npz"),
                                pool_inputs_sha256=sha_file(pool_dir / "pool_inputs.npz"), train_band_sha256=sha_file(HERE / "train_band.py"))
    (out / "pilot_shift_x.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("pilot", json.dumps(res["pilot"], ensure_ascii=False, default=str)[:5200], flush=True)
    print("lowc", json.dumps(res["lowc_supplement"], ensure_ascii=False, default=str)[:900], flush=True)
    print("grain_probe", json.dumps(res["grain_constraint_probe"], ensure_ascii=False, default=str)[:900], flush=True)
    print(json.dumps(dict(sha256=sha_file(out / "pilot_shift_x.json"), grid=res["grid"]["pairs"], groups=res["grid"]["groups"])), flush=True)


if __name__ == "__main__":
    main()
