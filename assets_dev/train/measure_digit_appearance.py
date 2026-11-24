"""숫자 줄 외관을 실촬과 합성에 같은 자로 잰다 — 18차 B·C (2026-11-24, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-24 17:19 판정:
"(가) 무학습 숫자 외관 비교를 먼저 실행 … measure_glyph_axes의 ink_mask/axes_from_ink 재사용 전 극성/표시 좌표,
대상 숫자 획과 보조자 제외, magic threshold에 대한 양·음성 대조 QA. 합성은 활성 획 mask 참조로 측정 검출의
실패율 검산. 실촬은 IoU나 모델 점수로 사례를 고르지 말고 코드 입력·출력·장면별 실제 분모·실패/불명 분모를
포함. 2개 코퍼스와 기기별 n, 원래 416 입력에서의 가독 픽셀/크기와 정렬 후 모양(굵기/길이·획 간격·기울기·
극성/대비)을 서로 구분. 사람이 보기 애매한 표본의 익명 원본/측정 마스크 묶음을 Codex 검수용으로 남겨라."

하는 일(사례 선정에 IoU·모델 점수·모델 예측은 쓰지 않는다 — 사람 밴드 쿼드와 값 라벨만 쓴다):
qa        양성·음성 대조. 기존 자 measure_glyph_axes.ink_mask/axes_from_ink 를 import 해 쓴다(그 main 은
          2026-09-24 보고서를 덮어쓰므로 부르지 않는다).
synthetic 학습 풀 1,865 시드를 다시 그려 원본 해상도(o["panel"])와 416 입력(letterbox) 두 척도로 잰다.
          활성 획(stroke_registry·stroke_plane)으로 잉크 검출·문턱의 오류를 검산한다.
real      사람 밴드가 있는 Datumo 346 + DC238 207 을 EXIF 표시 프레임에서 같은 절차로 잰다(두 척도).

한 장면의 절차(measure):
  1. 사람 밴드 쿼드/숫자 줄 쿼드를 원근 변환으로 축 정렬(긴 변이 가로). 축척은 1(그 척도의 원래 px).
  2. 숫자 줄의 행 = 경사도 구조(3×3 블러 뒤 |Sobel x|+|Sobel y| 가 첨두의 20% 이상)의 행 투영에서 가장 큰 띠.
     극성과 무관하고 숫자 줄과 보조 줄 사이 빈 행에는 엣지가 없어 줄이 나뉜다(행 a..b).
     밴드 중앙 60% 열에서 먼저 Otsu 극성을 가른 뒤, **그 극성의** 가는 구조(top-hat, 커널 반지름 = 밴드 높이의
     15%)에서 세로 연속 길이가 행 높이 30% 이상인 열들 = 세로 획 씨앗. 모든 숫자에 오른쪽 세로 획이 있고
     보조 글자(높이 ~17%)는 못 미친다. 씨앗을 인접 간격 1.2h 이하로 묶어 가장 큰 묶음 ± 여백 = 숫자 영역(열 X0..X1).
     top-hat 은 위치를 찾는 데만 쓴다.
  3. 잉크 = 숫자 영역을 평탄화(배경 = 창이 행 높이 60% 인 중간값 필터, 신호 = 원본 − 배경)한 뒤 |신호| 를
     Otsu 로 가른 쪽. 조명 기울기·반사는 배경으로 빠지고 넓은 이물 영역은 신호가 0 에 가깝다. 극성은
     신호의 부호(음수 = 어두운 잉크), 대비는 잉크와 그 바로 바깥 고리의 원본 밝기차. 문턱을 올려 감도를 적는다.
  4. 숫자 줄 단위 축(슬롯 없음) — 획 굵기 px(잉크 거리변환 p90×2)·숫자 높이 px·숫자 줄 폭·잉크 비율·대비·
     극성, 그리고 기존 자 axes_from_ink(ink_mask(숫자 영역)).
  5. 숫자 1 은 앞자리·끝자리일 때만 잰다 — 숫자 줄 행 안에서 세로 연속 잉크가 행 높이의 30% 이상인 열들의
     맨 앞(앞자리)·맨 뒤(끝자리) 구간. 두 획 사이 틈 px·기울기(기존 자).
     가운데 1 은 재지 않고 one_not_measured 로 센다.
  6. 합성만: 같은 변환으로 숫자별 활성 획 면을 보내 오염률·누락률·참값 축(획 굵기·높이·1 의 틈)을 낸다.

세그 간격 축은 숫자 '1' 의 두 획 사이 틈만 잰다 — 다른 숫자는 옆 획이 모든 행을 채워 정의상 0이다.

사용(assets_dev/train, melotts):
  python -B -u measure_digit_appearance.py all --pool _diag/scale_pool_20261123 --run _diag/w_real_score_20261124 --out _diag/digit_appearance_<날짜>
  python -B -u measure_digit_appearance.py qa --out _diag/digit_appearance_qa_<날짜>
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from PIL import Image, ImageOps

from measure_glyph_axes import ink_mask, axes_from_ink          # noqa: F401  (기존 자 — main 은 부르지 않는다)
import measure_synth_aux_rows as msa
import train_band

HERE = Path(__file__).resolve().parent
FREEZE = HERE / "_diag" / "real_photo_groups_freeze_20261122_v2" / "groups_freeze.json"
BAND = HERE / "band_boxes.jsonl"
DC_LABELS = HERE / "dc238_labels.jsonl"
IN_SIZE, BUDGET = 416, 4000
DT_P, GAP_LO, GAP_HI = 90.0, 0.02, 0.05     # axes_from_ink 의 상수(획 p90·띠/틈 판정 2%/5%)
HAT_R_FRAC, HAT_TAU = 0.15, 0.35            # top-hat 커널 반지름(밴드 높이 비율)·구조 문턱(경사도·반응 p99.5 비율)
OTSU_SHIFTS = (0.1, 0.2)                    # Otsu 문턱 감도 — 문턱과 잉크 p99.5 사이의 비율
WIDTH_BINS = (0, 60, 90, 120, 10 ** 9)
SYNTH_MIN_W = 62.735                        # 17차 합성 풀 숫자 줄 폭 최솟값(letterbox px)
WIDE_PROFILES = ("onetouch_ultramini", "wide_unknown")   # 17차 measure_synth_aux_rows.by_profile.wide 와 같다
DISPLAY_CONTROL_N = 60                      # 표시 좌표 음성 대조: EXIF 미적용 프레임으로 같은 절차를 돌려 볼 장면 수
BUNDLE_FLAGGED, BUNDLE_CLEAN, BUNDLE_SEED = 48, 12, 20261206
FAIL = ("no_ink", "ink_high", "small(<8px)")   # 측정 실패로만 보는 깃발 — 잉크를 못 찾음·잉크가 영역의 45% 이상·숫자 높이 8px 미만
INFO = ("extra_ink", "near_border", "region_fallback", "ruler_none", "one_not_measured", "no_one", "low_contrast")
LOW_CONTRAST = 0.15                         # |대비| 가 이보다 작으면 low_contrast — 사진의 속성이지 측정 실패가 아니다
BG_WINDOW_FRAC = 0.60                        # 평탄화 배경 창(중간값) 한 변 = 숫자 줄 행 높이의 비율
STRICT = dict(ink_frac=(0.10, 0.40), digit_h_over_rect=(0.55, 1.0))   # 엄격 집합: 깃발 없음 + 잉크 비율·숫자 높이·종횡비가 자릿수에 어울림
TRUTH_FAIL = ("purity<0.9", "core_miss>0.1", "stroke_err>25%", "height_err>15%", "region_miss>5%")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path, bom=False):
    raw = Path(path).read_bytes()
    return [json.loads(l) for l in (raw.decode("utf-8-sig") if bom else raw.decode("utf-8")).splitlines() if l.strip()]


def q(vals, ps=(5, 25, 50, 75, 95)):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    return dict(n=int(len(v)), **{f"p{p}": round(float(np.percentile(v, p)), 3) for p in ps}) if len(v) else dict(n=0)


# ── 자 ───────────────────────────────────────────────────────────────────────
def order_quad(quad):
    """네 점을 이웃 순서로 놓고 긴 변이 p0→p1 이 되게 한다(정렬 뒤 긴 변이 가로). 180° 는 정하지 않는다 —
    굵기·간격은 대칭이고 기울기는 절댓값만 쓴다."""
    p = np.asarray(quad, np.float64)
    ang = np.arctan2(p[:, 1] - p[:, 1].mean(), p[:, 0] - p[:, 0].mean())
    p = p[np.argsort(ang)]
    e = [np.linalg.norm(p[(i + 1) % 4] - p[i]) for i in range(4)]
    if e[1] > e[0]:
        p = np.roll(p, -1, axis=0)
    return p


def rectify(img, quad, interp=cv2.INTER_LINEAR):
    p = order_quad(quad)
    w = (np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[3])) / 2
    h = (np.linalg.norm(p[3] - p[0]) + np.linalg.norm(p[2] - p[1])) / 2
    W, H = max(8, int(round(w)) + 1), max(8, int(round(h)) + 1)   # 모서리 좌표는 픽셀 중심 — 폭 = x1−x0+1
    M = cv2.getPerspectiveTransform(p.astype(np.float32), np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]]))
    return cv2.warpPerspective(img, M, (W, H), flags=interp, borderMode=cv2.BORDER_REPLICATE), M, (W, H)


def edge_structure(rect):
    """경사도 구조(3×3 블러 뒤 |Sobel x|+|Sobel y| 가 첨두의 20% 이상) — 숫자 줄의 **행**을 찾는 데만 쓴다.
    극성과 무관하고, 숫자 줄과 보조 줄 사이의 빈 행에는 엣지가 없어 줄이 나뉜다. 넓은 배경 영역은 가장자리 한 줄만 낸다.
    반응이 없으면 (None, 첨두)."""
    g = cv2.GaussianBlur(rect, (3, 3), 0)
    mag = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    hi = float(np.percentile(mag, 99.5))
    if hi < 8.0:
        return None, hi
    return cv2.morphologyEx((mag > HAT_TAU * hi).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)), hi


def longest_vertical_run(mask):
    best = np.zeros(mask.shape[1], np.int32)
    cur = np.zeros(mask.shape[1], np.int32)
    for row in mask:
        cur = (cur + 1) * row
        best = np.maximum(best, cur)
    return best


def hat_mask(rect, pol):
    """한 극성의 가는 구조(top-hat, 커널 반지름 = 밴드 높이의 15%) — 세로 획 씨앗을 찾는 데만 쓴다.
    반지름이 12px 을 넘으면 축소 그림(반지름 12px)에서 계산해 키운다 — 씨앗의 열 위치만 필요하고, 원본 해상도에서
    지름 수백 px 인 타원 커널을 그대로 쓰면 장면당 수십 초 걸린다."""
    h, w = rect.shape
    r = max(3, int(round(HAT_R_FRAC * h)))
    f = max(1.0, r / 12.0)
    src = rect if f <= 1.0 else cv2.resize(rect, (max(8, int(round(w / f))), max(8, int(round(h / f)))), interpolation=cv2.INTER_AREA)
    rr = max(3, int(round(r / f)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))
    resp = cv2.morphologyEx(src.astype(np.float32), cv2.MORPH_TOPHAT if pol == "light" else cv2.MORPH_BLACKHAT, k)
    hi = float(np.percentile(resp, 99.5))
    if hi < 8.0:
        return None
    m = cv2.morphologyEx((resp > HAT_TAU * hi).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m if f <= 1.0 else cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)


def row_bands(ink):
    """행 투영의 잉크 띠들 [(시작, 끝)] (첨두의 2% 이상)."""
    proj = ink.sum(axis=1).astype(np.float32)
    on = proj > GAP_LO * max(1.0, float(proj.max()))
    bands, start = [], None
    for y, v in enumerate(on):
        if v and start is None:
            start = y
        if not v and start is not None:
            bands.append((start, y))
            start = None
    if start is not None:
        bands.append((start, len(on)))
    return bands


def longest_run(on):
    best, start = (0, 0), None
    for x, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = x
        if not v and start is not None:
            if x - start > best[1] - best[0]:
                best = (start, x)
            start = None
    return best


def stroke_seeds(mask, a, b):
    """세로 획 씨앗 — 행 a..b 안에서 세로 연속 길이가 행 높이의 30% 이상인 열들의 구간 [(s, e)].
    모든 숫자는 오른쪽 세로 획(1·3·7 은 오른쪽만)을 가지고, 보조 글자(높이 ~17%)는 이 기준에 못 미친다."""
    vr = longest_vertical_run(mask[a:b])
    xs = np.where(vr >= 0.30 * (b - a))[0]
    if len(xs) == 0:
        return []
    out, s0, e0 = [], int(xs[0]), int(xs[0])
    for x in xs[1:]:
        if x - e0 > max(1, 0.08 * (b - a)):
            out.append((s0, e0 + 1))
            s0 = int(x)
        e0 = int(x)
    out.append((s0, e0 + 1))
    return out


def main_group(cl, h):
    """씨앗 구간들을 인접 간격 1.2h 이하로 묶고, 구간 수가 가장 많고 가장 넓은 묶음을 돌린다.
    숫자 줄에서 이웃 숫자의 세로 획 사이는 셀 간격(~0.7h) 안이고, 멀리 떨어진 외곽선·다른 글 줄은 그 밖이다."""
    groups, cur = [], [cl[0]]
    for c in cl[1:]:
        if c[0] - cur[-1][1] <= 1.2 * h:
            cur.append(c)
        else:
            groups.append(cur)
            cur = [c]
    groups.append(cur)
    return max(groups, key=lambda g: (len(g), g[-1][1] - g[0][0]))


def region_ink(region, shift=0.0):
    """숫자 영역 안의 잉크. 먼저 숫자보다 훨씬 큰 창(σ = 높이의 35%)으로 배경을 추정해 빼서(평탄화) LCD 위
    조명 기울기·반사를 없앤다 — 남는 |신호| 는 획뿐이다(넓은 배경 영역은 0 에 가깝다). 그 |신호| 를 Otsu 로
    두 클래스로 가르고 큰 쪽이 잉크. 극성은 잉크 위 신호의 부호로 정한다(음수 = 어두운 잉크).
    shift 는 문턱과 잉크 99.5 백분위 사이의 비율만큼 문턱을 올린다(감도). 잉크가 30 픽셀 미만이면 (None, 0)."""
    return ink_from_flat(flatten(region), shift)


def flatten(rows_img):
    """평탄화 신호 = 원본 − 배경. 입력은 숫자 줄 **행 전체 폭**(rows_img = rect[a:b, :]) — 숫자 영역만 잘라
    추정하면 가장자리 획이 배경을 오염시킨다. 배경 = 창(한 변 = 행 높이의 60%)인 중간값 필터에 반사 패딩:
    창 안 잉크이 절반 미만이면 배경을 그대로 돌려주고 조명 기울기도 따라간다. 가우시안 블러는 획이 두꺼울 때
    획이 배경에 섞여 획 사이 배경까지 잉크로 분류했고, 중간값도 패딩 없이는 복제 경계 때문에 가장자리 획을
    삼켰다. 창이 31px 을 넘으면 축소 그림(창 31px)에서 계산해 키운다."""
    h, w = rows_img.shape
    k_full = max(3.0, BG_WINDOW_FRAC * h)
    f = max(1.0, k_full / 31.0)
    small = rows_img if f <= 1.0 else cv2.resize(rows_img, (max(8, int(round(w / f))), max(8, int(round(h / f)))), interpolation=cv2.INTER_AREA)
    k = max(3, int(round(k_full / f)) | 1)
    pad = k // 2
    padded = cv2.copyMakeBorder(small, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    bg_s = cv2.medianBlur(padded, k)[pad:pad + small.shape[0], pad:pad + small.shape[1]]
    bg = bg_s if f <= 1.0 else cv2.resize(bg_s, (w, h), interpolation=cv2.INTER_LINEAR)
    return rows_img.astype(np.float32) - bg


def ink_from_flat(d, shift=0.0):
    """평탄화 신호 d 에서 잉크: |d| 를 Otsu 로 가른 큰 쪽. 극성은 잉크 위 신호의 부호(음수 = 어두운 잉크)."""
    mag = np.clip(np.abs(d), 0, 255).astype(np.uint8)
    if float(np.percentile(mag, 99.5)) < 8.0:
        return None, 0.0
    t, _ = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if t < 4.0:                                                 # 두 값뿐인 영상 등에서 Otsu 가 0 에 가깝게 나오면 중점
        t = 0.5 * float(np.percentile(mag, 99.5))
    ink = mag > t
    if shift and int(ink.sum()):
        t = t + shift * (float(np.percentile(mag[ink], 99.5)) - t)
        ink = mag > t
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return (ink if int(ink.sum()) >= 30 else None), float(t)


def blank_walk(cols, x, step, limit, peak):
    """비어 있지 않은 열 x 에서 step 방향으로 빈 열(첨두의 3% 미만)을 만나거나 limit 열을 지나면 멈춘다."""
    y = x
    for _ in range(limit):
        n = y + step
        if n < 0 or n >= len(cols) or cols[n] <= 0.03 * peak:
            break
        y = n
    return y


def gap_px(bink):
    """두 획 사이 틈 — 행 투영 내부에서 첨두의 5% 미만인 가장 긴 빈 행 run (axes_from_ink 와 같은 규칙)."""
    proj = bink.sum(axis=1).astype(np.float32)
    peak = max(1.0, float(proj.max()))
    inside = np.where(proj > GAP_LO * peak)[0]
    run = best = 0
    for y in range(int(inside.min()), int(inside.max()) + 1):
        run = run + 1 if proj[y] < GAP_HI * peak else 0
        best = max(best, run)
    return int(best)


def stroke_px_of(mask):
    """획 굵기 px = 잉크 거리변환 p90 × 2 — axes_from_ink 의 수학을 높이 정규화 없이."""
    if int(mask.sum()) < 30:
        return None
    bp = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(bp, cv2.DIST_L2, 5)[1:-1, 1:-1]
    r = dist[dist > 0]
    return round(2.0 * float(np.percentile(r, DT_P)), 2)


def local_contrast(gray, ink, stroke_px):
    """잉크와 그 바로 바깥 고리(획 두께의 0.25~1.0배)의 밝기차. 양수면 잉크가 어둡다."""
    k0 = 2 * max(1, int(round(0.25 * stroke_px))) + 1
    k1 = 2 * max(2, int(round(1.0 * stroke_px))) + 1
    near = cv2.dilate(ink, np.ones((k0, k0), np.uint8)) > 0
    far = cv2.dilate(ink, np.ones((k1, k1), np.uint8)) > 0
    ring = far & ~near
    if ring.sum() < 10 or ink.sum() < 10:
        return dict(contrast=None, ink_darker=None)
    i_, b_ = float(gray[ink > 0].mean()), float(gray[ring].mean())
    return dict(contrast=round((b_ - i_) / max(1e-6, b_ + i_), 4), ink_darker=bool(b_ > i_))


def locate_rows(rect):
    """숫자 줄의 행 (a, b) — 경사도 구조의 행 투영에서 가장 큰 띠. 없으면 None."""
    st, hi = edge_structure(rect)
    if st is None:
        return None
    bands = row_bands(st)
    if not bands:
        return None
    a, b = max(bands, key=lambda t: t[1] - t[0])
    return dict(a=a, b=b, st=st, hi=hi, bands=len(bands))


def one_run(ink, h, pos):
    """숫자 1 의 슬롯 — 숫자 줄 행 안에서 세로 연속 잉크가 행 높이의 30% 이상인 열들의 맨 앞(앞자리 1)·
    맨 뒤(끝자리 1) 연속 구간. 보조 글자는 그만큼 세로로 길지 않아 걸리지 않는다."""
    vr = longest_vertical_run(ink)
    on = vr >= 0.30 * h
    idx = np.where(on)[0]
    if len(idx) == 0:
        return None
    if pos == "leading":
        s = int(idx[0])
        e = s + 1
        while e < len(on) and on[e]:
            e += 1
    else:
        e = int(idx[-1]) + 1
        s = e - 1
        while s > 0 and on[s - 1]:
            s -= 1
    return s, e


def measure(frame, quad, chars, plane=None):
    rect, M, (W, H) = rectify(frame, quad)
    out = dict(rect_w=W, rect_h=H, flags=[], info=[], n_digits=len(chars), row=None, one=None, one_pos=None)
    loc = locate_rows(rect)
    if loc is None:
        out["flags"].append("no_ink")
        return out
    a, b, st = loc["a"], loc["b"], loc["st"]
    Wc0, Wc1 = int(0.2 * W), max(int(0.2 * W) + 4, int(0.8 * W))      # 먼저 밴드 중앙 60% 열로 극성을 가른다
    d_rows = flatten(rect[a:b, :])                                   # 배경은 숫자 줄 행 전체 폭에서
    pre, _t = ink_from_flat(d_rows[:, Wc0:Wc1])
    if pre is None:
        out["flags"].append("no_ink")
        return out
    psp = stroke_px_of(pre)
    plc = local_contrast(rect[a:b, Wc0:Wc1], pre, psp) if psp else dict(ink_darker=None)
    pol = None if plc["ink_darker"] is None else ("dark" if plc["ink_darker"] else "light")
    hm = hat_mask(rect, pol) if pol else None
    seeds = stroke_seeds(hm, a, b) if hm is not None else []
    if seeds:
        grp = main_group(seeds, b - a)
        pad_l = (0.45 if chars[0] in "37" else 0.04) * (b - a)       # 3·(3세그)7 의 가로획은 오른쪽 세로획 왼쪽으로 뻗는다
        X0, X1 = max(0, int(round(grp[0][0] - pad_l))), min(W, int(round(grp[-1][1] + 0.04 * (b - a))))   # 숫자의 오른쪽 끝 = 오른쪽 세로 획
    else:                                                            # 세로 획을 못 찾으면 중앙 60% 열로
        X0, X1 = Wc0, Wc1
        out["info"].append("region_fallback")
    d_flat = d_rows[:, X0:X1]
    ink, thr = ink_from_flat(d_flat)
    if ink is None:
        out["flags"].append("no_ink")
        return out
    ys, xs = np.nonzero(ink)
    out.update(otsu_threshold=round(thr, 1), response_p995=round(float(loc["hi"]), 1), ink_rows=[int(a), int(b)],
               region=[int(X0), int(X1)], row_bands=loc["bands"], main_ink_px=int(len(ys)),
               extra_structure_px=int(st.sum() - st[a:b, X0:X1].sum()), polarity_prelim=pol,
               stroke_seeds=[[int(u), int(v)] for u, v in seeds])
    if loc["bands"] > 1 and out["extra_structure_px"] >= 0.01 * max(1, out["main_ink_px"]):
        out["info"].append("extra_ink")
    m_ = 2
    if st[:m_].any() or st[-m_:].any() or st[:, :m_].any() or st[:, -m_:].any():
        out["info"].append("near_border")
    r = dict(ink_frac=round(float(ink.mean()), 4), digit_h=int(ys.max() - ys.min() + 1), digit_w=int(xs.max() - xs.min() + 1))
    r["stroke_px"] = stroke_px_of(ink)
    r["stroke_ratio"] = round(r["stroke_px"] / r["digit_h"], 4)
    r["row_w_over_h"] = round(r["digit_w"] / r["digit_h"], 4)
    r.update(local_contrast(rect[a:b, X0:X1], ink, r["stroke_px"]))
    out["polarity_hat"] = None if r["ink_darker"] is None else ("dark" if r["ink_darker"] else "light")
    for shift in OTSU_SHIFTS:                                   # 문턱 감도
        mk, _t = ink_from_flat(d_flat, shift)
        r[f"stroke_px_shift{int(shift * 100)}"] = stroke_px_of(mk) if mk is not None else None
    ax = axes_from_ink(ink_mask(rect[a:b, X0:X1]), None)
    if ax is None:                                               # 기존 자의 규칙으로는 잉크가 30 픽셀 미만
        out["info"].append("ruler_none")
    else:
        r["ruler_stroke"], r["ruler_gap"] = round(ax[0], 4), round(ax[1], 4)
    if ink.mean() >= 0.45:
        out["flags"].append("ink_high")
    if r["contrast"] is not None and abs(r["contrast"]) < LOW_CONTRAST:
        out["info"].append("low_contrast")
    if r["digit_h"] < 8:
        out["flags"].append("small(<8px)")
    truth = cv2.warpPerspective(plane, M, (W, H), flags=cv2.INTER_NEAREST) if plane is not None else None
    if truth is not None:
        t = truth[a:b, X0:X1] > 0
        k3 = np.ones((3, 3), np.uint8)
        dil, ero = cv2.dilate(t.astype(np.uint8), k3) > 0, cv2.erode(t.astype(np.uint8), k3) > 0
        r["t_purity"] = round(float((dil & (ink > 0)).sum()) / int(ink.sum()), 4)      # 잉크 가장자리 1px 은 오염 아님
        r["t_core_miss"] = round(1 - float((ero & (ink > 0)).sum()) / int(ero.sum()), 4) if ero.any() else None
        tys = np.nonzero(t)[0]
        r["t_digit_h"], r["t_stroke_px"] = int(tys.max() - tys.min() + 1), stroke_px_of(t)
        r["t_region_coverage"] = round(float(t.sum()) / max(1, int((truth > 0).sum())), 4)   # 숫자 영역이 활성 획을 다 담는가
        if r["t_purity"] < 0.9:
            out["flags"].append("purity<0.9")
        if r["t_core_miss"] is not None and r["t_core_miss"] > 0.1:
            out["flags"].append("core_miss>0.1")
        if r["t_stroke_px"] and abs(r["stroke_px"] - r["t_stroke_px"]) > 0.25 * r["t_stroke_px"]:
            out["flags"].append("stroke_err>25%")
        if abs(r["digit_h"] - r["t_digit_h"]) > 0.15 * r["t_digit_h"]:
            out["flags"].append("height_err>15%")
        if r["t_region_coverage"] < 0.95:
            out["flags"].append("region_miss>5%")
    pos = "leading" if chars[0] == "1" else ("trailing" if chars[-1] == "1" else None)
    if pos is None:
        out["info"].append("one_not_measured" if "1" in chars else "no_one")
    else:
        o = dict(slot=None)
        sl = one_run(ink, b - a, pos)
        if sl is not None:
            s, e = sl
            o["slot"] = [int(X0 + s), int(X0 + e)]              # 절대(정렬 후 밴드) 좌표
            b1 = ink[:, s:e]
            if int(b1.sum()) >= 30:
                o.update(gap_px=gap_px(b1), stroke_px=stroke_px_of(b1))
                oxs = np.nonzero(b1)[1]
                o["one_w"] = int(oxs.max() - oxs.min() + 1)
                o["gap_ratio"], o["w_over_h"] = round(o["gap_px"] / r["digit_h"], 4), round(o["one_w"] / r["digit_h"], 4)
                mrg = int(round(r["stroke_px"]))               # 기존 자는 슬롯이 잉크 다수면 극성을 뒤집는다 — 셀만큼 여백
                a1 = axes_from_ink(ink_mask(rect[a:b, max(0, X0 + s - mrg):X0 + e + mrg]), "1")
                if a1 is not None:
                    o["ruler_stroke"], o["ruler_gap"] = round(a1[0], 4), round(a1[1], 4)
                    if a1[2] is not None:
                        o["ruler_slant_deg"] = round(a1[2], 2)
            if truth is not None:
                k = 1 if pos == "leading" else len(chars)
                t1all = truth == k
                t1 = t1all[a:b, X0 + s:X0 + e]
                o["t_coverage"] = round(float(t1.sum()) / max(1, int(t1all.sum())), 4)
                o["t_gap_px"] = gap_px(t1.astype(np.uint8)) if t1.any() else None
                o["t_stroke_px"] = stroke_px_of(t1) if t1.any() else None
        out["one"], out["one_pos"] = o, pos
    out["row"] = r
    out["_rect"], out["_ink"] = rect[a:b, X0:X1], ink * 255
    return out


# ── QA ───────────────────────────────────────────────────────────────────────
def qa():
    from synth_profiles import _glyph_mask
    res = dict(positive_control={}, negative_control={})

    def glyph(d, v="Regular"):
        return _glyph_mask(d, v, 200).astype(np.uint8)

    def quad_of(im):
        return [[0, 0], [im.shape[1] - 1, 0], [im.shape[1] - 1, im.shape[0] - 1], [0, im.shape[0] - 1]]

    def pol_of(img):
        """이미지 전체를 한 장면으로 재 극성·굵기·잉크 외접 (QA 전용)."""
        m = measure(img, quad_of(img), "8")
        r = m["row"]
        if not r:
            return None
        return dict(stroke_px=r["stroke_px"], polarity=("dark" if r["ink_darker"] else "light"), contrast=r["contrast"],
                    digit_h=r["digit_h"], flags=m["flags"])

    for v in ("Light", "Regular", "Bold"):                       # 양성: 글꼴 변형 순서를 자가 회복하는가
        st = [stroke_px_of(glyph(d, v)) / 200 for d in "0123456789"]
        r = axes_from_ink(glyph("1", v), "1")
        res["positive_control"][v] = dict(n=10, native_stroke_ratio_median=round(float(np.median(st)), 4),
                                          native_one_gap_px=gap_px(glyph("1", v)), ruler_stroke=round(r[0], 4),
                                          ruler_gap=round(r[1], 4), ruler_slant_deg=round(r[2], 2))
    res["positive_control"]["note"] = "gap(세그 간격)은 숫자 '1' 의 두 획 사이 틈만 측정 가능하다 — 다른 숫자는 0."
    base = np.full((230, 300), 255, np.uint8)
    base[15:215, 60:184][glyph("8") > 0] = 0
    res["negative_control"]["polarity_inverted_copy"] = dict(     # 극성이 뒤집혀도 같은 굵기·반대 극성
        dark_image=pol_of(base), light_image=pol_of(255 - base))
    blank = np.zeros((60, 140), np.uint8)
    res["negative_control"]["blank"] = dict(edges_is_none=edge_structure(blank)[0] is None, measure_is_no_ink="no_ink" in measure(blank, quad_of(blank), "8")["flags"])
    noise = np.random.default_rng(0).integers(0, 256, (60, 140)).astype(np.uint8)
    nk = region_ink(noise)[0]
    mn = measure(noise, quad_of(noise), "8")
    res["negative_control"]["uniform_noise"] = dict(edges_is_none=edge_structure(noise)[0] is None,
                                                    ink_frac=(round(float(nk.mean()), 4) if nk is not None else None),
                                                    measure_flags=mn["flags"], measure_info=mn["info"], measure_row=mn["row"],
                                                    note="균일 잡음에서도 자는 숫자를 돌려준다(극성·대비가 뚜렷하지 않다) — |대비| 가 작으면 low_contrast(info)로 표시된다. 이것만으로 잡음을 가리킬 수는 없다.")
    res["negative_control"]["transposed_without_rectification"] = dict(   # 축 정렬 없이 재면 폭·높이가 뒤바뀐다
        upright=pol_of(base), transposed=pol_of(np.ascontiguousarray(base.T)))
    big8 = glyph("8")
    small8 = cv2.resize(big8 * 255, (int(round(big8.shape[1] * 0.17)), 34), interpolation=cv2.INTER_AREA) > 127
    two = np.full((250, 320), 255, np.uint8)                    # 숫자 줄 + 8px 아래 작은 보조 줄
    two[0:200, 2:2 + big8.shape[1]][big8 > 0] = 0
    two[208:242, 2:2 + small8.shape[1]][small8] = 0
    mt = measure(two, quad_of(two), "8")
    res["negative_control"]["two_rows_in_band"] = dict(row_bands=row_bands(edge_structure(two)[0]), digit_h=mt["row"]["digit_h"],
                                                       info=mt["info"], note="숫자 줄 높이는 200 이어야 하고 보조 줄(208~242)은 행 밖이어야 한다.")
    beside = np.full((206, 320), 255, np.uint8)                 # 숫자 + 오른쪽 보조 글자
    beside[2:202, 2:2 + big8.shape[1]][big8 > 0] = 0
    beside[2 + 166:2 + 166 + small8.shape[0], 2 + big8.shape[1] + 12:2 + big8.shape[1] + 12 + small8.shape[1]][small8] = 0
    mb = measure(beside, quad_of(beside), "8")
    res["negative_control"]["aux_beside_digit"] = dict(region=mb.get("region"), aux_starts=int(2 + big8.shape[1] + 12),
                                                       region_excludes_aux=bool(mb.get("region") and mb["region"][1] <= 2 + big8.shape[1] + 12))
    aux_img = np.full((44, 120), 255, np.uint8)
    aux_img[5:39, 4:4 + small8.shape[1]][small8] = 0
    ma = measure(aux_img, quad_of(aux_img), "8")
    res["negative_control"]["aux_row_only"] = dict(              # 보조 줄만 — 자는 '숫자가 아니다'를 모른다
        row_measured=bool(ma["row"]), digit_h=(ma["row"] or {}).get("digit_h"), flags=ma["flags"],
        note="보조 줄만 있어도 숫자를 돌려준다 — 사람 밴드에 숫자 줄이 있다는 전제가 이걸 막는다. 높이 8px 미만이면 small 깃발.")
    one_control = {}
    for text in ("102", "21", "212", "66", "117", "711"):
        cells = []
        for ch in text:
            gm = glyph(ch) > 0
            cell = np.zeros((200, 150), bool)
            if ch == "1":
                cell[:, 150 - gm.shape[1]:] = gm
            else:
                cell[:, 16:16 + min(gm.shape[1], 134)] = gm[:, :134]
            cells.append(cell)
        row = np.full((210, 6 + sum(c.shape[1] for c in cells) + 12 * len(cells)), 255, np.uint8)
        x, truth_ink = 3, []
        for c in cells:
            row[5:205, x:x + c.shape[1]][c] = 0
            cx = np.where(c.any(axis=0))[0]
            truth_ink.append((x + int(cx.min()), x + int(cx.max()) + 1))
            x += c.shape[1] + 12
        m = measure(row, quad_of(row), list(text))
        sl = (m["one"] or {}).get("slot")
        idx = 0 if m["one_pos"] == "leading" else (len(text) - 1 if m["one_pos"] == "trailing" else None)
        one_control[text] = dict(one_pos=m["one_pos"], one=m["one"], info=m["info"], flags=m["flags"], truth_ink_cols=truth_ink,
                                 slot_on_truth_one=bool(sl and idx is not None and sl[0] <= truth_ink[idx][0] + 2 and sl[1] >= truth_ink[idx][1] - 2))
    res["one_digit_control"] = one_control
    d_base = flatten(base[15:215, :])                              # measure 와 같은 경로 — 행 전체 폭에서 배경 추정
    res["threshold_sweep"] = {str(sh): stroke_px_of(ink_from_flat(d_base[:, 60:184], sh)[0]) for sh in (0.0,) + OTSU_SHIFTS}
    res["constants"] = dict(dt_p=DT_P, gap_lo=GAP_LO, gap_hi=GAP_HI, hat_r_frac=HAT_R_FRAC, structure_tau=HAT_TAU,
                            otsu_shifts=OTSU_SHIFTS, bg_window_frac=BG_WINDOW_FRAC, hat_downsample_radius_px=12, strict=STRICT, seed_vrun_frac=0.30, seed_merge_frac=0.08, group_gap_h=1.2, pad_left_h=0.04, pad_left_37_h=0.45, pad_right_h=0.04)
    return res


# ── 장면 ─────────────────────────────────────────────────────────────────────
def synth_scene(args):
    i, seed, g_ref, f_ref = args
    cv2.setNumThreads(1)
    o = msa.plain_render(seed)
    gray = np.ascontiguousarray(o["panel"])
    assert gray.ndim == 2 and gray.dtype == np.uint8, (seed, gray.shape, gray.dtype)
    H, W = gray.shape
    sp, reg = o["stroke_plane"], o["stroke_registry"]
    lut = np.zeros(int(sp.max()) + 2, np.uint8)                     # 획 ID → 숫자 번호(1부터)
    for k, e in enumerate(reg):
        for sid in e["ids"]:
            lut[sid] = k + 1
    plane = lut[sp]
    chars = [e["ch"] for e in reg]
    assert "".join(chars) == str(o["label"]), (seed, chars, o["label"])
    lb, r, dx, dy = train_band.letterbox(gray, IN_SIZE)
    nh, nw = int(round(H * r)), int(round(W * r))
    plane_lb = np.zeros((IN_SIZE, IN_SIZE), np.uint8)
    plane_lb[dy:dy + nh, dx:dx + nw] = cv2.resize(plane, (nw, nh), interpolation=cv2.INTER_NEAREST)
    quad_lb = np.asarray(o["quad"], np.float64) * r + np.float64([dx, dy])
    res = dict(i=i, seed=seed, profile=o["profile"], inverted=bool(o["inverted"]), zoom=float(o["camera_diagnostic"]["requested_zoom"]),
               gray_same_as_pool=bool(gray.shape == g_ref.shape and gray.tobytes() == np.ascontiguousarray(g_ref).tobytes()),
               letterbox_same_as_pool=bool(lb.tobytes() == np.ascontiguousarray(f_ref).tobytes()),
               orig=measure(gray, o["quad"], chars, plane), lb=measure(lb, quad_lb, chars, plane_lb))
    for m in (res["orig"], res["lb"]):
        m.pop("_rect", None)
        m.pop("_ink", None)
    return res


def control_of(m):
    r = m["row"] or {}
    return dict(no_ink="no_ink" in m["flags"], ink_high="ink_high" in m["flags"], small="small(<8px)" in m["flags"],
                digit_h=r.get("digit_h"),
                fills_band=bool(r.get("digit_h") and r["digit_h"] >= m["rect_h"] - 1),   # 잉크가 밴드 행을 꽉 채움 = 숫자 줄이 아니다
                abs_contrast=(abs(r["contrast"]) if r.get("contrast") is not None else None),
                stroke_ratio=r.get("stroke_ratio"), polarity=m.get("polarity_hat"))


def real_scene(args):
    key, path, quad, value, out_dir, control = args
    with Image.open(path) as im:
        raw = np.ascontiguousarray(np.asarray(im.convert("L")))                       # EXIF 미적용(음성 대조용)
        gray = np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(im).convert("L")))   # 채점 경로와 같은 표시 프레임
    lb, r, dx, dy = train_band.letterbox(gray, IN_SIZE)
    quad_lb = np.asarray(quad, np.float64) * r + np.float64([dx, dy])
    chars = list(str(value))
    m0, m1 = measure(gray, quad, chars), measure(lb, quad_lb, chars)
    res = dict(key=key, orig=m0, lb=m1, raw_same_shape=bool(raw.shape == gray.shape))
    if control:                                                                        # 같은 쿼드로 EXIF 미적용 프레임을 재 본다
        res["raw_control"], res["disp_control"] = control_of(measure(raw, quad, chars)), control_of(m0)
    strips = []
    for m, f in ((m0, 1), (m1, 3)):
        if m.get("_rect") is None:
            continue
        crop, ink = m.pop("_rect"), m.pop("_ink")
        crop3 = cv2.cvtColor(cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        ink3 = cv2.cvtColor(cv2.resize(ink, (crop3.shape[1], crop3.shape[0]), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        for img in (crop3, ink3):
            for x in ((m.get("one") or {}).get("slot") or []):
                xx = (x - m["region"][0]) * f
                cv2.line(img, (max(0, min(img.shape[1] - 1, xx)), 0), (max(0, min(img.shape[1] - 1, xx)), img.shape[0] - 1), (0, 0, 255), 1)
        strips += [crop3, ink3]
    if strips:
        h = max(s0.shape[0] for s0 in strips)
        strips = [cv2.copyMakeBorder(s0, 0, h - s0.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for s0 in strips]
        png = Path(out_dir) / f"{key}.png"
        if not cv2.imwrite(str(png), np.hstack(strips)):
            raise RuntimeError(f"imwrite failed: {png}")
    return res


# ── 집계 ─────────────────────────────────────────────────────────────────────
def is_strict(m, r, flags):
    """엄격 집합 — 측정 실패 깃발도, 숫자 줄 밖 잉크(region_fallback·extra_ink)도 없고, 잉크 비율·숫자 높이/밴드 높이·
    숫자 줄 종횡비(자릿수 n 에 대해 대략 0.45n~0.75n)가 어울리는 범위. 깃발만 없는 clean 보다 한 단계 좁다."""
    if any(f in FAIL for f in flags) or {"extra_ink", "region_fallback"} & set(flags) or not r.get("stroke_px"):
        return False
    lo, hi = STRICT["ink_frac"]
    n = max(1, int(m["n_digits"]))
    return bool(lo <= r["ink_frac"] <= hi and STRICT["digit_h_over_rect"][0] * m["rect_h"] <= r["digit_h"] <= STRICT["digit_h_over_rect"][1] * m["rect_h"]
                and 0.45 * n - 0.25 <= r["row_w_over_h"] <= 0.75 * n + 0.35)


def scene_rows(scene, corpus, extra, scales=("orig", "lb")):
    rows = []
    for scale in scales:
        m = scene[scale]
        flags = sorted(set(m["flags"] + m["info"]))
        row, one = m["row"] or {}, m["one"] or {}
        rows.append(dict(corpus=corpus, scale=scale, **extra, flags=flags, fail=any(f in FAIL for f in flags),
                         strict=is_strict(m, row, flags), truth_fail=any(f in TRUTH_FAIL for f in flags),
                         polarity_hat=m.get("polarity_hat"), rect_w=m["rect_w"], rect_h=m["rect_h"],
                         **row, **{f"one_{k}": v for k, v in one.items() if k != "slot"}, one_pos=m["one_pos"]))
    return rows


def summarize(rows, select=None):
    """select(row) 가 참인 장면(기본: 측정 실패 깃발 없음 = clean). 1 관련 축은 1 을 잰 장면만."""
    select = select or (lambda r: not r["fail"])
    ok = [r for r in rows if select(r) and r.get("stroke_px") is not None]
    one = [r for r in ok if r.get("one_gap_px") is not None]
    sweep = [max(abs(r["stroke_px_shift10"] - r["stroke_px"]), abs(r["stroke_px_shift20"] - r["stroke_px"])) / r["stroke_px"]
             for r in ok if r.get("stroke_px_shift10") is not None and r.get("stroke_px_shift20") is not None]

    def share(key, val):
        v = [r[key] == val for r in ok if r.get(key) is not None]
        return round(float(np.mean(v)), 4) if v else None
    return dict(n=len(rows), measured=sum(r.get("stroke_px") is not None for r in rows), selected=len(ok),
                fail=dict(Counter(f for r in rows for f in r["flags"] if f in FAIL)),
                info=dict(Counter(f for r in rows for f in r["flags"] if f in INFO)),
                digit_h_px=q([r["digit_h"] for r in ok]), digit_w_px=q([r["digit_w"] for r in ok]),
                row_w_over_h=q([r["row_w_over_h"] for r in ok]),
                stroke_px=q([r["stroke_px"] for r in ok]), stroke_px_le4_share=(round(float(np.mean([r["stroke_px"] <= 4.0 for r in ok])), 4) if ok else None),
                stroke_ratio=q([r["stroke_ratio"] for r in ok]), stroke_ratio_iqr=q([r["stroke_ratio"] for r in ok], (25, 50, 75)),
                stroke_threshold_sweep_rel=q(sweep), ink_frac=q([r["ink_frac"] for r in ok]),
                abs_contrast=q([abs(r["contrast"]) for r in ok if r.get("contrast") is not None]),
                ink_darker_share=share("ink_darker", True), polarity_light_share=share("polarity_hat", "light"),
                ruler_stroke=q([r["ruler_stroke"] for r in ok if "ruler_stroke" in r]),
                one_n=len(one), one_gap_px=q([r["one_gap_px"] for r in one]), one_gap_ratio=q([r["one_gap_ratio"] for r in one]),
                one_gap_zero_share=(round(float(np.mean([r["one_gap_px"] == 0 for r in one])), 4) if one else None),
                one_w_over_h=q([r["one_w_over_h"] for r in one]),
                one_stroke_ratio=q([r["one_stroke_px"] / r["digit_h"] for r in one if r.get("one_stroke_px")]),
                ruler_one_gap=q([r["one_ruler_gap"] for r in one if "one_ruler_gap" in r]),
                ruler_slant_abs_deg=q([abs(r["one_ruler_slant_deg"]) for r in one if "one_ruler_slant_deg" in r]))


def group(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return {str(k): v for k, v in sorted(g.items(), key=lambda kv: (-len(kv[1]), str(kv[0])))}


def scene_summary(scenes):
    """장면 단위 분모 — 척도별 장면 수와 실패·정보 깃발."""
    o = dict(scenes=len(scenes))
    for sc in ("orig", "lb"):
        o[sc] = dict(no_ink=sum("no_ink" in s[sc]["flags"] for s in scenes),
                     scenes_with_fail=sum(any(f in FAIL for f in s[sc]["flags"]) for s in scenes),
                     ink_high=sum("ink_high" in s[sc]["flags"] for s in scenes),
                     small=sum("small(<8px)" in s[sc]["flags"] for s in scenes),
                     low_contrast=sum("low_contrast" in s[sc]["info"] for s in scenes),
                     ruler_none=sum("ruler_none" in s[sc]["info"] for s in scenes),
                     extra_ink=sum("extra_ink" in s[sc]["info"] for s in scenes),
                     near_border=sum("near_border" in s[sc]["info"] for s in scenes),
                     one_not_measured=sum("one_not_measured" in s[sc]["info"] for s in scenes),
                     region_fallback=sum("region_fallback" in s[sc]["info"] for s in scenes),
                     rect_w=q([s[sc]["rect_w"] for s in scenes if "region" in s[sc]]),
                     rect_h=q([s[sc]["rect_h"] for s in scenes if "region" in s[sc]]))
    return o


def width_class(w):
    return "<60" if w < WIDTH_BINS[1] else ("60-90" if w < WIDTH_BINS[2] else ("90-120" if w < WIDTH_BINS[3] else ">=120"))


def write_jsonl(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("cmd", choices=("all", "qa"))
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--run", type=Path, default=HERE / "_diag" / "w_real_score_20261124")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="검사용: 합성 앞 N 장면만")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    res = dict(scope="숫자 줄 외관 — 실촬 대 합성, 같은 자, 원본 해상도와 416 입력 (무학습)", qa=qa())
    print("qa", json.dumps(res["qa"], ensure_ascii=False), flush=True)
    if args.cmd == "qa":
        (out / "qa.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    nproc = max(1, min(12, (mp.cpu_count() or 2) - 4))
    pool_dir = args.pool.resolve()
    pool = json.loads((pool_dir / "pool.json").read_text(encoding="utf-8"))["rows"][:args.limit or None]
    grays, inputs = np.load(pool_dir / "pool_grays.npz"), np.load(pool_dir / "pool_inputs.npz")
    frames = inputs["frames_u8"]                                    # 308MB — 장면마다 다시 읽지 않는다
    jobs = [(p["i"], p["seed"], grays[f"g{p['i']:04d}"], frames[p["i"]]) for p in pool]
    with mp.Pool(nproc) as wk:
        synth = wk.map(synth_scene, jobs, chunksize=8)
    assert all(s["gray_same_as_pool"] and s["letterbox_same_as_pool"] for s in synth), "다시 그린 프레임이 풀과 다르다"
    srows = []
    for s, p in zip(synth, pool):
        srows += scene_rows(s, "synthetic", dict(i=s["i"], device=s["profile"], wide=s["profile"] in WIDE_PROFILES, inverted=s["inverted"],
                                                 zoom=round(s["zoom"], 3), digit_n=int(p["digit_n"]),
                                                 band_w=round(p["gt_box_letterbox"][2] - p["gt_box_letterbox"][0], 1)))
    print(f"synthetic scenes {len(synth)} rows {len(srows)}", flush=True)

    run = args.run.resolve()
    fz = {r["id"]: r for r in json.loads(FREEZE.read_text(encoding="utf-8"))["rows"]}
    bands = {b["id"]: b for b in read_jsonl(BAND) if b.get("source") == "human"}
    dcl = {r["id"].split("/", 1)[1]: r for r in read_jsonl(DC_LABELS, bom=True)}
    from eval_real_judge import IMG as DC_IMG
    rrows, real_jobs, meta = [], [], {}
    bdir = out / "bundle_tmp"
    bdir.mkdir()
    for corpus in ("datumo", "dc238"):
        for r in read_jsonl(run / f"rows_{corpus}_{BUDGET}.jsonl"):
            pid = r["id"]
            if corpus == "datumo":
                if pid not in bands:
                    continue
                quad, path = bands[pid]["quad"], HERE.parent / "upstream" / "datumo" / "extracted" / "TILDE" / f"{pid}.jpg"
                device = fz[pid].get("device_key") if pid in fz else None
            else:
                if pid not in dcl or not r["positive"] or not dcl[pid].get("quad"):
                    continue
                quad, path, device = dcl[pid]["quad"], DC_IMG / f"{pid}.jpg", None
            key = f"{corpus}~{pid}".replace("/", "~").replace(":", "~").replace(" ", "_")
            meta[key] = dict(corpus=corpus, id=pid, device=device, digit_n=len(str(r["gt_value"])), exif=str(r["exif_orientation"]))
            real_jobs.append((key, str(path), quad, str(r["gt_value"]), str(bdir), len(real_jobs) < DISPLAY_CONTROL_N))
    with mp.Pool(nproc) as wk:
        real = wk.map(real_scene, real_jobs, chunksize=4)
    for sc in real:
        mt = meta[sc["key"]]
        rrows += scene_rows(sc, mt["corpus"], dict(key=sc["key"], device=mt["device"], digit_n=mt["digit_n"], exif=mt["exif"],
                                                  band_w=sc["lb"]["rect_w"], below_synth_min=sc["lb"]["rect_w"] < SYNTH_MIN_W))
    for r in srows + rrows:
        r["width_class"] = width_class(r["band_w"])
    print(f"real scenes {len(real)} rows {len(rrows)}", flush=True)

    lb_s = [r for r in srows if r["scale"] == "lb"]
    tk = [r for r in srows if "t_purity" in r]
    to = [r for r in tk if r.get("one_t_gap_px") is not None and r.get("one_gap_px") is not None]
    res["synthetic"] = dict(
        scenes=scene_summary(synth),
        frame_identity=dict(scenes=len(synth), gray_same_as_pool=sum(s["gray_same_as_pool"] for s in synth),
                            letterbox_same_as_pool=sum(s["letterbox_same_as_pool"] for s in synth)),
        by_scale={sc: summarize([r for r in srows if r["scale"] == sc]) for sc in ("orig", "lb")},
        by_scale_strict={sc: summarize([r for r in srows if r["scale"] == sc], lambda r: r["strict"]) for sc in ("orig", "lb")},
        by_scale_truth_clean={sc: summarize([r for r in srows if r["scale"] == sc], lambda r: not r["truth_fail"]) for sc in ("orig", "lb")},
        truth=dict(purity=q([r["t_purity"] for r in tk]), core_miss=q([r["t_core_miss"] for r in tk if r.get("t_core_miss") is not None]),
                   region_coverage=q([r["t_region_coverage"] for r in tk]),
                   stroke_rel_err=q([(r["stroke_px"] - r["t_stroke_px"]) / r["t_stroke_px"] for r in tk if r.get("t_stroke_px") and r.get("stroke_px")]),
                   height_rel_err=q([(r["digit_h"] - r["t_digit_h"]) / r["t_digit_h"] for r in tk if r.get("stroke_px")]),
                   one_coverage=q([r["one_t_coverage"] for r in tk if "one_t_coverage" in r]),
                   one_gap_rel_err=q([(r["one_gap_px"] - r["one_t_gap_px"]) / r["one_t_gap_px"] for r in to if r["one_t_gap_px"]]),
                   truth_fail=dict(Counter(f for r in srows for f in r["flags"] if f in TRUTH_FAIL)),
                   true_by_scale={sc: dict(stroke_ratio=q([r["t_stroke_px"] / r["t_digit_h"] for r in tk if r["scale"] == sc and r.get("t_stroke_px")]),
                                           one_gap_ratio=q([r["one_t_gap_px"] / r["t_digit_h"] for r in tk if r["scale"] == sc and r.get("one_t_gap_px") is not None]),
                                           digit_h_px=q([r["t_digit_h"] for r in tk if r["scale"] == sc])) for sc in ("orig", "lb")},
                   polarity_crosstab={f"inverted={k[0]}|ink_darker={k[1]}": v for k, v in sorted(
                       Counter((bool(r["inverted"]), r.get("ink_darker")) for r in tk if r.get("ink_darker") is not None).items(), key=lambda kv: str(kv[0]))}),
        lb_by_inverted={k: summarize(v) for k, v in group(lb_s, lambda r: r["inverted"]).items()},
        lb_by_width={k: summarize(v) for k, v in group(lb_s, lambda r: r["width_class"]).items()},
        lb_by_layout={k: summarize(v) for k, v in group(lb_s, lambda r: r["wide"]).items()})
    ctrl = [s for s in real if "raw_control" in s]
    res["real"] = dict(
        scenes=len(real),
        scenes_by_corpus={c: scene_summary([s for s in real if meta[s["key"]]["corpus"] == c]) for c in ("datumo", "dc238")},
        display_coordinate_control=dict(
            n=len(ctrl), raw_shape_differs=sum(not s["raw_same_shape"] for s in ctrl),
            note="같은 사람 쿼드로 EXIF 미적용(원본 센서) 프레임을 재 본 결과. 회전된 사진(n_rotated)에서 표시 프레임이 맞다면 원본 프레임 쪽은 엉뚱한 영역이라 잉크가 밴드를 채우거나(fills_band) 잉크·숫자줄을 못 찾는다. 극성·대비만으로는 가르기 어렵다 — 자가 어디서나 구조를 찾기 때문.",
            raw_frame={k: sum(s["raw_control"][k] for s in ctrl) for k in ("no_ink", "ink_high", "small", "fills_band")},
            display_frame={k: sum(s["disp_control"][k] for s in ctrl) for k in ("no_ink", "ink_high", "small", "fills_band")},
            n_rotated=sum(not s["raw_same_shape"] for s in ctrl),
            abs_contrast_raw=q([s["raw_control"]["abs_contrast"] for s in ctrl]),
            abs_contrast_display=q([s["disp_control"]["abs_contrast"] for s in ctrl]),
            contrast_display_gt_raw=sum(1 for s in ctrl if s["raw_control"]["abs_contrast"] is not None and s["disp_control"]["abs_contrast"] is not None
                                         and s["disp_control"]["abs_contrast"] > s["raw_control"]["abs_contrast"]),
            digit_h_equal=sum(s["raw_control"]["digit_h"] is not None and s["raw_control"]["digit_h"] == s["disp_control"]["digit_h"] for s in ctrl),
            digit_h_ratio=q([s["raw_control"]["digit_h"] / s["disp_control"]["digit_h"] for s in ctrl
                             if s["raw_control"]["digit_h"] and s["disp_control"]["digit_h"]])),
        by_corpus_scale={f"{c}|{sc}": summarize([r for r in rrows if r["corpus"] == c and r["scale"] == sc])
                         for c in ("datumo", "dc238") for sc in ("orig", "lb")},
        by_corpus_scale_strict={f"{c}|{sc}": summarize([r for r in rrows if r["corpus"] == c and r["scale"] == sc], lambda r: r["strict"])
                                for c in ("datumo", "dc238") for sc in ("orig", "lb")},
        datumo_by_device_lb={k: summarize(v) for k, v in group([r for r in rrows if r["corpus"] == "datumo" and r["scale"] == "lb"],
                                                             lambda r: r["device"] or "(none)").items() if len(v) >= 12},
        by_width_lb={f"{c}|{k}": summarize(v) for c in ("datumo", "dc238")
                     for k, v in group([r for r in rrows if r["corpus"] == c and r["scale"] == "lb"], lambda r: r["width_class"]).items()},
        small_stratum={c: dict(lb=summarize([r for r in rrows if r["corpus"] == c and r["scale"] == "lb" and r["below_synth_min"]]),
                               orig=summarize([r for r in rrows if r["corpus"] == c and r["scale"] == "orig" and r["below_synth_min"]]),
                               rest_lb=summarize([r for r in rrows if r["corpus"] == c and r["scale"] == "lb" and not r["below_synth_min"]]))
                       for c in ("datumo", "dc238")})

    def key_fail(key, scale):
        return any(f in FAIL for r in rrows if r["key"] == key and r["scale"] == scale for f in r["flags"])
    flagged = sorted({r["key"] for r in rrows if key_fail(r["key"], "orig") or key_fail(r["key"], "lb")})
    clean = sorted({r["key"] for r in rrows if r["strict"]} - set(flagged))       # 대조: 두 척도 모두 엄격 집합
    rng = random.Random(BUNDLE_SEED)
    rng.shuffle(flagged)
    rng.shuffle(clean)
    qdir = out / "review_bundle"
    qdir.mkdir()
    public, sealed = [], []
    chosen = [("fail", k) for k in flagged if (bdir / f"{k}.png").exists()][:BUNDLE_FLAGGED] + \
             [("clean", k) for k in clean if (bdir / f"{k}.png").exists()][:BUNDLE_CLEAN]
    for n, (grp, key) in enumerate(chosen, 1):
        anon = f"a{n:03d}"
        (qdir / f"{anon}.png").write_bytes((bdir / f"{key}.png").read_bytes())
        mt = meta[key]
        public.append(dict(anon_id=anon, png=f"{anon}.png", sha256=sha_file(qdir / f"{anon}.png"), digit_n=mt["digit_n"], corpus=mt["corpus"],
                           group=grp, flags=sorted({f for r in rrows if r["key"] == key for f in r["flags"]})))
        sealed.append(dict(anon=anon, key=key, device=mt["device"]))
    shutil.rmtree(bdir)
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    res["bundle"] = dict(fail_scenes=len(flagged), clean_scenes=len(clean), photos=len(public),
                         public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                         legend="한 줄 = 한 척도. [숫자 영역 원본 | 그 잉크 마스크] 가 원본 해상도(위)·416 입력(아래, 3배 확대). 빨강 세로선 = 숫자 1 슬롯.")
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), glyph_axes_sha256=sha_file(HERE / "measure_glyph_axes.py"),
                                pool_json_sha256=sha_file(pool_dir / "pool.json"), pool_grays_sha256=sha_file(pool_dir / "pool_grays.npz"),
                                pool_inputs_sha256=sha_file(pool_dir / "pool_inputs.npz"),
                                rows={c: sha_file(run / f"rows_{c}_{BUDGET}.jsonl") for c in ("datumo", "dc238")},
                                band_boxes_sha256=sha_file(BAND), dc238_labels_sha256=sha_file(DC_LABELS),
                                synth_panel_sha256=sha_file(HERE / "synth_panel.py"), train_band_sha256=sha_file(HERE / "train_band.py"))
    (out / "digit_appearance.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    write_jsonl(out / "rows.jsonl", srows + rrows)
    write_jsonl(out / "real_scenes.jsonl", real)
    for k, keys in (("synthetic", ("scenes", "by_scale", "by_scale_strict", "by_scale_truth_clean")), ("real", ("scenes_by_corpus", "display_coordinate_control", "by_corpus_scale", "by_corpus_scale_strict"))):
        print(k, json.dumps({kk: res[k][kk] for kk in keys}, ensure_ascii=False, default=str)[:9000], flush=True)
    print(json.dumps(dict(sha256=sha_file(out / "digit_appearance.json"), bundle=res["bundle"]["photos"])), flush=True)


if __name__ == "__main__":
    main()
