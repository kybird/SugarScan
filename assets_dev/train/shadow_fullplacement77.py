"""77차 전 위치 C 탐색 — 76차 그림자 프로파일(8%·36%)·B 위치는 그대로, C 위치 탐색 누락만 해소한다 (카드 AC#1, 2026-11-29).
카드 "같은 그림자 대조를 놓을 수 있는 모든 위치를 탐색한다".
조건(76차 와 같은 정의): 원래 B 알파(soft 필드)를 정수 (dx, dy) 만큼 평행 이동했을 때 지지집합(soft>0) 전체가
  ①유리 다각형 안 ②같은 넓은 크롭 안(잘리지 않는다) ③제외 구역(혈당 획 ∪ 주변 문자 사각형, 1px 확장)과 겹치지 않음
을 모두 만족하는 이동 전체를 찾고, 고정 순서 (제곱거리 dx²+dy², dy, dx) 로 최초 적격 C 를 고른다.
두 경로: admissible_shifts(FFT 상관 — 빠른 후보) 와 exhaustive_shifts(직접 수집 전수 탐색 — 독립 검산). 최종 선택은 직접 픽셀 검사(verify_shift)를 거친다.
엔진은 shadow_profile76.bind() → shadow_pairs75(해시 불변). 판독값은 쓰지 않는다.
"""
import numpy as np

import shadow_profile76 as s76
import shadow_pairs75 as sp

SETTINGS = s76.bind()


def free_region(glass, inbox, excl):
    """C 의 지지집합이 놓여도 되는 영역 — 유리 ∧ 크롭 ∧ ¬제외구역."""
    return np.asarray(glass, bool) & np.asarray(inbox, bool) & ~np.asarray(excl, bool)


def admissible_shifts(soft_b, free):
    """FFT 상관으로 지지집합 전체가 free 안에 들어오는 정수 이동 전체를 구한다. 반환 {(dx, dy)}.
    이동 d 의 위반 픽셀 수 = Σ_p S[p]·(1−free)[p+d] — 프레임 밖은 위반으로 센다(1 로 채운 패딩). 위반 수 < 0.5 인 이동이 적격."""
    S = (np.asarray(soft_b) > 0).astype(np.float64)
    H, W = S.shape
    bad = np.ones((2 * H, 2 * W), np.float64)                  # 프레임 밖 = 위반
    bad[:H, :W] = (~np.asarray(free, bool)).astype(np.float64)
    corr = np.fft.irfft2(np.fft.rfft2(bad) * np.conj(np.fft.rfft2(S, s=bad.shape)), s=bad.shape)
    ys, xs = np.nonzero(S)
    ymin, ymax, xmin, xmax = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    ymask = np.zeros(corr.shape, bool)                          # 지지집합 상자가 프레임 안에 머무는 이동만 (음수 이동은 2H/2W 만큼 올림)
    ymask[2 * H - ymin:2 * H, :], ymask[0:H - ymax, :] = True, True
    xmask = np.zeros(corr.shape, bool)
    xmask[:, 2 * W - xmin:2 * W], xmask[:, 0:W - xmax] = True, True
    dy, dx = np.nonzero((corr < 0.5) & ymask & xmask)
    return {(int(x - 2 * W if x >= W else x), int(y - 2 * H if y >= H else y)) for y, x in zip(dy, dx)}


def exhaustive_shifts(soft_b, free):
    """독립 전수 탐색 — 지지집합 상자가 프레임 안에 머무는 모든 정수 이동을 직접 수집해 본다. 반환 {(dx, dy)}. FFT 를 쓰지 않는다."""
    S = np.asarray(soft_b) > 0
    nf = ~np.asarray(free, bool)
    ys, xs = np.nonzero(S)
    H, W = S.shape
    out = set()
    for dy in range(-int(ys.min()), H - int(ys.max())):
        for dx in range(-int(xs.min()), W - int(xs.max())):
            if not nf[ys + dy, xs + dx].any():
                out.add((dx, dy))
    return out


def select_shift(shifts):
    """고정 순서 (제곱거리, dy, dx) 로 최초 적격 C."""
    return min(shifts, key=lambda d: (d[0] * d[0] + d[1] * d[1], d[1], d[0])) if shifts else None


def verify_shift(soft_b, dx, dy, glass, inbox, excl):
    """선택 이동의 직접 픽셀 검사 — 지지집합 전체가 유리·크롭 안, 제외 구역 비접촉, 알파(면적·최대 감쇠) 동치. 반환 dict."""
    moved = sp.shift_soft(soft_b, dx, dy)
    sup = moved > 0
    return dict(dx=int(dx), dy=int(dy),
                in_glass=bool(not (sup & ~np.asarray(glass, bool)).any()), in_crop=bool(not (sup & ~np.asarray(inbox, bool)).any()),
                touch_exclusion=bool((sup & np.asarray(excl, bool)).any()),
                area_rel_diff=float(abs(moved.sum() - soft_b.sum()) / soft_b.sum()), max_abs_diff=float(abs(moved.max() - soft_b.max())),
                support_px=int(sup.sum()), support_b_px=int((soft_b > 0).sum()), passed=None)


def passed(v):
    return bool(v["in_glass"] and v["in_crop"] and not v["touch_exclusion"] and v["area_rel_diff"] <= sp.AREA_REL_TOL and v["max_abs_diff"] <= sp.MAX_ABS_TOL
                and v["support_px"] == v["support_b_px"])


def place_c_full(soft_b, glass, excl, e, n, inbox=None):
    """shadow_pairs75.place_c 와 같은 서명·반환 (dx, dy, zone). 전 위치 탐색 결과를 그대로 돌려준다(직접 검사는 build 에서 다시)."""
    s = select_shift(admissible_shifts(soft_b, free_region(glass, inbox if inbox is not None else np.ones_like(glass), excl)))
    return (s[0], s[1], "full_search") if s else None
