"""76차 그림자 프로파일 — 75차 엔진(shadow_pairs75.py, 해시 불변)을 그대로 쓰고 프로파일만 바꾼다 (카드 AC#1, 2026-11-29).
카드 "실촬에 가까운 넓고 옅은 그림자의 판독 영향을 확인한다": 최대 감쇠 8%·폭 밴드 너비 36% — 함께 바꾸는 한 프로파일.
길이(0.8×밴드 높이−커널)·경계 함수/커널(밴드 너비 12%)·숫자 줄 수직·B 대상 위치·C 정수 평행 이동·C 적격 규칙·탐색 순서는 75차 봉인값 그대로다.
bind() 는 엔진의 K_DEPTH·W_FRAC 전역만 바꾸고, 다른 상수가 75차 봉인값과 다르면 멈춘다. rect_soft 의 기본 k 는 정의 시점 값(0.15)이라
명시적으로 넘긴다. 합성기(synth_lcd·synth_panel)는 건드리지 않는다.
"""
import shadow_pairs75 as sp

K76, W76 = 0.08, 0.36
SEAL75 = dict(K_DEPTH=0.15, W_FRAC=0.18, T_FRAC=0.12, T_MIN=8, T_MAX=50, L_FRAC=0.8, MARGIN=1, STEP=2, CONTACT_MIN=8, CORE_FRAC=0.5,
              C_ORDER=("below", "above", "right", "left"), C_CORE_IN_CROP=True, AREA_REL_TOL=1e-6, MAX_ABS_TOL=1e-7, K_TOL=1e-4, K_HI_TOL=1e-6)
KEYS = ("K_DEPTH", "W_FRAC", "T_FRAC", "T_MIN", "T_MAX", "L_FRAC", "MARGIN", "STEP", "CONTACT_MIN", "CORE_FRAC", "C_ORDER", "C_CORE_IN_CROP",
        "AREA_REL_TOL", "MAX_ABS_TOL", "K_TOL", "K_HI_TOL")


def bind():
    """엔진 전역을 76 프로파일로 — 먼저 75차 봉인값과 전부 같은지 본다(다르면 이미 바뀐 것이다). 반환 현재 설정 전부."""
    for k, v in SEAL75.items():
        assert getattr(sp, k) == v, f"엔진 상수 {k} 가 75차 봉인값과 다르다: {getattr(sp, k)!r} != {v!r}"
    sp.K_DEPTH, sp.W_FRAC = K76, W76
    return {k: getattr(sp, k) for k in KEYS}


def rect_soft(shape, cx, cy, L, wdt, t, ang):
    """75차 rect_soft (사각형 마스크 → GaussianBlur(ksz, σ=0) → ×k) — k 만 0.08."""
    return sp.rect_soft(shape, cx, cy, L, wdt, t, k=K76, ang=ang)


def make_b(img, o, geo):
    soft = rect_soft(img.shape, geo["cx"], geo["cy"], geo["L"], geo["wdt"], geo["t"], ang=geo["angle"])
    return sp.apply_soft(img, soft), soft
