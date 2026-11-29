"""78차 실험 코드 — 넓은 LCD 리더(72차 B20K 256×160, 고정)의 오독 중 작은 날짜·시간 숫자의 글자 형태가 유발한 몫을 같은 합성 장면에서 분리한다.
카드 "작은 날짜와 시간 글자가 넓은 LCD 판독을 방해하는지 분리한다" (2026-11-29).

A = 원래 렌더(72차 저장 입력과 비트 동치여야 한다). B = 같은 시드·옵션으로 다시 그리되 **시간·날짜 보조 줄만** 같은 잉크 상자에
38차 confuse_axis_38.row_pattern(45° 빗금, 같은 잉크값, 잉크 면적 ±5%)으로 그린다. 계측은 같은 파일의 aux_probe 를 쓴다.

기본 생성기(synth_panel.py)는 건드리지 않는다 — 생성기의 confuse 옵션을 쓰지 않는 이유: 그 옵션을 켜면 반사 기준색이
몸체색으로 바뀌어(glare_base) 줄 바깥 픽셀까지 달라지기 때문이다. 대신 실험 코드에서 두 함수만 감싼다.
  ① synth_panel._lcd_text — _draw_text 가 전역 조회로 부르는 보조 글자 그리기 함수. 가로채서 aux_probe 로 잉크 상자·잉크 픽셀을
     재고, 시간·날짜 줄이면 row_pattern 으로 그린다(난수를 쓰지 않는다 — 장면의 난수 소비는 한 칸도 안 밀린다).
  ② device_scene.compose — LCD 캔버스가 몸체 캔버스에 붙는 오프셋 (ox, oy) 과 LCD 캔버스 자체를 받아 좌표 변환에 쓴다.
좌표: LCD 캔버스 → (x+ox)*sx, (y+oy)*sy 로 프레임 직전 캔버스(pre) → 유리 사각형↔glass_quad 단사변환으로 최종 프레임.
판독값은 쓰지 않는다.
"""
import contextlib
import re

import cv2
import numpy as np

import certify_glyph_masks as cgm
import confuse_axis_38 as c38
import device_scene
import synth_panel as synth

ROW_KEYS = c38.ROW_KEYS                                   # ("time", "date") — 38차 와 같은 줄 종류 이름 규칙
# 이름 규칙이 놓치는 날짜·시간 줄: dotrow_below 이름으로 그려지는 '02:15   6-23'·'10 59' 류(280장 중 21건, 78차 기하 조사) — 텍스트로 본다.
ROW_TEXT_RES = (re.compile(r"\d{1,2}:\d{2}"),             # 시각 hh:mm
                re.compile(r"\d{1,2}[-.]\d{1,2}"),         # 날짜 m-d / m.d
                re.compile(r"(?<!\d)\d{2} \d{2}(?!\d)"))  # 시각 hh mm (구분자 없는 형식)
ORIG_LCD_TEXT = synth._lcd_text
ORIG_COMPOSE = device_scene.compose
FAR_GT = (-1e9, -1e9, -1e9, -1e9)                          # GT 접촉 검사는 프레임 좌표에서 따로 한다(여기서는 끄기)
STATE = {}


def is_row(name, text=""):
    """시간·날짜 줄 판정 — 38차 이름 규칙(name 에 time/date) 또는 날짜·시간 텍스트 패턴. AM/PM 글자만 있는 줄은 숫자가 아니라 제외."""
    if any(k in str(name) for k in ROW_KEYS):
        return True
    return any(r.search(str(text)) for r in ROW_TEXT_RES)


def _patched_lcd_text(img, x, y, text, h, ink, name="", heights=None, thick=None, slant=0.0, digit_mask=None, digit_w=None):
    """보조 글자 한 번의 그리기를 가로챈다 — 항상 aux_probe 로 재고(계측), STATE['pattern'] 이면 시간·날짜 줄에 빗금을 그린다."""
    rec = c38.aux_probe(img, x, y, text, h, ink, name, heights, thick, slant, digit_mask, digit_w,
                        lcd_text=ORIG_LCD_TEXT, seg_text_width=synth.seg_text_width, stroke_plane=None, gt_rect=FAR_GT, region_rows=False)
    rec["pattern"] = False
    STATE["aux"].append(rec)
    STATE["canvas"] = (img.shape[0], img.shape[1], id(img))
    if STATE.get("pattern") and is_row(name, text) and rec.get("box"):
        w = c38.row_pattern(img, x, y, text, h, ink, name, heights, thick, slant, digit_mask, digit_w,
                            lcd_text=ORIG_LCD_TEXT, seg_text_width=synth.seg_text_width, log=STATE["rows"], probe=rec)
        rec["pattern"] = True
        return w
    return ORIG_LCD_TEXT(img, x, y, text, h, ink, name, heights, thick, slant, digit_mask, digit_w)


def _patched_compose(img, body_mask, glyph_plane, rng, body_col, bg_col, *a, **k):
    out = ORIG_COMPOSE(img, body_mask, glyph_plane, rng, body_col, bg_col, *a, **k)
    STATE["compose"] = dict(lcd_shape=(int(img.shape[0]), int(img.shape[1])), lcd=img.copy(), offset=(int(out[3][0]), int(out[3][1])),
                           composed_shape=(int(out[0].shape[0]), int(out[0].shape[1])))   # 리사이즈 전 몸체 합성 캔버스
    return out


@contextlib.contextmanager
def hooked(pattern):
    """생성기의 두 함수를 실험 구현으로 잠시 바꿨다가 원복한다."""
    STATE.clear()
    STATE.update(pattern=bool(pattern), aux=[], rows=[])
    synth._lcd_text, device_scene.compose = _patched_lcd_text, _patched_compose
    try:
        yield STATE
    finally:
        synth._lcd_text, device_scene.compose = ORIG_LCD_TEXT, ORIG_COMPOSE


def render(seed, pattern):
    """한 장면을 그린다. 반환 (프레임 회색, 생성기 출력 dict, aux 기록, 빗금 기록, compose 기록)."""
    with hooked(pattern) as st:
        o = cgm.render_cert(seed)
    return np.ascontiguousarray(o["panel"]), o, st["aux"], st["rows"], st.get("compose")


def lcd_to_pre(o, comp):
    """LCD 캔버스 좌표 → pre 좌표 의 3×3 행렬: 몸체 합성 캔버스에 (ox, oy) 로 붙은 뒤 긴변 896 으로 리사이즈된다.
    축척은 합성 캔버스(LCD 캔버스가 아님) 기준 — pre 크기 / 합성 캔버스 크기."""
    nw, nh = int(o["W"]), int(o["H"])
    h1, w1 = comp["composed_shape"]
    ox, oy = comp["offset"]
    sx, sy = nw / w1, nh / h1
    return np.array([[sx, 0.0, ox * sx], [0.0, sy, oy * sy], [0.0, 0.0, 1.0]], np.float64)


def pre_to_frame(o):
    gr = o["glass_rect_panel"]
    return cv2.getPerspectiveTransform(np.float32([[gr[0], gr[1]], [gr[2], gr[1]], [gr[2], gr[3]], [gr[0], gr[3]]]),
                                       np.asarray(o["glass_quad"], np.float32))


def box_to_frame(box, M):
    x0, y0, x1, y1 = box
    c = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), M)[0]
    return c


def poly_mask(shape, poly):
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 1)
    return m.astype(bool)
