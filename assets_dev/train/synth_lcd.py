# 합성 LCD 화면 렌더러 — CTC 리더 학습 데이터 무한 생성.
# 실사진에서 관찰된 요소를 모두 포함: 회색 패널, 7세그 숫자 1~3개(우정렬),
# 소수점(가끔), 작은 시간줄(아래), 단위 텍스트(오른쪽/아래 랜덤), mem 표시(가끔),
# 극성 반전, 노이즈·블러·밝기 변화, 살짝 기울임.
#
# G27(2026-09-05) 실화면화 — 사용자 오류 보고 5종에서 나온 빠진 요소 넷:
#   국소 그림자 경계(1717·694) · 선형 반사 줄무늬(488·845) · shear 이탤릭(101)
#   · 키스톤(사다리꼴 원근). 확률·범위는 지시서 값 그대로다.
import random
from pathlib import Path

import cv2
import numpy as np

SEG_MAP = {
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc",
    "5": "afgcd", "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}


def draw_digit(img, x, y, w, h, ch, ink, thickness=None):
    """[레거시 블록 글리프 — 보조 문자 전용] cv2.rectangle 사각형 획.

    2026-10-04 경계 정리(사람: "혼란스럽지 않게 잘못 그려질 경로는 정리해라").
    이 함수가 그리는 것은 시간줄 등 작은 보조 글자다(사람 확정 2026-09-13
    "작은 글자는 세그먼트가 아니다"의 구형 블록 렌더).
    **값 숫자(큰 글리프)에는 절대 쓰지 않는다** — 값 숫자의 정본은
    synth_profiles._glyph_mask(파라메트릭·절단각·변형별 trim)다.
    검증판을 이 경로로 그렸다가 "모서리가 사각형으로 변했다"(2026-10-04).
    """
    t = thickness or max(3, int(w * 0.22))
    m = max(2, int(t * 0.6))
    on = SEG_MAP[ch]
    hw = (w - 2 * m) // 2
    hh = (h - 2 * m) // 2
    segs = {
        "a": (x + m, y, w - 2 * m, t),
        "d": (x + m, y + h - t, w - 2 * m, t),
        "g": (x + m, y + h // 2 - t // 2, w - 2 * m, t),
        "f": (x, y + m, t, hh),
        "b": (x + w - t, y + m, t, hh),
        "e": (x, y + h // 2 + m, t, hh),
        "c": (x + w - t, y + h // 2 + m, t, hh),
    }
    for s in on:
        if s in segs:
            sx, sy, sw, sh = segs[s]
            cv2.rectangle(img, (sx, sy), (sx + sw - 1, sy + sh - 1), ink, -1)


def put_7seg_text(img, x, y, w, h, text, ink, gap_ratio=0.25):
    cw = int(w / max(1, len(text)))
    for i, ch in enumerate(text):
        if ch == ":":
            r = max(2, h // 8)
            cx = x + i * cw + cw // 2
            cv2.rectangle(img, (cx - r, y + h // 3), (cx + r, y + h // 3 + 2 * r), ink, -1)
            cv2.rectangle(img, (cx - r, y + 2 * h // 3), (cx + r, y + 2 * h // 3 + 2 * r), ink, -1)
        elif ch == " ":
            continue
        elif ch in SEG_MAP:
            draw_digit(img, x + i * cw, y, int(cw * 0.72), h, ch, ink)


# ── 세그먼트 스트로크 폰트 — 카드 「합성 글리프 네 결함」(2026-09-13) ──────────
# LCD 보조 글자는 Hershey 벡터 폰트의 곡선을 쓸 수 없다 — 세그먼트 LCD 의 획은
# 전부 직선이다. 근거: glucose_batch1/722(Gmate) — 값·시간·단위·days 줄이 전부
# 각진 세그먼트 글자고 콜론은 사각 점 두 개('1:27'). 스트로크 표는 실물 계산기
# 세그먼트 글자 관례(대부분 축정렬, 굳은 모서리)를 따라 자체 정의했다(외부
# 폰트 자산 아님). 좌표는 글자 셀 안 0..1 (x 오른쪽, y 아래). 소문자 x-높이
# 상단 0.42, 대문자는 전 높이.
#
# 2026-09-13 2차(사람 리뷰): 1차 지그재그 대각선 글자('m' 등)가 작은 크기에서
# 깨져 보였고, 예약 폭(seg_text_width)이 실제 그은 폭보다 글자당 간격(h/8)
# 만큼 적어 단위·mem 이 배치 박스를 뚫고 나갔다(실측 'mg/dL' +10px, h=30).
# 글자를 계산기식 블록 형태로 바꾸고 폭 계산을 seg_char_advance 단일 소스로
# 통일했다. 굵기·이탤릭 변형은 큰 숫자의 DSEG 변형(_pick_variant)과 같은
# 계열을 따른다 — 한 패널 안에서 숫자와 보조 글자의 굵기·기울기가 일치.
# ── 작은 글자는 세그먼트가 아니다(2026-09-13 확정) ───────────────────────
# 한때 14-세그 행렬(SEG14_GEO/SEG14_MAP/SEG14_RAW)로 알파벳을 그렸다. 근거로
# 든 사진 722(Gmate)를 확대해 보니 반대였다 — 722·713·842 셋 다 날짜·시간
# '숫자'는 세그먼트인데 'mg/dL'·'pm'·'Review'·'Average' 는 일반 폰트다
# ('g' 의 내림획, 'R' 의 곡선). 물리적으로도 그렇다: 그 글자들은 유리에 인쇄된
# 고정 범례이고, 세그먼트로 구동되는 것은 값이 변하는 자리(숫자)뿐이다.
#
# 그래서 행렬과 font 파라미터를 지웠다. 규칙은 하나로 남는다:
#   숫자·콜론 -> 세그먼트 · 글자·기호 -> 폰트
# 행렬이 필요해지면 git 에서 꺼낸다(기호 / - . # 항목이 없어 미완성이었다 —
# seg14 모드에서 폭만 예약하고 잉크는 안 그렸다).
# 굵기 변형 — 큰 숫자의 DSEG 변형(DSEG_WEIGHTS, 실기기 8종 눈검 근거)과
# 같은 3계열. 두께/높이 비율.
SEG_WEIGHTS = {"Light": .08, "Regular": .11, "Bold": .15}
# 이탤릭 전단 계수(양수=오른쪽 기울임) — DSEG Italic 관례각 ~10°.
SEG_SLANT = 0.17


def seg_weight_from_variant(variant):
    """DSEG 변형 이름(put_7seg_text 큰 숫자용) -> 보조 글자 굵기 키."""
    if "Bold" in variant:
        return "Bold"
    if "Light" in variant:      # ModernLight 포함
        return "Light"
    return "Regular"


_HERSHEY_W = {}
_GLYPH_CACHE = {}
_LEGEND_FONT = {}

# 인쇄 범례는 좁다 — 폭을 눌러 콘덴스드로 만든다(842·1058·267 눈검).
LEGEND_SQUEEZE = 0.82


def _legend_font(px):
    """인쇄 범례용 TTF. Hershey 획 폰트는 글자가 둥글고 넓어 'mg/dL' 이
    벌어져 보였다(사람 지적 세 번, 2026-09-13: "폰트 변경이 필요하면 변경하라").
    DejaVuSans 는 sugartrain 환경의 matplotlib 이 이미 갖고 있고 라이선스가
    허용적이다(Bitstream Vera 계열). 없으면 Hershey 로 떨어진다.

    **굵기는 Regular 하나다**(사람 지시 2026-09-15: "bold 전부 빼"). 구판은
    Bold 로 못박혀 있어서 모든 기기의 모든 범례(mg/dL·AM/PM·GLU)가 굵었고,
    작게 그린 글자일수록 그게 볼드로 읽혔다. 고를 수 있게 만들었다가 도로
    걷어냈다 — 아무도 켜지 않을 스위치를 남기면 같은 혼동이 반복된다
    (`_lcd_text` 의 `aux` 노브가 그랬다). 바꿀 일이 생기면 그때 다시 만든다."""
    if px in _LEGEND_FONT:
        return _LEGEND_FONT[px]
    f = None
    try:
        import matplotlib
        from pathlib import Path as _P
        from PIL import ImageFont
        d = _P(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
        f = ImageFont.truetype(str(d / "DejaVuSans.ttf"), px)
    except Exception:
        f = None
    _LEGEND_FONT[px] = f
    return f


def _letter_ink(ch, h, thick):
    """글자 한 자의 (마스크, 잉크 폭, 베이스라인 오프셋).

    세로 위치는 폰트 메트릭이 정한다 — 잉크 상자만 잘라 바닥에 맞추면
    하이픈·마침표처럼 잉크가 작은 글자가 베이스라인으로 떨어진다
    (2026-09-13 '2-25' 에서 그랬다). 글자를 고정 베이스라인에 그린 뒤
    가로로만 잘라 내고, 그릴 때 베이스라인을 맞춘다."""
    key = (ch, h, thick)
    if key in _GLYPH_CACHE:
        return _GLYPH_CACHE[key]
    font = _legend_font(max(6, int(round(h * 1.36))))
    if font is not None:
        from PIL import Image, ImageDraw
        asc, desc = font.getmetrics()
        box_h = asc + desc + 4
        pil = Image.new("L", (int(h * 2.6) + 8, box_h), 0)
        ImageDraw.Draw(pil).text((4, 0), ch, font=font, fill=255)
        a = np.asarray(pil)
        xs = np.nonzero(a.max(0) > 96)[0]
        if len(xs):
            m = a[:, xs.min():xs.max() + 1] > 96
            w2 = max(2, int(round(m.shape[1] * LEGEND_SQUEEZE)))
            m = cv2.resize(m.astype(np.uint8) * 255, (w2, m.shape[0]),
                           interpolation=cv2.INTER_AREA) > 96
            _GLYPH_CACHE[key] = (m, m.shape[1], asc)
            return _GLYPH_CACHE[key]
    t = max(1, thick)
    (w0, h0), b0 = cv2.getTextSize("M", cv2.FONT_HERSHEY_SIMPLEX, 1.0, t)
    scale = h / max(1, h0 + b0)
    (w, hh), bb = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, scale, t)
    pad = max(2, t + 2)
    cv = np.zeros((hh + bb + 2 * pad, w + 2 * pad), np.uint8)
    cv2.putText(cv, ch, (pad, pad + hh), cv2.FONT_HERSHEY_SIMPLEX, scale, 255,
                t, cv2.LINE_AA)
    xs = np.nonzero(cv.max(0) > 96)[0]
    if len(xs) == 0:
        _GLYPH_CACHE[key] = (None, 0, 0)
    else:
        m = cv[:, xs.min():xs.max() + 1] > 96
        _GLYPH_CACHE[key] = (m, m.shape[1], pad + hh)
    return _GLYPH_CACHE[key]


def seg_char_advance(ch, h, slant=0.0, digit_w=None):
    """글자 하나의 진폭(px) — 그리기와 폭 계산이 같은 값을 쓴다(단일 소스).
    1차 결함: seg_text_width 가 간격을 빼먹어 실제 그은 폭보다 적었다."""
    # 자간은 글자 종류마다 다르다(2026-09-13). 7-세그 숫자는 칸 사이가 실제로
    # 벌어져 있지만(실물 '103'·'125' 의 자리 간격), 인쇄 범례는 붙어 있다 —
    # 842·1058·267 의 'mg/dL' 은 글자끼리 거의 닿는다. 구판은 둘 다 0.13h 를
    # 써서 'mg/dL' 이 'm g / d L' 로 벌어졌고, 가로형 정보 칼럼에서는 그 폭
    # 때문에 단위·시간이 통째로 배치 실패로 탈락했다(칼럼이 비어 나왔다).
    dgap = max(1, int(round(h * 0.13)))    # 숫자·콜론 — 세그먼트 칸 간격
    # 인쇄 범례는 글자끼리 거의 닿는다(842·1058·267 의 mg/dL). Hershey 는
    # 글리프 좌우에 자체 여백을 갖고 있어, 간격을 0 으로 둬도 벌어져 보인다 —
    # 그 여백만큼 당긴다(사람 지적 2026-09-13, 두 번째).
    # 진폭이 잉크 폭이므로 간격은 실제 글자 사이 간격 그대로다.
    lgap = max(1, int(round(h * 0.055)))   # 글자·기호 — 인쇄 자간
    if ch == " ":
        return int(round(h * 0.42))
    if ch == ":":
        # 콜론은 획 굵기와 같은 사각 점 두 개다. 앞뒤로 숫자 간격을 준다 —
        # 구판은 뒤에만 줘서 앞 글자에 붙어 나왔다(사람 지적 3회, 2026-09-13).
        return max(2, int(round(h * 0.12))) + 2 * dgap
    if ch in "-.":
        # 날짜의 '-' 는 폰트 하이픈이 아니라 7-세그의 가운데 획(g)이다. '.' 도
        # 세그먼트 점이다. 폰트로 그리면 굵기와 성격이 숫자와 달라진다
        # (사람 지적 2026-09-13). 진폭도 숫자 칸에서 낸다.
        _c = digit_w if digit_w else h * 0.62
        return int(round(_c * (0.62 if ch == "-" else 0.30))) + dgap
    if ch in SEG_MAP:                      # 숫자 — 큰 숫자와 같은 글리프
        cell = digit_w if digit_w else h * 0.62
        gap = dgap
    else:                                  # 글자·기호 — 언제나 폰트
        _m, cell, _ = _letter_ink(ch, h, max(2, int(round(h * 0.11))))
        gap = lgap
    lean = int(slant * h) if slant else 0   # 기운 글자가 위에서 차지하는 폭
    return int(round(cell)) + gap + lean


def _seg_lead(h):
    """줄 앞 여유 — 첫 글자 획의 왼쪽 반침(획 중심 원점 기준). 두께는
    변형에 따라 최대 Bold(0.15h) 까지라 그 절반+안티앨리어싱 1px."""
    return int(round(h * 0.075)) + 1


def _seg_trailing(h, slant=0.0):
    """줄 끝 여유 — 마지막 글자 획의 오른쪽 반침(최대 굵기 Bold 0.15h 기준)
    + 이탤릭 끝글자 기움이 간격(0.13h)을 넘는 몫."""
    return int(round(h * 0.15)) + 4 + (int(round(h * 0.05)) if slant else 0)


def seg_text_width(text, h, slant=0.0, digit_w=None):
    """seg_text 가 그을 폭(px) — 배치 사각형 계산용. seg_char_advance 합
    + 줄 끝 여유. seg_text 반환값과 같은 공식이다."""
    return sum(seg_char_advance(ch, h, slant, digit_w) for ch in text) \
        + _seg_trailing(h, slant)


def _seg_draw_upright(canvas, x, y, text, h, thick, slant=0.0,
                      digit_mask=None, digit_w=None):
    """오프스크린 캔버스에 정자로 그린다(값 255). 이탤릭 전단은 seg_text
    에서 한다 — 다만 진폭은 slant 를 포함해 잡아 전단 뒤 글자끼리 겹치지
    않게 한다(이탤릭 활자가 넓은 이유와 같다). 숫자는 7-세그, 콜론은 사각
    점 두 개(근거 722), 글자·기호는 폰트."""
    cx = x
    for ch in text:
        if ch == " ":
            cx += seg_char_advance(ch, h, slant, digit_w)
            continue
        if ch == ":":
            # 사각 점 두 개 — 크기는 획 굵기, 자리는 획이 놓이는 높이다.
            r = max(2, int(round(h * 0.12)))
            gx = cx + max(1, int(round(h * 0.13)))
            # 점 중심이 0.33h/0.67h 대칭이 되도록(사람 지적 2026-09-26:
            # "콜론 크기 위와 아래가 다르다") — 좌상단 = 중심−r/2.
            for fy in (0.33, 0.67):
                yy = y + int(round(h * fy - r / 2.0))
                cv2.rectangle(canvas, (gx, yy), (gx + r, yy + r), 255, -1)
            cx += seg_char_advance(ch, h, slant, digit_w)
            continue
        if ch in "-.":
            # 7-세그 획으로 그린다 — 굵기·색이 숫자와 같아진다.
            _c = digit_w if digit_w else int(h * 0.62)
            if ch == "-":
                bw = max(2, int(round(_c * 0.62)))
                yy = y + h // 2 - max(1, thick // 2)
                cv2.rectangle(canvas, (cx, yy), (cx + bw, yy + thick), 255, -1)
            else:
                r = max(2, thick)
                cv2.rectangle(canvas, (cx, y + h - r), (cx + r, y + h), 255, -1)
            cx += seg_char_advance(ch, h, slant, digit_w)
            continue
        if ch in SEG_MAP:
            # 작은 숫자도 큰 숫자와 같은 글리프를 쓴다(digit_mask 주입).
            # 구판은 여기서만 사각형 세그먼트(draw_digit)를 그려, 한 화면에
            # 두 가지 글리프 체계가 섞였다(사람 지적 2026-09-13: 큰 숫자는
            # DSEG 인데 시간줄은 다른 물건으로 보인다).
            if digit_mask is not None:
                m = digit_mask(ch, h)
                if m is not None:
                    reg = canvas[y:y + m.shape[0], cx:cx + m.shape[1]]
                    hh = min(reg.shape[0], m.shape[0])
                    ww = min(reg.shape[1], m.shape[1])
                    reg[:hh, :ww][m[:hh, :ww]] = 255
            else:
                draw_digit(canvas, cx, y, int(h * 0.62), h, ch, 255,
                           thickness=thick)
            cx += seg_char_advance(ch, h, slant, digit_w)
            continue
        m, iw, base = _letter_ink(ch, h, thick)
        if m is not None:
            # 베이스라인을 글자 줄 바닥에 맞춘다.
            oy = max(0, y + h - base)
            reg = canvas[oy:oy + m.shape[0], cx:cx + m.shape[1]]
            h2 = min(reg.shape[0], m.shape[0])
            w2 = min(reg.shape[1], m.shape[1])
            reg[:h2, :w2][m[:h2, :w2]] = 255
        cx += seg_char_advance(ch, h, slant, digit_w)


def seg_text(img, x, y, text, h, ink, thick=None, slant=0.0,
             digit_mask=None, digit_w=None):
    """세그먼트 보조 글자 줄. 숫자는 7-세그(SEG_MAP), 콜론은 사각 점
    두 개(put_7seg_text 와 같은 관례, 근거 722 '1:27'). 글자·기호는 폰트다 —
    실물에서 그 자리는 세그먼트가 아니라 유리에 인쇄된 고정 범례다
    (722·713·842, 2026-09-13).
    thick: 획 두께(기본 Regular). slant: 이탤릭 전단(0.17 ≈ DSEG Italic) —
    숫자·콜론까지 통째로 기울인다(오프스크린 전단). 반환값: 그은 폭 px.
    폭은 seg_char_advance 단일 소스라 seg_text_width 와 어긋나지 않는다."""
    t = thick or max(2, int(round(h * SEG_WEIGHTS["Regular"])))
    lead = _seg_lead(h)
    ov = t // 2 + 1          # 획 중심이 아닌 왼쪽 가장자리를 원점에 맞추는 몫
    w = seg_text_width(text, h, slant, digit_w)
    t_pad = t + 2
    # 내림글자(g·p·y) 자리를 둔다 — 범례를 TTF 로 바꾸면서 내림획이 생겼고,
    # 구판 상자(h + 2*t_pad)는 그걸 잘랐다(사람 지적 2026-09-13: mg/dL 의 g
    # 아랫부분 잘림). 폰트 descent 만큼 더 준다.
    _font = _legend_font(max(6, int(round(h * 1.36))))
    _desc = _font.getmetrics()[1] if _font is not None else int(h * 0.25)
    ch_box = h + 2 * t_pad + _desc
    canvas = np.zeros((ch_box + t_pad, w + 2 * t_pad), np.uint8)
    _seg_draw_upright(canvas, t_pad + lead + ov, t_pad, text, h, t, slant,
                      digit_mask, digit_w)
    if slant:
        sh = slant * (canvas.shape[0] - 1)
        M = np.float32([[1, -slant, sh], [0, 1, 0]])
        canvas = cv2.warpAffine(canvas, M, (canvas.shape[1], canvas.shape[0]),
                                flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # 캔버스 안 글자 원점은 t_pad+lead+ov(ov=획 반침 몫) — 합성은
    # (x-t_pad-lead, y-t_pad) 에 대고 붙인다. 잉크의 왼쪽 가장자리가 x 에,
    # 오른쪽은 trailing 안에 들어온다.
    ox = x - t_pad - lead
    reg = img[max(0, y - t_pad):y - t_pad + canvas.shape[0],
              max(0, ox):ox + canvas.shape[1]]
    m = canvas[:reg.shape[0], :reg.shape[1]] > 128
    reg[m] = ink
    return w


def put_small_text(img, x, y, text, h, ink):
    cv2.putText(img, text, (x, y + h), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.35, h / 28.0), ink, max(1, h // 14), cv2.LINE_AA)


def add_local_shadow(img, rng):
    """국소 그림자 — 임의 방향 직선 경계 한쪽을 밝기 계수 0.55~0.85 로 낮춘다.

    1717(그림자 경계가 293 을 가로질러 29 는 어둡고 3 은 밝다)·694(상단 그림자로
    7 의 윗획이 배경으로) 재현. 경계는 폭 5~25px 가우시안 블러로 부드럽게.
    """
    H, W = img.shape[:2]
    k = rng.uniform(0.55, 0.85)          # 어두운 쪽 밝기 계수
    t = int(rng.uniform(5, 25))          # 경계 부드러움 폭(px)
    ang = rng.uniform(0, 180)            # 경계선 방향
    cx, cy = rng.uniform(0, W), rng.uniform(0, H)
    yy, xx = np.mgrid[0:H, 0:W]
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    d = (xx - cx) * ca + (yy - cy) * sa  # 경계선 법선 좌표
    hard = ((d < 0) * (1.0 - k)).astype(np.float32)
    ksz = max(3, t) | 1                  # 홀수 커널
    soft = cv2.GaussianBlur(hard, (ksz, ksz), 0)
    return np.clip(img.astype(np.float32) * (1.0 - soft), 0, 255).astype(np.uint8)


def add_band_shadow(img, rng, box, ink=None, gaps=None, cover=None, return_field=False):
    """return_field=True 면 (이미지, 효과강도맵) 을 돌린다(픽셀 계산 불변 —
    2026-11-22 계측 규약: 효과 필드 밖은 무변화임의 독립 근거가 된다)."""
    """밴드 직격 그림자 — 경계가 숫자줄 상자를 가로질러 그 면적의 일부를 깊게
    어둡게 만든다(2026-10-04 사람 관찰: "검은색 글씨인데 숫자의 90퍼센트정도
    어두운 그림자가 드리어져 있다" — GEN1 검출기가 이 조건에서 숫자줄
    objectness 를 0~0.2 로 죽였다).

    add_local_shadow 와 다른 점은 **위치와 깊이**다: 경계를 밴드 상자 안에
    통과시켜 상자 면적의 55~95% 가 어두운 쪽에 들게 하고, 밝기 계수는
    0.25~0.55 로 깊게 한다(연한 글자가 배경과 구분되지 않는 실화면 조건).
    반직선 그림자는 상자 바깥까지 이어진다 — 캐스트 그림자의 물리다.
    """
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    k = rng.uniform(0.25, 0.55)          # 어두운 쪽 밝기 계수(깊게)
    t = int(rng.uniform(10, 40))         # 경계 부드러움 폭(px)
    ang = rng.uniform(0, 180)
    # 2026-10-09 사람 정정 2건: ① 글자가 흰색이면 그림자도 흰색(잉크 방향) —
    # 반전 LCD 는 그늘에서 배경이 밝은 쪽으로 젖어 대비가 무너진다.
    # ② 그림자는 숫자 전부를 덮을 수도 있다 — 상한 1.0.
    frac = rng.uniform(0.55, 1.0)       # 밴드 상자 중 그늘 쪽 면적 비(전체 가능)
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    # 2026-10-09 사람 관찰: "그림자가 한두 디짓을 통째로 가리고 하나는 명확히
    # 노출하는 구도를 리더가 못 읽는다" — 경계가 자릿수 갭에 정확히 서는
    # 구도(gap 모드). gaps=[자릿수 사이 x좌표] 를 주면 절반 확률로 세로 경계를
    # 갭 하나에 맞춘다(그늘 쪽 = 갭 왼쪽 또는 오른쪽 숫자들 전체).
    gap_side = None
    rise = False
    # 모드: 원래 각도 그림자 / 갭 모드(자릿수 단위 가림) / 상승 모드(2026-10-09
    # 사람: "아래에서 위로 올라오는데 딱 가운데 획 있는 곳까지 가린다" —
    # #4(69→65)·#21(118→116)의 아래 절반 소실 재현). SYNTH_FORCE_SHADOW 로
    # 검수 강제 가능.
    _mode = __import__("os").environ.get("SYNTH_FORCE_SHADOW", "")
    _m = rng.random()
    if _mode in ("gap", "rise", "plain", "cover"):
        _m = {"gap": 0.0, "rise": 0.25, "cover": 0.45, "plain": 0.9}[_mode]
    if _mode == "cover" and cover is None:
        cover = dict(xs=int(x0), xe=int(x1), y0=int(y0), y1=int(y1))
    _do_cover = (cover is not None and 0.35 <= _m < 0.60)
    if _do_cover:
        pass                              # 아래 rise 와 같은 구조로 처리
    elif gaps and _m < 0.35:
        ang = 0.0                      # 경계선 세로 — 법선은 x 축
        ca, sa = 1.0, 0.0
        gx = float(gaps[rng.randrange(len(gaps))])
        gap_side = 1 if rng.random() < 0.5 else -1
    elif _m < 0.70:
        rise = True
        ang = 90.0                     # 경계선 가로 — 법선은 y 축
        ca, sa = 0.0, 1.0
    corners = np.array([x0, y0, x1, y0, x1, y1, x0, y1], np.float64)
    d = corners[0::2] * ca + corners[1::2] * sa
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    if _do_cover:
        # cover 모드(2026-10-09 통합): 0도 사각형이 유리 전체 높이를 덮어
        # 숫자를 가린다(앞두글자=왼쪽끝 뻗음/뒤한글자=오른쪽끝/rand=칸만).
        # 어두운 판=그림자(곱), 밝은 판=하이라이트(덧) — 축의 극성 규칙.
        _mk = np.zeros((H, W), np.float32)
        cv2.rectangle(_mk, (cover["xs"], cover["y0"]),
                      (cover["xe"], cover["y1"]), 1.0, -1)
        _ksz = max(3, int((y1 - y0) * 0.05)) | 1
        soft = cv2.GaussianBlur(_mk, (_ksz, _ksz), 0) * k
        im_f = img.astype(np.float32)
        if ink is not None and float(ink) > 127:
            out = np.clip(im_f + (255.0 - im_f) * soft, 0, 255).astype(np.uint8)
        else:
            out = np.clip(im_f * (1.0 - soft), 0, 255).astype(np.uint8)
        return (out, soft) if return_field else out
    if rise:
        thr = (y0 + y1) / 2.0          # 딱 가운데 획(g세그) 높이까지
    elif gap_side is not None:
        thr = (gx - cx) * (1 if gap_side > 0 else -1)
    else:
        thr = d.min() + (1.0 - frac) * (d.max() - d.min())
    yy, xx = np.mgrid[0:H, 0:W]
    dd = (xx - cx) * ca + (yy - cy) * sa
    if rise:
        dark = dd > thr                # 아래쪽이 그늘
    elif gap_side is None:
        dark = dd < thr
    else:
        dark = dd * gap_side < thr
    hard = (dark * (1.0 - k)).astype(np.float32)
    ksz = max(3, t) | 1
    soft = cv2.GaussianBlur(hard, (ksz, ksz), 0)
    im_f = img.astype(np.float32)
    if ink is not None and float(ink) > 127:
        # 흰 글씨 LCD — 그늘 쪽을 흰 방향으로 끌어올린다(하얀 그림자)
        out = np.clip(im_f + (255.0 - im_f) * soft, 0, 255).astype(np.uint8)
    else:
        out = np.clip(im_f * (1.0 - soft), 0, 255).astype(np.uint8)
    return (out, soft) if return_field else out


def add_shadow_streak(img, rng, box, ink=None, return_field=False, apply=True):
    """긴 사각형 그림자 레이어(2026-10-09 사람: "레이어로 긴 사각형을 만들어
    LCD 위에 랜덤으로 투영" — 손가락·이물의 캐스트 그림자). 중심·각도·길이·
    폭·깊이·경계 부드러움을 전부 랜덤으로 뽑아 회전 사각형 마스크를 얹는다.
    극성은 밴드 그림자와 같다 — 잉크 방향(흰 글씨면 흰 그림자).

    apply=False 는 실험 옵션(render_options["lcd_glass_reflect"].legacy_off,
    157차 2026-12-05)용 — 난수 7개를 **같은 순서로 전부 소비**하고 픽셀은 그대로
    돌려준다. 기본 True 는 기존 호출과 바이트 동일이다(157차 바이트 앵커 8표본).
    """
    import math
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    diag = float(np.hypot(x1 - x0, y1 - y0))
    L = rng.uniform(0.5, 2.0) * diag                 # 길이
    wdt = rng.uniform(0.3, 1.5) * float(y1 - y0)     # 폭
    ang = rng.uniform(0, 180)
    cx = rng.uniform(x0, x1)
    cy = rng.uniform(y0 - 0.5 * (y1 - y0), y1 + 0.5 * (y1 - y0))
    k = rng.uniform(0.30, 0.70)                      # 깊이
    t = int(rng.uniform(8, 50))                      # 경계 부드러움
    if not apply:
        # 지원 0 짜리 필드를 돌려준다 — 소비 기록은 호출자 플래그가 대신한다.
        return (img, np.zeros((H, W), np.float32)) if return_field else img
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    ux, uy = ca * L / 2, sa * L / 2                  # 길이 방향 반
    vx, vy = -sa * wdt / 2, ca * wdt / 2             # 폭 방향 반
    quad = np.array([[cx - ux - vy, cy - uy - vx],
                     [cx + ux - vy, cy + uy - vx],
                     [cx + ux + vy, cy + uy + vx],
                     [cx - ux + vy, cy - uy + vx]], np.int32)
    mask = np.zeros((H, W), np.float32)
    cv2.fillConvexPoly(mask, quad, 1.0)
    ksz = max(3, t) | 1
    soft = cv2.GaussianBlur(mask, (ksz, ksz), 0) * k
    im_f = img.astype(np.float32)
    if ink is not None and float(ink) > 127:
        out = np.clip(im_f + (255.0 - im_f) * soft, 0, 255).astype(np.uint8)
    else:
        out = np.clip(im_f * (1.0 - soft), 0, 255).astype(np.uint8)
    return (out, soft) if return_field else out


def add_band_reflection(img, rng, box, return_field=False):
    """밴드 직격 반사광 — 경계가 숫자줄을 가로질러 밝게 '씻는다'.

    1709(상단 반사가 125 를 반쯤 지움)·2048·501·525 재현 — gen1_v1 잔여 실패의
    한 갈래. add_band_shadow 의 밝은 짝이다. 물리가 다르다: 그림자는 곱셈
    (어두운 쪽 계수), 스펙큘러는 덧셈(밝은 쪽을 255 쪽으로 끌어올림)이라
    잉크는 그대로 두고 배경만 밝아져 명도차가 좁아진다.
    """
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    # 강도·커버 — 2026-10-05 사람 눈검 2차(병치판): "조금만 더 감싸거나
    # 100% 감싸면 실촬과 비슷해질 것 같다" + 시각 확인 "REAL 은 2/3~전체를
    # 덮는데 합성은 절반±". 커버 하한을 0.70 으로 올리고 강도도 함께.
    k = rng.uniform(0.45, 0.80)          # 씻는 강도(밝기 상한 이동 비)
    t = int(rng.uniform(10, 40))
    # 경계 방향 — 실촬 광택은 세로 띠(1709)·대각선(2048)·전면(501)으로
    # 다양하다. 균일 리프트만 내면 '대각선 밝은 반쪽' 한 종류로 쏠린다(1차
    # 병치판에서 6판 중 5판이 같은 결). 세로/가로/대각선을 이산으로 섞는다.
    ang = (0.0, 90.0, rng.uniform(0, 180))[rng.randrange(3)]
    # 밴드 상자 중 밝은 쪽 면적 비. 1.0 은 경계가 밴드를 완전히 벗어나
    # 숫자줄 전체가 균일하게 씻기는 것 — 501 의 전면 광택 세척 재현.
    frac = rng.uniform(0.70, 1.00)
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    corners = np.array([x0, y0, x1, y0, x1, y1, x0, y1], np.float64)
    d = corners[0::2] * ca + corners[1::2] * sa
    thr = d.min() + (1.0 - frac) * (d.max() - d.min())
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    yy, xx = np.mgrid[0:H, 0:W]
    dd = (xx - cx) * ca + (yy - cy) * sa
    bright = (dd > thr).astype(np.float32)
    ksz = max(3, t) | 1
    soft = cv2.GaussianBlur(bright, (ksz, ksz), 0)
    f = img.astype(np.float32)
    out = np.clip(f + soft * k * (255.0 - f), 0, 255).astype(np.uint8)
    return (out, soft * k) if return_field else out


def add_reflection_stripe(img, rng):
    """선형 반사 줄무늬 — 폭 3~12px, 대각선의 0.3~0.9배 길이, 밝기 +30~90.

    488(거울 반사의 희미한 선을 세그먼트로 오인)·845(반사광 155→1559) 재현.
    포화(255) 는 클리프 — 실제로도 채도된 반사광은 하얗게 붕괴된다.
    """
    H, W = img.shape[:2]
    w = rng.uniform(3, 12)                              # 폭(px)
    ln = rng.uniform(0.3, 0.9) * (W * W + H * H) ** 0.5  # 길이(px)
    ang = rng.uniform(0, 180)
    cx, cy = rng.uniform(0, W), rng.uniform(0, H)
    add = rng.uniform(30, 90)
    yy, xx = np.mgrid[0:H, 0:W]
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    du = (xx - cx) * ca + (yy - cy) * sa     # 줄 방향 좌표
    dv = -(xx - cx) * sa + (yy - cy) * ca    # 줄 법선 좌표
    prof = np.exp(-(dv ** 2) / (2 * (w / 2) ** 2))       # 폭 방향 가우시안
    taper = np.clip(1.0 - (np.abs(du) / (ln / 2)) ** 2, 0, 1)  # 길이 방향 테이퍼
    return np.clip(img.astype(np.float32) + add * prof * taper,
                   0, 255).astype(np.uint8)


def add_glass_highlight(img, rng, glass_quad, band_quad):
    """Project a sharp light and reflected object onto the LCD glass.

    Quads are in the final frame, TL/TR/BR/BL. LCD transmission and light
    reflected by the glass are combined in linear light. The LCD image and its
    geometry are never warped a second time.
    """
    surface = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    glass = np.asarray(glass_quad, dtype=np.float32)
    to_surface = cv2.getPerspectiveTransform(glass, surface)
    band = cv2.perspectiveTransform(np.asarray([band_quad], np.float32), to_surface)[0]
    row_top, row_bottom = np.clip(
        [(band[0, 1] + band[1, 1]) / 2, (band[2, 1] + band[3, 1]) / 2], 0, 1)
    row_height = float(row_bottom - row_top)
    if row_height < 0.025:
        return img, None

    h, w = img.shape
    x0, y0 = np.maximum(np.floor(glass.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(glass.max(axis=0)).astype(int) + 1, [w, h])
    if x0 >= x1 or y0 >= y1:
        return img, None

    yy, xx = np.mgrid[y0:y1, x0:x1]
    points = np.stack((xx, yy), axis=-1).astype(np.float32)
    uv = cv2.perspectiveTransform(points.reshape(1, -1, 2), to_surface)
    u, v = uv.reshape(*xx.shape, 2).transpose(2, 0, 1)
    inside_glass = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)

    # The upper edge of the reflected object runs beneath the light.
    # The object extends below the glass, hiding its lower edge.
    line_y = min(float(row_top + rng.uniform(0.67, 0.88) * row_height), 0.94)
    tilt = rng.uniform(-0.018, 0.018)
    dy = v - line_y - tilt * (u - 0.5)
    object_right = rng.uniform(0.48, 0.68)
    radius = rng.uniform(0.035, 0.065)
    center_x = (object_right - 0.14) / 2
    half_width = (object_right + 0.14) / 2
    qx = np.abs(u - center_x) - half_width + radius
    qy = np.abs(dy - 0.58) - 0.58 + radius
    distance = (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
                + np.minimum(np.maximum(qx, qy), 0) - radius)
    silhouette = np.clip(0.5 - distance / 0.009, 0, 1)

    # Broadband glow is weak; the narrow core carries the visible specular
    # line. Let the core run slightly past the object's shoulder.
    core_width = float(row_height * rng.uniform(0.010, 0.018))
    strength = rng.uniform(0.68, 0.95)
    core = np.exp(-0.5 * (dy / core_width) ** 2)
    halo = np.exp(-0.5 * (dy / (core_width * 2.8)) ** 2)
    line_end = object_right + rng.uniform(0.025, 0.08)
    taper = np.clip((line_end - u) / 0.055, 0, 1)
    reflected_light = taper * (strength * core + 0.09 * halo)
    active = inside_glass & ((reflected_light > 0.001) | (silhouette > 0))
    if not active.any():
        return img, None

    source = img[y0:y1, x0:x1]
    encoded = source[active].astype(np.float32) / 255
    transmitted = np.where(encoded <= 0.04045, encoded / 12.92,
                           ((encoded + 0.055) / 1.055) ** 2.4)
    reflection = silhouette[active] * rng.uniform(0.49, 0.64)
    # A dark reflected object contributes little light while allowing the
    # display's own light through. A faint round glint gives it surface detail.
    glint = 0.05 * np.exp(-0.5 * (((u - (object_right - 0.14)) / 0.023) ** 2
                                 + ((dy - 0.10) / 0.021) ** 2))
    reflected_scene = 0.012 + glint[active]
    light = np.clip(transmitted * (1 - reflection)
                    + reflected_scene * reflection + reflected_light[active], 0, 1)
    encoded = np.where(light <= 0.0031308, light * 12.92,
                       1.055 * light ** (1 / 2.4) - 0.055)
    out = img.copy()
    region = out[y0:y1, x0:x1]
    region[active] = np.rint(encoded * 255).astype(np.uint8)
    return out, dict(core_width=float(core_width), strength=float(strength),
                     line_y=line_y, tilt=tilt, line_end=float(line_end),
                     object_right=float(object_right), reflection_pixels=int(active.sum()))


def apply_shear(img, rng):
    """shear(이탤릭) — x 방향 −0.25~+0.25. 101(숫자가 이탤릭체) 재현.

    참고: 7seg-image-generator(Apache-2.0)는 −10~30° 를 쓴다(±0.25 ≈ ∓14°).
    """
    H, W = img.shape[:2]
    sh = rng.uniform(-0.25, 0.25)
    M = np.float32([[1, sh, -sh * H / 2], [0, 1, 0]])
    return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)


def apply_keystone(img, rng):
    """키스톤 — 네 모서리를 화면 폭·높이의 0~6% 안에서 안쪽으로 밀어 원근 흉내."""
    H, W = img.shape[:2]
    fx = [rng.uniform(0, 0.06) for _ in range(4)]
    fy = [rng.uniform(0, 0.06) for _ in range(4)]
    src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    dst = np.float32([
        [fx[0] * W, fy[0] * H],
        [(W - 1) - fx[1] * W, fy[1] * H],
        [(W - 1) - fx[2] * W, (H - 1) - fy[2] * H],
        [fx[3] * W, (H - 1) - fy[3] * H],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)


def render_screen(value, rng, size=(320, 160)):
    """[폐기 경로 — 현행 파이프라인이 부르지 않는다]

    구세대 독립 굽기 파이프라인(synth_lcd 단독)의 유해다. 현행 코퍼스는
    전부 synth_panel.render_panel → build_synth_coco 로 굽는다. 값 숫자
    확인은 synth_profiles._glyph_mask 경로로 할 것(2026-10-04 정리).
    """
    W, H = size
    label = str(value)
    panel = int(rng.uniform(150, 215))
    img = np.full((H, W), panel, dtype=np.uint8)
    # 패널 밖(베젤) — 화면 가장자리에 어두운 띠
    bez = int(rng.uniform(2, 8))
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), int(rng.uniform(40, 90)), thickness=bez)

    # 극성: 정상(밝은 패널+어두운 숫자) / 반전(어두운 패널+밝은 숫자)
    polarity = rng.random() < 0.5
    if polarity:
        panel = int(rng.uniform(35, 95))
        ink_digit = int(rng.uniform(185, 245))
        ink_small = int(rng.uniform(150, 210))
    else:
        panel = int(rng.uniform(150, 215))
        ink_digit = int(rng.uniform(20, 90))
        ink_small = int(rng.uniform(60, 130))

    # 숫자 행: 우측 정렬 블록, 위쪽 45~75% 높이
    dh = int(H * rng.uniform(0.30, 0.42))
    dw = int(dh * 0.58)
    y0 = int(H * rng.uniform(0.10, 0.30))
    n = len(label)
    block_w = n * dw + int(dw * 0.25 * (n - 1))
    x0 = W - int(W * rng.uniform(0.04, 0.12)) - block_w
    ink = (ink_digit, ink_digit, ink_digit) if False else (ink_digit,)
    xcur = x0
    for i, ch in enumerate(label):
        wj = int(dw * rng.uniform(0.88, 1.12))
        draw_digit(img, xcur, y0, wj, dh, ch, ink_digit)
        xcur += wj + int(dw * 0.25)

    # 소수점 (10% 확률, 마지막 자리 뒤)
    if rng.random() < 0.10:
        r = max(2, dh // 10)
        px = x0 + block_w + int(dw * 0.1)
        py = y0 + dh - r * 2
        cv2.rectangle(img, (px, py), (px + r * 2, py + r * 2), ink_digit, -1)

    # 시간 줄 (아래, 작게) — 70% 확률
    # 간격은 붙은 배치부터 띄어진 배치까지 뽑는다(2026-09-28) — 예전 상수
    # 0.04H 하나로는 '밴드 바로 아래에 붙은 시간줄'이 안 나왔고, atone_s0 가
    # 실촬에서 시간줄을 밴드로 흡수했다(1091 관찰). 네거티브는 이 간격축이 준다.
    if rng.random() < 0.7:
        th = int(dh * rng.uniform(0.30, 0.45))
        ty = y0 + dh + int(H * rng.uniform(0.015, 0.10))
        tx = int(W * rng.uniform(0.06, 0.30))
        hh = f"{rng.randint(0,23):02d}:{rng.randint(0,59):02d}"
        put_7seg_text(img, tx, ty, int(W * rng.uniform(0.28, 0.45)), th, hh, ink_small)
        if rng.random() < 0.5:
            put_small_text(img, tx + int(W * 0.25), ty, "DAY", th, ink_small)

    # 단위 텍스트 (오른쪽 or 아래, 80% 확률)
    if rng.random() < 0.8:
        uh = max(9, int(dh * rng.uniform(0.18, 0.32)))
        if rng.random() < 0.5:
            put_small_text(img, x0 + block_w + 4, y0 + dh - uh, "mg/dL", uh, ink_small)
        else:
            put_small_text(img, int(W * 0.62),
                           y0 + dh + int(H * rng.uniform(0.015, 0.10)),
                           "mg/dL", uh, ink_small)

    # mem 표시 (가끔, 좌상단)
    if rng.random() < 0.35:
        put_small_text(img, int(W * 0.08), int(H * 0.08), "mem", max(8, int(dh * 0.25)), ink_small)

    # 노이즈·블러·밝기
    img = np.clip(img.astype(np.float32)
                  + np.random.normal(0, rng.uniform(2, 9), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (5, 5), rng.uniform(0.5, 1.2))
    a = rng.uniform(0.75, 1.25)
    b = rng.uniform(-25, 25)
    img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)

    # 광택(스페큘러) 블롭 — 유리 반사 흉내
    for _ in range(rng.randint(0, 2)):
        ex, ey = rng.randint(0, W - 1), rng.randint(0, H - 1)
        ax, ay = rng.randint(W // 12, W // 5), rng.randint(H // 12, H // 5)
        ang = rng.uniform(0, 180)
        glare_val = int(min(255, panel + rng.uniform(50, 100)))
        ov = rng.uniform(0.15, 0.3)
        m = np.zeros((H, W), np.float32)
        cv2.ellipse(m, (ex, ey), (ax, ay), ang, 0, 360, 1, -1)
        m *= ov
        img = np.clip(img.astype(np.float32) * (1 - m) + glare_val * m,
                      0, 255).astype(np.uint8)

    # 비네팅 — 가장자리 살짝 어둡게
    yy, xx = np.mgrid[0:H, 0:W]
    d2 = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    vig = 1.0 - rng.uniform(0.08, 0.22) * d2
    img = np.clip(img.astype(np.float32) * vig, 0, 255).astype(np.uint8)

    # G27 실화면화 네 요소 — 조명(그림자·반사) 뒤 기하(shear·키스톤) 순서.
    if rng.random() < 0.35:
        img = add_local_shadow(img, rng)
    if rng.random() < 0.30:
        img = add_reflection_stripe(img, rng)
    if rng.random() < 0.20:
        img = apply_shear(img, rng)
    if rng.random() < 0.25:
        img = apply_keystone(img, rng)

    # 미세 회전 — 촬영 기울기 흉내
    if rng.random() < 0.7:
        ang = rng.uniform(-1.5, 1.5)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
        img = cv2.warpAffine(img, M, (W, H),
                             borderValue=int(rng.uniform(30, 80)))
    return img, label


def generate(count, seed0, out_dir, size=(320, 160)):
    import json
    rng = random.Random(seed0)
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels = {}
    for i in range(count):
        val = rng.randint(30, 511)
        img, label = render_screen(val, rng, size)
        p = out / "images" / f"synth_{seed0}_{i}.png"
        cv2.imwrite(str(p), img)
        labels[f"synth_{seed0}_{i}"] = label
    (out / f"labels_{seed0}.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"generated {count} → {out}")


if __name__ == "__main__":
    import sys
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out = sys.argv[3] if len(sys.argv) > 3 else r"D:\Project\sugarScan\assets_dev\train\synth_screens"
    generate(count, seed, out)
