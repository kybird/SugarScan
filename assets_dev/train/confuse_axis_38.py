"""38차 — 혼동 영역 단일축 (2026-11-25, 기본 꺼짐·짝 지향).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 19:46 지시(원문):
"38차 방향은 (나) 혈당 밴드 후보 생성이다. 첫 제출은 합성기 단일축 설계 및 작은 쌍 렌더 QA까지 승인한다. 축은 동일 LCD
또는 기기 바로 주변에 있는 시간·날짜·기기 인쇄 숫자처럼, 실제 혈당 줄과 혼동되는 비혈당 숫자 문맥이다. 동일 시드의 A/B에서
기기·혈당값·혈당층 픽셀·정답 위치·각도·스케일·배경·광학 노이즈를 고정하고 B에서만 혼동 영역에 숫자 형태를 렌더링한다.
A는 동일 위치·명도·면적에 비문자 패턴을 둔다. … 본 실험에서 바꾸는 것은 합성 장면의 혼동 영역뿐이다. 실제 사진·패치
복제 금지, 위치 충돌이나 정답 영역 픽셀 손상은 실패로 세고 숨기지 않는다. 실제 훈련 입력에서 A/B 차이가 남는지 확인한다."

기존 생성기와 다른 점(코드 경로, synth_panel.py):
- LCD 의 시간·날짜·단위 줄은 aux_h = 0.17·dh 로 고정된 작은 글자다(2150 줄). 이 축의 lcd 영역은 그보다 큰
  0.60~0.30·dh 숫자를 **같은 LCD 의 빈 자리**에 놓는다(빈 자리가 없으면 no_room 실패로 센다).
- "경쟁 인쇄"(2732 줄, GEN2)는 숫자가 **아닌** 큰 글자(GREEN 등)로 "큰 글자 ≠ 밴드"를 가르친다. 이 축은 숫자 형태다.
- DISTRACT_LAYER 의 print·seg7 계열(3915·3972 줄)은 책상 위 소품을 캔버스 전역에 무작위로 놓으며 짝이 없다. 이 축은
  같은 시드의 A/B 가 자리·크기·명도·면적이 같고 내용만 다르다.
- 24차 순위 손실(train_rank_ab.py)은 같은 장면에서 선택자의 손실만 바꾼다. 이 축은 장면의 혼동 영역만 바꾼다.

두 팔(같은 시드, 같은 spec 키):
- B `arm="digits"`: 혼동 영역에 7세그 숫자(lcd) 또는 인쇄 숫자(bezel)를 그린다.
- A `arm="pattern"`: 같은 잉크 상자에 45° 빗금을 같은 잉크값, 잉크 픽셀(또는 반올림 픽셀 가중 면적)이 ±5% 안으로
  들어오도록 두께·간격을 맞춰 그린다 — 비문자 패턴.
혼동 영역: `region="lcd"`(액정 빈 자리 — 밴드 아래·위·왼쪽·오른쪽 후보를 뽑은 순서로, 높이는 0.60→0.30·dh 사다리,
  유리 안·기존 요소·밴드와 안 겹치는 첫 후보) 또는 `region="bezel"`(유리 바로 바깥 베젤 띠의 가장 넓은 빈 가로구간).
  어느 쪽도 자리가 없으면 `no_room`.
난수는 `_oseed ^ CONFUSE_SEED` 파생 스트림만 쓴다 — 장면의 다른 난수 흐름은 한 칸도 안 밀린다. placer 에 예약하지
않는다(두 팔의 rects 기록이 같아야 한다). 실제 사진·패치는 쓰지 않는다(숫자는 생성기의 7세그·Hershey 글꼴).
"""
import random

import cv2
import numpy as np

CONFUSE_SEED = 0x3C0F5EED
REGIONS = ("lcd", "bezel")
LCD_H_LADDER = (0.60, 0.50, 0.40, 0.30)      # 혼동 숫자 높이 / 혈당 숫자 높이 — 큰 쪽부터 맞는 첫 값
KINDS = ("time", "date", "number")
POS = ("below", "above", "left", "right")
TOL = 0.05                                     # 빗금 면적을 숫자 잉크 면적의 ±5% 안으로


def _text(rng, kind):
    if kind == "time":
        return f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"
    if kind == "date":
        return f"{rng.randint(1, 12)}-{rng.randint(1, 31):02d}"
    return f"{rng.randint(10, 599)}"


def plan(spec, oseed):
    """문자열 종류·내용·후보 순서를 정한다 — 팔과 무관하게 같은 난수 소비 순서다."""
    rng = random.Random(oseed ^ CONFUSE_SEED)
    region = spec.get("region") or rng.choice(REGIONS)
    kind = spec.get("kind") or rng.choice(KINDS)
    text = _text(rng, kind)
    order = list(POS)
    rng.shuffle(order)
    return dict(region=region, kind=kind, text=text, order=order, ladder=[spec["h_frac"]] if spec.get("h_frac") else list(LCD_H_LADDER))


def ink_box(draw, w, h):
    """draw(canvas, ox, oy) 가 (ox, oy) 를 글자 원점으로 그릴 때 잉크 픽셀 수와 원점 기준 잉크 상자를 돌린다."""
    c = np.zeros((h, w), np.uint8)
    ox, oy = 2 * (h // 8) + 8, 2 * (h // 8) + 8
    draw(c, ox, oy)
    ys, xs = np.nonzero(c)
    if not len(xs):
        return 0, None
    return int(len(xs)), [int(xs.min() - ox), int(ys.min() - oy), int(xs.max() - ox) + 1, int(ys.max() - oy) + 1]


def fit_stripes(bw, bh, target, th0, aa=False):
    """bw×bh 상자에 45° 빗금을 그린다. 두께(th0 부터 +6 까지)와 간격(이분 탐색)을 바꿔 잉크량을 target 의 ±TOL 안에
    맞춘다. 반환 (평면 0..1 float32, 두께, 간격, 잉크량, 맞춤 여부)."""
    c = np.zeros((bh, bw), np.float32)
    best = None
    lt = cv2.LINE_AA if aa else cv2.LINE_8
    for th in range(int(th0), int(th0) + 7):
        def paint(sp):
            c[:] = 0
            d = -bh
            while d < bw + bh:
                cv2.line(c, (d, bh - 1), (d + bh, 0), 1.0, th, lt)
                d += sp
            return float(c.sum())
        lo, hi = th + 1, bw + bh
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if paint(mid) > target:
                lo = mid
            else:
                hi = mid
        for sp in (lo, hi):
            n = paint(sp)
            if best is None or abs(n - target) < abs(best[3] - target):
                best = (c.copy(), th, sp, n)
        if abs(best[3] - target) <= TOL * target:
            break
    c[:, :] = best[0]
    return c, best[1], best[2], best[3], bool(abs(best[3] - target) <= TOL * target)


def lcd_plan(pl, ctx):
    """액정 빈 자리 — 높이 사다리(큰 쪽부터)×후보 순서에서 유리 안이고 기존 요소·밴드와 안 겹치는 첫 후보."""
    px0, py0, px1, py1 = ctx["glass"]
    x0, y0, fw, dh = ctx["band"]
    bl, bt, br, bb = ctx["band_ext"]
    dm = lambda ch, hh: ctx["glyph_mask"](ch, ctx["variant"], hh)
    gap = max(4, int(0.08 * dh))
    m = max(3, int(0.04 * dh))
    for hf in pl["ladder"]:
        h = max(8, int(round(dh * hf)))
        t = max(2, int(round(h * ctx["seg_w"])))
        m8 = dm("8", h)
        dw = int(m8.shape[1]) if m8 is not None else None
        box_w = int(ctx["seg_text_width"](pl["text"], h, ctx["slant"], dw)) + 2 * t + 6
        box_h = int(h * 1.45) + 2 * t + 6
        yb = max(bb + gap, py1 - m - box_h)          # 밴드 아래: 유리 바닥에 붙인다(자리가 모자라면 밴드와 겹쳐 탈락)
        ya = max(py0 + m, bt - gap - box_h)          # 밴드 위
        cands = dict(below=[((px1 - box_w) // 2, yb), (px0 + m, yb), (px1 - m - box_w, yb)],
                     above=[((px1 - box_w) // 2, ya), (px0 + m, ya), (px1 - m - box_w, ya)],
                     left=[(px0 + m, bt), (px0 + m, ya)], right=[(br + gap, bt), (br + gap, ya)])
        for name in pl["order"]:
            for cx, cy in cands[name]:
                if ctx["placer"]._fits(cx - m, cy - m, cx + box_w + m, cy + box_h + m):
                    return dict(h=h, t=t, dw=dw, dm=dm, x=int(cx), y=int(cy), box=[0, 0, box_w, box_h], pos=name, h_frac=hf)
    return None


def bezel_plan(pl, img, ctx):
    """유리 바로 바깥 베젤 띠(아래·위)의 가장 넓은 빈 가로구간 — 몸체색과 28 이상 다른 열이 하나라도 있으면 사용 중."""
    _py0, _py1, H, W = ctx["glass"][1], ctx["glass"][3], ctx["H"], ctx["W"]
    for name in (("bottom", "top") if pl["order"][0] in ("below", "right") else ("top", "bottom")):
        sy0, sy1 = (0, _py0) if name == "top" else (_py1, H)
        if sy1 - sy0 < 12:
            continue
        scale = max(8, int((sy1 - sy0) * 0.60)) / 22.0
        (tw, th), bl = cv2.getTextSize(pl["text"], ctx["font"], scale, 1)
        th, bl, pad = int(th), int(bl), 3
        if th + bl + 2 * pad > sy1 - sy0 or tw + 2 * pad > W:
            continue
        used = (np.abs(img[sy0 + 2:sy1 - 2].astype(np.int32) - ctx["body_col"]) > 28).any(axis=0)
        runs, s = [], None
        for x in range(W + 1):
            blank = x < W and not used[x]
            if blank and s is None:
                s = x
            if not blank and s is not None:
                runs.append((s, x))
                s = None
        runs = [r for r in runs if r[1] - r[0] >= tw + 2 * pad]
        if not runs:
            continue
        rx0, rx1 = max(runs, key=lambda r: (r[1] - r[0], -r[0]))
        x = rx0 + (rx1 - rx0 - tw) // 2
        base = sy0 + (sy1 - sy0 - (th + bl)) // 2 + th
        bink = (ctx["profile"].get("bezel") or {}).get("ink")
        ink = int(bink) if bink is not None else (int(ctx["bg_col"] * 0.6) if ctx["body_col"] > 110 else int(min(255, ctx["body_col"] + 70)))
        return dict(scale=scale, x=int(x), y=int(base - th - pad), base=int(base), box=[0, 0, int(tw) + 2 * pad, th + bl + 2 * pad],
                    pos=name, ink=ink, run=[int(rx0), int(rx1)])
    return None


def confuse_apply(spec, img, oseed, ctx):
    """훅 본체(액정 요소 뒤·광학 앞). 두 팔이 같은 plan(문자열·순서)에서 같은 자리·크기를 얻고 그리는 내용만 다르다.
    기록은 spec["_result"] 에 남긴다 — status 는 placed 또는 no_room."""
    if spec.get("region") == "rows":
        return rows_result(spec, ctx)
    pl = plan(spec, oseed)
    res = dict(arm=spec["arm"], region=pl["region"], kind=pl["kind"], text=pl["text"], status="no_room",
               glass_hook=[float(v) for v in ctx["glass"]])
    p = lcd_plan(pl, ctx) if pl["region"] == "lcd" else bezel_plan(pl, img, ctx)
    if p is not None:
        x, y, (bw, bh) = p["x"], p["y"], (p["box"][2], p["box"][3])
        before = img[y:y + bh, x:x + bw].astype(np.float64)
        if pl["region"] == "lcd":
            ink = int(ctx["ink_small"])

            def draw(c, ox, oy):
                ctx["seg_text"](c, ox, oy, pl["text"], p["h"], ink, thick=p["t"], slant=ctx["slant"], digit_mask=p["dm"], digit_w=p["dw"])
            target, _box = ink_box(draw, bw + 4 * p["t"] + 8, bh + 4 * p["t"] + 8)
            if spec["arm"] == "digits":
                draw(img, x, y)
                drawn, th, sp, ok = target, p["t"], None, True
            else:
                c, th, sp, drawn, ok = fit_stripes(bw, bh, max(1, target), p["t"], aa=False)
                reg = img[y:y + bh, x:x + bw]
                reg[c[:reg.shape[0], :reg.shape[1]] > 0.5] = ink
            extra = dict(h=int(p["h"]), h_frac=float(p["h_frac"]), ink=ink, pos=p["pos"])
        else:
            ink = int(p["ink"])
            scr = np.full((bh, bw), ctx["body_col"], np.uint8)
            cv2.putText(scr, pl["text"], (3, p["base"] - y), ctx["font"], p["scale"], ink, 1, cv2.LINE_AA)
            target = float(np.abs(scr.astype(np.float64) - ctx["body_col"]).sum() / max(1.0, abs(ink - ctx["body_col"])))
            if spec["arm"] == "digits":
                cv2.putText(img, pl["text"], (x + 3, p["base"]), ctx["font"], p["scale"], ink, 1, cv2.LINE_AA)
                drawn, th, sp, ok = target, None, None, True
            else:
                c, th, sp, drawn, ok = fit_stripes(bw, bh, max(1.0, target), max(1.0, p["scale"] * 1.6), aa=True)
                reg = img[y:y + bh, x:x + bw]
                reg[:] = np.clip(before * (1 - c) + ink * c, 0, 255).astype(np.uint8)
            extra = dict(scale=float(p["scale"]), ink=ink, pos=p["pos"], run=p["run"])
        res.update(status="placed", rect_panel=[x, y, x + bw, y + bh], ink_px=float(target), drawn_px=float(drawn), matched=bool(ok),
                   stripe=(None if th is None else [int(th), None if sp is None else int(sp)]),
                   mean_before=float(before.mean()), mean_after=float(img[y:y + bh, x:x + bw].astype(np.float64).mean()), **extra)
    spec["_result"] = res


ROW_KEYS = ("time", "date")                   # 보조 줄 종류 이름에 이것이 들어가면 시간·날짜 줄이다


def row_keys(spec):
    return tuple(spec.get("rows") or ROW_KEYS)


def row_pattern(img, x, y, text, h, ink, name="", heights=None, thick=None, slant=0.0,
                digit_mask=None, digit_w=None, lcd_text=None, seg_text_width=None, log=None, probe=None):
    """rows 영역의 A 팔 — 보조 줄 한 줄을 글자 대신 빗금으로 그린다. 자리·높이·너비·잉크값은 숫자 팔과 같다.
    숫자 팔과 같은 함수로 스크래치 캔버스에 숫자를 먼저 그려 잉크 상자와 잉크 픽셀 수를 얻는다(probe 가 있으면
    그것을 쓴다 — aux_probe 가 같은 것을 이미 재었다). 반환은 그은 폭."""
    t = thick or max(2, int(round(h * 0.11)))
    w = int(seg_text_width(text, h, slant, digit_w))
    if heights is not None:
        heights.add(h)
    if probe is not None and probe.get("box"):
        box, target = probe["box"], int(probe["ink_px"])
    else:
        sw, sh = w + 4 * t + 8, int(h * 1.6) + 4 * t + 8
        ox, oy = 2 * t + 4, 2 * t + 4
        scratch = np.zeros((sh, sw), np.uint8)
        lcd_text(scratch, ox, oy, text, h, ink, name, None, thick, slant, digit_mask, digit_w)
        ys, xs = np.nonzero(scratch)
        if not len(xs):
            return w
        box = [int(xs.min() - ox), int(ys.min() - oy), int(xs.max() - ox) + 1, int(ys.max() - oy) + 1]
        target = int(len(xs))
    c, th, sp, drawn, ok = fit_stripes(box[2] - box[0], box[3] - box[1], max(1, target), t, aa=False)
    reg = img[y + box[1]:y + box[3], x + box[0]:x + box[2]]
    reg[c[:reg.shape[0], :reg.shape[1]] > 0.5] = ink
    if log is not None:
        log.append(dict(kind=str(name), text=text, h=int(h), rect_panel=[int(x + box[0]), int(y + box[1]), int(x + box[2]), int(y + box[3])],
                        ink=int(ink), ink_px=target, drawn_px=int(drawn), matched=bool(ok)))
    return w


def rows_result(spec, ctx):
    """rows 영역 기록 — 시간·날짜 줄은 그리는 자리에서 처리되므로(aux_probe·row_pattern) 여기서는 그리기 로그를
    정리한다. skipped 는 GT 밴드 상자 또는 혈당 숫자 획과 닿아 **두 팔 공통으로 빼진** 줄이다(실패로 센다)."""
    keys = row_keys(spec)
    log = spec.get("_aux_drawn", [])
    is_row = lambda r: any(k in r["kind"] for k in keys)
    live = [r for r in log if is_row(r) and r.get("rect_body") and not r.get("skip")]
    skipped = [r for r in log if is_row(r) and r.get("rect_body") and r.get("skip")]
    spec["_result"] = dict(
        arm=spec["arm"], region="rows", status="rows" if live else ("skipped" if skipped else "no_room"),
        aux_h_frac=spec.get("aux_h_frac"), glass_hook=[float(v) for v in ctx["glass"]],
        rows=[dict(kind=r["kind"], text=r["text"], rect_panel=[float(v) for v in r["rect_body"]], ink_px=r["ink_px"], h=r["h"],
                   glyph_hit_px=r["glyph_hit_px"], gt_touch=r["gt_touch"]) for r in live],
        skipped=[dict(kind=r["kind"], text=r["text"], rect_panel=[float(v) for v in r["rect_body"]], reason=r["skip"]) for r in skipped],
        rows_drawn=spec.get("_rows_drawn", []))


def aux_probe(img, x, y, text, h, ink, name="", heights=None, thick=None, slant=0.0, digit_mask=None, digit_w=None,
              lcd_text=None, seg_text_width=None, stroke_plane=None, gt_rect=None, region_rows=False):
    """보조 글자 한 번의 그리기를 스크래치에 먼저 그려 잉크 상자·잉크 픽셀 수, 혈당 숫자 획(stroke_plane>0)과의
    픽셀 겹침, GT 밴드 상자(gt_rect) 접촉을 재고 로그한다(둘 다 잉크 픽셀 +2px 기준). region_rows 면 잉크가 GT 밴드
    상자나 획 픽셀과 닿는 줄에 skip 을 표시한다 — 호출부가 두 팔 공통으로 그 줄을 빼고, QA 는 실패로 센다."""
    t = thick if thick is not None else max(2, int(round(h * 0.11)))
    w = int(seg_text_width(text, h, slant, digit_w))
    rec = dict(kind=str(name), text=str(text), h=int(h), width=int(w), region_row=bool(region_rows))
    sw, sh = w + 4 * t + 8, int(h * 1.6) + 4 * t + 8
    ox, oy = 2 * t + 4, 2 * t + 4
    scratch = np.zeros((sh, sw), np.uint8)
    lcd_text(scratch, ox, oy, text, h, ink, name, None, thick, slant, digit_mask, digit_w)
    ys, xs = np.nonzero(scratch)
    if not len(xs):
        rec["empty"] = True
        return rec
    box = [int(xs.min() - ox), int(ys.min() - oy), int(xs.max() - ox) + 1, int(ys.max() - oy) + 1]
    m = scratch[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0
    # 실제 잉크 픽셀(+2px 번짐 여유 — 몸체 이미지가 뒤에서 축소·워프되며 잉크가 1px 정도 번진다)로 잰다.
    md = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    X0, Y0 = x + box[0], y + box[1]
    sp = stroke_plane[Y0:Y0 + box[3] - box[1], X0:X0 + box[2] - box[0]] if stroke_plane is not None else None
    hit = int((md & (sp > 0)).sum()) if sp is not None and sp.shape == md.shape else -1
    gx0, gy0, gx1, gy1 = gt_rect
    gtm = np.zeros_like(md)
    cx0, cy0 = max(gx0 - X0, 0.0), max(gy0 - Y0, 0.0)
    cx1, cy1 = min(gx1 - X0, float(md.shape[1])), min(gy1 - Y0, float(md.shape[0]))
    if cx1 > cx0 and cy1 > cy0:
        gtm[int(np.floor(cy0)):int(np.ceil(cy1)), int(np.floor(cx0)):int(np.ceil(cx1))] = True
    touch_px = int((md & gtm).sum())
    rec.update(rect_body=[int(X0), int(Y0), int(X0 + box[2] - box[0]), int(Y0 + box[3] - box[1])], ink_px=int(len(xs)),
               glyph_hit_px=hit, gt_touch_px=touch_px, gt_touch=bool(touch_px > 0), box=box)
    if region_rows and (touch_px > 0 or hit != 0):
        rec["skip"] = "gt_touch" if touch_px > 0 else "glyph_hit"
    return rec
