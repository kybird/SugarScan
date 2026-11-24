"""합성기의 보조 줄·버튼·로고 생성 조건을 고정 seed 로 잰다 (2026-11-24, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 17차. Codex 2026-11-24 11:33 판정:
"현재 생성기에서 보조 숫자줄/버튼/로고가 실제 어떤 확률·배치·크기로 렌더되고 active target 과
분리되는지 synth_panel.py/device_scene.py 에서 생성 조건과 고정 synthetic seed 의 수치로 대조."

재료는 학습 풀 그대로다 — _diag/scale_pool_20261123/pool.json 의 1,865 시드(train 1,585 + val 280)를
인증과 같은 렌더(certify_glyph_masks.render_cert, STROKE_IDS)로 다시 그리고 렌더가 돌려주는
기하를 읽는다. 버튼 개수·브랜드 글자는 device_scene.compose 가 rng 에서 뽑는 값을 rng 프록시로
기록해 얻는다(랜수 흐름은 바꾸지 않는다 — 프록시는 값을 그대로 돌려준다).

측정 항목 — 크기·위치 비율은 모두 **워프 전 캔버스의 밴드 rect**(숫자 줄 상자) 기준이다:
- 보조 글 줄: 종류별 존재율, 숫자 높이 대비 높이, 숫자 줄 아래/위·거리(숫자 높이 단위), 가로 정렬.
- 숫자 줄 대 LCD 유리: 폭·높이 비, 유리 안 위치. 최종 프레임(letterbox 416)의 숫자줄·LCD 크기·중심은 워프 후 quad 로 따로.

- 기기 몸체: LCD 둘레 여백 비율, 버튼 수·기호, 브랜드 글자(몸체·베젤).
- 아이콘 탈락·CODE 표시.

좌표계 함정(synth_panel.py:3272-3312): text_heights 는 리사이즈 **전** px, rects·glass_rect_panel 은 리사이즈 뒤
워프 전 px, digit_box·quad 는 워프 후다. 2026-11-24 첫 측정은 digit_box 를 기준 삼아 세 축을 섞었다 —
measure() 의 밴드 높이 관문(band_h = digit_h × sy)이 이 환산을 장면마다 확인한다.

사용(assets_dev/train, melotts):
  python -B -u measure_synth_aux_rows.py --pool _diag/scale_pool_20261123 --out _diag/synth_aux_rows_20261124
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IN_SIZE = 416
SYMBOLS = {"M", "S", "<", ">", "+", "-"}
BRANDS = {"GLUCO", "METER", "CARE", "CHECK", "SCAN"}


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def aabb(q):
    q = np.asarray(q, np.float64)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def lb_box(box, H, W):
    r = min(IN_SIZE / H, IN_SIZE / W)
    nh, nw = int(round(H * r)), int(round(W * r))
    dy, dx = (IN_SIZE - nh) // 2, (IN_SIZE - nw) // 2
    return [box[0] * nw / W + dx, box[1] * nh / H + dy, box[2] * nw / W + dx, box[3] * nh / H + dy]


def spied_render(seed):
    """render_cert 를 rng 프록시·putText 스파이 아래에서 돌린다 — (결과, compose 로그, 인쇄 기록).
    프록시는 값을 그대로 돌려주므로 랜수 흐름·픽셀은 바뀌지 않는다(check_spy 가 같은 seed 로 확인한다)."""
    cv2.setNumThreads(1)
    import certify_glyph_masks as cgm
    import device_scene
    cgm.SCENE = "device"
    log, prints = [], []
    real_compose = device_scene.compose

    class RngProxy:
        def __init__(self, rng):
            self._r = rng

        def uniform(self, a, b):
            v = self._r.uniform(a, b)
            log.append(("uniform", float(a), float(b), float(v)))
            return v

        def randint(self, a, b):
            v = self._r.randint(a, b)
            log.append(("randint", int(a), int(b), int(v)))
            return v

        def random(self):
            v = self._r.random()
            log.append(("random", float(v)))
            return v

        def choice(self, seq):
            v = self._r.choice(seq)
            log.append(("choice", v if isinstance(v, str) else str(v)))
            return v

    def spy(panel, coverage, glyph, rng, body_tone, background):
        log.append(("compose", float(body_tone), int(panel.shape[0]), int(panel.shape[1]), len(prints)))
        return real_compose(panel, coverage, glyph, RngProxy(rng), body_tone, background)

    real_put = cv2.putText

    def spy_put(img, text, org, font, scale, color, thickness=1, *a, **k):
        # Hershey 글자(베젤 인쇄·몸체 브랜드·버튼 기호)의 상자 높이를 그리는 순간에 잰다.
        # 기록은 **리사이즈 전** 캔버스 px 다 — 최종 캔버스로 환산은 measure 에서 한다.
        (tw, th), bl = cv2.getTextSize(text, font, scale, thickness)
        prints.append(dict(text=str(text), h=int(th), w=int(tw), yc=float(org[1]) + bl - th / 2,
                           x0=float(org[0]), x1=float(org[0]) + tw, canvas=(int(img.shape[0]), int(img.shape[1]))))
        return real_put(img, text, org, font, scale, color, thickness, *a, **k)

    device_scene.compose, cv2.putText = spy, spy_put
    try:
        o = cgm.render_cert(seed)
    finally:
        device_scene.compose, cv2.putText = real_compose, real_put
    return o, log, prints


def plain_render(seed):
    cv2.setNumThreads(1)
    import certify_glyph_masks as cgm
    cgm.SCENE = "device"
    return cgm.render_cert(seed)


def check_spy(seeds):
    """스파이가 렌더를 바꾸지 않는지 — 같은 seed 의 최종 panel 픽셀·쿼드를 맨 렌더와 대조한다."""
    bad = []
    for s in seeds:
        a, b = plain_render(s), spied_render(s)[0]
        if a["panel"].tobytes() != b["panel"].tobytes() or np.asarray(a["quad"]).tobytes() != np.asarray(b["quad"]).tobytes():
            bad.append(s)
    if bad:
        raise SystemExit(f"스파이 아래에서 렌더가 달라졌다: {bad}")
    return len(seeds)


def measure(seed):
    o, log, prints = spied_render(seed)
    H, W = int(o["H"]), int(o["W"])
    # 좌표계(synth_panel.py:3272-3312) —
    #   리사이즈 전 px : text_heights(리사이즈 뒤 갱신되지 않는다)·putText 기록(패널·몸체 캔버스)
    #   워프 전 캔버스  : rects·glass_rect_panel·margins (리사이즈 뒤, 카메라 워프 전)
    #   워프 후 최종    : quad·glass_quad·digit_box·panel
    # 크기·위치 비율은 전부 '워프 전 캔버스'의 밴드 rect 기준으로 잰다 — 두 좌표계를 섞지 않는다.
    dh = max(o["text_heights"])                       # 숫자 높이, 리사이즈 전 px
    ci0 = next((k for k, e in enumerate(log) if e[0] == "compose"), None)
    assert ci0 is not None and sum(e[0] == "compose" for e in log) == 1, "compose 는 장면당 한 번"
    tail0 = log[ci0 + 1:]
    panel_shape, p0 = (log[ci0][2], log[ci0][3]), log[ci0][4]   # 패널 h,w (리사이즈 전) · compose 직후 첫 putText
    body_shape = prints[p0]["canvas"]                            # compose 가 처음 그리는 캔버스 = 몸체
    sh, sv = W / body_shape[1], H / body_shape[0]                # 리사이즈 전 → 워프 전 캔버스 축척
    assert abs(sh - sv) < 0.01 * sh, (sh, sv)
    left_px = int(panel_shape[1] * tail0[0][3])                  # device_scene.compose:24 left (리사이즈 전 px)
    top_px = int(panel_shape[0] * tail0[2][3])                   # device_scene.compose:26 top (리사이즈 전 px)
    band = next((r for r in o["rects"] if r[4] == "band"), None)
    assert band is not None, "band rect 가 없다"
    bw, bh = band[2] - band[0], band[3] - band[1]
    assert abs(bh / dh - sv) < 0.01 * sv, ("좌표계 환산 불일치", seed, bh, dh, sv)   # 밴드 높이 = 숫자 높이 × sy
    bcx, bcy = (band[0] + band[2]) / 2, (band[1] + band[3]) / 2
    gl = o["glass_rect_panel"]
    gl_w, gl_h = gl[2] - gl[0], gl[3] - gl[1]

    # ── '변환·크롭 뒤 실제로 남는가' — 카메라 행렬을 유리 사각형(워프 전) → glass_quad(워프 후)
    # 네 점에서 재구성하고, 밴드 rect 를 같은 행렬로 보낸 외접 상자가 digit_box 와 일치하는지로 검증한다.
    def corners(box):
        return np.float32([[[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]])
    Mk = cv2.getPerspectiveTransform(corners(gl)[0], np.asarray(o["glass_quad"], np.float32).reshape(4, 2))
    canvas_poly = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])

    def seen(box):
        p = cv2.perspectiveTransform(corners(box), Mk)[0]
        inter = cv2.intersectConvexConvex(p, canvas_poly)[0]
        area = max(1e-6, cv2.contourArea(p))
        return dict(inside=round(float(inter) / area, 3), cx=float(p[:, 0].mean()), cy=float(p[:, 1].mean()),
                    h=float(np.linalg.norm(p[3] - p[0]) + np.linalg.norm(p[2] - p[1])) / 2,
                    w=float(np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[3])) / 2)
    sb = seen(band[:4])
    db = o["digit_box"]
    wb = cv2.perspectiveTransform(corners(band[:4]), Mk)[0]
    got = [float(wb[:, 0].min()), float(wb[:, 1].min()), float(wb[:, 0].max()), float(wb[:, 1].max())]
    assert max(abs(a - b) for a, b in zip(got, db)) < 0.6, ("카메라 행렬 재구성 불일치", seed, got, db)
    r_lb = IN_SIZE / max(H, W)                                    # 최종 캔버스 → letterbox 416 축척

    def rel(s):
        """워프 뒤 프레임에서의 크기·숫자 줄 대비 위치(숫자 줄 높이 단위)와 letterbox px 높이."""
        return dict(inside=s["inside"], h_over_digit=round(s["h"] / sb["h"], 3),
                    dx_band_h=round((s["cx"] - sb["cx"]) / sb["h"], 3), dy_band_h=round((s["cy"] - sb["cy"]) / sb["h"], 3),
                    h_lb_px=round(s["h"] * r_lb, 1))

    pr = []
    for i, p in enumerate(prints):
        on_body = i >= p0 and p["canvas"] == body_shape
        on_panel = p["canvas"] == panel_shape
        kind = ("button_symbol" if on_body and p["text"] in SYMBOLS else "body_brand" if on_body else
                "bezel" if on_panel and p["text"] == o.get("bezel") else
                "panel_print" if on_panel else "other_canvas_print")
        if not (on_body or on_panel):
            pr.append(dict(kind=kind, text=p["text"], h_over_digit=None, offset_dh=None, seen=None))
            continue
        ox, oy = (left_px, top_px) if on_panel else (0, 0)        # 리사이즈 전 몸체 캔버스 좌표 → 워프 전 캔버스
        box = [(p["x0"] + ox) * sh, (p["yc"] - p["h"] / 2 + oy) * sv, (p["x1"] + ox) * sh, (p["yc"] + p["h"] / 2 + oy) * sv]
        pr.append(dict(kind=kind, text=p["text"],                       # 워프 전(레시피) 값과 워프 뒤(seen) 값을 같이 둔다
                       h_over_digit=round(p["h"] / dh, 3),
                       offset_dh=round(((p["yc"] + oy) * sv - bcy) / bh, 3), seen=rel(seen(box))))
    aux = []
    for x0, y0, x1, y1, name in o["rects"]:
        if name == "band" or name.startswith("icon"):
            continue
        s = seen([x0, y0, x1, y1])
        aux.append(dict(name=name, h_ratio=round((y1 - y0) / bh, 3), w_ratio=round((x1 - x0) / bw, 3),
                        below=bool(y0 >= band[3] - 1), offset_dh=round(((y0 + y1) / 2 - bcy) / bh, 3),
                        x_align=("left" if x1 <= bcx + 1 else "right" if x0 >= bcx - 1 else "center"), seen=rel(s)))
    ci = ci0
    tail = log[ci + 1:]
    mg = o["margins"]                                             # [상, 하, 좌, 우] px (워프 전 캔버스)
    button_count = next((e[3] for e in tail if e[0] == "randint" and e[1] == 1 and e[2] == 3), None)
    symbols = [e[1] for e in tail if e[0] == "choice" and e[1] in SYMBOLS]
    brand = [e[1] for e in tail if e[0] == "choice" and e[1] in BRANDS]
    digit_lb = lb_box(aabb(o["quad"]), H, W)
    lcd_lb = lb_box(aabb(o["glass_quad"]), H, W) if o.get("glass_quad") is not None else None
    return dict(
        seed=seed, profile=o["profile"], wide=bool(W > 1.5 * H), digit_h=int(dh), band_h_canvas=round(bh, 1), scale=round(sv, 4),
        zoom=float(o["camera_diagnostic"]["requested_zoom"]),
        digit_lb_h_final=round(sb["h"] * r_lb, 2), digit_row_inside=round(sb["inside"], 4),
        text_height_ratios=[round(h / dh, 3) for h in sorted(set(o["text_heights"])) if h != dh],
        aux_rows=aux, prints=pr, dropped=list(o["dropped"]), code_drawn=bool(o["code_context"].get("drawn")), bezel=o.get("bezel"),
        digit_over_lcd_w=round(bw / gl_w, 4), digit_over_lcd_h=round(bh / gl_h, 4),
        digit_centre_in_glass=[round((bcx - gl[0]) / gl_w, 4), round((bcy - gl[1]) / gl_h, 4)],
        body_margins_frac=dict(left=round(float(mg[2]) / W, 4), right=round(float(mg[3]) / W, 4), top=round(float(mg[0]) / H, 4), bottom=round(float(mg[1]) / H, 4)),
        buttons=int(button_count) if button_count is not None else None, symbols=symbols,
        brand=(brand[0] if brand else None),
        digit_lb_w=round(digit_lb[2] - digit_lb[0], 2), digit_lb_h=round(digit_lb[3] - digit_lb[1], 2),
        digit_lb_cx=round((digit_lb[0] + digit_lb[2]) / 2 / IN_SIZE, 4), digit_lb_cy=round((digit_lb[1] + digit_lb[3]) / 2 / IN_SIZE, 4),
        lcd_lb_w=(round(lcd_lb[2] - lcd_lb[0], 2) if lcd_lb else None), lcd_lb_h=(round(lcd_lb[3] - lcd_lb[1], 2) if lcd_lb else None),
        lcd_lb_cx=(round((lcd_lb[0] + lcd_lb[2]) / 2 / IN_SIZE, 4) if lcd_lb else None),
        digit_centre_in_lcd=[round((((digit_lb[0] + digit_lb[2]) / 2) - lcd_lb[0]) / (lcd_lb[2] - lcd_lb[0]), 4),
                             round((((digit_lb[1] + digit_lb[3]) / 2) - lcd_lb[1]) / (lcd_lb[3] - lcd_lb[1]), 4)] if lcd_lb else None)

def q(vals, ps=(5, 25, 50, 75, 95)):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    return dict(n=int(len(v)), min=round(float(v.min()), 3), **{f"p{p}": round(float(np.percentile(v, p)), 3) for p in ps},
                max=round(float(v.max()), 3)) if len(v) else dict(n=0)


def _init():
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-seeds", type=int, default=8, help="스파이가 픽셀을 바꾸지 않는지 대조할 seed 수(앞뒤에서 고른다)")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    seeds = [r["seed"] for r in json.loads((args.pool.resolve() / "pool.json").read_text(encoding="utf-8"))["rows"]]
    half = args.check_seeds // 2
    n_chk = check_spy(seeds[:half] + seeds[len(seeds) - (args.check_seeds - half):]) if args.check_seeds else 0
    print(f"gate: 스파이 렌더 동일성 {n_chk} seed 통과", flush=True)
    with mp.Pool(max(1, min(12, (mp.cpu_count() or 2) - 4)), initializer=_init) as pool:
        rows = pool.map(measure, seeds, chunksize=8)
    n = len(rows)
    aux_any = [r for r in rows if r["aux_rows"]]
    names = Counter(a["name"] for r in rows for a in r["aux_rows"])
    kind = defaultdict(list)
    for r in rows:
        for a in r["aux_rows"]:
            kind[a["name"].split(":")[-1]].append(a)
    below = [a for r in rows for a in r["aux_rows"] if a["below"]]
    prs = [(r, p) for r in rows for p in r["prints"]]
    printed = {}
    for k in ("bezel", "body_brand", "button_symbol", "panel_print"):
        v = [x for x in prs if x[1]["kind"] == k]
        printed[k] = dict(n=len(v), scenes=len({id(r) for r, _p in v}), h_over_digit=q([p["h_over_digit"] for _r, p in v]),
                          offset_dh=q([p["offset_dh"] for _r, p in v]),
                          position=dict(Counter("above" if p["offset_dh"] < -0.5 else "below" if p["offset_dh"] > 0.5 else "beside"
                                                for _r, p in v if p["offset_dh"] is not None)),
                          texts=dict(Counter(p["text"] for _r, p in v).most_common(8)))
    oth = [x for x in prs if x[1]["kind"] == "other_canvas_print"]
    def after(items):
        """생성(레시피가 만든 수) 대 카메라 변환·크롭 뒤 프레임 안에 50% 이상 남은 수. 뒤의 크기·위치는 남은 것만 잰다."""
        v = [x for x in items if x[1].get("seen")]
        keep = [x for x in v if x[1]["seen"]["inside"] >= 0.5]
        return dict(created=len(items), scenes=len({id(r) for r, _p in items}),
                    remaining_ge05=len(keep), remaining_scenes=len({id(r) for r, _p in keep}),
                    fully_inside=sum(x[1]["seen"]["inside"] >= 0.999 for x in v),
                    h_over_digit=q([p["seen"]["h_over_digit"] for _r, p in keep]),
                    h_lb_px=q([p["seen"]["h_lb_px"] for _r, p in keep]),
                    dy_band_h=q([p["seen"]["dy_band_h"] for _r, p in keep]),
                    position=dict(Counter("above" if p["seen"]["dy_band_h"] < -0.5 else "below" if p["seen"]["dy_band_h"] > 0.5 else "beside"
                                          for _r, p in keep)))
    aux_pairs = [(r, a) for r in rows for a in r["aux_rows"]]
    n_below_0999 = sum(1 for r in rows if r["digit_row_inside"] < 0.999)
    created_vs_remaining = dict(
        note="생성 = 레시피가 만든 수(워프 전 캔버스 기준), 잔존 = 카메라 변환·크롭 뒤 프레임 안에 50% 이상 남은 수. "
             "카메라 행렬은 유리 사각형(워프 전)→glass_quad 네 점에서 재구성하고 밴드 rect 를 같은 행렬로 보낸 외접 상자가 "
             "digit_box 와 일치하는지로 장면마다 검증했다. h_lb_px = letterbox 416 에서의 높이, dy_band_h = 숫자 줄 중심에서의 거리(숫자 줄 높이 단위).",
        digit_row_h_lb_px=q([r["digit_lb_h_final"] for r in rows]), zoom=q([r["zoom"] for r in rows]),
        digit_row_rect_inside_frame=dict(min=round(min(r["digit_row_inside"] for r in rows), 4),
                                         below_0_999=f"{n_below_0999}/{n}"),
        prints={k: after([x for x in prs if x[1]["kind"] == k]) for k in ("bezel", "body_brand", "button_symbol", "panel_print")},
        aux_rows=after(aux_pairs),
        aux_by_kind={k: after([x for x in aux_pairs if x[1]["name"].split(":")[-1] == k]) for k in sorted(kind)})
    printed["other_canvas_print"] = dict(
        n=len(oth), scenes=len({id(r) for r, _p in oth}),
        texts=dict(Counter(p["text"] for _r, p in oth).most_common(12)),
        note="패널·몸체가 아닌 작은 캔버스에 그린 뒤 붙이는 글자(도트매트릭스 보조 줄·배경 포스터/가격표 인쇄). 위치·크기는 잰결과에 넣지 않았다.")
    scene_ge = {f"ge{t}": f"{sum(1 for r in rows if any(p['kind'] in ('bezel', 'body_brand', 'button_symbol') and p['h_over_digit'] >= t for p in r['prints']))}/{n}"
                for t in (0.3, 0.5, 0.8)}
    layout = {}
    for name, sub in (("wide", [r for r in rows if r["wide"]]), ("portrait", [r for r in rows if not r["wide"]])):
        ar = [a for r in sub for a in r["aux_rows"] if a["below"]]
        layout[name] = dict(scenes=len(sub), digit_w=q([r["digit_lb_w"] for r in sub]), digit_h=q([r["digit_lb_h"] for r in sub]),
                            digit_cx=q([r["digit_lb_cx"] for r in sub]), digit_cy=q([r["digit_lb_cy"] for r in sub]),
                            aux_rows=sum(len(r["aux_rows"]) for r in sub), aux_rows_below_digit=len(ar),
                            aux_below_h_ratio=q([a["h_ratio"] for a in ar]), aux_below_offset_dh=q([a["offset_dh"] for a in ar]),
                            buttons=dict(Counter(str(r["buttons"]) for r in sub)))
    res = dict(scope="합성기 보조 줄·버튼·로고 생성 조건 — 고정 seed 수치", n=n, gate=dict(spy_render_identity_seeds=n_chk, ok=True, band_frame_consistency=f"{n}/{n}(assert)", camera_matrix_reconstruction=f"{n}/{n}(assert)"),
               resize_scale=q([r["scale"] for r in rows]), text_height_ratios=dict(Counter(str(t) for r in rows for t in r["text_height_ratios"]).most_common(24)),
               sources=dict(synth_panel_sha256=sha_file(HERE / "synth_panel.py"), device_scene_sha256=sha_file(HERE / "device_scene.py"),
                            pool_json_sha256=sha_file(args.pool.resolve() / "pool.json")),
               aux_rows=dict(
                   scenes_with_any_aux_row=f"{len(aux_any)}/{n}", scenes_without=f"{n - len(aux_any)}/{n}",
                   by_name={k: f"{v}/{n}" for k, v in names.most_common()},
                   height_ratio_to_digit=q([a["h_ratio"] for r in rows for a in r["aux_rows"]]),
                   width_ratio_to_digit=q([a["w_ratio"] for r in rows for a in r["aux_rows"]]),
                   below_digit=f"{len(below)}/{sum(names.values())}",
                   offset_in_digit_heights=q([a["offset_dh"] for r in rows for a in r["aux_rows"]]),
                   x_align=dict(Counter(a["x_align"] for r in rows for a in r["aux_rows"])),
                   per_kind={k: dict(n=len(v), h_ratio=q([a["h_ratio"] for a in v]), offset_dh=q([a["offset_dh"] for a in v]),
                                     x_align=dict(Counter(a["x_align"] for a in v))) for k, v in kind.items()}),
               printed_elements=printed, scenes_with_print_at_least=scene_ge, by_layout=layout,
               created_vs_remaining=created_vs_remaining,
               printed_elements_note="cv2.putText 로 그린 글자 가운데 몸체·패널 캔버스에 놓인 것(베젤 인쇄·몸체 브랜드·버튼 기호) — 카메라 워프 이전, 최종 캔버스 축척으로 환산한 px. h_over_digit = 글자 상자 높이/숫자 높이, offset_dh = 글자 중심 − 숫자줄 중심(숫자 높이 단위). scenes_with_print_at_least = 셋 중 높이가 숫자 높이의 0.3/0.5/0.8 배 이상인 것이 있는 장면 수.",
               digit_vs_lcd=dict(w=q([r["digit_over_lcd_w"] for r in rows]), h=q([r["digit_over_lcd_h"] for r in rows]),
                                 centre_in_glass_x=q([r["digit_centre_in_glass"][0] for r in rows]),
                                 centre_in_glass_y=q([r["digit_centre_in_glass"][1] for r in rows]),
                                 centre_in_lcd_x_final=q([r["digit_centre_in_lcd"][0] for r in rows if r["digit_centre_in_lcd"]]),
                                 centre_in_lcd_y_final=q([r["digit_centre_in_lcd"][1] for r in rows if r["digit_centre_in_lcd"]])),
               final_frame_letterbox=dict(digit_w=q([r["digit_lb_w"] for r in rows]), digit_h=q([r["digit_lb_h"] for r in rows]),
                                         digit_cx=q([r["digit_lb_cx"] for r in rows]), digit_cy=q([r["digit_lb_cy"] for r in rows]),
                                         lcd_w=q([r["lcd_lb_w"] for r in rows]), lcd_h=q([r["lcd_lb_h"] for r in rows]),
                                         lcd_cx=q([r["lcd_lb_cx"] for r in rows])),
               body=dict(margins_frac={k: q([r["body_margins_frac"][k] for r in rows if r["body_margins_frac"]]) for k in ("left", "right", "top", "bottom")},
                         buttons=dict(Counter(str(r["buttons"]) for r in rows)), symbols=dict(Counter(s for r in rows for s in r["symbols"])),
                         brand_shown=f"{sum(1 for r in rows if r['brand'])}/{n}", brand_texts=dict(Counter(r["brand"] for r in rows if r["brand"])),
                         bezel_texts=dict(Counter(r["bezel"] for r in rows if r["bezel"])),
                         wide_share=f"{sum(1 for r in rows if r['wide'])}/{n}"),
               other=dict(dropped_icons=dict(Counter(d for r in rows for d in r["dropped"])), scenes_with_dropped=f"{sum(1 for r in rows if r['dropped'])}/{n}",
                          code_drawn=f"{sum(1 for r in rows if r['code_drawn'])}/{n}"),
               by_profile={p: dict(n=sum(1 for r in rows if r["profile"] == p),
                                   aux_any=f"{sum(1 for r in rows if r['profile'] == p and r['aux_rows'])}",
                                   digit_cx=q([r["digit_lb_cx"] for r in rows if r["profile"] == p]),
                                   digit_cy=q([r["digit_lb_cy"] for r in rows if r["profile"] == p]),
                                   wide=sum(1 for r in rows if r["profile"] == p and r["wide"]))
                          for p in sorted({r["profile"] for r in rows})},
               hash_bindings=dict(script_sha256=sha_file(Path(__file__))))
    (out / "synth_aux_rows.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    a = res["aux_rows"]
    print(f"n={n} aux any {a['scenes_with_any_aux_row']} by_name {a['by_name']} h_ratio {a['height_ratio_to_digit']} below {a['below_digit']} "
          f"offset {a['offset_in_digit_heights']} x_align {a['x_align']}", flush=True)
    print("digit_vs_lcd", json.dumps(res["digit_vs_lcd"], ensure_ascii=False), flush=True)
    print("final", json.dumps(res["final_frame_letterbox"], ensure_ascii=False), flush=True)
    print("body", json.dumps({k: v for k, v in res["body"].items() if k != "margins_frac"}, ensure_ascii=False), "margins", json.dumps(res["body"]["margins_frac"]), flush=True)
    print("other", json.dumps(res["other"], ensure_ascii=False), flush=True)
    print("printed_elements", json.dumps(res["printed_elements"], ensure_ascii=False), flush=True)
    print("scenes_with_print_at_least", scene_ge, flush=True)
    print("by_layout", json.dumps(layout), flush=True)
    print("created_vs_remaining", json.dumps(created_vs_remaining), flush=True)
    print("by_profile", json.dumps(res["by_profile"], ensure_ascii=False), flush=True)
    print(json.dumps(dict(sha256=sha_file(out / "synth_aux_rows.json"), rows_sha256=sha_file(out / "rows.jsonl"))), flush=True)


if __name__ == "__main__":
    main()
