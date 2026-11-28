"""38차 — 혼동 영역 단일축 쌍 렌더 QA (2026-11-25, 학습·전량 재평가 없음).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 19:46 지시(원문):
"첫 제출은 합성기 단일축 설계 및 작은 쌍 렌더 QA까지 승인한다. … 위치 충돌이나 정답 영역 픽셀 손상은 실패로 세고
숨기지 않는다. 실제 훈련 입력에서 A/B 차이가 남는지 확인한다. 정상/실패와 회전 사례 포함한 12쌍 이내의 원본·훈련
입력 확대를 SHA 매니페스트 및 재현 명령과 함께 올려 시각 검수 handoff. 학습 및 전량 재평가는 다음 리뷰 전 보류."

축 구현은 confuse_axis_38.py(주입구 synth_panel.render_options["confuse"]). 이 파일은:
1. 수확률 스캔 — 풀 train 장면 표본마다 세 영역 수준을 켜 보고 placed/no_room, rows 의 시간·날짜 줄 유무를 기기별로 센다.
2. 쌍 검증 — 같은 시드의 A(pattern)·B(digits) 가 획 평면·밴드·rects·글자 높이·라벨에서 같은지, 캔버스 픽셀 차이가
   혼동 영역(+8px) 밖에 없는지, 선택자 훈련 입력(416 letterbox)과 리더 GT 크롭(144×96)에서 A/B 차이가 남는지.
3. 큐 12쌍 이내 — [A 장면 | B 장면], [영역 확대 A | B], [416 입력 A | B], [GT 크롭 A | B]. 공개·봉인 매니페스트.
   정상(rows30·rows40·lcd·bezel)·회전·실패(lcd no_room, rows 빠진 줄) 사례를 담는다.
4. 충돌·손상 판정 — 시간·날짜 줄의 잉크 상자가 GT 밴드 상자나 혈당 숫자 획 픽셀과 닿으면 두 팔 공통으로 빼고(빠진 줄)
   실패로 센다. 혼동 영역∩GT 밴드 픽셀, 획 픽셀 위 A/B 차이, 영역 밖 차이, 다른 보조 글자의 GT 접촉·획 겹침을 센다.
실제 사진·패치는 쓰지 않는다(풀 시드와 값만 다시 렌더). 학습·추론·게이트 변경 0.

사용(assets_dev/train, melotts python -B -u): confuse_pairs_38.py --pool _diag/scale_pool_20261123 --out <새 폴더>
    [--scan 300] [--limit N]
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

import compare_ab_real_path as car
import pilot_two_view_v3_32 as v3
import pilot_two_view_xexp_33 as p33
import synth_panel as synth
from candidate_paths_smoke import CROP_H, CROP_W, IN_SIZE, crop_loader_path, crop_pixel_range, frame_tensor
from confuse_axis_38 import LCD_H_LADDER
from train_band import letterbox

HERE = Path(__file__).resolve().parent
LEVELS = dict(rows40=dict(region="rows", aux_h_frac=0.40), rows30=dict(region="rows", aux_h_frac=0.30),
              lcd=dict(region="lcd"), bezel=dict(region="bezel"))
QUEUE_SEED = 20261125
DILATE = 8


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def render(seed, confuse=None, roll_max=None):
    """풀 장면 조리(v3.render_like_pool 과 같다) + confuse + 원하면 롤 상한(렌더 중에만)."""
    old = (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY, synth.CAM_ROLL_MAX)
    try:
        synth.STROKE_IDS = True
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        if roll_max is not None:
            synth.CAM_ROLL_MAX = float(roll_max)
        rng = random.Random(seed)
        ro = None if confuse is None else {"confuse": dict(confuse)}
        o = synth.render_panel(synth.sample_value(rng), rng, scene="device", render_options=ro)
        if ro is None:
            return o, None
        res = ro["confuse"]["_result"]
        res["aux"] = ro["confuse"].get("_aux_drawn", [])
        return o, res
    finally:
        (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY, synth.CAM_ROLL_MAX) = old


def rects_of(res, glass_ret):
    """혼동 영역의 패널(워프 전) 사각형 목록. 훅은 몸체 이미지가 새 캔버스로 옮겨지고 긴 변 896 으로 축소되기
    **전** 좌표로 기록한다 — 반환되는 glass_rect_panel 과 훅 시점의 glass_hook 으로 같은 변환을 적용해
    반환 좌표계(rects·quad_panel 과 같은 축)로 옮긴다. 워프 후 좌표로는 p33.panel_to_image 이 올린다."""
    if (res["status"] != "placed" and res["region"] != "rows") or not res.get("glass_hook"):
        return []
    g, G = res["glass_hook"], glass_ret
    sx, sy = (G[2] - G[0]) / (g[2] - g[0]), (G[3] - G[1]) / (g[3] - g[1])
    ox, oy = G[0] / sx - g[0], G[1] / sy - g[1]
    conv = lambda r: [(r[0] + ox) * sx, (r[1] + oy) * sy, (r[2] + ox) * sx, (r[3] + oy) * sy]
    src = [r["rect_panel"] for r in res["rows"]] if res["region"] == "rows" else [res["rect_panel"]]
    return [conv([float(v) for v in r]) for r in src]


def matched_pair(ra, rb):
    if ra.get("region") == "rows":
        return all(x["matched"] for x in ra.get("rows_drawn", [])) and len(ra.get("rows_drawn", [])) == len(rb.get("rows", []))
    return bool(ra.get("matched") and rb.get("matched"))


def tilt_deg(o):
    """밴드 쿼드 윗변의 기울기(도)."""
    q = np.asarray(o["quad"], np.float64)
    return float(np.degrees(np.arctan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])))


def aux_stats(res):
    """보조 글자 로그 — 혼동 영역 줄이 아닌 보조 글자(단위·M·식사·하단행 시간 등) 중 GT 밴드 상자에 닿는 수와
    혈당 숫자 획 픽셀 위에 잉크가 놓이는 수. 기본 높이(lcd·bezel 수준)에서 재면 기존 생성기 자체의 기저선이다."""
    other = [r for r in (res or {}).get("aux", []) if not r.get("region_row") and r.get("rect_body")]
    return dict(texts=len((res or {}).get("aux", [])), other=len(other),
                other_gt_touch=sum(int(r["gt_touch_px"]) > 0 for r in other), other_glyph_hit=sum(int(r["glyph_hit_px"]) > 0 for r in other),
                rows_skipped=len((res or {}).get("skipped", [])))


def scan(rows):
    """수확률과 짝 검증 — 표본 장면마다 네 수준의 두 팔을 렌더한다. rows 는 시간·날짜 줄이 남은 장면·줄 수와
    GT 밴드에 닿아 빠진 줄, lcd·bezel 는 placed/no_room. 영역이 있는 장면만 두 팔을 검증한다(고정 동치·
    차이 범위·영역∩밴드·획 픽셀·416 입력·GT 크롭). 보조 글자 접촉(aux_*)은 영역 유무와 무관하게 모든 장면에서 센다."""
    out = {}
    for name, spec in LEVELS.items():
        st, by, tilts, viol = Counter(), defaultdict(Counter), [], []
        for r in rows:
            A, ra = render(r["seed"], dict(spec, arm="pattern"))
            B, rb = render(r["seed"], dict(spec, arm="digits"))
            has = has_region(rb)
            ax = aux_stats(rb)
            st["aux_other_gt_touch"] += int(ax["other_gt_touch"] > 0)
            st["aux_other_glyph_hit"] += int(ax["other_glyph_hit"] > 0)
            st["rows_skipped_scenes"] += int(ax["rows_skipped"] > 0)
            st["rows_skipped"] += ax["rows_skipped"]
            if spec["region"] == "rows":
                st["scenes_with_rows" if has else "scenes_without_rows"] += 1
                st["rows"] += len(rb["rows"])
                by[r["profile"]]["with_rows" if has else "without"] += 1
                by[r["profile"]]["skipped"] += ax["rows_skipped"]
            else:
                st[rb["status"]] += 1
                by[r["profile"]][rb["status"]] += 1
                if has:
                    st[f"pos={rb['pos']}"] += 1
                    if spec["region"] == "lcd":
                        st[f"h_frac={rb['h_frac']}"] += 1
            if not has:
                continue
            v, _ = verify(A, B, rb)
            st["with_region"] += 1
            st["fixed_all"] += int(all(v["fixed"].values()))
            st["diff_outside_region_0"] += int(v["canvas"]["diff_outside_region"] == 0)
            st["region_band_overlap_0"] += int(v["canvas"]["region_band_overlap_px"] == 0)
            st["diff_in_band_0"] += int(v["canvas"]["diff_in_band"] == 0)
            st["diff_in_glyph_0"] += int(v["canvas"]["diff_in_glyph"] == 0)
            st["input416_differs"] += int(v["input416"]["diff_px"] > 0)
            st["gt_crop_differs"] += int(not v["reader_crop"]["same"])
            st["matched"] += int(matched_pair(ra, rb))
            tilts.append(tilt_deg(B))
            # 0 이어야 할 값이 0 이 아닌 장면과 면적 미일치·다른 보조 글자의 획 겹침을 장면 단위로 남긴다(숨기지 않는다)
            bad = {k: v["canvas"][k] for k in ("diff_outside_region", "region_band_overlap_px", "diff_in_band", "diff_in_glyph",
                                                "region_corners_outside_canvas") if v["canvas"][k]}
            if not all(v["fixed"].values()):
                bad["fixed"] = [k for k, ok in v["fixed"].items() if not ok]
            if not matched_pair(ra, rb):
                bad["matched"] = False
            if v["aux"]["other_glyph_hit"]:
                bad["other_aux_glyph_hit"] = v["aux"]["other_glyph_hit"]
            if bad:
                viol.append(dict(seed=r["seed"], profile=r["profile"], **bad))
        out[name] = dict(n=len(rows), spec=spec, counts=dict(st), by_profile={k: dict(x) for k, x in by.items()},
                         tilt_deg_median=(float(np.median(tilts)) if tilts else None), violations=viol)
        print(f"scan {name}: {dict(st)} violations {len(viol)}", flush=True)
    return out


def region_of(_res, Hm, H, W, rects):
    """사각형 목록(반환 좌표계)을 캔버스 좌표 다각형과 마스크로 옮긴다(패널→이미지 동차변환은 p33.panel_to_image)."""
    polys = []
    for x0, y0, x1, y1 in rects:
        polys.append(cv2.perspectiveTransform(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(4, 1, 2), Hm).reshape(4, 2))
    mask = np.zeros((H, W), np.uint8)
    if polys:
        cv2.fillPoly(mask, [np.round(p).astype(np.int32) for p in polys], 1)
    return polys, mask


def verify(A, B, rb):
    """같은 시드의 두 팔 — 고정 조건 동치, 캔버스 차이의 범위, 훈련 입력(416)·리더 GT 크롭의 A/B 차이."""
    Hm = p33.panel_to_image(A)[0]
    H, W = A["panel"].shape
    rects = rects_of(rb, A["glass_rect_panel"])
    polys, mask = region_of(None, Hm, H, W, rects)
    skipped = [r["rect_panel"] for r in rb.get("skipped", [])]
    spolys = region_of(None, Hm, H, W, rects_of(dict(rb, rows=rb["skipped"]), A["glass_rect_panel"]))[0] if skipped else []
    d = np.abs(A["panel"].astype(np.int16) - B["panel"].astype(np.int16))
    glyph = A["stroke_plane"] > 0            # 혈당 숫자 획 픽셀(캔버스 좌표) — 두 팔이 같고 그 위에 다른 잉크가 못 놓인다
    diff = d > 0
    outside = (cv2.dilate(mask, np.ones((2 * DILATE + 1, 2 * DILATE + 1), np.uint8)) == 0) if polys else np.ones((H, W), bool)
    la, lb = letterbox(A["panel"], IN_SIZE)[0], letterbox(B["panel"], IN_SIZE)[0]
    d416 = np.abs(la.astype(np.int16) - lb.astype(np.int16))
    ba, bb = v3.quad_aabb(A["quad"]), v3.quad_aabb(B["quad"])
    ca, cb = crop_loader_path(A["panel"], ba), crop_loader_path(B["panel"], bb)
    mean_in = lambda g: (float(g[mask == 1].mean()) if mask.any() else None)
    corners = np.vstack(polys) if polys else np.zeros((0, 2))
    # 혈당층 고정 — 밴드 쿼드 안에서는 픽셀 차이가 0 이어야 한다(정답 영역 픽셀 손상 검사)
    bq = cv2.perspectiveTransform(np.asarray(A["quad"], np.float32).reshape(4, 1, 2), np.eye(3, dtype=np.float32)).reshape(4, 2)
    band = np.zeros((H, W), np.uint8)
    cv2.fillPoly(band, [np.round(bq).astype(np.int32)], 1)
    # 혼동 영역이 리더 GT 크롭 창(밴드 AABB±2px)과 겹치는가 — 기울어진 장면에서 AABB 가 옆줄까지 담는다
    rng4 = crop_pixel_range((H, W), ba)
    win = np.zeros((H, W), np.uint8)
    if rng4:
        win[rng4[1]:rng4[3], rng4[0]:rng4[2]] = 1
    return dict(
        fixed=dict(stroke_plane=sha(A["stroke_plane"]) == sha(B["stroke_plane"]), stroke_registry=A["stroke_registry"] == B["stroke_registry"],
                   quad=bool(np.array_equal(A["quad"], B["quad"])), quad_panel=bool(np.array_equal(A["quad_panel"], B["quad_panel"])),
                   rects=A["rects"] == B["rects"], text_heights=A["text_heights"] == B["text_heights"],
                   label=A["label"] == B["label"], glass_quad=bool(np.array_equal(A["glass_quad"], B["glass_quad"]))),
        canvas=dict(diff_px=int(diff.sum()), diff_outside_region=int((diff & outside).sum()), max_abs_diff=int(d.max()),
                    diff_in_band=int((diff & (band == 1)).sum()), band_px=int(band.sum()),
                    region_band_overlap_px=int(((mask == 1) & (band == 1)).sum()),
                    diff_in_glyph=int((diff & glyph).sum()), glyph_px=int(glyph.sum()),
                    region_px=int(mask.sum()), region_corners_outside_canvas=int(((corners[:, 0] < 0) | (corners[:, 0] > W - 1)
                                                                                 | (corners[:, 1] < 0) | (corners[:, 1] > H - 1)).sum()) if len(corners) else 0,
                    region_in_gt_crop_window_px=int(((mask == 1) & (win == 1)).sum()),
                    mean_A=mean_in(A["panel"]), mean_B=mean_in(B["panel"])),
        input416=dict(diff_px=int((d416 > 0).sum()), max_abs_diff=int(d416.max()), sha_A=sha(la), sha_B=sha(lb)),
        reader_crop=dict(same=sha(ca) == sha(cb), sha_A=sha(ca), sha_B=sha(cb)),
        aux=aux_stats(rb), tilt_deg=tilt_deg(A), _spolys_raw=spolys,
        skipped_polys=[[[round(float(x), 1), round(float(y), 1)] for x, y in p] for p in spolys]), polys


def bgr(g):
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def fit(g, h):
    return cv2.resize(g, (max(1, int(round(g.shape[1] * h / g.shape[0]))), h), interpolation=cv2.INTER_AREA)


CYAN, YELLOW, RED = (230, 230, 0), (0, 220, 255), (0, 0, 255)


def dark(h, w):
    return np.full((int(h), max(1, int(w)), 3), 40, np.uint8)


def label_strip(text, w, h=20):
    s = dark(h, w)
    cv2.putText(s, text, (4, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    return s


def draw_polys(im, groups, to_tile, closed=True):
    """groups = [(다각형 목록, 색, 두께)]. to_tile 은 캔버스 (x, y) 를 타일 좌표로 옮긴다. closed=False 면 외접 상자."""
    for polys, col, th in groups:
        for p in polys:
            pts = np.round(np.array([to_tile(float(x), float(y)) for x, y in p])).astype(np.int32)
            if closed:
                cv2.polylines(im, [pts], True, col, th, cv2.LINE_AA)
            else:
                cv2.rectangle(im, (int(pts[:, 0].min()), int(pts[:, 1].min())), (int(pts[:, 0].max()), int(pts[:, 1].max())), col, th)


def panel_pair(A, B, polys, spolys=(), title=""):
    """[A 장면 | B 장면] / [영역 확대 A | B | 416 훈련 입력 A | B] / [리더 GT 크롭 A | B].
    시안 = GT 밴드, 노랑 = 혼동 영역, 빨강 = GT 밴드에 닿아 두 팔에서 빠진 줄(실패 사례). 머리글은 영문
    (cv2 는 한글을 못 그린다). 영역이 없는 실패 판은 확대가 빠진 줄 자리를 비춘다."""
    gap = 6
    ga, gb = A["panel"], B["panel"]
    H, W = ga.shape
    la, r_a, dx_a, dy_a = letterbox(ga, IN_SIZE)
    lb, r_b, dx_b, dy_b = letterbox(gb, IN_SIZE)
    bq = [np.asarray(A["quad"], np.float64)]
    row = lambda tiles: np.hstack(sum([[t, dark(tiles[0].shape[0], gap)] for t in tiles[:-1]], []) + [tiles[-1]])
    tagged = lambda tiles, labels: row([np.vstack([label_strip(l, t.shape[1]), t]) for l, t in zip(labels, tiles)])
    sc = []
    for g in (ga, gb):
        im = bgr(fit(g, 440))
        s = 440.0 / H
        draw_polys(im, [(bq, CYAN, 2), (polys, YELLOW, 2), (spolys, RED, 2)], lambda x, y: (x * s, y * s))
        sc.append(im)
    r1 = tagged(sc, [f"A: pattern {title}", "B: digits"])
    focus = polys or list(spolys)
    zoom = []
    if focus:
        c = np.vstack(focus)
        mx, my = 0.35 * float(np.ptp(c[:, 0]) + 1), 0.35 * float(np.ptp(c[:, 1]) + 1)
        x0, y0 = int(max(0, c[:, 0].min() - mx)), int(max(0, c[:, 1].min() - my))
        x1, y1 = int(min(W, c[:, 0].max() + mx)), int(min(H, c[:, 1].max() + my))
        for g in (ga, gb):
            crop = g[y0:y1, x0:x1]
            im = bgr(fit(crop, 300))
            s = 300.0 / crop.shape[0]
            draw_polys(im, [(bq, CYAN, 1), (polys, YELLOW, 1), (spolys, RED, 1)], lambda x, y: ((x - x0) * s, (y - y0) * s))
            zoom.append(im)
    zoom = zoom or [dark(300, 300)] * 2
    ins = []
    for l, r, dx, dy in ((la, r_a, dx_a, dy_a), (lb, r_b, dx_b, dy_b)):
        im = bgr(l)
        to416 = lambda x, y: (x * r + dx, y * r + dy)
        draw_polys(im, [(bq, CYAN, 2)], to416)
        draw_polys(im, [(polys, YELLOW, 1), (spolys, RED, 1)], to416, closed=False)
        ins.append(cv2.resize(im, (300, 300), interpolation=cv2.INTER_AREA))
    crops = [bgr(cv2.resize(v3.denorm(crop_loader_path(g, v3.quad_aabb(o["quad"]))), (CROP_W * 2, CROP_H * 2), interpolation=cv2.INTER_NEAREST))
             for g, o in ((ga, A), (gb, B))]
    rows_ = [r1, tagged(zoom + ins, ["zoom A", "zoom B", "416 input A", "416 input B"]),
             tagged(crops, ["reader GT crop A", "reader GT crop B"])]
    wmax = max(x.shape[1] for x in rows_)
    pad = lambda x: (np.hstack([x, dark(x.shape[0], wmax - x.shape[1])]) if wmax > x.shape[1] else x)
    return np.vstack([pad(x) for x in rows_])


def has_region(res):
    return bool(res["rows"]) if res["region"] == "rows" else res["status"] == "placed"


def select(train, limit):
    """큐에 넣을 쌍(결정적 순서) — rows30 3·rows40 2·lcd 2·bezel 1·회전(rows30, 롤 상한 80°, 밴드 기울기 25° 이상) 2·
    실패(lcd no_room) 1·실패(rows: GT 밴드에 닿아 빠진 줄) 1 = 12. 먼저 아직 안 나온 기기 종류에서 고르고, 모자라면
    같은 기기의 다른 장면을 허용한다."""
    used, picks = set(), []
    want = [("rows30", LEVELS["rows30"], 3, None, "ok"), ("rows40", LEVELS["rows40"], 2, None, "ok"),
            ("lcd", LEVELS["lcd"], 2, None, "ok"), ("bezel", LEVELS["bezel"], 1, None, "ok"),
            ("rotated", LEVELS["rows30"], 2, 80.0, "ok"), ("fail_lcd", LEVELS["lcd"], 1, None, "no_room"),
            ("fail_rows", LEVELS["rows30"], 1, None, "skipped")]
    for name, spec, n, roll, mode in want:
        got = 0
        for new_only in (True, False):
            for r in train:
                if got >= n or len(picks) >= limit:
                    break
                if r["i"] in used:
                    continue
                o, res = render(r["seed"], dict(spec, arm="digits"), roll)
                ok = (has_region(res) if mode == "ok"
                      else (not has_region(res) and bool(res.get("skipped")) == (mode == "skipped")))
                if roll is not None:
                    ok = ok and abs(tilt_deg(o)) >= 25.0          # 회전 사례는 밴드 쿼드 기울기 25° 이상만
                if not ok or (new_only and any(p["row"]["profile"] == r["profile"] for p in picks)):
                    continue
                used.add(r["i"])
                picks.append(dict(group=name, row=r, spec=spec, roll=roll))
                got += 1
            if got >= n or len(picks) >= limit:
                break
    return picks


def make_queue(out, picks):
    qdir = out / "queue"
    qdir.mkdir()
    items = []
    for p in picks:
        r = p["row"]
        A, ra = render(r["seed"], dict(p["spec"], arm="pattern"), p["roll"])
        B, rb = render(r["seed"], dict(p["spec"], arm="digits"), p["roll"])
        v, polys = verify(A, B, rb)
        items.append(dict(p, A=A, B=B, ra=ra, rb=rb, v=v, polys=polys, spolys=v.pop("_spolys_raw")))
    order = sorted(range(len(items)), key=lambda k: hashlib.sha256(f"{items[k]['row']['seed']}:{items[k]['group']}".encode()).hexdigest())
    pub, sealed = [], []
    for n, k in enumerate(order, 1):
        it = items[k]
        anon = f"t{n:03d}"
        png = qdir / f"{anon}.png"
        img = panel_pair(it["A"], it["B"], it["polys"], it["spolys"], title=f"({anon})")
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        pub.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png), w=int(img.shape[1]), h=int(img.shape[0])))
        sealed.append(dict(anon=anon, group=it["group"], seed=it["row"]["seed"], value=it["row"]["value"], profile=it["row"]["profile"],
                           spec=it["spec"], roll_max=it["roll"], result_A=it["ra"], result_B=it["rb"], verify=it["v"],
                           panel_sha_A=sha(it["A"]["panel"]), panel_sha_B=sha(it["B"]["panel"]),
                           region_canvas=[[[round(float(x), 1), round(float(y), 1)] for x, y in p] for p in it["polys"]],
                           skipped_canvas=[[[round(float(x), 1), round(float(y), 1)] for x, y in p] for p in it["spolys"]]))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=pub), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    cv = [it["v"]["canvas"] for it in items]
    return dict(n=len(items), by_group=dict(Counter(it["group"] for it in items)),
                fixed_all=sum(all(it["v"]["fixed"].values()) for it in items),
                diff_outside_region_max=max((c["diff_outside_region"] for c in cv), default=None),
                region_band_overlap_max=max((c["region_band_overlap_px"] for c in cv), default=None),
                diff_in_glyph_max=max((c["diff_in_glyph"] for c in cv), default=None),
                input416_diff_px=[min((it["v"]["input416"]["diff_px"] for it in items), default=0), max((it["v"]["input416"]["diff_px"] for it in items), default=0)],
                input416_max_abs_diff_max=max((it["v"]["input416"]["max_abs_diff"] for it in items), default=0),
                reader_crop_same=sum(it["v"]["reader_crop"]["same"] for it in items),
                matched=sum(matched_pair(it["ra"], it["rb"]) for it in items if has_region(it["rb"])),
                rows_skipped=sum(len(it["rb"].get("skipped", [])) for it in items),
                by_pair={s["anon"]: dict(group=s["group"], profile=s["profile"], seed=s["seed"], tilt_deg=round(s["verify"]["tilt_deg"], 1),
                                         text=(s["result_B"].get("text") or [x["text"] for x in s["result_B"].get("rows", [])]) if has_region(s["result_B"]) else "(none)",
                                         input416_diff_px=s["verify"]["input416"]["diff_px"], gt_crop_same=s["verify"]["reader_crop"]["same"],
                                         rows_skipped=len(s["result_B"].get("skipped", []))) for s in sealed},
                public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                note="한 판 = [A 장면 | B 장면] / [혼동 영역 확대 A | B | 416 훈련 입력 A | B] / [리더 GT 크롭 A | B]. "
                     "시안 = GT 밴드, 노랑 = 혼동 영역, 빨강 = GT 밴드에 닿아 두 팔에서 빠진 줄. A 는 비문자 빗금, B 는 숫자.")


def write_json(path, value):
    def ok(v):
        if isinstance(v, dict):
            return {str(k): ok(x) for k, x in v.items() if not str(k).startswith("_")}
        if isinstance(v, (list, tuple)):
            return [ok(x) for x in v]
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, (np.bool_,)):
            return bool(v)
        return v
    Path(path).write_text(json.dumps(ok(value), ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scan", type=int, default=300, help="수확률 스캔 장면 수(장면마다 4 수준×2 팔을 렌더한다)")
    ap.add_argument("--limit", type=int, default=12, help="큐 쌍 수 상한(연기 검사)")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    args.pool = args.pool.resolve()
    t0 = time.perf_counter()
    pool = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))
    train = [r for r in pool["rows"] if r["split"] == "train"]
    sample = train[::max(1, len(train) // args.scan)][:args.scan]
    sc = scan(sample)
    print(f"scan done {round(time.perf_counter() - t0, 1)}s", flush=True)
    picks = select(train, args.limit)
    q = make_queue(out, picks)
    res = dict(scope="38차 — 혼동 영역 단일축 쌍 렌더 QA(학습·전량 재평가 없음)", scan=sc, queue=q,
               hash_bindings=dict(synth_panel_sha256=sha_file(HERE / "synth_panel.py"), confuse_axis_38_sha256=sha_file(HERE / "confuse_axis_38.py"),
                                  script_sha256=sha_file(Path(__file__)), pool_json_sha256=sha_file(args.pool / "pool.json")),
               seconds=round(time.perf_counter() - t0, 1), not_claimed=["학습", "전량 재평가", "실촬", "앱 변경", "기존 성적 채택"])
    write_json(out / "pairs38.json", res)
    print(json.dumps(dict(queue={k: v for k, v in q.items() if k != "note"}, seconds=res["seconds"], sha256=sha_file(out / "pairs38.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
