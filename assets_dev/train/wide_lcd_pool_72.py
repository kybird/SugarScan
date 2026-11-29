"""72차 입력 집합 — 합성 wide crop(256×160)+값+혈당 획 마스크 (AC#1, 2026-11-28).
카드 "넓은 LCD 입력에서 혈당 숫자 획을 구별하도록 학습한다".

기존 풀(_diag/scale_pool_20261123, 장면 1,865 = train 1,585·val 280)의 장면을 인증과 같은 렌더(certify_glyph_masks.render_cert,
STROKE_IDS)로 다시 굽는다 — 회색 프레임·획 좌표가 저장된 것과 같은지(재현 관문) 확인하고, 거기서 얻는 것:
  quad(워프 후 밴드 쿼드)·glass_quad(워프 후 LCD 유리 쿼드)·stroke_plane(획 ID 평면)·stroke_registry(글리프별 획 ID)·rects(패널 좌표 요소)
넓은 상자 = 밴드 쿼드의 모서리 범위(x0,y0,x1,y1)에서 좌우 각 밴드 너비 0.35배·위아래 각 밴드 높이 0.75배 확장, 2px pad 와
원본 경계 클립은 crop_loader_path(crop_pixel_range) 와 같은 규칙. 이미지는 256×160 으로 리사이즈(회색/255−0.5),
획 마스크는 같은 픽셀 범위를 INTER_AREA 로 내려 0 보다 큰 셀(= 획 픽셀이 하나라도 걸친 셀), 헤드 해상도(20×32)는 8×8 max.
롤·원근은 그대로(펴지 않는다), 단위·날짜·시간·아이콘은 지우지 않는다. 큰 숫자만 남기는 필터는 쓰지 않는다.

인증(기존 자의 규칙을 넓은 크롭에 그대로): 글리프별 획 ID 에 대해 (a) 경계 손실(certify_glyph_masks.strokes_edge_cut)
(b) 256×160 NEAREST 리사이즈 후 획별 픽셀 수(cgm.MIN_STROKE_PX=8 기록) (c) 최소 대비(13×13 고리, cgm.MIN_SEP=30 기록)
(d) 보조 타깃(INTER_AREA 마스크·20×32 max)에 획이 남는가. 라벨 유효 = 잘림 없음·입력에 1px 이상·헤드에 1셀 이상.
낱 장면 기록: 유리 포함률·주변 요소(시간·날짜·단위·아이콘) 포함·회전층·상대 글자 크기·클립 변·비등방 배율.

사용(assets_dev/train, melotts): python -B -u wide_lcd_pool_72.py [--limit N]
출력 _diag/wide_lcd_glyph72_20261128/pool/ (wide_inputs.npz·wide_pool.json). 관문 실패는 기록만 남기고 종료 코드 3.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import certify_glyph_masks as cgm

HERE = Path(__file__).resolve().parent
POOL_DIR = HERE / "_diag" / "scale_pool_20261123"
OUT_DIR = HERE / "_diag" / "wide_lcd_glyph72_20261128"
W_IN, H_IN = 256, 160                      # 가로×세로
HEAD = (H_IN // 8, W_IN // 8)              # (20, 32) — 풀링 3회
EX, EY = 0.35, 0.75                        # 좌우 각 밴드 너비 0.35배·위아래 각 밴드 높이 0.75배
PAD = 2.0                                  # crop_loader_path 와 같은 pad
T0 = time.perf_counter()
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()


def wide_range(shape, box):
    """넓은 상자의 원본 픽셀 범위 (PX0,PY0,PX1,PY1,X0,Y0,X1,Y1). shape=(H,W). 비거나 거꾸로면 None."""
    H, W = shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = x1 - x0, y1 - y0
    X0, Y0, X1, Y1 = x0 - EX * w, y0 - EY * h, x1 + EX * w, y1 + EY * h
    PX0, PY0 = max(0, int(X0 - PAD)), max(0, int(Y0 - PAD))
    PX1, PY1 = min(W, int(X1 + PAD) + 1), min(H, int(Y1 + PAD) + 1)
    if not (PX0 < PX1 and PY0 < PY1):
        return None
    return PX0, PY0, PX1, PY1, X0, Y0, X1, Y1


def wide_crop(gray, rng):
    PX0, PY0, PX1, PY1 = rng[:4]
    return cv2.resize(gray[PY0:PY1, PX0:PX1], (W_IN, H_IN)).astype(np.float32) / 255.0 - 0.5


def mask_input(mask_u8, rng):
    """같은 픽셀 범위의 마스크를 입력 해상도로 — INTER_AREA 후 0 보다 큰 셀(획 픽셀이 하나라도 걸친 셀)."""
    PX0, PY0, PX1, PY1 = rng[:4]
    return (cv2.resize(mask_u8[PY0:PY1, PX0:PX1].astype(np.float32), (W_IN, H_IN), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)


def head_target(mask_in):
    return mask_in.reshape(HEAD[0], 8, HEAD[1], 8).max(axis=(1, 3)).astype(np.uint8)


def rot_stratum(c_deg):
    a = abs(float(c_deg))
    return "0" if a == 0 else "(0,0.5]" if a <= .5 else "(0.5,1]" if a <= 1 else "(1,2]" if a <= 2 else ">2"


def quad_bbox(q):
    q = np.asarray(q, np.float64)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def rect_overlap_frac(a, b):
    """사각형 a 가 픽셀 범위 b 안에 들어오는 면적 비율."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def certify_wide(o, gray, rng):
    """기존 자(certify_glyph_masks.certify)의 획별 검사를 넓은 크롭 범위에 적용. 반환: 획별 행·글루코스 마스크·요약."""
    PX0, PY0, PX1, PY1 = rng[:4]
    sp = o["stroke_plane"]
    reg = o["stroke_registry"]
    ids = [sid for e in reg for sid in e["ids"]]
    glucose = np.isin(sp, ids)
    crop_u8 = cv2.resize(gray[PY0:PY1, PX0:PX1], (W_IN, H_IN))
    sp_small = cv2.resize(sp[PY0:PY1, PX0:PX1], (W_IN, H_IN), interpolation=cv2.INTER_NEAREST)
    rows = []
    for e in reg:
        for sid in e["ids"]:
            ys, xs = np.nonzero(sp == sid)
            if not len(xs):
                rows.append(dict(id=sid, ch=e["ch"], reason="no_pixels"))
                continue
            edge_cut = cgm.strokes_edge_cut(xs, ys, (PX0, PY0, PX1, PY1))
            m_small = sp_small == sid
            px = int(m_small.sum())
            one = (sp == sid)
            present = cv2.resize(one[PY0:PY1, PX0:PX1].astype(np.float32), (W_IN, H_IN), interpolation=cv2.INTER_AREA) > 0
            area_px = int(present.sum())
            head_cells = int(head_target(present.astype(np.uint8)).sum())
            sep = None
            if px:
                s_ys, s_xs = np.nonzero(m_small)
                stroke = crop_u8[s_ys, s_xs].astype(np.float32)
                ring = cv2.dilate(m_small.astype(np.uint8), np.ones((13, 13), np.uint8)) - m_small
                r_ys, r_xs = np.nonzero(ring)
                bg = crop_u8[r_ys, r_xs].astype(np.float32) if len(r_ys) else np.array([])
                sep = float(abs(stroke.mean() - bg.mean())) if len(bg) else 0.0
            dimmed = (e.get("feat") or {}).get("kind") in ("kill", "subtle")
            rows.append(dict(id=sid, ch=e["ch"], px_nearest=px, px_area=area_px, head_cells=head_cells, edge_cut=bool(edge_cut),
                             sep=(round(sep, 1) if sep is not None else None), dimmed=dimmed,
                             lost=bool(area_px == 0 or head_cells == 0)))
    return rows, glucose


def bake_one(i, row):
    """한 장면: 재렌더 → 재현 대조 → 넓은 크롭·마스크·인증·통계."""
    cv2.setNumThreads(1)
    cgm.SCENE = "device"
    o = cgm.render_cert(row["seed"])
    gray = np.ascontiguousarray(o["panel"])
    gray_sha = sha_bytes(gray.tobytes())
    ids = [sid for e in o["stroke_registry"] for sid in e["ids"]]
    ys, xs = np.nonzero(np.isin(o["stroke_plane"], ids))
    box = quad_bbox(o["quad"])
    rng = wide_range(gray.shape, box)
    if rng is None:
        return dict(i=i, seed=row["seed"], error="empty_range")
    PX0, PY0, PX1, PY1, X0, Y0, X1, Y1 = rng
    sr = (X0, Y0, X1, Y1)
    crop = wide_crop(gray, rng)
    strokes, glucose = certify_wide(o, gray, rng)
    m_in = mask_input(glucose.astype(np.uint8), rng)
    head = head_target(m_in)
    # 좌표 변환 자기 검증 ①: 글루코스 픽셀이 헤드 타깃에 모두 남는가(획 픽셀→입력→헤드)
    # 좌표 변환 자기 검증 ②: 패널→프레임 단사변환(유리 4쌍)으로 밴드 쿼드를 보내 저장 quad 와 비교
    gr = o["glass_rect_panel"]
    Hm = cv2.getPerspectiveTransform(np.float32([[gr[0], gr[1]], [gr[2], gr[1]], [gr[2], gr[3]], [gr[0], gr[3]]]),
                                     np.asarray(o["glass_quad"], np.float32))
    qp_raw = cv2.perspectiveTransform(np.asarray(o["quad_panel"], np.float32)[None], Hm)[0]
    # 합성기는 라벨 쿼드가 프레임을 넘으면 보이는 만큼만(프레임으로 클립) 남긴다 — 같이 클립해 비교한다(클립 장면 26장, 2026-11-28).
    qp = np.stack([np.clip(qp_raw[:, 0], 0, o["W"] - 1), np.clip(qp_raw[:, 1], 0, o["H"] - 1)], 1)
    quad_clipped = bool(((qp_raw[:, 0] < 0) | (qp_raw[:, 0] > o["W"] - 1) | (qp_raw[:, 1] < 0) | (qp_raw[:, 1] > o["H"] - 1)).any())
    qp_err = float(np.abs(qp - np.asarray(o["quad"], np.float32)).max())
    # 주변 요소(패널 좌표 rects)를 프레임으로 보내 넓은 상자 안에 들어오는가
    elems = []
    for r_ in o["rects"]:
        if r_[4] == "band":
            continue
        c = cv2.perspectiveTransform(np.float32([[[r_[0], r_[1]], [r_[2], r_[1]], [r_[2], r_[3]], [r_[0], r_[3]]]]), Hm)[0]
        inside = [PX0 <= p[0] < PX1 and PY0 <= p[1] < PY1 for p in c]
        elems.append(dict(kind=r_[4], included=all(inside), center_in=bool(PX0 <= c[:, 0].mean() < PX1 and PY0 <= c[:, 1].mean() < PY1)))
    gq = quad_bbox(o["glass_quad"])
    band_rect = next((r_ for r_ in o["rects"] if r_[4] == "band"), None)
    db = o.get("digit_box")
    digit_h_in = rel_glyph = None
    if db and band_rect and gr[3] > gr[1] and band_rect[3] > band_rect[1]:
        scale_v = (box[3] - box[1]) / (band_rect[3] - band_rect[1])          # 패널→프레임 세로 배율(밴드에서)
        digit_h_in = round(float(db[3] - db[1]) * scale_v * (H_IN / (PY1 - PY0)), 2)   # 클립 뒤 실제 픽셀 범위 기준
        rel_glyph = round(float(db[3] - db[1]) / (gr[3] - gr[1]), 4)          # 원본 화면(유리) 세로에 대한 글자 높이
    by_id = {s["id"]: s for s in strokes}
    last = o["stroke_registry"][-1]
    last_ok = all(sid in by_id and not by_id[sid].get("lost") and not by_id[sid].get("edge_cut") for sid in last["ids"])
    valid = len(strokes) > 0 and all(not s.get("lost") and not s.get("edge_cut") and s.get("reason") != "no_pixels" for s in strokes)
    rows_m, cols_m = np.nonzero(m_in)
    glyph_h_in = int(rows_m.max() - rows_m.min() + 1) if len(rows_m) else 0     # 입력 마스크로 잰 혈당 획의 실제 세로 폭(px)
    glyph_w_in = int(cols_m.max() - cols_m.min() + 1) if len(cols_m) else 0
    return dict(
        i=i, seed=row["seed"], value=o["label"], split=row["split"], near_group=row["near_group"], profile=o["profile"],
        crop=crop, mask=m_in, head=head,
        gray_sha256=gray_sha, gray_eq=bool(gray_sha == row["gray_sha256"]),
        strokes_eq=bool(sorted(zip(xs.tolist(), ys.tolist())) == sorted(zip(STROKE_XS[STROKE_OFF[i]:STROKE_OFF[i + 1]].tolist(), STROKE_YS[STROKE_OFF[i]:STROKE_OFF[i + 1]].tolist()))),
        box_eq=bool(np.allclose(box, row["gt_box_orig"], atol=1e-6)), range=[PX0, PY0, PX1, PY1], wide_box=[round(v, 3) for v in sr],
        quad_clipped_by_frame=quad_clipped,
        clipped=[bool(X0 < 0), bool(Y0 < 0), bool(X1 > gray.shape[1]), bool(Y1 > gray.shape[0])],
        clip_frac=round(max(0.0, 1.0 - ((PX1 - PX0) * (PY1 - PY0)) / ((X1 - X0) * (Y1 - Y0))), 4),   # 확장상자 가운데 원본 밖으로 잘린 면적 비율
        anisotropy=round(float((W_IN / (PX1 - PX0)) / (H_IN / (PY1 - PY0))), 4),                        # 클립 뒤 범위 기준 가로/세로 배율비
        glass_in_crop=round(rect_overlap_frac(gq, [PX0, PY0, PX1, PY1]), 4), crop_in_glass=round(rect_overlap_frac([PX0, PY0, PX1, PY1], gq), 4),
        elements=elems, quad_map_err=round(qp_err, 3), c_deg=o["c_deg"], rot=rot_stratum(o["c_deg"]),
        stroke_rows=strokes, n_strokes=len(strokes), label_valid=bool(valid), last_digit_ok=bool(last_ok),
        glyph_h_in=glyph_h_in, glyph_w_in=glyph_w_in,
        digit_box_h_in_est=digit_h_in, rel_glyph_size=rel_glyph, text_heights=list(o.get("text_heights") or []))
def main():
    global STROKE_XS, STROKE_YS, STROKE_OFF
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=0, help="연기 — 앞 N장만(pool_smoke 에 쓴다, 정본 아님)")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    meta = json.loads((POOL_DIR / "pool.json").read_text(encoding="utf-8"))
    rows_all = meta["rows"]
    z = np.load(POOL_DIR / "pool_inputs.npz")                 # 작은 멤버만 읽는다(frames_u8·crops 는 건드리지 않음)
    STROKE_XS, STROKE_YS, STROKE_OFF = z["stroke_xs"], z["stroke_ys"], z["stroke_offsets"]
    out = OUT_DIR / ("pool_smoke" if args.limit else "pool")
    if out.exists():
        raise SystemExit(f"{out} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True)
    rows = rows_all[: args.limit or len(rows_all)]
    bakes, errors = [], []
    for k, r in enumerate(rows, 1):
        b = bake_one(r["i"], r)
        (errors if "error" in b else bakes).append(b)
        if k % 200 == 0 or k == len(rows):
            print(f"baked {k}/{len(rows)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    crops = np.stack([b["crop"] for b in bakes]).astype(np.float32)
    masks = np.stack([b["mask"] for b in bakes]).astype(np.uint8)
    heads = np.stack([b["head"] for b in bakes]).astype(np.uint8)
    for b, c in zip(bakes, crops):
        b["crop_sha256"] = sha_bytes(np.ascontiguousarray(c).tobytes())
        b.pop("crop"), b.pop("mask"), b.pop("head")
    np.savez_compressed(out / "wide_inputs.npz", crops=crops, masks=masks, heads=heads, idx=np.array([b["i"] for b in bakes], np.int64))
    q = lambda v: ({k: round(float(x), 4) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))} if len(v) else None)
    tr = [b for b in bakes if b["split"] == "train"]
    va = [b for b in bakes if b["split"] == "val"]
    st = [s for b in bakes for s in b["stroke_rows"]]
    invalid = [dict(i=b["i"], seed=b["seed"], value=b["value"], split=b["split"],
                    reasons=sorted({("edge_cut" if s.get("edge_cut") else "") + ("lost" if s.get("lost") else "") + (s.get("reason") or "") for s in b["stroke_rows"] if s.get("edge_cut") or s.get("lost") or s.get("reason")}))
               for b in bakes if not b["label_valid"]]
    kinds = Counter(e["kind"] for b in bakes for e in b["elements"])
    kinds_in = Counter(e["kind"] for b in bakes for e in b["elements"] if e["included"])
    td = lambda b: any(("time" in e["kind"] or "date" in e["kind"]) and e["included"] for e in b["elements"])
    # 실제 학습 계획(make_plan 20K)에서 날짜/시간이 함께 남은 노출·기울어진 노출의 수
    import compare_scale_2k as cs
    by_i = {b["i"]: b for b in bakes}
    tr_idx = [r["i"] for r in rows_all if r["split"] == "train"]
    plan = cs.make_plan(tr_idx, 20000)
    expo = Counter()
    for idx in plan:
        for i in idx:
            b = by_i.get(i)
            if b is None:
                expo["missing"] += 1
                continue
            expo["total"] += 1
            expo["time_or_date_included"] += int(td(b))
            expo["tilted"] += int(b["rot"] != "0")
            expo["invalid_label"] += int(not b["label_valid"])
    sets = lambda key: (set(key(tr)), set(key(va)))
    s_seed, s_gray, s_crop, s_grp = (sets(lambda bs: {b["seed"] for b in bs}), sets(lambda bs: {b["gray_sha256"] for b in bs}),
                                     sets(lambda bs: {b["crop_sha256"] for b in bs}), sets(lambda bs: {b["near_group"] for b in bs}))
    sep_ok = all(not (a & b) for a, b in (s_seed, s_gray, s_crop, s_grp))
    gate = dict(
        render_repro_ok=bool(bakes) and all(b["gray_eq"] and b["strokes_eq"] and b["box_eq"] for b in bakes),
        no_empty_range=not errors,
        quad_map_ok=bool(bakes) and max(b["quad_map_err"] for b in bakes) <= 0.5,
        split_separated=sep_ok,
        labels_ok=all(b["label_valid"] and b["last_digit_ok"] for b in bakes),
        masks_nonempty=bool(bakes) and all(bool(m.any()) for m in masks) and all(bool(h.any()) for h in heads),
        plan_has_date_time_and_tilt=bool(not args.limit and expo["time_or_date_included"] > 0 and expo["tilted"] > 0),
        environment=dict(device="cpu", python=platform.python_version(), cv2=cv2.__version__, numpy=np.__version__))
    gate["passed"] = bool(all(v is True for k, v in gate.items() if k.endswith("_ok") or k in ("no_empty_range", "split_separated", "masks_nonempty", "plan_has_date_time_and_tilt")))
    summary = dict(
        n=len(bakes), train=len(tr), val=len(va), errors=errors,
        label_valid=dict(train=sum(b["label_valid"] for b in tr), val=sum(b["label_valid"] for b in va), invalid=invalid),
        last_digit_ok=sum(b["last_digit_ok"] for b in bakes),
        strokes=dict(n=len(st), lost=sum(bool(s.get("lost")) for s in st), edge_cut=sum(bool(s.get("edge_cut")) for s in st),
                     px_area=q([s["px_area"] for s in st if "px_area" in s]), px_nearest=q([s["px_nearest"] for s in st if "px_nearest" in s]),
                     below_min_stroke_px_8=sum(1 for s in st if s.get("px_nearest", 0) < cgm.MIN_STROKE_PX),
                     below_min_stroke_px_8_area=sum(1 for s in st if s.get("px_area", 999) < cgm.MIN_STROKE_PX),
                     sep=q([s["sep"] for s in st if s.get("sep") is not None]), below_min_sep_30=sum(1 for s in st if s.get("sep") is not None and s["sep"] < cgm.MIN_SEP),
                     head_cells=q([s["head_cells"] for s in st if "head_cells" in s])),
        rot_strata=dict(train=dict(Counter(b["rot"] for b in tr)), val=dict(Counter(b["rot"] for b in va))),
        elements=dict(present=dict(kinds), included=dict(kinds_in),
                      scenes_with_time_or_date_included=dict(train=sum(td(b) for b in tr), val=sum(td(b) for b in va)),
                      scenes_with_any_element=dict(train=sum(bool(b["elements"]) for b in tr), val=sum(bool(b["elements"]) for b in va))),
        glass_in_crop=q([b["glass_in_crop"] for b in bakes]), crop_in_glass=q([b["crop_in_glass"] for b in bakes]),
        anisotropy=q([b["anisotropy"] for b in bakes]), clip_frac=q([b["clip_frac"] for b in bakes]),
        glyph_h_in=q([b["glyph_h_in"] for b in bakes]), glyph_w_in=q([b["glyph_w_in"] for b in bakes]),
        digit_box_h_in_est=q([b["digit_box_h_in_est"] for b in bakes if b["digit_box_h_in_est"] is not None]),
        quad_clipped_by_frame=sum(b["quad_clipped_by_frame"] for b in bakes), sep_below_30_scenes=sum(1 for b in bakes if any(s.get("sep") is not None and s["sep"] < cgm.MIN_SEP for s in b["stroke_rows"])),
        rel_glyph_size=q([b["rel_glyph_size"] for b in bakes if b["rel_glyph_size"] is not None]),
        clipped=dict(left=sum(b["clipped"][0] for b in bakes), top=sum(b["clipped"][1] for b in bakes), right=sum(b["clipped"][2] for b in bakes), bottom=sum(b["clipped"][3] for b in bakes)),
        plan_20k_exposures=dict(expo), quad_map_err_max=(max(b["quad_map_err"] for b in bakes) if bakes else None),
        rule=dict(input="256×160(가로×세로) 회색/255−0.5", expand="밴드 쿼드(워프 후) 모서리 범위에서 좌우 각 너비 0.35배·위아래 각 높이 0.75배, pad 2px, 원본 경계 클립, 리사이즈(비등방)",
                  mask="같은 픽셀 범위·INTER_AREA>0 → 입력 160×256, 헤드 20×32 는 8×8 max", head_hw=list(HEAD),
                  label_valid="잘림 없음·입력에 1px 이상·헤드에 1셀 이상", certify="certify_glyph_masks 의 획별 규칙(경계·리사이즈 후 픽셀·13×13 고리 대비)을 넓은 크롭 범위에 적용"))
    rec = dict(scope="72차 입력 집합 — 합성 wide crop+값+혈당 획 마스크", smoke=bool(args.limit), rule=summary["rule"], summary=summary, gate=gate,
               hash_bindings=dict(script_sha256=sha_bytes(Path(__file__).read_bytes()), synth_panel_sha256=sha_bytes((HERE / "synth_panel.py").read_bytes()),
                                  certify_glyph_masks_sha256=sha_bytes((HERE / "certify_glyph_masks.py").read_bytes()),
                                  pool_json_sha256=sha_bytes((POOL_DIR / "pool.json").read_bytes()), pool_inputs_sha256=meta["summary"]["hash_bindings"]["pool_inputs_sha256"],
                                  wide_inputs_npz=sha_bytes((out / "wide_inputs.npz").read_bytes())),
               rows=[{k: v for k, v in b.items()} for b in bakes], seconds=round(time.perf_counter() - T0, 1))
    (out / "wide_pool.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(dict(gate=gate, n=summary["n"], label_valid={k: v for k, v in summary["label_valid"].items() if k != "invalid"},
                          invalid_n=len(invalid), strokes={k: v for k, v in summary["strokes"].items() if not isinstance(v, dict)},
                          strokes_q={k: v for k, v in summary["strokes"].items() if isinstance(v, dict)},
                          rot=summary["rot_strata"], elements=summary["elements"], glass_in_crop=summary["glass_in_crop"], anisotropy=summary["anisotropy"],
                          glyph_h_in=summary["glyph_h_in"], glyph_w_in=summary["glyph_w_in"], clip_frac=summary["clip_frac"], rel_glyph=summary["rel_glyph_size"], clipped=summary["clipped"], expo=summary["plan_20k_exposures"],
                          quad_map_err_max=summary["quad_map_err_max"], seconds=rec["seconds"]), ensure_ascii=False, default=str), flush=True)
    if not args.limit and not gate["passed"]:
        print("GATE FAILED", json.dumps({k: v for k, v in gate.items() if v is not True}, ensure_ascii=False), flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
