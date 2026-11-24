"""2-view 검증 파일럿 33차 — x 방향 확장만 비교 (2026-11-25, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 07:15 판정(원문):
"32차 판정: 24 PNG 해시·직접 눈검, 공개 SHA 021e5095…. 상단 strong 13 판에서 전체 숫자 드러남(t001 68↔168,
t006 99↔199, t013 6↔61), pending 예시는 넓은 뷰에서 마지막 숫자 경계가 남는다(t014/t020 등). strong 13과
control 16은 파일럿 재현·QA 기준만 동결. 이 큐에 없는 control 16 전수 시각 승인은 아님. head 학습
규모/승인 보류. 다음은 같은 64절단과 16 control에서 x 방향 확장만 비교(각 변 0.25/0.50/0.75, y 각 변 0.25
고정; 같은 중심 및 클립·144×96·세로). 위치/폭 후보 결정은 모델 출력 없이 기하·가독성으로만. 전체 획 포함·
원값의 글자 크기(넓은 뷰로 줄어드는 픽셀), 화면 밖 클립, 실제 입력 밀도, 주변 날짜/단위/기기 비율(가능한
마스크·눈검), 영행/잘린 확대를 차례로 분해. px full과 범위는 v3 계약 그대로. 0.25 결과 13 재현. 충분한
원값 획과 최소 해상도를 동시에 확보하는 가설을 비교할 대표 큐 최대 24에 유효 2자리 control 최소 5을
포함하고, 옵션별 A 좁은 SHA 동일·좌우 구별·겹침·저대비 n. 51 pending 중 확대 뒤에도 불명은 ignore. 새
파일과 명령, 해시를 handoff. 동결 eval에서 파라미터 탐색 금지, 실촬/학습/앱 미실행. TASK running 유지."

계약 — 슬롯·획 픽셀·범위·strong 판정은 전부 v3(pilot_two_view_v3_32) 함수를 그대로 부른다:
ordered_slots · slot_px_in_range · full_px · min_margin · quad_aabb · render_like_pool ·
crop_pixel_range/crop_loader_path(±2 규약). 이 파일이 새로 더하는 것은 넓은 상자의 x 배율뿐이다.
모델(선택자·리더)은 로드하지 않는다 — 위치/폭 판단에 모델 출력을 쓰지 않는다.

판정 문구에서 모호한 세 곳 — 추측으로 좁히지 않고 겹치는 읽기를 전부 잰다(handoff 에 명시):
- "세로": 합성 판은 가로형(467×896)이다. "y 각 변 0.25 고정"의 되풀이로 읽었다 — 세로 확장은 옵션과
  무관하게 0.25 이고 옵션은 x 배율만 바꾼다.
- "영행/잘린 확대": (가) 분해표의 0건 행은 빠짐없이 남긴다 (나) 실제 입력 범위 중 숫자 획·보조 텍스트가
  없는 빈 행/열 비율 (다) 명목 확장이 화면 밖에서 잘린 양과 실현 확장.
- "겹침": (가) 옵션 간 strong 집합의 중복(포함 관계) (나) 같은 장면 좌·우 절단이 모두 strong (다) 넓은 뷰와
  주변 줄(time/date/unit/mem…)의 겹침.

주변 요소의 마스크 — 세 좌표계를 섞지 않는다. rects 는 워프 전 패널 좌표, quad·glass_quad·digit_box 는
이미지 좌표다. 이미지 전체가 한 동차변환으로 워프되므로(synth_panel._warp_img — warpPerspective 뒤
warpAffine) 클립되지 않은 유리 사각형 4쌍(glass_rect_panel→glass_quad)에서 그 변환을 복원해 주변 줄
상자를 이미지 좌표로 옮긴다. 내보낸 quad 는 프레임으로 클립된 값이라 대응점이 아니다(잘린 구도 장면에서
적발). 장면마다 독립적인 두 점으로 검증한다: 밴드 rect → digit_box, clip(H(quad_panel)) == quad
(오차 < 0.05 px, 아니면 중단).

저대비: 합성기 자체의 정의 c_deg < 0.40 (synth_panel.py — LOWC_GRAIN 주석 "저대비(c<0.40)", 본문
`if LOWC_GRAIN and c_deg < 0.40`). 이 파일에서 문턱을 새로 정하지 않는다.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np

import compare_scale_2k as cs
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
import pilot_two_view_v3_32 as v3
from candidate_paths_smoke import CROP_H, CROP_W, crop_loader_path, crop_pixel_range, set_deterministic

HERE = Path(__file__).resolve().parent
OPTS = (0.25, 0.50, 0.75)
KEYS = ("0.25", "0.50", "0.75")
FY = 0.25
LOWC = 0.40
QUEUE_MAX, QUEUE_CONTROL_MIN, QUEUE_PENDING = 24, 5, 6
ZOOM = 4
V3_JSON_SHA = "b6ca616bb5ec1fccff77cc60abe781d3b879a2562612d4da560062f61dc9acd2"
V3_SCRIPT_SHA = "e942b39661ee810b31c295e8e4297eb718e400ed48f1d8df096b8358e891086a"
P29_JSON_SHA = "b0eae3d63004d6e742bf16bbd95fced25e229226ee8eb33fdce663ba49175257"
SIDES = ("left", "right", "top", "bottom")
SURROUND = ("ink_frac", "band_frac", "glass_frac", "nonglass_frac", "aux_frac", "blank_row_frac", "blank_col_frac")


def key(f):
    return f"{f:.2f}"


def sha_file(path):
    return d3.sha_file(path)


def tensor_sha(t):
    return v3.tensor_sha(t)


def expand_xy(box, fx, fy, shape):
    """v3.expand_box 의 x·y 배율 분리판. 명목 상자(클립 전)와 클립 뒤 상자를 함께 돌려준다.
    fx=fy=0.25 이면 v3.expand_box(box, 0.25) 와 같은 연산 순서 → 같은 값(self_test 에서 증명)."""
    w, h = box[2] - box[0], box[3] - box[1]
    nominal = [box[0] - w * fx, box[1] - h * fy, box[2] + w * fx, box[3] + h * fy]
    clipped = [max(0, nominal[0]), max(0, nominal[1]), min(shape[1], nominal[2]), min(shape[0], nominal[3])]
    return nominal, clipped


def rect_corners(r):
    return np.float32([[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]])


def panel_to_image(o):
    """워프 전 패널 좌표 → 이미지 좌표 동차행렬.

    대응점은 유리 사각형 4쌍(glass_rect_panel → glass_quad) — 둘 다 프레임으로 클립되지 않은 값이다.
    내보낸 quad 는 프레임 넘음분이 잘려 있다(synth_panel — "라벨이 프레임을 넘으면 보이는 만큼만") 그래서
    대응점으로 쓸 수 없다: quad_panel→quad 로 복원했다가 잘린 구도 장면에서 106/139px 오차로 적발됐다.
    검증(대응점과 다른 점): ① 밴드 rect 모서리 → AABB == digit_box ② clip(H(quad_panel)) == quad."""
    Hm = cv2.getPerspectiveTransform(rect_corners(o["glass_rect_panel"]).reshape(4, 2),
                                     np.asarray(o["glass_quad"], np.float32).reshape(4, 2))

    def pts(r):
        return cv2.perspectiveTransform(rect_corners(r).reshape(-1, 1, 2), Hm).reshape(4, 2)

    br = next(r for r in o["rects"] if r[4] == "band")
    pb = pts(br[:4])
    aabb = np.float32([pb[:, 0].min(), pb[:, 1].min(), pb[:, 0].max(), pb[:, 1].max()])
    err_band = float(np.abs(aabb - np.asarray(o["digit_box"], np.float32)).max())
    q = cv2.perspectiveTransform(np.asarray(o["quad_panel"], np.float32).reshape(4, 1, 2), Hm).reshape(4, 2)
    qc = np.clip(q, [0, 0], [o["W"] - 1, o["H"] - 1])
    err_quad = float(np.abs(qc - np.asarray(o["quad"], np.float32)).max())
    return Hm, err_band, err_quad, bool((np.abs(qc - q) > 1e-6).any())


def prepare(o):
    """장면 공용 준비 — 동차변환 검증(안 되면 중단) 뒤 주변 줄 사각형을 이미지 좌표로."""
    Hm, e1, e2, clipped = panel_to_image(o)
    assert max(e1, e2) < 0.05, ("패널→이미지 동차변환 재현 오차", o.get("profile"), e1, e2)
    o["_aux"] = aux_quads(o, Hm)
    return e1, e2, clipped


def aux_quads(o, Hm):
    """밴드 아닌 요소(time/date/unit/mem…)를 이미지 좌표 사각형으로."""
    out = []
    for r in o["rects"]:
        if r[4] == "band":
            continue
        p = cv2.perspectiveTransform(rect_corners(r[:4]).reshape(-1, 1, 2), Hm).reshape(4, 2)
        out.append((r[4], p.astype(np.float32)))
    return out


def stroke_gaps(sp, slots, sx):
    """인접 슬롯 획 사이의 행별 최소 가로 간격(입력 px). bbox 차가 아니라 실제 획 픽셀로 잰다 —
    기울어진 숫자는 bbox 가 겹쳐 bbox 차가 음수로 나온다. 두 슬롯이 같은 행에 모두 있는 행만."""
    gaps = []
    for a, b in zip(slots, slots[1:]):
        y0, y1 = int(min(a["bbox"][1], b["bbox"][1])), int(max(a["bbox"][3], b["bbox"][3]))
        x0, x1 = int(min(a["bbox"][0], b["bbox"][0])), int(max(a["bbox"][2], b["bbox"][2]))
        sub = sp[y0:y1, x0:x1]
        swap = b["bbox"][0] < a["bbox"][0]
        g = None
        for ya, yb in zip(np.isin(sub, a["ids"]), np.isin(sub, b["ids"])):
            xa, xb = np.nonzero(ya)[0], np.nonzero(yb)[0]
            if len(xa) and len(xb):
                d = int((xa.min() - xb.max() - 1) if swap else (xb.min() - xa.max() - 1))
                g = d if g is None else min(g, d)
        if g is not None:
            gaps.append(g * sx)
    return gaps


def view(o, slots, gray, box):
    """한 상자의 실제 입력(144×96) 기하·획·주변 비율. 범위는 crop_pixel_range 단 한 곳에서."""
    shape = gray.shape
    rng = crop_pixel_range(shape, box)
    if rng is None:
        return None
    PX0, PY0, PX1, PY1 = rng
    cw, ch = PX1 - PX0, PY1 - PY0
    sx, sy = CROP_W / cw, CROP_H / ch                      # 입력 px / 원본 px
    sp = o["stroke_plane"]
    ws = v3.slot_px_in_range(sp, slots, rng)
    inside = np.zeros(shape, bool)
    inside[PY0:PY1, PX0:PX1] = True
    missing, sizes = {}, []
    for s in slots:
        m = np.isin(sp, s["ids"])
        miss = m & ~inside
        if miss.any():
            ys, xs = np.nonzero(miss)
            if (xs < PX0).all():
                d = "left"
            elif (xs >= PX1).all():
                d = "right"
            elif (ys < PY0).all():
                d = "above"
            elif (ys >= PY1).all():
                d = "below"
            else:
                d = "mixed"
            missing[s["idx"]] = (int(miss.sum()), d)
        b = s["bbox"]
        t_src = 2.0 * float(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5).max())
        sizes.append(dict(idx=s["idx"], ch=s["ch"], h_in=(b[3] - b[1]) * sy, w_in=(b[2] - b[0]) * sx,
                          t_x_in=t_src * sx, t_y_in=t_src * sy, px_in=ws[s["idx"]] * sx * sy))
    area = float(cw * ch)
    rp = np.float32([[PX0, PY0], [PX1, PY0], [PX1, PY1], [PX0, PY1]]).reshape(-1, 1, 2)

    def inter(poly):
        a, _ = cv2.intersectConvexConvex(np.asarray(poly, np.float32).reshape(-1, 1, 2), rp)
        return float(a) / area

    crop = (slice(PY0, PY1), slice(PX0, PX1))
    aux_mask = np.zeros(shape, np.uint8)
    aux_in = []
    for kind, poly in o["_aux"]:
        km = np.zeros(shape, np.uint8)
        cv2.fillPoly(km, [np.round(poly).astype(np.int32)], 1)
        f = float(km[crop].mean())
        if f > 0:
            aux_in.append([kind, round(f, 4)])
        aux_mask |= km
    content = (sp > 0) | (aux_mask > 0)
    return dict(rng=rng, ws=ws, missing=missing, sizes=sizes, cw=cw, ch=ch, sx=sx, sy=sy,
                gaps_in=stroke_gaps(sp, slots, sx),
                ink_frac=sum(ws.values()) / area, band_frac=inter(o["quad"]), glass_frac=inter(o["glass_quad"]),
                aux_frac=float(aux_mask[crop].mean()), aux_in=aux_in,
                blank_row_frac=float((~content[crop].any(axis=1)).mean()),
                blank_col_frac=float((~content[crop].any(axis=0)).mean()))


def opt_record(o, slots, gray, narrow, narrow_sha, f, fp):
    """넓은 상자 한 옵션분(원료). complete 은 v3 과 같은 식(wide[slot]==full_px[slot]>0)."""
    nominal, wide = expand_xy(narrow, f, FY, gray.shape)
    v = view(o, slots, gray, wide)
    if v is None:
        return None
    assert abs((nominal[0] + nominal[2]) / 2 - (narrow[0] + narrow[2]) / 2) < 1e-9      # 같은 중심
    assert abs((nominal[1] + nominal[3]) / 2 - (narrow[1] + narrow[3]) / 2) < 1e-9
    # 옵션별 A 좁은 SHA 동일 — 옵션을 바꿔도 좁은 텐서를 다시 만들어 해시까지 대조한다(믿지 않고 잰다).
    assert tensor_sha(crop_loader_path(gray, narrow)) == narrow_sha, ("A 좁은 SHA 불일치", narrow, f)
    wc = crop_loader_path(gray, wide)
    assert crop_pixel_range(gray.shape, wide) == v["rng"]
    v.update(box=wide, nominal=nominal, sha=tensor_sha(wc), complete=all(v["ws"].get(i, 0) == fp.get(i, 0) > 0 for i in range(len(slots))),
             tile=v3.panel_img(v3.denorm(wc), CROP_H))
    return v


def clip_info(nominal, clipped, narrow, shape):
    """화면 밖 클립·실현 확장·중심 이동. 명목 중심은 좁은 상자 중심과 같다(같은 중심)."""
    H, W = shape
    c = dict(left=max(0.0, -nominal[0]), top=max(0.0, -nominal[1]),
             right=max(0.0, nominal[2] - W), bottom=max(0.0, nominal[3] - H))
    w, h = narrow[2] - narrow[0], narrow[3] - narrow[1]
    return dict(clipped_px={k: round(v, 1) for k, v in c.items()}, any_clip=any(v > 1e-9 for v in c.values()),
                realized=dict(left=(narrow[0] - clipped[0]) / w, right=(clipped[2] - narrow[2]) / w,
                              top=(narrow[1] - clipped[1]) / h, bottom=(clipped[3] - narrow[3]) / h),
                center_shift_px=[((clipped[0] + clipped[2]) - (narrow[0] + narrow[2])) / 2,
                                 ((clipped[1] + clipped[3]) - (narrow[1] + narrow[3])) / 2])


def public_opt(v, narrow, shape, chars):
    """JSON 에 남기는 옵션 기록."""
    ci = clip_info(v["nominal"], v["box"], narrow, shape)
    sz = v["sizes"]
    return dict(box=v["box"], nominal=v["nominal"], rng=list(v["rng"]), sha=v["sha"],
                ws={f"{chars[i]}{i}": v["ws"][i] for i in sorted(v["ws"])}, complete=v["complete"],
                strong=v.get("strong"), valid=v.get("valid"),
                margin=None if v.get("margin") is None else round(v["margin"], 2),
                missing={f"{chars[i]}{i}": list(m) for i, m in sorted(v["missing"].items())},
                clipped_px=ci["clipped_px"], any_clip=ci["any_clip"], realized=ci["realized"],
                center_shift_px=ci["center_shift_px"],
                size=dict(h_in=[round(s["h_in"], 2) for s in sz], w_in=[round(s["w_in"], 2) for s in sz],
                          t_x_in=[round(s["t_x_in"], 2) for s in sz], t_y_in=[round(s["t_y_in"], 2) for s in sz],
                          px_in=[round(s["px_in"], 1) for s in sz], stroke_gap_in=[round(x, 2) for x in v["gaps_in"]]),
                density=dict(crop_w=v["cw"], crop_h=v["ch"], sx_in=round(v["sx"], 4), sy_in=round(v["sy"], 4),
                             sx_over_sy=round(v["sx"] / v["sy"], 4)),
                surround=dict(ink_frac=round(v["ink_frac"], 4), band_frac=round(v["band_frac"], 4),
                              glass_frac=round(v["glass_frac"], 4), nonglass_frac=round(1 - v["glass_frac"], 4),
                              aux_frac=round(v["aux_frac"], 4), aux_in=v["aux_in"],
                              blank_row_frac=round(v["blank_row_frac"], 4), blank_col_frac=round(v["blank_col_frac"], 4)))


def dist(vals):
    """관측 범위 — 0건 행도 n=0 으로 남긴다(버리지 않는다)."""
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return dict(n=0)
    q = np.percentile(vals, [5, 25, 50, 75, 95])
    return dict(n=len(vals), min=round(min(vals), 2), p5=round(float(q[0]), 2), p25=round(float(q[1]), 2),
                median=round(float(q[2]), 2), p75=round(float(q[3]), 2), p95=round(float(q[4]), 2), max=round(max(vals), 2))


def sides(rows):
    """좌·우 건수 — 0건 변도 비우지 않고 남긴다(판정 문구 "영행"의 읽기 (가))."""
    c = Counter(r["side"] for r in rows)
    return {"left": int(c.get("left", 0)), "right": int(c.get("right", 0))}


def is_ok(r, k):
    v = r["opt"][k]
    return v["strong"] if r["kind"] == "cut" else v["valid"]   # control 기록의 strong 키는 None 이다 — 종류로 가른다


def option_summary(rows, k, cuts):
    """옵션별 분해 — 순서: 전체 획 포함 → 글자 크기 → 화면 밖 클립 → 입력 밀도 → 주변 비율 → 빈 행/잘린 확장."""
    def g(rs, fn):
        return dist([fn(r) for r in rs])

    raw = lambda r: r["raw"][k]
    ok = [r for r in rows if is_ok(r, k)]
    no = [r for r in rows if not is_ok(r, k)]
    clipped = [r for r in rows if r["opt"][k]["any_clip"]]

    def size(rs):
        return dict(digit_h_in=g(rs, lambda r: min(s["h_in"] for s in raw(r)["sizes"])),
                    digit_w_in=g(rs, lambda r: min(s["w_in"] for s in raw(r)["sizes"])),
                    digit_w_max_in=g(rs, lambda r: max(s["w_in"] for s in raw(r)["sizes"])),
                    stroke_t_in=g(rs, lambda r: min(min(s["t_x_in"], s["t_y_in"]) for s in raw(r)["sizes"])),
                    digit_px_in=g(rs, lambda r: sum(s["px_in"] for s in raw(r)["sizes"])),
                    stroke_gap_in=g(rs, lambda r: min(raw(r)["gaps_in"]) if raw(r)["gaps_in"] else None),
                    squeeze_sx_over_sy=g(rs, lambda r: raw(r)["sx"] / raw(r)["sy"]))

    if cuts:
        xclip = dict(cut_side_clipped_rows=sum(1 for r in rows if r["opt"][k]["clipped_px"][r["side"]] > 0), any_x_clipped_rows=None)
    else:
        xclip = dict(cut_side_clipped_rows=None,
                     any_x_clipped_rows=sum(1 for r in rows if r["opt"][k]["clipped_px"]["left"] > 0 or r["opt"][k]["clipped_px"]["right"] > 0))
    return dict(
        included=dict(n=len(ok), by_side=sides(ok) if cuts else None,
                      not_included=len(no), not_included_by_side=sides(no) if cuts else None,
                      missing_dirs=dict(Counter(m[1] for r in no for m in r["opt"][k]["missing"].values()))),
        lowc=dict(included=sum(r["lowc"] for r in ok), all=sum(r["lowc"] for r in rows), n=len(rows)),
        size_all=size(rows), size_included=size(ok),
        clip=dict(rows_any=len(clipped),
                  by_side={sd: sum(1 for r in rows if r["opt"][k]["clipped_px"][sd] > 0) for sd in SIDES},
                  px_any=g(clipped, lambda r: sum(r["opt"][k]["clipped_px"].values())),
                  abs_center_shift_x_px=g(clipped, lambda r: abs(r["opt"][k]["center_shift_px"][0])),
                  abs_center_shift_y_px=g(clipped, lambda r: abs(r["opt"][k]["center_shift_px"][1])), **xclip),
        density=dict(crop_w=g(rows, lambda r: raw(r)["cw"]), crop_h=g(rows, lambda r: raw(r)["ch"]),
                     sx_in=g(rows, lambda r: raw(r)["sx"]), sy_in=g(rows, lambda r: raw(r)["sy"])),
        realized={sd: g(rows, lambda r, sd=sd: r["opt"][k]["realized"][sd]) for sd in SIDES},
        surround={f: g(rows, lambda r, f=f: r["opt"][k]["surround"][f]) for f in SURROUND},
        aux_lines_in_view=g(rows, lambda r: len(r["opt"][k]["surround"]["aux_in"])),
        aux_kinds_in_view=dict(Counter(a[0] for r in rows for a in r["opt"][k]["surround"]["aux_in"])))


def pattern(r):
    return tuple(k for k in KEYS if r["opt"][k]["strong"])


def ignore_reason(r):
    """0.75 에서도 온전하지 않은 절단의 사유 — 못 들어온 획의 방향 + 절단쪽이 화면에서 잘렸는지."""
    v = r["opt"]["0.75"]
    dirs = "|".join(sorted({m[1] for m in v["missing"].values()}))
    return dirs + ("|cut_side_clipped" if v["clipped_px"][r["side"]] > 0 else "")


def self_test():
    """작은 단위 증명 — 장면 없이 순수 함수만."""
    rng = np.random.RandomState(20261217)
    shape = (467, 896)
    boxes = [[0.0, 0.0, 10.0, 10.0], [0.0, 100.0, 500.0, 300.0], [400.0, 100.0, 896.0, 300.0],
             [100.0, 400.0, 300.0, 467.0], [880.0, 455.0, 896.0, 467.0], [0.0, 0.0, 1.0, 467.0]]
    for _ in range(200):
        a, b, c, d = rng.uniform(-5, 901, 4)
        boxes.append([min(a, c), min(b, d), max(a, c), max(b, d)])
    n_live = 0
    for b in boxes:
        _, cl = expand_xy(b, 0.25, 0.25, shape)
        ref = v3.expand_box(b, 0.25, shape)
        assert cl == ref, (b, cl, ref)                                   # (1) 0.25 옵션 = v3 상자
        nom = [expand_xy(b, f, FY, shape) for f in OPTS]
        for nm, clp in nom:                                              # (2) y 고정·중심 동일
            assert nm[1] == nom[0][0][1] and nm[3] == nom[0][0][3]
            assert clp[1] == nom[0][1][1] and clp[3] == nom[0][1][3]
            assert abs((nm[0] + nm[2]) / 2 - (b[0] + b[2]) / 2) < 1e-9 and abs((nm[1] + nm[3]) / 2 - (b[1] + b[3]) / 2) < 1e-9
        x0 = [nm[1][0] for nm in nom]
        x1 = [nm[1][2] for nm in nom]
        assert all(a >= c - 1e-12 for a, c in zip(x0, x0[1:])) and all(a <= c + 1e-12 for a, c in zip(x1, x1[1:]))   # (3) x 단조
        r0 = [crop_pixel_range(shape, nm[1]) for nm in nom]
        live = [x is not None for x in r0]
        assert live in ([False] * 3, [False, False, True], [False, True, True], [True] * 3)   # (4) 한 번 유효하면 유효
        if all(live):                                                     # 실제 범위의 포함 관계(y 고정)
            assert r0[0][1] == r0[1][1] == r0[2][1] and r0[0][3] == r0[1][3] == r0[2][3]
            assert r0[0][0] >= r0[1][0] >= r0[2][0] and r0[0][2] <= r0[1][2] <= r0[2][2]
        n_live += sum(live)
    b = [0.0, 100.0, 200.0, 200.0]
    ci = clip_info(*expand_xy(b, 0.75, FY, shape), b, shape)
    assert ci["any_clip"] and ci["clipped_px"]["left"] == 150.0 and ci["realized"] == dict(left=0.0, right=0.75, top=0.25, bottom=0.25)
    assert ci["center_shift_px"] == [75.0, 0.0]                          # (5) 왼쪽이 잘려 중심이 오른쪽으로 — 잘린 확대
    b2 = [300.0, 100.0, 500.0, 200.0]
    ci2 = clip_info(*expand_xy(b2, 0.75, FY, shape), b2, shape)
    assert not ci2["any_clip"] and ci2["center_shift_px"] == [0.0, 0.0]
    assert ci2["realized"] == dict(left=0.75, right=0.75, top=0.25, bottom=0.25)
    return dict(boxes=len(boxes), boxes_with_live_range=n_live, opt_0_25_equals_v3_expand_box=True, y_fixed_center_same=True,
                x_monotone=True, pixel_range_nested=True, clip_and_center_shift=True)


def tensor_bbox_max_err(o, slots, v):
    """글자 크기(기하식 h_in·w_in)를 실제 리사이즈와 대조 — 슬롯 마스크를 144×96 으로 같은 선형 보간으로
    줄여 0.5 문턱 bbox 를 잰다. 그 옵션에서 온전히 들어온 슬롯만 비교한다.
    한도는 모서리당 1px(=2.0): 축소된 선형 보간 뒤 문턱 bbox 는 각 모서리가 최대 1px 어긋난다.
    처음에 1.51 로 두었다가 전체 실행에서 1.834 로 걸렸다 — 공식 오류가 아니라 한도가 한 끗 낮았다."""
    PX0, PY0, PX1, PY1 = v["rng"]
    sp = o["stroke_plane"]
    worst, n = 0.0, 0
    for s, q in zip(slots, v["sizes"]):
        if s["idx"] in v["missing"] or v["ws"][s["idx"]] == 0:
            continue
        m = np.isin(sp, s["ids"])[PY0:PY1, PX0:PX1].astype(np.float32)
        t = cv2.resize(m, (CROP_W, CROP_H), interpolation=cv2.INTER_LINEAR) > 0.5
        ys, xs = np.nonzero(t)
        worst = max(worst, abs((ys.max() - ys.min() + 1) - q["h_in"]), abs((xs.max() - xs.min() + 1) - q["w_in"]))
        n += 1
    return worst, n


def render_scene(seed, expect_sha):
    o = v3.render_like_pool(seed)
    gray = np.ascontiguousarray(o["panel"])
    assert hashlib.sha256(gray.tobytes()).hexdigest() == expect_sha, seed
    return o, v3.ordered_slots(o), gray


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pilot29", type=Path, default=HERE / "_diag" / "incomplete_crop_pilot_20261125")
    ap.add_argument("--v3", type=Path, default=HERE / "_diag" / "two_view_v3_20261125")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="장면 4(strong 절단 2·pending 만 2)·control 2 — 본체와 같은 분기")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    hb = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))["hash_bindings"]
    gate = dict(pool_files_ok=(sha_file(args.pool / "pool.json") == hb["pool_json_sha256"]
                               and sha_file(args.pool / "pool_inputs.npz") == hb["pool_inputs_sha256"]
                               and sha_file(args.pool / "pool_grays.npz") == hb["pool_grays_sha256"]),
                pilot29_sha_ok=sha_file(args.pilot29 / "incomplete_crop_pilot.json") == P29_JSON_SHA,
                v3_json_sha_ok=sha_file(args.v3 / "two_view_v3.json") == V3_JSON_SHA,
                v3_script_sha_ok=sha_file(HERE / "pilot_two_view_v3_32.py") == V3_SCRIPT_SHA)
    gate["passed"] = all(gate.values())
    (out / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate {gate}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과")

    st = self_test()
    print("self_test", json.dumps(st), flush=True)

    pool = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    by_seed = {r["seed"]: r for r in pool}
    train_seeds = {r["seed"] for r in pool if r["split"] == "train"}
    p29 = json.loads((args.pilot29 / "incomplete_crop_pilot.json").read_text(encoding="utf-8"))
    v3j = json.loads((args.v3 / "two_view_v3.json").read_text(encoding="utf-8"))
    v3_cut = {(r["seed"], r["side"]): r for r in v3j["rows"] if "class" in r}
    v3_ctl = {r["seed"]: r for r in v3j["rows"] if "class" not in r}
    scenes, ctl_seeds = p29["scenes"], list(v3_ctl)
    if args.smoke:       # strong 절단 장면 2 + pending 만 있는 장면 2 + 밴드가 프레임에 닿는(잘린 quad) 장면 2
        has_strong = {s for (s, _), r in v3_cut.items() if r["class"] == "strong"}
        hw = {r["seed"]: r["gray_hw"] for r in pool}

        def touches(s):
            b, (hh, ww) = s["band_box"], hw[s["seed"]]
            return b[0] <= 0 or b[1] <= 0 or b[2] >= ww - 1 or b[3] >= hh - 1
        scenes = ([s for s in scenes if s["seed"] in has_strong][:2]
                  + [s for s in scenes if s["seed"] not in has_strong][:2]
                  + [s for s in scenes if touches(s)][:2])
        ctl_seeds = ctl_seeds[:2]

    cut_rows, ctl_rows, excluded, h_err, bbox_err, bbox_n = [], [], Counter(), [], 0.0, 0
    for sc in scenes:
        if sc["seed"] not in train_seeds:
            excluded["not_train_split"] += len(sc["cuts"])
            continue
        o, slots, gray = render_scene(sc["seed"], sc["gray_sha256"])
        if slots is None:
            excluded["diagnostic_unavailable"] += len(sc["cuts"])
            continue
        h_err.append(prepare(o))
        sp, shape = o["stroke_plane"], gray.shape
        chars = [s["ch"] for s in slots]
        if "".join(chars) != str(sc["value"]):
            excluded["value_slot_mismatch"] += len(sc["cuts"])
            continue
        fp = v3.full_px(sp, slots)
        for cut in sc["cuts"]:
            assert cut["digit"] == chars[0] or cut["digit"] == chars[-1], (sc["value"], cut["digit"], chars)
            target = 0 if cut["side"] == "left" else len(slots) - 1      # v3 계약 그대로
            sb = slots[target]["bbox"]
            if cut["side"] == "left":
                narrow = [sb[2] + 2.0, sc["band_box"][1], sc["band_box"][2], sc["band_box"][3]]
            else:
                narrow = [sc["band_box"][0], sc["band_box"][1], sb[0] - 3.0, sc["band_box"][3]]
            narrow = [max(0, narrow[0]), max(0, narrow[1]), min(shape[1], narrow[2]), min(shape[0], narrow[3])]
            nr = crop_pixel_range(shape, narrow)
            if nr is None:
                excluded["empty_range"] += 1
                continue
            ns = v3.slot_px_in_range(sp, slots, nr)
            if ns.get(target, 0) != 0:
                excluded["target_trace_in_narrow"] += 1
                continue
            nc = crop_loader_path(gray, narrow)
            w_n = narrow[2] - narrow[0]
            # 잘린 숫자를 끝까지 담는 데 필요한 x 확장 배율(슬롯 bbox 기준 연속값)과 화면이 허용하는 최대 배율.
            need = narrow[0] - slots[0]["bbox"][0] if cut["side"] == "left" else slots[-1]["bbox"][2] - narrow[2]
            room = narrow[0] if cut["side"] == "left" else shape[1] - narrow[2]
            row = dict(kind="cut", seed=sc["seed"], scene_idx=sc["idx"], value=sc["value"], profile=sc["profile"],
                       inverted=bool(sc["inverted"]), c_deg=o["c_deg"], lowc=bool(o["c_deg"] < LOWC),
                       side=cut["side"], cut_slot=target, cut_ch=chars[target], v3_class=v3_cut[(sc["seed"], cut["side"])]["class"],
                       required_fx=need / w_n, frame_max_fx=room / w_n,
                       cut_digit_w_over_narrow_w=(slots[target]["bbox"][2] - slots[target]["bbox"][0]) / w_n,
                       narrow=narrow, narrow_sha=tensor_sha(nc), tile_narrow=v3.panel_img(v3.denorm(nc), CROP_H),
                       slot_px_narrow={f"{chars[i]}{i}": ns[i] for i in sorted(ns)},
                       slot_px_full={f"{chars[i]}{i}": fp[i] for i in sorted(fp)}, opt={}, raw={})
            for f in OPTS:
                v = opt_record(o, slots, gray, narrow, row["narrow_sha"], f, fp)
                assert v is not None
                v["strong"] = v["complete"]                                 # 절단 자리는 좁은 뷰에서 0(위에서 걸러짐)
                e_bb, n_bb = tensor_bbox_max_err(o, slots, v)
                bbox_err, bbox_n = max(bbox_err, e_bb), bbox_n + n_bb
                row["raw"][key(f)] = v
                row["opt"][key(f)] = public_opt(v, narrow, shape, chars)
            cut_rows.append(row)
    for seed in ctl_seeds:
        r, ref = by_seed[seed], v3_ctl[seed]
        assert r["split"] == "train" and len(str(r["value"])) == 2, seed
        o, slots, gray = render_scene(seed, r["gray_sha256"])
        if slots is None:
            continue
        h_err.append(prepare(o))
        sp, shape = o["stroke_plane"], gray.shape
        chars = [s["ch"] for s in slots]
        if "".join(chars) != str(r["value"]):
            continue
        assert abs(o["c_deg"] - r["c_deg"]) < 1e-9, (seed, o["c_deg"], r["c_deg"])
        fp = v3.full_px(sp, slots)
        narrow = v3.quad_aabb(o["quad"])                                  # v3 계약 그대로(밴드)
        nc = crop_loader_path(gray, narrow)
        ns = v3.slot_px_in_range(sp, slots, crop_pixel_range(shape, narrow))
        row = dict(kind="control", seed=seed, value=r["value"], profile=r["profile"], inverted=bool(r["inverted"]),
                   c_deg=r["c_deg"], lowc=bool(r["c_deg"] < LOWC), v3_class="control", narrow=narrow, narrow_sha=tensor_sha(nc),
                   tile_narrow=v3.panel_img(v3.denorm(nc), CROP_H),
                   slot_px_narrow={f"{chars[i]}{i}": ns[i] for i in sorted(ns)},
                   slot_px_full={f"{chars[i]}{i}": fp[i] for i in sorted(fp)}, opt={}, raw={})
        for f in OPTS:
            v = opt_record(o, slots, gray, narrow, row["narrow_sha"], f, fp)
            assert v is not None
            v["margin"] = v3.min_margin(sp, slots, v["rng"])
            v["valid"] = bool(v["complete"] and v["margin"] >= -1e-9)   # v3 control 조건 그대로
            e_bb, n_bb = tensor_bbox_max_err(o, slots, v)
            bbox_err, bbox_n = max(bbox_err, e_bb), bbox_n + n_bb
            row["raw"][key(f)] = v
            row["opt"][key(f)] = public_opt(v, narrow, shape, chars)
        ctl_rows.append(row)
    print(f"cuts {len(cut_rows)} controls {len(ctl_rows)} excluded {dict(excluded)}", flush=True)

    # ── 증명(전부 본체 데이터 위에서) ─────────────────────────────────────
    n_cmp = 0
    for row, ref, is_cut in ([(r, v3_cut[(r["seed"], r["side"])], True) for r in cut_rows]
                             + [(r, v3_ctl[r["seed"]], False) for r in ctl_rows]):
        k = "0.25"                                                        # 0.25 옵션이 v3 기록과 같은지
        checks = dict(narrow=row["narrow"] == ref["narrow"], wide=row["opt"][k]["box"] == ref["wide"],
                      narrow_sha=row["narrow_sha"] == ref["narrow_sha"], wide_sha=row["opt"][k]["sha"] == ref["wide_sha"],
                      px_narrow=row["slot_px_narrow"] == ref["slot_px_narrow"], px_wide=row["opt"][k]["ws"] == ref["slot_px_wide"],
                      px_full=row["slot_px_full"] == ref["slot_px_full"],
                      cls=(("strong" if row["opt"][k]["strong"] else "pending") == ref["class"]) if is_cut else (row["opt"][k]["valid"] and row["opt"][k]["margin"] == ref["margin_wide"]))
        assert all(checks.values()), ("0.25 옵션이 v3 와 다르다", row["seed"], row.get("side"), checks)
        n_cmp += 1
    for row in cut_rows + ctl_rows:
        n = len(row["slot_px_full"])
        w = [[row["raw"][k]["ws"][i] for i in range(n)] for k in KEYS]
        full = list(row["slot_px_full"].values())
        for j in range(n):                                                # (6) 단조 포함·full 상한(0.75 에도 못 들어오는 행이 있다)
            assert full[j] > 0 and 0 <= w[0][j] <= w[1][j] <= w[2][j] <= full[j]
        h = [[s["h_in"] for s in row["raw"][k]["sizes"]] for k in KEYS]
        wd = [[s["w_in"] for s in row["raw"][k]["sizes"]] for k in KEYS]
        assert h[0] == h[1] == h[2]                                       # (7) y 고정 → 입력 글자 높이 불변
        for a, b, c in zip(*wd):
            assert a >= b >= c                                            #      너비는 줄어든다
        for a, b in zip(KEYS, KEYS[1:]):                                  # (8) strong 집합 포함 관계
            if "side" in row:
                assert not row["opt"][a]["strong"] or row["opt"][b]["strong"]
            else:
                assert row["opt"][b]["valid"] or not row["opt"][a]["valid"]
        if row["kind"] == "cut" and not any(row["opt"][k]["clipped_px"][row["side"]] for k in KEYS):
            # (9) 필요 배율과 실제 획 픽셀의 정합 — crop_pixel_range 의 ±2 패딩과 int 절삭(모서리당 3px) 안에서
            t, wn = row["cut_slot"], row["narrow"][2] - row["narrow"][0]
            ft = list(row["slot_px_full"].values())[t]
            for f, k in zip(OPTS, KEYS):
                full_t = row["raw"][k]["ws"][t] == ft
                assert not full_t or row["required_fx"] < f + 3.01 / wn, (row["seed"], row["side"], k)
                assert row["required_fx"] > f - 3 / wn or full_t, (row["seed"], row["side"], k)
    assert bbox_err <= 2.01, ("글자 크기 기하식과 실제 리사이즈 bbox 불일치(모서리당 1px 한도)", bbox_err)
    strong25 = [r for r in cut_rows if r["opt"]["0.25"]["strong"]]
    if not args.smoke:
        assert len(cut_rows) == 64 and not excluded and len(ctl_rows) == 16 and n_cmp == 80
        assert len(strong25) == 13 and sum(1 for r in cut_rows if r["v3_class"] == "pending") == 51   # 0.25 결과 13 재현
        assert sum(1 for r in ctl_rows for k in KEYS if r["opt"][k]["valid"]) == 48   # control 16 × 3옵션 모두 유효
    proofs = dict(v3_rows_compared=n_cmp, narrow_sha_same_across_options=True,   # opt_record 안에서 옵션마다 재해시 대조(80행×3옵션)
        narrow_rehash_checks=len(cut_rows + ctl_rows) * len(KEYS),
        pixel_range_nested_monotone=True, full_is_upper_bound=True,
        digit_height_constant_y_fixed=True, digit_width_non_increasing=True,
        strong_sets_nested=True, required_fx_consistent_with_stroke_px=True, digit_size_vs_resize_bbox=dict(slot_option_checks=bbox_n, limit_px_per_edge=1.0,
                                                               max_err_px=round(bbox_err, 3)),
        panel_to_image_reproduce_err_px=dict(scenes=len(h_err), band_rect_to_digit_box_max=round(max(e[0] for e in h_err), 5),
                                             clipped_quad_to_export_max=round(max(e[1] for e in h_err), 5),
                                             scenes_with_clipped_exported_quad=sum(e[2] for e in h_err)))
    print("proofs", json.dumps(proofs), flush=True)

    # ── 분해 ─────────────────────────────────────────────────────────────
    v3p = [r for r in cut_rows if r["v3_class"] == "pending"]
    ign = [r for r in v3p if not r["opt"]["0.75"]["strong"]]
    cut_sum = {k: option_summary(cut_rows, k, True) for k in KEYS}
    ctl_sum = {k: option_summary(ctl_rows, k, False) for k in KEYS}
    trans = dict(v3_pending_n=len(v3p),
                 recovered_at_0_50=sum(1 for r in v3p if r["opt"]["0.50"]["strong"]),
                 recovered_at_0_50_by_side=sides([r for r in v3p if r["opt"]["0.50"]["strong"]]),
                 recovered_at_0_75_only=sum(1 for r in v3p if r["opt"]["0.75"]["strong"] and not r["opt"]["0.50"]["strong"]),
                 recovered_at_0_75_only_by_side=sides([r for r in v3p if r["opt"]["0.75"]["strong"] and not r["opt"]["0.50"]["strong"]]),
                 ignore_n=len(ign), ignore_by_side=sides(ign),
                 ignore_reasons=dict(Counter(ignore_reason(r) for r in ign)),
                 ignore_rows=[dict(seed=r["seed"], value=r["value"], side=r["side"], required_fx=round(r["required_fx"], 3),
                                   frame_max_fx=round(r["frame_max_fx"], 3), cut_digit_w_over_narrow_w=round(r["cut_digit_w_over_narrow_w"], 3),
                                   clip=r["opt"]["0.75"]["clipped_px"]) for r in ign],
                 required_fx=dict(all=dist([r["required_fx"] for r in cut_rows]),
                                  within_0_25=sum(1 for r in cut_rows if r["required_fx"] <= 0.25),
                                  within_0_50=sum(1 for r in cut_rows if r["required_fx"] <= 0.50),
                                  within_0_75=sum(1 for r in cut_rows if r["required_fx"] <= 0.75),
                                  beyond_0_75=sum(1 for r in cut_rows if r["required_fx"] > 0.75),
                                  beyond_frame_room=sum(1 for r in cut_rows if r["required_fx"] > r["frame_max_fx"])),
                 cut_digit_w_over_narrow_w=dist([r["cut_digit_w_over_narrow_w"] for r in cut_rows]),
                 v3_pending_patterns=dict(Counter(",".join(pattern(r)) or "none" for r in v3p)),
                 all_cut_patterns=dict(Counter(",".join(pattern(r)) or "none" for r in cut_rows)))
    overlap = dict(strong_sizes={k: sum(1 for r in cut_rows if r["opt"][k]["strong"]) for k in KEYS},
                   scenes_total=len({r["seed"] for r in cut_rows}),
                   scenes_both_cuts_strong={k: sum(1 for s, c in Counter(r["seed"] for r in cut_rows if r["opt"][k]["strong"]).items() if c == 2) for k in KEYS},
                   scenes_any_cut_strong={k: len({r["seed"] for r in cut_rows if r["opt"][k]["strong"]}) for k in KEYS},
                   aux_lines_in_view={k: cut_sum[k]["aux_lines_in_view"] for k in KEYS},
                   aux_kinds_in_view={k: cut_sum[k]["aux_kinds_in_view"] for k in KEYS},
                   rows_with_aux_in_wide={k: sum(1 for r in cut_rows if r["opt"][k]["surround"]["aux_in"]) for k in KEYS})

    # ── 대표 큐(≤24, 2자리 control ≥5): [A 좁은 | B 0.25 | B 0.50 | B 0.75] ──
    rec50 = [r for r in cut_rows if r["v3_class"] == "pending" and r["opt"]["0.50"]["strong"]]
    rec75 = [r for r in cut_rows if r["v3_class"] == "pending" and r["opt"]["0.75"]["strong"] and not r["opt"]["0.50"]["strong"]]
    half = QUEUE_PENDING // 2
    pend = rec50[:half] + rec75[:half]
    pend += (rec50[half:] + rec75[half:] + ign)[:QUEUE_PENDING - len(pend)]
    ctl = ctl_rows[:QUEUE_CONTROL_MIN]
    items = ([("strong", r) for r in strong25] + [("pending", r) for r in pend] + [("control", c) for c in ctl])[:QUEUE_MAX]
    # 종류 비노출 순서 — sha256("seed:side") 정렬. 시드 재배치가 아니다(같은 시드가 같은 장면을 렌더).
    items.sort(key=lambda it: hashlib.sha256(f"{it[1]['seed']}:{it[1].get('side', 'c')}".encode()).hexdigest())
    qdir, zdir = out / "queue", out / "queue" / f"zoom{ZOOM}x"
    qdir.mkdir()
    zdir.mkdir()
    sep = np.full((CROP_H, 4, 3), 90, np.uint8)
    pub, sealed = [], []
    for n, (kind, r) in enumerate(items, 1):
        anon = f"t{n:03d}"
        img = r["tile_narrow"]
        for k in KEYS:
            img = np.hstack([img, sep, r["raw"][k]["tile"]])
        for png, im in ((qdir / f"{anon}.png", img),
                        (zdir / f"{anon}.png", cv2.resize(img, (img.shape[1] * ZOOM, img.shape[0] * ZOOM), interpolation=cv2.INTER_NEAREST))):
            if not cv2.imwrite(str(png), im):
                raise RuntimeError(f"imwrite failed: {png}")
        pub.append(dict(anon_id=anon, png=png.name, zoom_png=f"zoom{ZOOM}x/{png.name}", sha256=sha_file(qdir / png.name),
                        zoom_sha256=sha_file(zdir / png.name)))
        sealed.append(dict(anon=anon, kind=kind, v3_class=r["v3_class"], seed=r["seed"], value=r["value"], side=r.get("side"),
                           cut_slot=r.get("cut_slot"), cut_ch=r.get("cut_ch"), profile=r["profile"], inverted=r["inverted"],
                           c_deg=round(r["c_deg"], 4), lowc=r["lowc"], narrow_box=[round(v, 1) for v in r["narrow"]], narrow_sha=r["narrow_sha"],
                           slot_px_narrow=r["slot_px_narrow"], slot_px_full=r["slot_px_full"],
                           opt={k: dict(box=[round(v, 1) for v in r["opt"][k]["box"]], nominal=[round(v, 1) for v in r["opt"][k]["nominal"]],
                                        sha=r["opt"][k]["sha"], ws=r["opt"][k]["ws"], strong=r["opt"][k]["strong"], valid=r["opt"][k]["valid"],
                                        missing=r["opt"][k]["missing"], clipped_px=r["opt"][k]["clipped_px"], size=r["opt"][k]["size"],
                                        density=r["opt"][k]["density"], surround=r["opt"][k]["surround"]) for k in KEYS},
                           visual_fields_to_fill=dict(narrow_readable=None, full_value_in_wide={k: None for k in KEYS},
                                                      smallest_legible_option=None)))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=pub), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")

    res = dict(scope="2-view 파일럿 33차 — x 방향 확장만 비교(0.25/0.50/0.75, y 각 변 0.25 고정), 무학습·모델 미사용", device=dev, gate=gate,
               design=dict(opts_x=list(OPTS), fy=FY, lowc_c_deg_below=LOWC, queue_rule="v3 strong 13 전부 + pending 6(0.50 회수 3 + 0.75 전용 회수 3, 부족하면 ignore 로 채움) + control 처음 5, 최대 24; 정렬 sha256('seed:side')",
                           readings=dict(세로="y 각 변 0.25 고정의 되풀이(판은 가로형)", 영행="0건 행 유지 + 입력 범위의 빈 행/열 비율",
                                         잘린확대="명목 확장의 화면 밖 클립 양과 실현 확장",
                                         겹침="옵션 간 strong 중복 + 같은 장면 좌·우 + 넓은 뷰와 주변 줄")),
               self_test=st, proofs=proofs, excluded=dict(excluded),
               cuts={k: dict(strong=cut_sum[k]["included"]["n"], strong_by_side=cut_sum[k]["included"]["by_side"]) for k in KEYS},
               transitions=trans, overlap=overlap, cut_summary=cut_sum, control_summary=ctl_sum,
               queue=dict(n=len(items), by_kind=dict(Counter(k for k, _ in items)), controls_2digit=sum(1 for k, r in items if k == "control" and len(str(r["value"])) == 2),
                          public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                          note="한 줄 = [A 좁은 | B x0.25 | B x0.50 | B x0.75] — 리더 실제 144×96 원본 해상도. zoom4x/ 는 같은 텐서의 최근접 4배(검색 보조)."),
               rows=[{k: v for k, v in r.items() if k not in ("raw", "tile_narrow")} for r in cut_rows + ctl_rows],
               environment=dict(python=platform.python_version(), opencv=cv2.__version__, device=dev),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), v3_script_sha256=sha_file(HERE / "pilot_two_view_v3_32.py"),
                                  v3_json_sha256=sha_file(args.v3 / "two_view_v3.json"),
                                  pilot29_json_sha256=sha_file(args.pilot29 / "incomplete_crop_pilot.json"),
                                  pool_json_sha256=sha_file(args.pool / "pool.json")),
               not_claimed=["모델 출력(선택자·리더) 사용", "동결 eval 파라미터 탐색", "실촬·학습·앱", "protected/real 사용"])
    (out / "two_view_xexp_33.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), cuts=len(cut_rows), controls=len(ctl_rows),
                          strong={k: res["cuts"][k]["strong"] for k in KEYS}, strong_by_side={k: res["cuts"][k]["strong_by_side"] for k in KEYS},
                          trans=dict(recovered_050=trans["recovered_at_0_50"], recovered_075_only=trans["recovered_at_0_75_only"], ignore=trans["ignore_n"],
                                     ignore_reasons=trans["ignore_reasons"], required_fx=trans["required_fx"], ignore_rows=trans["ignore_rows"]),
                          queue=res["queue"]["n"], queue_by_kind=res["queue"]["by_kind"], sha256=sha_file(out / "two_view_xexp_33.json")),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
