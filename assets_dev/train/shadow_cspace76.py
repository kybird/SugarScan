"""76차 C 자리 진단 — E7(C 자리 없음) 장면이 '어느 방향으로도 들어갈 수 없는가'를 가른다 (판독 없음, 2026-11-29).
75차 탐색(아래→위→오른쪽→왼쪽, 2px 걸음)은 4방향 직선 위만 본다. 여기서는 유리·크롭 안의 모든 위치를 본다:
어떤 중심 (x, y) 에 스트릭의 지지집합(회전 사각형 (L+t)×(wdt+t))을 놓았을 때 ①유리 안 ②제외 구역(혈당 획 ∪ 요소 사각형, 1px 확장)과 안 겹침
③핵(회전 사각형 L×wdt)이 크롭 안 — 세 조건을 만족하는 중심이 하나라도 있는가. 후보는 거리 변환으로 좁힌 뒤 다각형 마스크로 정확히 본다.
탐색 규칙·순서는 바꾸지 않는다 — 결과 해석을 위한 진단일 뿐이다.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_cspace76.py
출력 _diag/shadow_profile76_20261129/cspace76.json
"""
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import certify_glyph_masks as cgm
import shadow_pairs75 as sp
import shadow_profile76 as s76

SETTINGS = s76.bind()
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
ROOT76 = HERE / "_diag" / "shadow_profile76_20261129"
OUT = ROOT76 / "cspace76.json"
GRID = 2
T0 = time.perf_counter()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rect_poly(cx, cy, L, wdt, e, n):
    u, v = n * L / 2.0, e * wdt / 2.0
    return np.float32([[cx - u[0] - v[0], cy - u[1] - v[1]], [cx + u[0] - v[0], cy + u[1] - v[1]], [cx + u[0] + v[0], cy + u[1] + v[1]], [cx - u[0] + v[0], cy - u[1] + v[1]]])


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT} 이 이미 있다 — 덮어쓰지 않는다.")
    cv2.setNumThreads(1)
    cgm.SCENE = "device"
    pj = json.loads((ROOT76 / "pairs76.json").read_text(encoding="utf-8"))
    pool = {r["i"]: r for r in json.loads((D72 / "pool" / "wide_pool.json").read_text(encoding="utf-8"))["rows"]}
    targets = [x for x in pj["rows"] if "E7_no_control_position" in x["reasons"]]
    out = []
    for k, rec in enumerate(targets, 1):
        row = pool[rec["i"]]
        o = cgm.render_cert(row["seed"])
        gray = np.ascontiguousarray(o["panel"])
        geo = sp.b_geometry(o)
        glass = sp.glass_mask(gray.shape, o["glass_quad"])
        rects = sp.element_rects_frame(o)
        excl = sp.exclusion_mask(o, rects)
        PX0, PY0, PX1, PY1 = row["range"]
        inbox = np.zeros(gray.shape, bool)
        inbox[PY0:PY1, PX0:PX1] = True
        e, n = geo["e"], geo["n"]
        Lb, Wb = geo["L"] + geo["t"], geo["wdt"] + geo["t"]         # 지지집합(블러 포함)의 회전 사각형
        inr_big = min(Lb, Wb) / 2.0                                  # 내접반지름 — 필요조건
        dg = cv2.distanceTransform(glass.astype(np.uint8), cv2.DIST_L2, 5)
        de = cv2.distanceTransform((~excl).astype(np.uint8), cv2.DIST_L2, 5)
        dc = cv2.distanceTransform(inbox.astype(np.uint8), cv2.DIST_L2, 5)
        cand = (dg >= inr_big) & (de >= inr_big) & (dc >= min(geo["L"], geo["wdt"]) / 2.0)
        ys, xs = np.nonzero(cand)
        n_ok, tried = 0, 0
        for y, x in zip(ys, xs):
            if (x % GRID) or (y % GRID):
                continue
            tried += 1
            pb = rect_poly(x, y, Lb, Wb, e, n)
            x0, y0 = int(np.floor(pb[:, 0].min())), int(np.floor(pb[:, 1].min()))
            x1, y1 = int(np.ceil(pb[:, 0].max())) + 2, int(np.ceil(pb[:, 1].max())) + 2
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(gray.shape[1], x1), min(gray.shape[0], y1)
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            mb = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillConvexPoly(mb, np.round(pb - np.float32([x0, y0])).astype(np.int32), 1)
            mb = mb.astype(bool)
            if (mb & ~glass[y0:y1, x0:x1]).any() or (mb & excl[y0:y1, x0:x1]).any():
                continue
            pc = rect_poly(x, y, geo["L"], geo["wdt"], e, n)
            cx0, cy0 = int(np.floor(pc[:, 0].min())), int(np.floor(pc[:, 1].min()))
            cx1, cy1 = int(np.ceil(pc[:, 0].max())) + 2, int(np.ceil(pc[:, 1].max())) + 2
            if cx0 < 0 or cy0 < 0 or cx1 > gray.shape[1] or cy1 > gray.shape[0]:
                continue
            mc = np.zeros((cy1 - cy0, cx1 - cx0), np.uint8)
            cv2.fillConvexPoly(mc, np.round(pc - np.float32([cx0, cy0])).astype(np.int32), 1)
            if (mc.astype(bool) & ~inbox[cy0:cy1, cx0:cx1]).any():
                continue
            n_ok += 1
        out.append(dict(i=rec["i"], seed=rec["seed"], value=rec["value"], profile=rec["profile"], contact=rec.get("contact"), reasons=rec["reasons"],
                        band_w=round(geo["band_w"], 2), band_h=round(geo["band_h"], 2), Lb=round(Lb, 2), Wb=round(Wb, 2), angle=round(geo["angle"], 2),
                        cand_px=int(len(xs)), tried=tried, admissible_centers=n_ok, has_space=bool(n_ok > 0),
                        n_rects=len(rects), rect_kinds=sorted({r["kind"] for r in rects}), n_glyphs=len(geo["glyphs"]),
                        glass_px=int(glass.sum()), crop_px=int(inbox.sum()), excl_px=int(excl.sum())))
        if k % 50 == 0 or k == len(targets):
            print(f"cspace {k}/{len(targets)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    has = [x for x in out if x["has_space"]]
    summ = dict(n_E7=len(out), has_space=len(has), no_space=len(out) - len(has), grid_step=GRID,
                no_space_by_value_len=dict(Counter(len(str(x["value"])) for x in out if not x["has_space"])),
                has_space_by_value_len=dict(Counter(len(str(x["value"])) for x in has)),
                no_space_by_profile=dict(Counter(x["profile"] for x in out if not x["has_space"])),
                note="has_space 참 = 4방향 탐색이 못 찾았지만 어딘가에 자리가 있다(탐색의 틈)·거짓 = 어느 위치에도 못 들어간다(크기·주변 요소 때문)",
                seconds=round(time.perf_counter() - T0, 1))
    OUT.write_text(json.dumps(dict(scope="76차 C 자리 진단(E7 장면) — 판독 없음", settings=SETTINGS, summary=summ, rows=out,
                                   hash_bindings=dict(script_sha256=sha(Path(__file__)), pairs76_json=sha(ROOT76 / "pairs76.json"))), ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
