"""63차 진단 3 — 정본 짝 검사에서 제외된 장면의 검사 값과 '유리 안 잉크 구조' 수치를 본다(이미지를 보지 않는다).
사용(assets_dev/train): melotts python -B -u diag63_excluded.py"""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import certify_glyph_masks as cgm
from offpair_63 import glass_mask, render_off

cv2.setNumThreads(1)
cgm.SCENE = "device"
P = json.loads(Path("_diag/offpair63_20261127/pairs63.json").read_text(encoding="utf-8"))
ex = [r for r in P["rows"] if not r["ok"]]
print("제외", len(ex), Counter(w for r in ex for w in r["why"]))
keys = ("aux_removed_px", "scratch_ink_px", "n_aux", "digits_removed_px", "a_vs_b_px", "overlap_px", "outside_struct_px", "outside_absmax", "outside_small_far_px", "aux_outside_px", "strokes_px", "glass_std_a", "glass_std_b")
for r in ex:
    c = r["checks"]
    print(r["i"], r["seed"], r["why"], {k: c[k] for k in keys}, c["aux_names"][:4])


def strong_edges(img, m):
    """유리 안(경계 3px 제외)의 강한 국소 구조 — |라플라시안|>40 픽셀 수."""
    inner = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    u = img.astype(np.float64)
    lap = np.zeros_like(u)
    lap[1:-1, 1:-1] = np.abs(4 * u[1:-1, 1:-1] - u[:-2, 1:-1] - u[2:, 1:-1] - u[1:-1, :-2] - u[1:-1, 2:])
    return int((lap[inner] > 40).sum()), int(inner.sum())


print("--- 강한 구조(|라플라시안|>40, 유리 안 3px 안쪽): 제외 장면 앞 12 + 적격 대조 6")
rows = json.loads(Path("_diag/scale_pool_20261123/pool.json").read_text(encoding="utf-8"))["rows"]
by_seed = {r["seed"]: r for r in rows}
sample = ex[:12] + [r for r in P["rows"] if r["ok"]][:6]
for r in sample:
    seed = r["seed"]
    a = cgm.render_cert(seed)
    o, _ = render_off(seed, False)
    b, _ = render_off(seed, True)
    A, O, B = (np.ascontiguousarray(x["panel"]) for x in (a, o, b))
    m = glass_mask(a["glass_quad"], A.shape)
    ea, eo, eb = strong_edges(A, m), strong_edges(O, m), strong_edges(B, m)
    print(("제외" if not r["ok"] else "적격"), r["i"], seed, r["why"], "A", ea, "O", eo, "B", eb, "| inverted", a.get("inverted"), "| B-A 유리 안 최대", int(np.abs(A[m].astype(int) - B[m].astype(int)).max()))
