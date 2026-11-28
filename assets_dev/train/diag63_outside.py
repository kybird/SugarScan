"""63차 진단 — LCD 밖 원시 차이(O vs B, A vs O)의 위치·크기를 장면별로 잰다(이미지를 보지 않는다). 번짐(유리 경계 근처·저대비)인지
기기·배경 차이(멀리·크게)인지 가르는 임곗값을 정본 전에 정하기 위한 자료.
사용(assets_dev/train): melotts python -B -u diag63_outside.py <n_scenes>"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import certify_glyph_masks as cgm
from offpair_63 import glass_mask, render_off

cv2.setNumThreads(1)
cgm.SCENE = "device"
rows = json.loads(Path("_diag/scale_pool_20261123/pool.json").read_text(encoding="utf-8"))["rows"]
tr = [r for r in rows if r["split"] == "train"][:int(sys.argv[1])]
stats = []
for r in tr:
    seed = r["seed"]
    a = cgm.render_cert(seed)
    o, _ = render_off(seed, False)
    b, _ = render_off(seed, True)
    A, O, B = (np.ascontiguousarray(x["panel"]) for x in (a, o, b))
    m = glass_mask(a["glass_quad"], A.shape)
    dist = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    for name, X, Y in (("A-O", A, O), ("O-B", O, B), ("A-B", A, B)):
        d = (X != Y) & ~m
        if d.any():
            dv = np.abs(X[d].astype(int) - Y[d].astype(int))
            stats.append(dict(seed=seed, pair=name, n=int(d.sum()), dmax=float(dist[d].max()), absmax=int(dv.max()), absmed=float(np.median(dv)),
                              far6=int((dist[d] > 6).sum()), far12=int((dist[d] > 12).sum()), big40=int((dv > 40).sum())))
        else:
            stats.append(dict(seed=seed, pair=name, n=0, dmax=0.0, absmax=0, absmed=0.0, far6=0, far12=0, big40=0))
for name in ("A-O", "O-B", "A-B"):
    ss = [s for s in stats if s["pair"] == name and s["n"] > 0]
    if ss:
        print(f"{name}: 장면 {len(ss)}/{len(tr)} 에 바깥 차이 | n 합 {sum(s['n'] for s in ss)} 최대 {max(s['n'] for s in ss)} | 거리 최대 {max(s['dmax'] for s in ss):.2f}px | |Δ| 최대 {max(s['absmax'] for s in ss)} 중앙값의 최대 {max(s['absmed'] for s in ss):.1f} | 6px 밖 {sum(s['far6'] for s in ss)} | 12px 밖 {sum(s['far12'] for s in ss)} | |Δ|>40 {sum(s['big40'] for s in ss)}")
    else:
        print(f"{name}: 바깥 차이 0")
worst = sorted([s for s in stats if s["pair"] == "A-B"], key=lambda s: -s["n"])[:5]
print("A-B 상위", worst)
