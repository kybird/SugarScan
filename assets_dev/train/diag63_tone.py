"""63차 진단 2 — LCD 밖 작은 차이(|Δ|≤16)가 어디서 오는지 한 장면을 수치로 본다(이미지를 보지 않는다).
사용(assets_dev/train): melotts python -B -u diag63_tone.py <seed>"""
import sys
from collections import Counter

import cv2
import numpy as np

import certify_glyph_masks as cgm
from offpair_63 import glass_mask, render_off

cv2.setNumThreads(1)
cgm.SCENE = "device"
seed = int(sys.argv[1])
a = cgm.render_cert(seed)
o, _ = render_off(seed, False)
b, _ = render_off(seed, True)
A, O, B = (np.ascontiguousarray(x["panel"]) for x in (a, o, b))
m = glass_mask(a["glass_quad"], A.shape)
print("meta same: profile", a["profile"] == o["profile"] == b["profile"], "| family", a.get("distractor_family") == o.get("distractor_family") == b.get("distractor_family"),
      "| camera diag", a.get("camera_diagnostic") == b.get("camera_diagnostic"), "| glare", a.get("glare") == b.get("glare"), "| cover", a.get("cover") == b.get("cover"))
print("glare", a.get("glare"), "| cover", a.get("cover"), "| band_shadow/reflect", a.get("band_shadow"), a.get("band_reflect"))
for name, X, Y in (("O-B", O, B), ("A-B", A, B)):
    for region, msk in (("outside", ~m), ("inside", m)):
        d = X.astype(int) - Y.astype(int)
        v = d[msk]
        nz = v[v != 0]
        print(f"{name} {region}: 바뀐 픽셀 {nz.size}/{v.size} | 부호 + {int((nz > 0).sum())} − {int((nz < 0).sum())} | 값 히스토그램 {dict(sorted(Counter(np.clip(nz, -20, 20)).items()))}")
dz = (O != B) & ~m
ys, xs = np.nonzero(dz)
if len(ys):
    print("O-B outside bbox", int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), "| glass bbox", [int(v) for v in (np.nonzero(m)[1].min(), np.nonzero(m)[0].min(), np.nonzero(m)[1].max(), np.nonzero(m)[0].max())])
# 내용 없는 자리의 톤: A==O 이고 |A-B|<=4 인 유리 안 픽셀의 부호 있는 차이
v = (A.astype(int) - B.astype(int))[m & (A == O)]
print("inside no-digit px: A-B 히스토그램(절대 4 이하만)", dict(sorted(Counter(v[np.abs(v) <= 4]).items())))
