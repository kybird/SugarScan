"""78차 디버그 — 한 장면에서 B−A 차이가 줄 잉크 상자 밖으로 새는 원인을 본다(판독 없음). LCD 캔버스·프레임·256 입력 단계별로
상자 밖 변경 픽셀의 수·밝기 차 분포·위치를 찍는다. 사용: python -B -u aux_rows78_debug.py [i]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import aux_rows78 as ax
import certify_glyph_masks as cgm
import wide_lcd_pool_72 as wp

cgm.SCENE = "device"
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
rows = [r for r in json.loads((D72 / "pool" / "wide_pool.json").read_text(encoding="utf-8"))["rows"] if r["split"] == "val"]
i = int(sys.argv[1]) if len(sys.argv) > 1 else 0
row = next(r for r in rows if r["i"] == i)                  # 장면 번호(i) 로 고른다
A, oA, auxA, _, compA = ax.render(row["seed"], False)
B, oB, auxB, rowsB, compB = ax.render(row["seed"], True)
print("scene", row["i"], "value", oA["label"], "profile", oA["profile"], "| frame", A.shape, "| pre", oA["W"], oA["H"], "| lcd", compA["lcd_shape"], "offset", compA["offset"])
for r, p in zip(auxA, auxB):
    if r.get("box"):
        print("  aux", r["kind"], repr(r["text"]), "h", r["h"], "rect_body", r["rect_body"], "ink_px", r["ink_px"], "pattern", p["pattern"])
lcdA, lcdB = compA["lcd"], compB["lcd"]
d = lcdA.astype(int) - lcdB.astype(int)
ch = d != 0
ys, xs = np.nonzero(ch)
print("LCD changed", int(ch.sum()), "bbox", (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else None,
      "| abs diff hist", {k: int(v) for k, v in zip(*np.unique(np.abs(d[ch]) // 16, return_counts=True))})
boxes = [r["rect_body"] for r, p in zip(auxA, auxB) if r.get("box") and p["pattern"]]
mk = np.zeros(ch.shape, bool)
for b in boxes:
    mk[max(0, b[1] - 2):b[3] + 2, max(0, b[0] - 2):b[2] + 2] = True
out = ch & ~mk
print("LCD outside row boxes(+2):", int(out.sum()), "| inside:", int((ch & mk).sum()))
if out.any():
    oy, ox = np.nonzero(out)
    print("  outside bbox", (int(ox.min()), int(oy.min()), int(ox.max()), int(oy.max())), "| abs diff max", int(np.abs(d[out]).max()),
          "mean", round(float(np.abs(d[out]).mean()), 2), "| signed mean", round(float(d[out].mean()), 2))
    # 행 방향 분포 — 어디에 몰려 있는가
    hy, _ = np.histogram(oy, bins=12)
    hx, _ = np.histogram(ox, bins=12)
    print("  outside rows hist", hy.tolist(), "cols hist", hx.tolist())
    print("  sample outside diffs", d[out][:12].tolist())
# 프레임
M = ax.pre_to_frame(oA) @ ax.lcd_to_pre(oA, compA)
print("M", np.round(M, 4).tolist())
for b in boxes:
    print("  box->frame", b, np.round(ax.box_to_frame(b, M), 1).tolist())
df = A != B
yy, xx = np.nonzero(df)
print("frame changed", int(df.sum()), "bbox", (int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())) if len(xx) else None)
