"""58차 저장 행 독립 재집계 — contour_outside_58 의 요약 함수를 부르지 않고 rows_ab.jsonl 만으로 다시 센다.
사용(assets_dev/train): melotts python -B -u recount_58.py _diag/contour58_20261126"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
rows = [json.loads(l) for l in (d / "rows_ab.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
res = json.loads((d / "contour58.json").read_text(encoding="utf-8"))
print("rows", len(rows), dict(Counter(r["domain"] for r in rows)))
bad = 0
for dom in ("datumo", "dc238", "synth"):
    rs = [r for r in rows if r["domain"] == dom]
    s = res["domains"][dom]
    top = dict(n=len(rs),
               top1_valid_a=sum(r["a"]["top1_valid"] for r in rs), top1_valid_b=sum(r["b"]["top1_valid"] for r in rs),
               gate_a=sum(r["a"]["gate_pass_valid"] for r in rs), gate_b=sum(r["b"]["gate_pass_valid"] for r in rs),
               wh_a=sum(r["a"]["wrong_location_higher"] for r in rs), wh_b=sum(r["b"]["wrong_location_higher"] for r in rs),
               change=dict(Counter(r["change"] for r in rs)),
               cell_same=sum(r["flips"]["top1_cell_same"] for r in rs),
               bw_down=sum(1 for r in rs if r["delta"]["best_wrong"] is not None and r["delta"]["best_wrong"] < 0),
               bw_up=sum(1 for r in rs if r["delta"]["best_wrong"] is not None and r["delta"]["best_wrong"] > 0),
               bv_same=sum(1 for r in rs if r["delta"]["best_valid"] == 0), bv_up=sum(1 for r in rs if r["delta"]["best_valid"] is not None and r["delta"]["best_valid"] > 0),
               bv_down=sum(1 for r in rs if r["delta"]["best_valid"] is not None and r["delta"]["best_valid"] < 0),
               gate_off=sum(r["flips"]["gate_off"] for r in rs), gate_on=sum(r["flips"]["gate_on"] for r in rs),
               wh_off=sum(r["flips"]["wrong_higher_off"] for r in rs), wh_on=sum(r["flips"]["wrong_higher_on"] for r in rs))
    exp = dict(n=s["n"], top1_valid_a=s["top1_valid"]["a"], top1_valid_b=s["top1_valid"]["b"], gate_a=s["gate_pass_valid"]["a"], gate_b=s["gate_pass_valid"]["b"],
               wh_a=s["wrong_location_higher"]["a"], wh_b=s["wrong_location_higher"]["b"], change=s["change"], cell_same=s["top1_cell_same"],
               bw_down=s["delta"]["best_wrong"]["down"], bw_up=s["delta"]["best_wrong"]["up"], bv_same=s["delta"]["best_valid"]["same"],
               bv_up=s["delta"]["best_valid"]["up"], bv_down=s["delta"]["best_valid"]["down"], gate_off=s["flips"]["gate_off"], gate_on=s["flips"]["gate_on"],
               wh_off=s["flips"]["wrong_higher_off"], wh_on=s["flips"]["wrong_higher_on"])
    ok = top == exp
    bad += (not ok)
    print(dom, "recount==summary", ok, "" if ok else (top, exp))
    print("  ", {k: top[k] for k in ("n", "top1_valid_a", "top1_valid_b", "gate_a", "gate_b", "wh_a", "wh_b")})
    print("   change", top["change"], "| cell same", top["cell_same"], "| best_wrong down/up", top["bw_down"], top["bw_up"],
          "| best_valid same/up/down", top["bv_same"], top["bv_up"], top["bv_down"], "| flips gate_on/off", top["gate_on"], top["gate_off"], "wh_on/off", top["wh_on"], top["wh_off"])

# B 열지도(npz) 와 행의 최상위 셀·유효 셀 점수를 직접 대조 — 지표 함수를 거치지 않고 여기서 셀 상자·IoU 를 새로 짠다.
# letterbox 파라미터·사람 밴드는 47차 행(실촬)·풀 행(합성)에서 가져온다(도구가 쓴 것과 같은 저장).
z = np.load(d / "heat_b.npz")
keys = [str(v) for v in z["keys"]]
G, S = z["heat"].shape[1], 416.0
c = (np.arange(G) + .5) / G * S
r47 = {r["id"]: (r["letterbox"], r["hb"]) for r in (json.loads(l) for l in Path("_diag/heatmap_47_b_20261126/rows_raw.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
pool_rows = json.loads(Path("_diag/scale_pool_20261123/pool.json").read_text(encoding="utf-8"))["rows"]
psyn = {str(r["seed"]): ({a_: r["letterbox"][a_] for a_ in ("r", "dx", "dy")}, [float(v) for v in r["gt_box_orig"]]) for r in pool_rows}
n_top, n_bv, bv_mismatch = 0, 0, []
for j, k in enumerate(keys):
    r = next(x for x in rows if x["key"] == k)
    h = z["heat"][j].astype(np.float64)
    top = int(np.argmax(h))
    n_top += (top == r["b"]["top1_index"] and float(h.ravel()[top]) == r["b"]["global_best"]["score"])
    lb, hb = r47[k] if r["domain"] != "synth" else psyn[k]
    sz = z["size"][j].astype(np.float64)
    x0, x1 = (c[None, :] - sz[0] / 2 - lb["dx"]) / lb["r"], (c[None, :] + sz[0] / 2 - lb["dx"]) / lb["r"]
    y0, y1 = (c[:, None] - sz[1] / 2 - lb["dy"]) / lb["r"], (c[:, None] + sz[1] / 2 - lb["dy"]) / lb["r"]
    ix = np.maximum(0.0, np.minimum(x1, hb[2]) - np.maximum(x0, hb[0]))
    iy = np.maximum(0.0, np.minimum(y1, hb[3]) - np.maximum(y0, hb[1]))
    inter = ix * iy
    union = (x1 - x0) * (y1 - y0) + (hb[2] - hb[0]) * (hb[3] - hb[1]) - inter
    iou = np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)
    valid = np.round(iou, 4) >= 0.5
    mine = float(h[valid].max()) if valid.any() else None
    if mine == r["b"]["best_valid_score"]:
        n_bv += 1
    else:
        bv_mismatch.append((r["domain"], k[-8:], mine, r["b"]["best_valid_score"], int(valid.sum()), r["b"]["iou50_cells"]))
print("B npz top1 == row top1:", n_top, "/", len(keys), "| best valid (새로 짠 IoU) == row:", n_bv, "/", len(keys), "| mismatch", bv_mismatch)
# 고주파 감소 — 저장 행의 hf 값으로 중앙값 재계산
for dom in ("datumo", "dc238", "synth"):
    rs = [r for r in rows if r["domain"] == dom]
    ra = [r["hf"]["hf_outside_a"] for r in rs]
    rb = [r["hf"]["hf_outside_b"] for r in rs]
    ratio = [b / a for a, b in zip(ra, rb)]
    print(dom, "hf outside median A/B", float(np.median(ra)), float(np.median(rb)), "ratio median/max", float(np.median(ratio)), float(np.max(ratio)),
          "| stored", res["domains"][dom]["hf"]["outside_a"], res["domains"][dom]["hf"]["outside_b"], res["domains"][dom]["hf"]["ratio_outside"])
print("mismatch domains", bad)
