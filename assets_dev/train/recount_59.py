"""59차 저장 행 독립 재집계 — band_contrast_59 의 요약 함수를 부르지 않고 rows_abc.jsonl·열지도 npz 만으로 다시 센다.
사용(assets_dev/train): melotts python -B -u recount_59.py _diag/contrast59_20261127"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
rows = [json.loads(l) for l in (d / "rows_abc.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
res = json.loads(next(d.glob("contrast59*.json")).read_text(encoding="utf-8"))
print("rows", len(rows), dict(Counter(r["domain"] for r in rows)), "| excluded", sum(r["excluded"] for r in rows))
bad = 0
for tag in ("datumo", "dc238", "synth", "real"):
    rs = [r for r in rows if not r["excluded"] and (r["domain"] in ("datumo", "dc238") if tag == "real" else r["domain"] == tag)]
    s = res["real"] if tag == "real" else res["domains"][tag]
    mine = dict(n=len(rs),
                top1={arm: sum(r[arm]["top1_valid"] for r in rs) for arm in "abc"},
                gate={arm: sum(r[arm]["gate_pass_valid"] for r in rs) for arm in "abc"},
                wh={arm: sum(r[arm]["wrong_location_higher"] for r in rs) for arm in "abc"})
    theirs = dict(n=s["n"], top1=s["top1_valid"], gate=s["gate_pass_valid"], wh=s["wrong_location_higher"])
    ok = mine == theirs
    bad += (not ok)
    print(tag, "recount==summary", ok, "" if ok else (mine, theirs))
    for arm in ("b", "c"):
        ch = dict(Counter(r["cmp"][arm]["change"] for r in rs))
        sr = dict(Counter(r["cmp"][arm]["score_rank"] for r in rs))
        x = s[f"{arm}_vs_a"]
        ok2 = ch == x["change"] and sr == x["score_rank"]
        bad += (not ok2)
        both = [r for r in rs if r["a"]["best_valid_score"] is not None and r[arm]["best_valid_score"] is not None]
        up = sum(1 for r in both if r[arm]["best_valid_score"] > r["a"]["best_valid_score"])
        dn = sum(1 for r in both if r[arm]["best_valid_score"] < r["a"]["best_valid_score"])
        ahead = sum(1 for r in both if r[arm]["best_valid_rank"] < r["a"]["best_valid_rank"])
        back = sum(1 for r in both if r[arm]["best_valid_rank"] > r["a"]["best_valid_rank"])
        ok3 = (up, dn) == (x["delta"]["best_valid"]["up"], x["delta"]["best_valid"]["down"]) and (ahead, back) == (x["delta"]["best_valid_rank"]["ahead"], x["delta"]["best_valid_rank"]["back"])
        bad += (not ok3)
        print(f"   {arm} vs A: change {ch} | score/rank {sr} | best valid up/down {up}/{dn} | rank ahead/back {ahead}/{back} | match {ok2 and ok3}")
    print("   contrast ratio median B/C", float(np.median([r["stats"]["b"]["p90_p10"] / r["stats"]["a"]["p90_p10"] for r in rs])), float(np.median([r["stats"]["c"]["p90_p10"] / r["stats"]["a"]["p90_p10"] for r in rs])),
          "| stored", s["contrast"]["ratio_median"])
# 열지도 npz 와 행의 값 직접 대조
for arm in ("b", "c"):
    z = np.load(d / f"heat_{arm}.npz")
    keys = [str(v) for v in z["keys"]]
    n_eq = 0
    for j, k in enumerate(keys):
        r = next(x for x in rows if x["key"] == k)
        h = z["heat"][j].astype(np.float64)
        top = int(np.argmax(h))
        n_eq += (top == r[arm]["top1_index"] and float(h.ravel()[top]) == r[arm]["global_best"]["score"])
    print(f"arm {arm}: npz top1 == row top1 {n_eq}/{len(keys)}")
# 변화 지도 npz == B−A
zd = np.load(d / "delta_maps.npz")
print("delta_maps delta_b[0] max|d| vs rows", float(np.abs(zd["delta_b"][0]).max()), "| keys", len([str(v) for v in zd["keys"]]))
# 제외 장면
print("excluded rows:")
for r in rows:
    if r["excluded"]:
        print("  ", r["domain"], r["key"], "| clip B", round(r["clip"]["b"]["frac_band"], 4), "C", r["clip"]["c"]["frac_band"], "| m", r["m"], "| p90-p10 A/B/C", r["stats"]["a"]["p90_p10"], r["stats"]["b"]["p90_p10"], r["stats"]["c"]["p90_p10"],
              "| top1 valid A/B/C", r["a"]["top1_valid"], r["b"]["top1_valid"], r["c"]["top1_valid"], "| best valid A/B/C", r["a"]["best_valid_score"], r["b"]["best_valid_score"], r["c"]["best_valid_score"], "| gate A/B/C", r["a"]["gate_pass_valid"], r["b"]["gate_pass_valid"], r["c"]["gate_pass_valid"])
print("mismatch groups", bad)
