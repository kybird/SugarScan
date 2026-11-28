"""58차 부가 검사(저장 행만, 추론 0) — ① A 열을 57차 저장 행(외부 기준)과 맞춘다 ② 보고용 서술을 뽑는다.
사용(assets_dev/train): melotts python -B -u extra_check_58.py _diag/contour58_20261126 _diag/scoregap57_20261126"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

d, d57 = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in (d / "rows_ab.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
real57 = {r["id"]: r for r in json.loads((d57 / "rows_real.json").read_text(encoding="utf-8"))}
syn57 = {str(r["seed"]): r for r in json.loads((d57 / "rows_synth.json").read_text(encoding="utf-8"))}
print("== (1) A 열 대 57차 저장 행(외부 기준)")
n = 0
for r in rows:
    s = real57[r["key"]] if r["domain"] != "synth" else syn57[r["key"]]
    a = r["a"]
    ok = (a["global_best"]["score"] == s["global_best"]["score"] and a["global_best"]["iou"] == s["global_best"]["iou"] and a["global_best"]["cell"] == s["global_best"]["cell"]
          and a["best_valid_score"] == s["best_valid_score"] and a["gate_pass_valid"] == s["gate_pass_valid"] and a["wrong_location_higher"] == s["wrong_location_higher"]
          and a["iou50_cells"] == s["iou50_cells"] and (a["top1_valid"] == (s["global_best"]["iou"] >= 0.5)))
    n += ok
    if not ok:
        print("   MISMATCH", r["domain"], r["key"][-8:])
print("   A 열 == 57차 행:", n, "/", len(rows))
for dom in ("datumo", "dc238", "synth"):
    ss = [(real57 if dom != "synth" else syn57)[r["key"]] for r in rows if r["domain"] == dom]
    print(f"   {dom}: 57차 행만으로 — top1 IoU>=.5 {sum(1 for s in ss if s['global_best']['iou'] >= 0.5)}/{len(ss)} | best valid median {float(np.median([s['best_valid_score'] for s in ss])):.6g} | gate(valid) {sum(s['gate_pass_valid'] for s in ss)} | wrong-higher {sum(s['wrong_location_higher'] for s in ss)}")

print("== (2) 보고용 서술(저장 행)")
for dom in ("datumo", "dc238", "synth"):
    rs = [r for r in rows if r["domain"] == dom]
    oth = [r for r in rs if r["change"] == "top1_wrong_to_other_wrong"]
    print(f"{dom}: 최고 유효 셀이 A/B 같은 셀 {sum(r['a']['best_valid_cell'] == r['b']['best_valid_cell'] for r in rs)}/{len(rs)}")
    print(f"   A top1 IoU 분포(전체): <0.25 {sum(r['a']['global_best']['iou'] < 0.25 for r in rs)} | 0.25<=..<0.5 {sum(0.25 <= r['a']['global_best']['iou'] < 0.5 for r in rs)} | >=0.5 {sum(r['a']['global_best']['iou'] >= 0.5 for r in rs)}")
    print(f"   B top1 IoU 분포(전체): <0.25 {sum(r['b']['global_best']['iou'] < 0.25 for r in rs)} | 0.25<=..<0.5 {sum(0.25 <= r['b']['global_best']['iou'] < 0.5 for r in rs)} | >=0.5 {sum(r['b']['global_best']['iou'] >= 0.5 for r in rs)}")
    print(f"   다른 잘못된 위치로 옮긴 {len(oth)}장의 B top1 IoU: {sorted(round(r['b']['global_best']['iou'], 2) for r in oth)} | A top1 IoU: {sorted(round(r['a']['global_best']['iou'], 2) for r in oth)}")
    w2v = [r for r in rs if r["change"] == "top1_wrong_to_valid"]
    g = lambda v: float(format(v, ".3g"))
    print(f"   잘못된 위치→혈당 영역 {len(w2v)}장: A top1 점수 {[round(r['a']['global_best']['score'], 5) for r in w2v]} → B {[round(r['b']['global_best']['score'], 5) for r in w2v]} | A best valid {[g(r['a']['best_valid_score']) for r in w2v]} → B {[g(r['b']['best_valid_score']) for r in w2v]} | 짧은 변 {[round(r['short416'], 1) for r in w2v]}")
    kept = [r for r in rs if r["change"] == "top1_valid_kept"]
    print(f"   혈당 영역 유지 {len(kept)}장: best valid {[g(r['a']['best_valid_score']) for r in kept]} → {[g(r['b']['best_valid_score']) for r in kept]} | 같은 셀 {sum(r['flips']['top1_cell_same'] for r in kept)}")
    bv = [(r["a"]["best_valid_score"], r["b"]["best_valid_score"], r["short416"]) for r in rs]
    up = [(a, b, s) for a, b, s in bv if b > a]
    dn = [(a, b, s) for a, b, s in bv if b < a]
    print(f"   유효 점수 오른 {len(up)}장(짧은 변 {[round(s, 1) for _, _, s in up]}) · 내린 {len(dn)}장(짧은 변 {[round(s, 1) for _, _, s in dn]}) · 같음 {sum(b == a for a, b, _ in bv)}장")
    print(f"   유효 셀 순위 중앙값 A {float(np.median([r['a']['best_valid_rank'] for r in rs]))} → B {float(np.median([r['b']['best_valid_rank'] for r in rs]))} | 잘못된 상자 최고 점수 중앙값 A {float(np.median([r['a']['best_wrong_score'] for r in rs])):.5g} → B {float(np.median([r['b']['best_wrong_score'] for r in rs])):.5g}")
print("합계 top1 유효 A/B:", sum(r["a"]["top1_valid"] for r in rows), sum(r["b"]["top1_valid"] for r in rows), "| 실촬만:", sum(r["a"]["top1_valid"] for r in rows if r["domain"] != "synth"), sum(r["b"]["top1_valid"] for r in rows if r["domain"] != "synth"))
print("실촬 잘못된 상자 최고 점수 down/up:", sum(1 for r in rows if r["domain"] != "synth" and r["delta"]["best_wrong"] < 0), sum(1 for r in rows if r["domain"] != "synth" and r["delta"]["best_wrong"] > 0))
print("guard px:", dict(sorted(Counter(r["guard_px"] for r in rows).items())))
