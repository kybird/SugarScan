"""60차 저장 행 독립 재집계 — lcd_eval_60 의 요약 함수를 부르지 않고 저장 파일만으로 다시 센다.
사용(assets_dev/train): melotts python -B -u recount_60.py _diag/lcd60_20261127/eval2 _diag/zoom_43_eval_20261126
불일치 그룹이 하나라도 있으면 비정상 종료 코드(1)로 끝난다.
분모 둘: 553장 = 사람 밴드가 있는 장면(43차 position_candidates.json 의 REF 행 — eval60 와 같은 규약) · 2,745장 = 실촬 전량.
RECOUNT60_INJECT=1 은 종료 경로 시험용 — 저장 요약 한 값을 일부러 틀리게 비교한다(저장 파일은 건드리지 않는다)."""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
e43 = Path(sys.argv[2])
res = json.loads((d / "eval60.json").read_text(encoding="utf-8"))
bad = 0
rowsl = lambda p: [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

# ① 실촬 rows — outcome·stage·score 재계산
for c in ("datumo", "dc238"):
    for a in ("B1", "B2"):
        rs = rowsl(d / f"rows_{c}_{a}.jsonl")
        mine = dict(n=len(rs), outcomes=dict(Counter(r["outcome"] for r in rs)), stages=dict(Counter(r["stage"] for r in rs)))
        pos = [r for r in rs if r["positive"]]
        unl = [r for r in rs if not r["positive"]]
        mine["pos_correct"] = sum(r["outcome"] == "correct" for r in pos)
        mine["pos_wrong"] = sum(r["outcome"] == "wrong" for r in pos)
        mine["unlabeled_confirmed"] = sum(r["stage"] == "confirmed" for r in unl)
        t = res["real"][a]
        theirs = dict(n=(2507 if c == "datumo" else 238), pos_correct=t["dc238"]["positives"]["correct"] if c == "dc238" else t["datumo"]["correct"],
                      pos_wrong=t["dc238"]["positives"]["wrong"] if c == "dc238" else t["datumo"]["wrong"],
                      unlabeled_confirmed=t["dc238"]["unlabeled"]["confirmed"] if c == "dc238" else None)
        if c == "datumo":
            ok = mine["n"] == theirs["n"] and mine["pos_correct"] == theirs["pos_correct"] and mine["pos_wrong"] == theirs["pos_wrong"]
        else:
            ok = mine["n"] == theirs["n"] and mine["pos_correct"] == theirs["pos_correct"] and mine["pos_wrong"] == theirs["pos_wrong"] and mine["unlabeled_confirmed"] == theirs["unlabeled_confirmed"]
        bad += not ok
        print(f"{c} {a}: n {mine['n']} correct {mine['pos_correct']} wrong {mine['pos_wrong']} unl_conf {mine['unlabeled_confirmed']} | ==summary {ok}")
# REF 는 43차 저장 행 그대로인지(해시 관문 외에 행 내용 spot)
ref = rowsl(e43 / "rows_datumo_REF.jsonl")
print("REF datumo rows", len(ref), "correct", sum(r["outcome"] == "correct" for r in ref), "| eval60 real.REF", res["real"]["REF"]["datumo"]["correct"])

# ② position — rows 안 position 필드로 top1:iou50·gated 재계산(553 = 사람 밴드 있는 행만)
pos_cnt = {}
for a in ("B1", "B2"):
    n50 = n50g = 0
    for c in ("datumo", "dc238"):
        for r in rowsl(d / f"rows_{c}_{a}.jsonl"):
            p = r.get("position")
            if p is None:
                continue
            n50 += p["iou"] >= .5
            n50g += p["iou"] >= .5 and p["gate"]
    pos_cnt[a] = (n50, n50g)
    t = res["position"]["table"][a]["all"]
    ok = (n50, n50g) == (t["top1:iou50"], t["top1:iou50:gated"])
    bad += not ok
    print(f"position {a}: iou50 {n50} gated {n50g} | ==summary {ok}")
pc = json.loads((e43 / "position_candidates.json").read_text(encoding="utf-8"))["rows"]["REF"]
r50 = sum(pc[i]["cands"][0]["iou"] >= .5 for i in pc)
r50g = sum(pc[i]["cands"][0]["iou"] >= .5 and pc[i]["cands"][0]["gate"] for i in pc)
t = res["position"]["table"]["REF"]["all"]
okR = (r50, r50g) == (t["top1:iou50"], t["top1:iou50:gated"])
bad += not okR
print(f"position REF(43차 저장): iou50 {r50} gated {r50g} | ==summary {okR}")

# ③ two_stage — 분모 둘을 나눠 대조한다
#    553장(사람 밴드 있는 장면) ↔ two_stage_553 · 2,745장(실촬 전량) ↔ all_lcd_states_real2745 / all_lcd_gate_reason_real2745
#    553장 범위는 eval60 와 같은 규약: 43차 position_candidates.json 의 REF 행 id 중 B2 저장 행에 있는 것.
by2 = {r["id"]: r for r in rowsl(d / "rows_datumo_B2.jsonl") + rowsl(d / "rows_dc238_B2.jsonl")}
ids_553 = [i for i in pc if i in by2]
ids_pos = [i for i, r in by2.items() if r.get("position") is not None]
ok_scope = len(ids_553) == 553 == res["position"]["n"] and set(ids_553) == set(ids_pos)
bad += not ok_scope
print(f"분모 553: position_candidates REF∩B2 {len(ids_553)} · position 필드가 있는 B2 행 {len(ids_pos)} · eval60 position.n {res['position']['n']} | 같은 집합 {ok_scope}")
ids_2745 = list(by2)
ok_n2745 = len(ids_2745) == 2745
bad += not ok_n2745
print(f"분모 2745: B2 저장 행 Datumo+DC238 {len(ids_2745)} | ==2745 {ok_n2745}")


def ts_counts(ids):
    st, rs, bi = Counter(), Counter(), Counter()
    for i in ids:
        s = by2[i]["two_stage"]
        st[s["state"]] += 1
        rs[s["lcd_gate_reason"]] += 1
        b = (by2[i].get("position") or {}).get("band_in_expanded_lcd")
        if s["state"] != "lcd_rejected" and b is not None:
            bi["full" if b == 1.0 else "ge_08_lt_1" if b >= 0.8 else "lt_08"] += 1
    return st, rs, bi


T = dict(res["two_stage_553"])                       # 얕은 복사 — INJECT 는 이 사본의 안쪽만 바꾼다
if os.environ.get("RECOUNT60_INJECT"):
    T["lcd_state"] = {**T["lcd_state"], "pass": T["lcd_state"]["pass"] + 1}
st5, rs5, bi5 = ts_counts(ids_553)
B = T["band_in_expanded_lcd"]
mine5 = dict(lcd_state=dict(st5), lcd_gate_reason=dict(rs5), n_with_lcd=sum(bi5.values()), lcd_rejected=st5["lcd_rejected"],
             full=bi5["full"], ge_08_lt_1=bi5["ge_08_lt_1"], lt_08=bi5["lt_08"])
theirs5 = dict(lcd_state=T["lcd_state"], lcd_gate_reason=T["lcd_gate_reason"], n_with_lcd=B["n_with_lcd"], lcd_rejected=B["lcd_rejected"],
               full=B["full"], ge_08_lt_1=B["ge_08_lt_1"], lt_08=B["lt_08"])
ok5 = mine5 == theirs5
bad += not ok5
print(f"two_stage 분모 553: {json.dumps(mine5, ensure_ascii=False)}")
print(f"  eval60 two_stage_553: {json.dumps(theirs5, ensure_ascii=False)} | 일치 {ok5}")
st_all, rs_all, _ = ts_counts(ids_2745)
mine_all = dict(lcd_state=dict(st_all), lcd_gate_reason=dict(rs_all))
theirs_all = dict(lcd_state=T["all_lcd_states_real2745"], lcd_gate_reason=T["all_lcd_gate_reason_real2745"])
ok_all = mine_all == theirs_all
bad += not ok_all
print(f"two_stage 분모 2745: {json.dumps(mine_all, ensure_ascii=False)}")
print(f"  eval60 all_lcd_states·gate_reason_real2745: {json.dumps(theirs_all, ensure_ascii=False)} | 일치 {ok_all}")

# ④ val280 — val_cache 에서 b2/b1 재계산
vc = rowsl(d / "val_cache.jsonl")
for a in ("b2", "b1"):
    oc = dict(Counter(o[a]["outcome"] for o in vc))
    iou50 = sum(o[a]["iou"] >= .5 for o in vc)
    gate = sum(o[a]["gate_pass"] for o in vc)
    t = res["synthetic"][a.upper()]["val280"]
    ok = oc.get("correct", 0) == t["final_exact"] and oc.get("wrong", 0) == t["final_wrong"] and iou50 == t["iou_ge_05"] and gate == t["gate_pass"]
    bad += not ok
    print(f"val280 {a}: correct {oc.get('correct', 0)} wrong {oc.get('wrong', 0)} iou50 {iou50} gate {gate} | ==summary {ok}")
lcds = [o["lcd"] for o in vc]
g = [x for x in lcds if x["lcd_iou"] is not None]
L = res["synthetic"]["lcd_branch_val"]
okL = sum(x["lcd_gate_reason"] == "pass" for x in lcds) == L["gate_pass"] and sum(x["lcd_iou"] >= .5 for x in g) == L["iou50"] and dict(Counter(x["state"] for x in lcds)) == L["two_stage"]
bad += not okL
print(f"lcd_branch_val: gate {sum(x['lcd_gate_reason'] == 'pass' for x in lcds)}/{len(lcds)} iou50 {sum(x['lcd_iou'] >= .5 for x in g)} two_stage {dict(Counter(x['state'] for x in lcds))} | ==summary {okL}")

# ⑤ 판 — 파일 존재·sha·자동검사
man = json.loads((d / "panels" / "manifest_public.json").read_text(encoding="utf-8"))["rows"]
okP = all((d / "panels" / m["png"]).is_file() and hashlib.sha256((d / "panels" / m["png"]).read_bytes()).hexdigest() == m["sha256"] for m in man)
ch = res["panels"]["checks"]
okC = all(x["overlay_pixels_found"] and x["boxes_contain_cell_centres"] for x in ch)
bad += not (okP and okC)
print(f"panels: {len(man)} files sha ok {okP} auto-checks ok {okC} | eval60 n {res['panels']['n']}")

# ⑥ B1→B2 짝 전이 — 기준은 REF 가 아니라 B1. 짝 범위는 eval60 와 같다(Datumo 전체 · DC238 양성 = 세 팔 공통 id)
tg = res["transitions"]
b2b1_new_correct = 0
for cname, c, positive_only in (("datumo", "datumo", False), ("dc238_positive", "dc238", True)):
    r1 = {r["id"]: r for r in rowsl(d / f"rows_{c}_B1.jsonl")}
    r2 = {r["id"]: r for r in rowsl(d / f"rows_{c}_B2.jsonl")}
    r0 = {r["id"]: r for r in rowsl(e43 / f"rows_{c}_REF.jsonl")}
    ids = [i for i in r0 if (not positive_only or r0[i]["positive"]) and i in r1 and i in r2]
    tab = Counter((r1[i]["outcome"], r2[i]["outcome"]) for i in ids)
    m = dict(n=len(ids),
             n_recovered=sum(r1[i]["outcome"] != "correct" and r2[i]["outcome"] == "correct" for i in ids),
             n_regressed=sum(r1[i]["outcome"] == "correct" and r2[i]["outcome"] != "correct" for i in ids),
             n_new_wrong=sum(r1[i]["outcome"] != "wrong" and r2[i]["outcome"] == "wrong" for i in ids),
             n_resolved_wrong=sum(r1[i]["outcome"] == "wrong" and r2[i]["outcome"] != "wrong" for i in ids))
    t = tg[f"{cname}:B2_vs_B1"]
    ok = (all(m[k] == t[k] for k in m) and sum(tab.values()) == t["n"]
          and all(t["table"][a][b] == n for (a, b), n in tab.items()) and sum(sum(r.values()) for r in t["table"].values()) == t["n"])
    bad += not ok
    b2b1_new_correct += m["n_recovered"]
    print(f"B1→B2 {cname}: n {m['n']} 새로 맞힘 {m['n_recovered']} B1 정답→B2 정답 아님 {m['n_regressed']} 새 오답 {m['n_new_wrong']} 오답 해소 {m['n_resolved_wrong']} | ==eval60.transitions {ok}")
    for (a, b), n in sorted(tab.items()):
        if n and a != b:
            print(f"    {a}→{b} {n}")
# REF 대비 이득 판 후보(값 회복 ∪ 위치 획득) — B1→B2 짝 전이와는 다른 기준이다
pg = res["position"]["pairs"]["B2_vs_REF"]["top1:iou50:gated"]["gained_ids"]
gain = set(tg["datumo:B2_vs_REF"]["recovered_ids"]) | set(tg["dc238_positive:B2_vs_REF"]["recovered_ids"]) | set(pg)
cp = res["panels"]["candidate_pool"]
okG = len(gain) == cp["gain_ids"]
bad += not okG
print(f"REF 대비 이득 판 후보 = 값 회복 Datumo {len(tg['datumo:B2_vs_REF']['recovered_ids'])}·DC238 {len(tg['dc238_positive:B2_vs_REF']['recovered_ids'])} ∪ 위치 획득 {len(pg)} → {len(gain)} | eval60 panels.candidate_pool.gain_ids {cp['gain_ids']} | 일치 {okG}")
print(f"기준별 새로 맞힘: REF→B2 Datumo {tg['datumo:B2_vs_REF']['n_recovered']}·DC238 {tg['dc238_positive:B2_vs_REF']['n_recovered']} / B1→B2 {b2b1_new_correct}")

print("mismatch groups", bad)
sys.exit(1 if bad else 0)
