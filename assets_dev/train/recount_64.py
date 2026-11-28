"""64차 저장 행 독립 재집계 — offpair_eval_64 의 요약·판정 코드를 부르지 않고 저장 행만으로 다시 센다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_64.py _diag/offpair_add64_20261127 _diag/offpair63_20261127 _diag/zoom_43_eval_20261126
불일치 그룹이 하나라도 있으면 종료 코드 1. 분모 — 실촬 Datumo 2,507·DC238 238, 위치 553, 보호 val280 280, 음성 288(종별 96), 학습 노출 팔당 35,200."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

d, d63, e43d = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
HERE = Path(__file__).resolve().parent
E = d / "eval"
ev = json.loads((E / "eval64.json").read_text(encoding="utf-8"))
ev43 = json.loads((e43d / "eval43.json").read_text(encoding="utf-8"))
ev63 = json.loads((d63 / "eval" / "eval63.json").read_text(encoding="utf-8"))
pre = json.loads((d / "prereg64.json").read_text(encoding="utf-8"))
tr = json.loads((d / "train" / "train64.json").read_text(encoding="utf-8"))
lines = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
COH, NEG = ("datumo", "dc238"), ("no_meter", "off_lcd", "code")
REF, B63, A64, B64 = "REF", "B63", "A64", "B64"
NEW, ARMS, ALL4 = (A64, B64), (REF, A64, B64), (REF, B63, A64, B64)
PAIRS = ((A64, B64), (REF, B64), (REF, A64))
R = {REF: {c: lines(e43d / f"rows_{c}_REF.jsonl") for c in COH}, B63: {c: lines(d63 / "eval" / f"rows_{c}_B.jsonl") for c in COH}}
R.update({a: {c: lines(E / f"rows_{c}_{a}.jsonl") for c in COH} for a in NEW})
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | eval64 {theirs}"))


def real_counts(rows):
    pos = [r for r in rows if r["positive"]]
    return dict(n=len(rows), correct=sum(r["outcome"] == "correct" for r in pos), wrong=sum(r["outcome"] == "wrong" for r in pos),
                unconfirmed=sum(r["outcome"] == "unconfirmed" for r in pos), mixed_confirmed=sum((not r["positive"]) and r["stage"] == "confirmed" for r in rows))


def trans(old, new):
    ids = [i for i in new if i in old]
    return dict(n=len(ids), n_recovered=sum(old[i] != "correct" and new[i] == "correct" for i in ids),
                n_regressed=sum(old[i] == "correct" and new[i] != "correct" for i in ids),
                n_new_wrong=sum(old[i] != "wrong" and new[i] == "wrong" for i in ids),
                n_resolved_wrong=sum(old[i] == "wrong" and new[i] != "wrong" for i in ids))


# ① 실촬 — 네 줄 모두 저장 행에서 다시. 분모와 코호트 id 집합이 같아야 한다
M = {a: {r["id"]: r for c in COH for r in R[a][c]} for a in ALL4}
dt = {a: real_counts(R[a]["datumo"]) for a in ALL4}
dp = {a: real_counts(R[a]["dc238"]) for a in ALL4}
for a in ALL4:
    t = ev["real"][a]
    theirs = dict(datumo=(dt[a]["n"], dt[a]["correct"], dt[a]["wrong"], dt[a]["unconfirmed"]),
                  dc238_positive=(dp[a]["n"], dp[a]["correct"], dp[a]["wrong"]), dc238_mixed_confirmed=dp[a]["mixed_confirmed"])
    mine = dict(datumo=(2507, t["datumo"]["correct"], t["datumo"]["wrong"], t["datumo"]["unconfirmed"]),
                dc238_positive=(238, t["dc238"]["positives"]["correct"], t["dc238"]["positives"]["wrong"]), dc238_mixed_confirmed=t["dc238"]["unlabeled"]["confirmed"])
    grp(f"real {a} Datumo 2,507·DC238 238 (정답·오답·미확정·혼합 확정)", theirs == mine, theirs, mine)
    grp(f"real {a} 행 id 유일", len(M[a]) == len(R[a]["datumo"]) + len(R[a]["dc238"]))
for c in COH:
    ids = {a: {r["id"] for r in R[a][c]} for a in ALL4}
    grp(f"코호트 {c}: 네 줄의 id 집합 동일", all(ids[a] == ids[REF] for a in ALL4), {a: len(ids[a]) for a in ALL4})
# ② 위치 553 — A64·B64·B63 은 행의 position 필드, REF 는 43차 저장 후보
pc = json.loads((e43d / "position_candidates.json").read_text(encoding="utf-8"))["rows"]["REF"]
P = {REF: {i: pc[i]["cands"][0] for i in pc}}
for a in (*NEW, B63):
    P[a] = {r["id"]: r["position"] for c in COH for r in R[a][c] if r.get("position") is not None and r["id"] in pc}
ids_all = [i for i in pc if all(i in P[a] for a in ARMS)]
corp = lambda i: M[REF][i]["corpus"] if i in M[REF] else pc[i]["corpus"]
posc = lambda a, ids=ids_all: dict(n=len(ids), iou50=sum(P[a][i]["iou"] >= .5 for i in ids), gated=sum(P[a][i]["iou"] >= .5 and P[a][i]["gate"] for i in ids))
reach = lambda a, i: P[a][i]["iou"] >= .5 and P[a][i]["gate"]
for a in ARMS:
    mine = posc(a)
    theirs = ev["position"]["table"][a]["all"]
    grp(f"position {a} 553", (mine["n"], mine["iou50"], mine["gated"]) == (ev["position"]["n"], theirs["top1:iou50"], theirs["top1:iou50:gated"]), mine, theirs)
    for c in COH:
        ids_c = [i for i in ids_all if corp(i) == c]
        grp(f"position {a} {c}", (len(ids_c), sum(reach(a, i) for i in ids_c)) == (ev["position"][f"n_{c}"], ev["position"]["table"][a][c]["top1:iou50:gated"]))
ids63 = [i for i in pc if i in P[B63]]
m63, t63 = posc(B63, ids63), ev63["position"]["table"]["B"]["all"]
grp("position B63 (63차 저장 행) = 63차 기록 = 64차 사본, 같은 553장", (m63["n"], m63["iou50"], m63["gated"]) == (ev63["position"]["n"], t63["top1:iou50"], t63["top1:iou50:gated"])
    and ev["position"]["table_B63_stored"]["all"] == t63 and ids63 == ids_all and len(ids_all) == 553, (m63, len(ids_all)))
for ra, na in PAIRS:
    t = ev["position"]["pairs"][f"{na}_vs_{ra}"]["top1:iou50:gated"]
    g_, l_ = [i for i in ids_all if reach(na, i) and not reach(ra, i)], [i for i in ids_all if reach(ra, i) and not reach(na, i)]
    grp(f"position 짝 {na}_vs_{ra}", t["gained"] == len(g_) and t["lost"] == len(l_) and t["gained_ids"] == g_ and t["lost_ids"] == l_)
# ③ val280 — A64·B64 캐시 행, REF·B63 는 저장 행(rows_val280)
V = {}
for a in NEW:
    V[a] = {str(o["i"]): (o["row"]["outcome"], o["row"]["stage"] == "detector_gate") for o in lines(E / f"val_cache_{a}.jsonl")}
V[REF] = {str(i): (v["outcome"], not v["gate_pass"]) for i, v in ev43["synthetic"]["REF"]["rows_val280"].items()}
V[B63] = {str(i): (v["outcome"], not v["gate_pass"]) for i, v in ev63["synthetic"]["B"]["rows_val280"].items()}
vc = lambda a: dict(n=len(V[a]), exact=sum(o == "correct" for o, _ in V[a].values()), wrong=sum(o == "wrong" for o, _ in V[a].values()), rejected=sum(g for _, g in V[a].values()))
for a in ALL4:
    t = ev["synthetic"][a]["val280"]
    grp(f"val280 {a}", vc(a) == dict(n=280, exact=t["final_exact"], wrong=t["final_wrong"], rejected=t["final_gate_rejected"]), vc(a))
grp("val280 코호트 id 집합 동일(네 줄)", all(set(V[a]) == set(V[REF]) for a in ALL4))
grp("val280 REF·B63 요약 사본 = 원본 기록", ev["synthetic"][REF] == ev43["synthetic"][REF] and ev["synthetic"][B63] == ev63["synthetic"]["B"])
for ra, na in PAIRS:
    mine = trans({i: o for i, (o, _) in V[ra].items()}, {i: o for i, (o, _) in V[na].items()})
    t = ev["transitions"][f"val280:{na}_vs_{ra}"]
    grp(f"transitions val280 {na}_vs_{ra}", mine == {k: t[k] for k in mine}, mine, {k: t[k] for k in mine})
# ④ 음성 288 — A64·B64 저장 행, B63 은 63차 저장 행, REF 는 43차 기록과 사본
N = {}
neg_count = lambda rows: dict(n=len(rows), gate_pass=sum(r["stage"] != "detector_gate" for r in rows), confirmed=sum(r["stage"] == "confirmed" for r in rows))
for a in NEW:
    nr = json.loads((E / f"neg_rows_{a}.json").read_text(encoding="utf-8"))
    N[a] = {k: neg_count(nr[k]["rows"]) for k in NEG}
    for k in NEG:
        t = ev["synthetic"][a]["negatives"][k]
        grp(f"negatives {a} {k}", N[a][k] == dict(n=t["n"], gate_pass=t["gate_pass"], confirmed=len(t["confirmed"])), N[a][k])
nr63 = json.loads((d63 / "eval" / "neg_rows.json").read_text(encoding="utf-8"))
N[B63] = {k: neg_count(nr63[k]["rows"]) for k in NEG}
N[REF] = {k: dict(n=ev43["synthetic"]["REF"]["negatives"][k]["n"], gate_pass=ev43["synthetic"]["REF"]["negatives"][k]["gate_pass"], confirmed=len(ev43["synthetic"]["REF"]["negatives"][k]["confirmed"])) for k in NEG}
for a in (B63, REF):
    for k in NEG:
        t = ev["synthetic"][a]["negatives"][k]
        grp(f"negatives {a} {k} 사본 = 원본 기록", N[a][k] == dict(n=t["n"], gate_pass=t["gate_pass"], confirmed=len(t["confirmed"])), N[a][k])
grp("음성 종별 n = 96 (네 줄)", all(N[a][k]["n"] == 96 for a in ALL4 for k in NEG))
conf = lambda a: sum(N[a][k]["confirmed"] for k in NEG)
# ⑤ 실촬 짝 전이 — 저장 행에서 다시
O = {a: {i: r["outcome"] for i, r in M[a].items()} for a in ALL4}
for ra, na in PAIRS:
    for cname, ids in (("datumo", [i for i, r in M[REF].items() if r["corpus"] == "datumo"]),
                       ("dc238_positive", [i for i, r in M[REF].items() if r["corpus"] == "dc238" and r["positive"]]),
                       ("dc238_mixed31", [i for i, r in M[REF].items() if r["corpus"] == "dc238" and not r["positive"]])):
        mine = trans({i: O[ra][i] for i in ids}, {i: O[na][i] for i in ids})
        t = ev["transitions"][f"{cname}:{na}_vs_{ra}"]
        grp(f"transitions {cname} {na}_vs_{ra}", mine == {k: t[k] for k in mine}, mine, {k: t[k] for k in mine})
# ⑥ 47차 고정 ID 군
g47 = json.loads((d.parent / "heatmap_47_b_20261126" / "groups.json").read_text(encoding="utf-8"))
for gname, short in (("목록 5개 안에 혈당 영역 후보 없음", "339(목록에 없음)"), ("혈당 후보가 목록 2~5번째(점수에 밀림)", "132(목록 2~5번째)"), ("top1 이 혈당 영역", "82(top1 이 혈당 영역)")):
    ids = [i for i in P[REF] if g47.get(i, {}).get("group") == gname]
    for a in ARMS:
        fg = ev["fixed_groups_47"][short]
        mine = dict(top1_iou50_gated=sum(reach(a, i) for i in ids), top1_iou50=sum(P[a][i]["iou"] >= .5 for i in ids), outcomes=dict(Counter(O[a][i] for i in ids)))
        grp(f"47차 군 {short} {a}", len(ids) == fg["n_compared"] and mine == {k: fg[a][k] for k in mine}, mine, {k: fg[a][k] for k in mine})
# ⑦ 판정 c1~c5·d1~d4 — ①~④ 에서 다시 센 값으로 봉인 규칙을 다시 적용
pg = {a: posc(a)["gated"] for a in ARMS}
pg[B63] = m63["gated"]
iu = {a: posc(a)["iou50"] for a in ARMS}
iu[B63] = m63["iou50"]
c = dict(
    c1_position_top1_iou50_gated_increases=pg[B64] > pg[REF],
    c2_value_correct=(dt[B64]["correct"] > dt[REF]["correct"] and dp[B64]["correct"] >= dp[REF]["correct"]),
    c3_positive_wrong_not_increases=(dt[B64]["wrong"] <= dt[REF]["wrong"] and dp[B64]["wrong"] <= dp[REF]["wrong"]),
    c4_negatives_not_increases=(all(N[B64][k]["gate_pass"] <= N[REF][k]["gate_pass"] for k in NEG) and conf(B64) <= conf(REF)),
    c5_protected_correct_not_decreases=vc(B64)["exact"] >= vc(REF)["exact"],
    d1_same_budget_datumo_correct_increases=dt[B64]["correct"] > dt[A64]["correct"],
    d2_same_budget_position_increases=pg[B64] > pg[A64],
    d3_same_budget_datumo_wrong_not_increases=dt[B64]["wrong"] <= dt[A64]["wrong"],
    d4_same_budget_negative_confirmed_not_increases=conf(B64) <= conf(A64))
grp("판정 c1~c5·d1~d4 (저장 행 재계산 == 저장 조건)", c == ev["candidate"]["conditions"], c, ev["candidate"]["conditions"])
grp("판정 passed == 9개 전부", ev["candidate"]["passed"] == all(ev["candidate"]["conditions"].values()) and len(ev["candidate"]["conditions"]) == 9)
grp("봉인의 판정 문구 = 평가 기록의 판정 문구", pre["eval_criteria"] == ev["candidate"]["criteria"])
# ⑧ 네 줄 지표표 — 모든 값과 네 델타를 다시 계산
EXP = {
    "Datumo 정답 확정": lambda a: dt[a]["correct"], "Datumo 오답 확정": lambda a: dt[a]["wrong"], "Datumo 미확정": lambda a: dt[a]["unconfirmed"],
    "DC238 양성 정답 확정": lambda a: dp[a]["correct"], "DC238 양성 오답 확정": lambda a: dp[a]["wrong"],
    "DC238 혼합(무라벨) 확정": lambda a: dp[a]["mixed_confirmed"],
    "위치 553 top1 IoU>=.50 게이트 통과": lambda a: pg[a],
    "위치 553 top1 IoU>=.50(게이트 전)": lambda a: iu[a],
    "val280 정답 확정": lambda a: vc(a)["exact"], "val280 오답 확정": lambda a: vc(a)["wrong"], "val280 관문 거절": lambda a: vc(a)["rejected"],
    "보호 음성 확정 합(288)": conf}
EXP.update({f"보호 음성 {k} 검출 관문 통과": (lambda k: lambda a: N[a][k]["gate_pass"])(k) for k in NEG})
grp("지표표 줄 수", len(ev["metrics"]) == len(EXP), len(ev["metrics"]), len(EXP))
for m in ev["metrics"]:
    f = EXP.get(m["metric"].split("(n=")[0])
    if f is None:
        grp(f"지표표 {m['metric']}: 재계산식 없음", False, None, None)
        continue
    v = {a: f(a) for a in ALL4}
    grp(f"지표표 {m['metric']}", all(m[a] == v[a] for a in ALL4) and m["A64_minus_REF"] == v[A64] - v[REF] and m["B64_minus_REF"] == v[B64] - v[REF]
        and m["B64_minus_A64"] == v[B64] - v[A64] and m["B63_minus_REF"] == v[B63] - v[REF], v, {a: m[a] for a in ALL4})
# ⑨ 봉인·학습·평가 기록 — 파일 해시·슬롯 재현
grp("prereg64 sha = 학습 기록 = 평가 기록", sha(d / "prereg64.json") == tr["seal"]["sha256"] == ev["hash_bindings"]["prereg64_sha256"])
grp("train64.json sha = 평가 기록", sha(d / "train" / "train64.json") == ev["hash_bindings"]["train64_json_sha256"])
for a in NEW:
    grp(f"{a} 4000 체크포인트 sha = 학습 기록 = 평가가 쓴 모델", sha(d / "train" / "ckpt" / f"SEL_add{a}_4000.pt") == tr["arms"][a]["checkpoint_sha256"]["4000"] == ev["model"][a])
lock = json.loads((E / "eval_prereg.json").read_text(encoding="utf-8"))
grp("평가 자 해시 = 잠금 파일 = 현재 파일", ev["hash_bindings"]["script_sha256"] == lock["script_sha256"] == sha(HERE / "offpair_eval_64.py")
    and ev["eval_lock_sha256"] == sha(E / "eval_prereg.json"))
flat = dict(lock["stored_rows"]["REF"], **{f"rows_{c}_B63": lock["stored_rows"]["B63"][f"rows_{c}_B"] for c in COH})
grp("잠금 파일의 모델·저장 행 해시·판정 문구 = 평가가 쓴 것·봉인", lock["checkpoints"] == {a: ev["model"][a] for a in NEW} and flat == ev["hash_bindings"]["stored_rows"]
    and lock["criteria"] == pre["eval_criteria"])
grp("학습 자 해시 = 봉인 = 학습 기록 = 현재 파일", pre["inputs"]["script_sha256"] == tr["hash_bindings"]["script_sha256"] == sha(HERE / "offpair_train_64.py"))
for c_ in COH:
    grp(f"행 파일 sha {c_}: A64·B64 = 평가 기록, REF = 43차 기록, B63 = 63차 기록",
        all(sha(E / f"rows_{c_}_{a}.jsonl") == ev["hash_bindings"]["new_rows"][f"rows_{c_}_{a}"] for a in NEW)
        and sha(e43d / f"rows_{c_}_REF.jsonl") == ev["hash_bindings"]["stored_rows"][f"rows_{c_}_REF"] == ev43["hash_bindings"]["rows"][f"{c_}_REF"]
        and sha(d63 / "eval" / f"rows_{c_}_B.jsonl") == ev["hash_bindings"]["stored_rows"][f"rows_{c_}_B63"] == ev63["hash_bindings"]["new_rows"][f"rows_{c_}_B"])
grp("봉인 = 학습 전·통과·정본, 학습의 봉인 대조 통과", pre["training_done_before_seal"] is False and pre["passed"] is True and pre["smoke"] is False and tr["seal"]["checks"]["passed"] is True)
grp("두 팔 예산 = 팔당 35,200 = 32,000 + 3,200, update 4,000", all(tr["arms"][a]["training"]["updates"] == 4000 and tr["arms"][a]["training"]["total_items_in_run"] == 35200 for a in NEW)
    and tr["arms"][A64]["training"]["n_extra_off_items_in_run"] == 0 and tr["arms"][B64]["training"]["n_extra_off_items_in_run"] == 3200
    and tr["arms"][A64]["training"]["n_extra_on_items_in_run"] == 3200 and ev["training"]["common"]["exposures_per_arm"] == 35200)
grp("두 팔 초기화 = 25차 B 초기화, 두 팔은 서로 다름", tr["arms"][A64]["training"]["init_params_sha256"] == tr["arms"][B64]["training"]["init_params_sha256"] == tr["gate"]["ref_init_sha256"]
    and tr["tensor_identity"]["4000"]["A64_vs_B64"] is False)
grp("REF 모델·리더 sha = 43차 기록", sha(d.parent / "rank_ab_20261125" / "ckpt" / "SEL_rank_B_4000.pt") == ev43["model"]["sels"]["REF"] == ev["model"]["REF"]
    and sha(d.parent / "reader_budget_20261125" / "ckpt" / "RDR_j50_5000.pt") == ev43["model"]["rdr_r5k"] == ev["model"]["rdr_r5k"])
from offpair_63 import eligible, select_slots
import compare_scale_2k as cs
import diagnose_w_3seed as d3
import train_rank_ab as tra
pairs = json.loads((d63 / "pairs63.json").read_text(encoding="utf-8"))
rows = pairs["rows"]
grp("pairs: ok == 현행 규칙 재판정(전 행)", all(r["ok"] == eligible(r["checks"])[0] for r in rows))
grp("pairs: 적격 수 = 요약 = 프레임 수 = 봉인", sum(r["ok"] for r in rows) == pairs["summary"]["n_eligible"] == pairs["files"]["n_frames"] == pre["input_gate"]["n_eligible_pairs"])
grp("off_frames.npz sha = pairs 기록 = 봉인 = 학습 기록", sha(d63 / "off_frames.npz") == pairs["files"]["off_frames_sha256"] == pre["inputs"]["off_frames_sha256"] == tr["hash_bindings"]["off_frames_sha256"])
pool_rows = json.loads((d.parent / "scale_pool_20261123" / "pool.json").read_text(encoding="utf-8"))["rows"]
tr_idx = [r["i"] for r in pool_rows if r["split"] == "train"]
plan = d3.make_plan_seeded(tr_idx, tra.DECIDED, tra.SEED)
ok_i = {r["i"] for r in rows if r["ok"]}
slots_elig = [(s, p, int(i)) for s, b in enumerate(plan, 1) for p, i in enumerate(b) if int(i) in ok_i]
again, n_t = select_slots(slots_elig, tra.DECIDED * cs.BATCH)
sealed = [(x["step"], x["pos"], x["i"]) for x in json.loads((d63 / "prereg63.json").read_text(encoding="utf-8"))["slots"]["selected"]]
grp("봉인 슬롯 재현(해시 순서) = 63차 봉인, 3,200", again == sealed and len(sealed) == n_t == pre["slots"]["n_selected"] == pre["slots"]["n_in_run"] == 3200, (len(again), len(sealed), n_t))
grp("봉인 슬롯은 plan·적격 짝와 일치·중복 없음·목록 해시 = 봉인", all(plan[s - 1][p] == i and i in ok_i for s, p, i in sealed) and len({(s, p) for s, p, i in sealed}) == len(sealed)
    and hashlib.sha256(json.dumps(sealed).encode()).hexdigest() == pre["slots"]["selected_sha256"])
grp("plan 해시 = 봉인 = 학습 기록", hashlib.sha256(json.dumps(plan).encode()).hexdigest() == pre["inputs"]["plan_sha256"] == tr["gate"]["plan_sha256"])
# ⑩ 판 — 파일·sha·개수 ≤6
man = json.loads((E / "panels" / "manifest_public.json").read_text(encoding="utf-8"))["rows"]
grp("panels 파일·sha·개수 ≤6·이득 ≤3·손실 ≤3", all((E / "panels" / m["png"]).is_file() and sha(E / "panels" / m["png"]) == m["sha256"] for m in man)
    and len(man) == ev["panels"]["n"] <= 6 and sum(m["kind"] == "gain" for m in man) <= 3 and sum(m["kind"] == "loss" for m in man) <= 3, len(man), ev["panels"]["n"])
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
