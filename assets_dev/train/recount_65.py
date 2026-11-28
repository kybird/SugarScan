"""65차 저장 행 독립 재집계 — ondedup_eval_65 의 요약·판정 코드를 부르지 않고 저장 행만으로 다시 센다. 배정은 처음부터 다시 풀어 봉인 해시와 비교한다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_65.py _diag/on_dedup65_20261127 _diag/offpair_add64_20261127 _diag/offpair63_20261127 _diag/zoom_43_eval_20261126
불일치 그룹이 하나라도 있으면 종료 코드 1. 분모 — 실촬 Datumo 2,507·DC238 238, 위치 553, 보호 val280 280, 음성 288(종별 96), 학습 노출 35,200(기본 32,000 + 추가 3,200)."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

d, d64, d63, e43d = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
HERE = Path(__file__).resolve().parent
E = d / "eval"
ev = json.loads((E / "eval65.json").read_text(encoding="utf-8"))
ev64 = json.loads((d64 / "eval" / "eval64.json").read_text(encoding="utf-8"))
ev43 = json.loads((e43d / "eval43.json").read_text(encoding="utf-8"))
pre = json.loads((d / "prereg65.json").read_text(encoding="utf-8"))
tr = json.loads((d / "train" / "train65.json").read_text(encoding="utf-8"))
lines = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
COH, NEG = ("datumo", "dc238"), ("no_meter", "off_lcd", "code")
REF, A64, B64, C = "REF", "A64", "B64", "C"
ARMS, ALL4 = (REF, A64, B64, C), (REF, A64, B64, C)
PAIRS = ((A64, C), (REF, C), (B64, C))
R = {REF: {c: lines(e43d / f"rows_{c}_REF.jsonl") for c in COH}}
R.update({a: {c: lines(d64 / "eval" / f"rows_{c}_{a}.jsonl") for c in COH} for a in (A64, B64)})
R[C] = {c: lines(E / f"rows_{c}_C.jsonl") for c in COH}
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | eval65 {theirs}"))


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
    mine = dict(datumo=(dt[a]["n"], dt[a]["correct"], dt[a]["wrong"], dt[a]["unconfirmed"]), dc238_positive=(dp[a]["n"], dp[a]["correct"], dp[a]["wrong"]), dc238_mixed_confirmed=dp[a]["mixed_confirmed"])
    theirs = dict(datumo=(2507, t["datumo"]["correct"], t["datumo"]["wrong"], t["datumo"]["unconfirmed"]), dc238_positive=(238, t["dc238"]["positives"]["correct"], t["dc238"]["positives"]["wrong"]),
                  dc238_mixed_confirmed=t["dc238"]["unlabeled"]["confirmed"])
    grp(f"real {a} Datumo 2,507·DC238 238 (정답·오답·미확정·혼합 확정)", mine == theirs, mine, theirs)
    grp(f"real {a} 행 id 유일", len(M[a]) == len(R[a]["datumo"]) + len(R[a]["dc238"]))
for c in COH:
    ids = {a: {r["id"] for r in R[a][c]} for a in ALL4}
    grp(f"코호트 {c}: 네 줄의 id 집합 동일", all(ids[a] == ids[REF] for a in ALL4), {a: len(ids[a]) for a in ALL4})
# ② 위치 553 — REF 는 43차 저장 후보, 나머지는 행의 position 필드
pc = json.loads((e43d / "position_candidates.json").read_text(encoding="utf-8"))["rows"]["REF"]
P = {REF: {i: pc[i]["cands"][0] for i in pc}}
for a in (A64, B64, C):
    P[a] = {r["id"]: r["position"] for c in COH for r in R[a][c] if r.get("position") is not None and r["id"] in pc}
ids_all = [i for i in pc if all(i in P[a] for a in ARMS)]
grp("위치 대상 = 사람 밴드 553장 전부", len(ids_all) == 553 == len(pc), len(ids_all))
corp = lambda i: M[REF][i]["corpus"]
posc = lambda a, ids=ids_all: dict(n=len(ids), iou50=sum(P[a][i]["iou"] >= .5 for i in ids), gated=sum(P[a][i]["iou"] >= .5 and P[a][i]["gate"] for i in ids))
reach = lambda a, i: P[a][i]["iou"] >= .5 and P[a][i]["gate"]
for a in ARMS:
    mine = posc(a)
    theirs = ev["position"]["table"][a]["all"]
    grp(f"position {a} 553", (mine["n"], mine["iou50"], mine["gated"]) == (ev["position"]["n"], theirs["top1:iou50"], theirs["top1:iou50:gated"]), mine, theirs)
    for c in COH:
        ids_c = [i for i in ids_all if corp(i) == c]
        grp(f"position {a} {c}", (len(ids_c), sum(reach(a, i) for i in ids_c)) == (ev["position"][f"n_{c}"], ev["position"]["table"][a][c]["top1:iou50:gated"]))
for ra, na in PAIRS:
    t = ev["position"]["pairs"][f"{na}_vs_{ra}"]["top1:iou50:gated"]
    g_, l_ = [i for i in ids_all if reach(na, i) and not reach(ra, i)], [i for i in ids_all if reach(ra, i) and not reach(na, i)]
    grp(f"position 짝 {na}_vs_{ra}", t["gained"] == len(g_) and t["lost"] == len(l_) and t["gained_ids"] == g_ and t["lost_ids"] == l_)
# ③ val280 — C 캐시 행, REF·A64·B64 는 저장 행(rows_val280)
V = {C: {str(o["i"]): (o["row"]["outcome"], o["row"]["stage"] == "detector_gate") for o in lines(E / "val_cache_C.jsonl")},
     REF: {str(i): (v["outcome"], not v["gate_pass"]) for i, v in ev43["synthetic"]["REF"]["rows_val280"].items()}}
for a in (A64, B64):
    V[a] = {str(i): (v["outcome"], not v["gate_pass"]) for i, v in ev64["synthetic"][a]["rows_val280"].items()}
vc = lambda a: dict(n=len(V[a]), exact=sum(o == "correct" for o, _ in V[a].values()), wrong=sum(o == "wrong" for o, _ in V[a].values()), rejected=sum(g for _, g in V[a].values()))
for a in ALL4:
    t = ev["synthetic"][a]["val280"]
    grp(f"val280 {a}", vc(a) == dict(n=280, exact=t["final_exact"], wrong=t["final_wrong"], rejected=t["final_gate_rejected"]), vc(a))
grp("val280 코호트 id 집합 동일(네 줄)", all(set(V[a]) == set(V[REF]) for a in ALL4))
grp("val280·음성 요약 사본 = 원본 기록(43차·64차)", ev["synthetic"][REF] == ev43["synthetic"][REF] and all(ev["synthetic"][a] == ev64["synthetic"][a] for a in (A64, B64)))
for ra, na in PAIRS:
    mine = trans({i: o for i, (o, _) in V[ra].items()}, {i: o for i, (o, _) in V[na].items()})
    t = ev["transitions"][f"val280:{na}_vs_{ra}"]
    grp(f"transitions val280 {na}_vs_{ra}", mine == {k: t[k] for k in mine}, mine, {k: t[k] for k in mine})
# ④ 음성 288 — C 저장 행, REF·A64·B64 사본 = 원본 기록(43차·64차)
neg_count = lambda rows: dict(n=len(rows), gate_pass=sum(r["stage"] != "detector_gate" for r in rows), confirmed=sum(r["stage"] == "confirmed" for r in rows))
nr = json.loads((E / "neg_rows_C.json").read_text(encoding="utf-8"))
N = {C: {k: neg_count(nr[k]["rows"]) for k in NEG}}
src = {REF: ev43, A64: ev64, B64: ev64}
for a in (REF, A64, B64):
    N[a] = {k: dict(n=src[a]["synthetic"][a]["negatives"][k]["n"], gate_pass=src[a]["synthetic"][a]["negatives"][k]["gate_pass"], confirmed=len(src[a]["synthetic"][a]["negatives"][k]["confirmed"])) for k in NEG}
    for k in NEG:
        t = ev["synthetic"][a]["negatives"][k]
        grp(f"negatives {a} {k} 사본 = 원본 기록", N[a][k] == dict(n=t["n"], gate_pass=t["gate_pass"], confirmed=len(t["confirmed"])), N[a][k])
for k in NEG:
    t = ev["synthetic"][C]["negatives"][k]
    grp(f"negatives C {k}", N[C][k] == dict(n=t["n"], gate_pass=t["gate_pass"], confirmed=len(t["confirmed"])), N[C][k])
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
# ⑦ 판정 e1~e3 + 별도 기록(DC238·val280·음성 회귀, REF 도달) — ①~④ 에서 다시 센 값으로 봉인 규칙을 다시 적용
pg = {a: posc(a)["gated"] for a in ARMS}
c = dict(e1_datumo_correct_increases=dt[C]["correct"] > dt[A64]["correct"], e2_position_increases=pg[C] > pg[A64], e3_datumo_wrong_not_increases=dt[C]["wrong"] <= dt[A64]["wrong"])
grp("판정 e1~e3 (저장 행 재계산 == 저장 조건)", c == ev["candidate"]["conditions"], c, ev["candidate"]["conditions"])
grp("판정 passed == 3개 전부", ev["candidate"]["passed"] == all(ev["candidate"]["conditions"].values()) and len(ev["candidate"]["conditions"]) == 3)
rp = ev["candidate"]["reported_separately"]
mix = lambda a: dp[a]["mixed_confirmed"]
chk = dict(
    dc238=dict(positive_correct_not_decreases=dp[C]["correct"] >= dp[A64]["correct"], positive_wrong_not_increased=dp[C]["wrong"] <= dp[A64]["wrong"], mixed_confirmed_not_increased=mix(C) <= mix(A64)),
    val280=dict(exact_not_decreases=vc(C)["exact"] >= vc(A64)["exact"], wrong_not_increased=vc(C)["wrong"] <= vc(A64)["wrong"]),
    negatives=dict(gate_pass_not_increased_each={k: N[C][k]["gate_pass"] <= N[A64][k]["gate_pass"] for k in NEG}, confirmed_not_increased=conf(C) <= conf(A64)),
    ref_reach=dict(datumo_correct=dt[C]["correct"] >= dt[REF]["correct"], datumo_wrong_not_increased=dt[C]["wrong"] <= dt[REF]["wrong"], position=pg[C] >= pg[REF],
                   dc238_positive_correct=dp[C]["correct"] >= dp[REF]["correct"], val280_exact=vc(C)["exact"] >= vc(REF)["exact"], val280_wrong_not_increased=vc(C)["wrong"] <= vc(REF)["wrong"],
                   negatives_gate_pass_not_increased_each={k: N[C][k]["gate_pass"] <= N[REF][k]["gate_pass"] for k in NEG}, negatives_confirmed_not_increased=conf(C) <= conf(REF)))
chk["ref_reach"]["main_three"] = bool(chk["ref_reach"]["datumo_correct"] and chk["ref_reach"]["datumo_wrong_not_increased"] and chk["ref_reach"]["position"])
grp("별도 기록(DC238·val280·음성 회귀, REF 도달) 재계산 일치", all(rp[k]["c_vs_a64"] == v for k, v in chk.items() if k != "ref_reach") and rp["ref_reach"] == chk["ref_reach"],
    {k: rp[k]["c_vs_a64"] == v for k, v in chk.items() if k != "ref_reach"} | {"ref_reach": rp["ref_reach"] == chk["ref_reach"]})
grp("봉인의 판정 문구 = 평가 기록의 판정 문구", pre["eval_criteria"] == ev["candidate"]["criteria"])
# ⑧ 네 줄 지표표 — 모든 값과 네 델타를 다시 계산
EXP = {
    "Datumo 정답 확정": lambda a: dt[a]["correct"], "Datumo 오답 확정": lambda a: dt[a]["wrong"], "Datumo 미확정": lambda a: dt[a]["unconfirmed"],
    "DC238 양성 정답 확정": lambda a: dp[a]["correct"], "DC238 양성 오답 확정": lambda a: dp[a]["wrong"], "DC238 혼합(무라벨) 확정": mix,
    "위치 553 top1 IoU>=.50 게이트 통과": lambda a: pg[a], "위치 553 top1 IoU>=.50(게이트 전)": lambda a: posc(a)["iou50"],
    "val280 정답 확정": lambda a: vc(a)["exact"], "val280 오답 확정": lambda a: vc(a)["wrong"], "val280 관문 거절": lambda a: vc(a)["rejected"], "보호 음성 확정 합(288)": conf}
EXP.update({f"보호 음성 {k} 검출 관문 통과": (lambda k: lambda a: N[a][k]["gate_pass"])(k) for k in NEG})
grp("지표표 줄 수", len(ev["metrics"]) == len(EXP), len(ev["metrics"]), len(EXP))
for m in ev["metrics"]:
    f = EXP.get(m["metric"].split("(n=")[0])
    if f is None:
        grp(f"지표표 {m['metric']}: 재계산식 없음", False, None, None)
        continue
    v = {a: f(a) for a in ALL4}
    grp(f"지표표 {m['metric']}", all(m[a] == v[a] for a in ALL4) and m["A64_minus_REF"] == v[A64] - v[REF] and m["B64_minus_A64"] == v[B64] - v[A64]
        and m["C_minus_A64"] == v[C] - v[A64] and m["C_minus_REF"] == v[C] - v[REF], v, {a: m[a] for a in ALL4})
# ⑨ 봉인·학습·평가 기록 — 파일 해시
grp("prereg65 sha = 학습 기록 = 평가 기록", sha(d / "prereg65.json") == tr["seal"]["sha256"] == ev["hash_bindings"]["prereg65_sha256"])
grp("train65.json sha = 평가 기록", sha(d / "train" / "train65.json") == ev["hash_bindings"]["train65_json_sha256"])
grp("C 4000 체크포인트 sha = 학습 기록 = 평가가 쓴 모델", sha(d / "train" / "ckpt" / "SEL_C_4000.pt") == tr["arms"][C]["checkpoint_sha256"]["4000"] == ev["model"][C])
lock = json.loads((E / "eval_prereg.json").read_text(encoding="utf-8"))
grp("평가 자 해시 = 잠금 파일 = 현재 파일", ev["hash_bindings"]["script_sha256"] == lock["script_sha256"] == sha(HERE / "ondedup_eval_65.py") and ev["eval_lock_sha256"] == sha(E / "eval_prereg.json"))
grp("잠금 파일의 모델·저장 행 해시·판정 문구 = 평가가 쓴 것·봉인", lock["checkpoints"] == {C: ev["model"][C]} and lock["stored_rows"] == ev["hash_bindings"]["stored_rows"] and lock["criteria"] == pre["eval_criteria"])
grp("학습 자·배정 자 해시 = 봉인 = 학습 기록 = 현재 파일", pre["inputs"]["script_sha256"] == tr["hash_bindings"]["script_sha256"] == sha(HERE / "ondedup_train_65.py")
    and pre["inputs"]["assign_py_sha256"] == tr["hash_bindings"]["assign_py_sha256"] == sha(HERE / "ondedup_assign_65.py"))
for c_ in COH:
    grp(f"행 파일 sha {c_}: C = 평가 기록, REF = 43차 기록, A64·B64 = 64차 기록",
        sha(E / f"rows_{c_}_C.jsonl") == ev["hash_bindings"]["new_rows"][f"rows_{c_}_C"]
        and sha(e43d / f"rows_{c_}_REF.jsonl") == ev["hash_bindings"]["stored_rows"]["REF"][f"rows_{c_}_REF"] == ev43["hash_bindings"]["rows"][f"{c_}_REF"]
        and all(sha(d64 / "eval" / f"rows_{c_}_{a}.jsonl") == ev["hash_bindings"]["stored_rows"][a][f"rows_{c_}_{a}"] == ev64["hash_bindings"]["new_rows"][f"rows_{c_}_{a}"] for a in (A64, B64)))
grp("봉인 = 학습 전·통과·정본, 학습의 봉인 대조 통과, A64 250 제어 동치", pre["training_done_before_seal"] is False and pre["passed"] is True and pre["smoke"] is False
    and tr["seal"]["checks"]["passed"] is True and pre["control"]["tensors_identical_to_64th_A64_250"] is True)
grp("C 예산 = 35,200 = 32,000 + 3,200, update 4,000, 음성 0", tr["arms"][C]["training"]["updates"] == 4000 and tr["arms"][C]["training"]["total_items_in_run"] == 35200
    and tr["arms"][C]["training"]["n_extra_on_items_in_run"] == 3200 and tr["arms"][C]["training"]["n_extra_off_items_in_run"] == 0 and pre["settings"]["exposures"] == 35200)
grp("C 초기화 = 25차 B 초기화, C 는 A64·B64·REF 와 다름", tr["arms"][C]["training"]["init_params_sha256"] == tr["gate"]["round64"]["ref_init_sha256"]
    and all(v is False for v in tr["tensor_identity"]["4000"].values()) and set(tr["tensor_identity"]["4000"]) == {"C_vs_A64", "C_vs_B64", "C_vs_REF"})
grp("REF 모델·리더 sha = 43차 기록", sha(d.parent / "rank_ab_20261125" / "ckpt" / "SEL_rank_B_4000.pt") == ev43["model"]["sels"]["REF"] == ev["model"]["REF"]
    and sha(d.parent / "reader_budget_20261125" / "ckpt" / "RDR_j50_5000.pt") == ev43["model"]["rdr_r5k"] == ev["model"]["rdr_r5k"])
# ⑩ 배정 재현 — 63차 봉인 슬롯에서 다시 풀어 봉인·학습 기록과 같은가 (검사도 다시 계산)
from ondedup_assign_65 import SEED65, checks, solve
import diagnose_w_3seed as d3
import train_rank_ab as tra
pool_rows = json.loads((d.parent / "scale_pool_20261123" / "pool.json").read_text(encoding="utf-8"))["rows"]
tr_idx = [r["i"] for r in pool_rows if r["split"] == "train"]
plan = d3.make_plan_seeded(tr_idx, tra.DECIDED, tra.SEED)
sel = json.loads((d63 / "prereg63.json").read_text(encoding="utf-8"))["slots"]["selected"]
ex_a = {}
for x in sel:
    ex_a.setdefault(int(x["step"]), []).append((int(x["pos"]), int(x["i"])))
for s in ex_a:
    ex_a[s].sort()
grp("63차 봉인 슬롯 = plan·3,200·plan 해시 = 봉인", len(sel) == 3200 and all(plan[int(x["step"]) - 1][int(x["pos"])] == int(x["i"]) for x in sel)
    and hashlib.sha256(json.dumps(plan).encode()).hexdigest() == pre["inputs"]["plan_sha256"])
ex_c = solve(plan, {s: len(v) for s, v in ex_a.items()}, [i for v in ex_a.values() for _p, i in v], seed=SEED65)
canon = hashlib.sha256(json.dumps({str(k): [int(x) for x in v] for k, v in sorted(ex_c.items())}, sort_keys=True).encode()).hexdigest()
chk2 = checks(plan, ex_c, ex_a, len(plan))
grp("배정 재현 해시 = 봉인 = 학습 기록", ex_c is not None and canon == pre["assignment"]["sha256"] == tr["assignment"]["sha256"], canon[:16])
grp("배정 검사 재계산 = 봉인 기록 (C 배치 내 중복 0·A64 3,200·멀티셋·배치 크기·장면별 빈도·35,200)", chk2["c_in_batch_duplicates"] == 0 and chk2["a64_in_batch_duplicates"] == 3200
    and chk2["extra_multiset_equal"] and chk2["batch_size_per_step_equal"] and chk2["per_scene_exposure_hist_equal"] and chk2["steps_with_extras_equal"]
    and chk2["c_extras_inside_base"] == 0 and chk2["c_extras_repeated_in_step"] == 0 and chk2["c_total_exposures"] == chk2["a64_total_exposures"] == 35200
    and json.loads(json.dumps(chk2)) == pre["assignment"]["checks"], chk2)
# ⑫ 평가 다시 실행의 근거 — 첫 실행은 위치 대상이 0장(REF 저장 행에 position 필드가 없는데 같이 검사함)이라 무효, 둘째 실행은 C 행을 가져와 재추론 0
ef = json.loads((d / "eval_failed_position" / "eval65.json").read_text(encoding="utf-8"))
grp("첫 실행(무효)은 위치 대상 0·판정 e2 거짓, 둘째 실행(정본)은 위치 대상 553", ef["position"]["n"] == 0 and ef["candidate"]["passed"] is False and ev["position"]["n"] == 553)
CFILES = ("val_cache_C.jsonl", "real_cache_C.jsonl", "neg_rows_C.json")
grp("둘째 실행은 재추론 0 — C 행 3종은 첫 실행의 채점 행(같은 C 체크포인트·같은 채점 함수)과 바이트 동일",
    ev["parity"]["real_scored_this_run"] == 0 and ev["parity"]["negatives_scored_this_run"] == 0
    and all(sha(E / f) == sha(d / "eval_failed_position" / f) == ev["parity"]["rows_origin"]["files"][f] for f in CFILES)
    and json.loads((d / "eval_failed_position" / "eval_prereg.json").read_text(encoding="utf-8"))["checkpoints"] == {C: ev["model"][C]})
grp("두 실행의 실촬·val280·음성 수치는 같다", all(ef["real"][a] == ev["real"][a] for a in ALL4) and ef["synthetic"][C]["val280"] == ev["synthetic"][C]["val280"]
    and ef["synthetic"][C]["negatives"] == ev["synthetic"][C]["negatives"])
# ⑪ 판 — 파일·sha·개수 ≤6
man = json.loads((E / "panels" / "manifest_public.json").read_text(encoding="utf-8"))["rows"]
grp("panels 파일·sha·개수 ≤6·이득 ≤3·손실 ≤3", all((E / "panels" / m["png"]).is_file() and sha(E / "panels" / m["png"]) == m["sha256"] for m in man)
    and len(man) == ev["panels"]["n"] <= 6 and sum(m["kind"] == "gain" for m in man) <= 3 and sum(m["kind"] == "loss" for m in man) <= 3, len(man), ev["panels"]["n"])
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
