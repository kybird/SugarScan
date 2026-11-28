"""63차 저장 행 독립 재집계 — offpair_eval_63 의 요약·판정 코드를 부르지 않고 저장 행만으로 다시 센다.
사용(assets_dev/train): melotts python -B -u recount_63.py _diag/offpair63_20261127 _diag/zoom_43_eval_20261126
불일치 그룹이 하나라도 있으면 종료 코드 1. 분모 — 실촬 Datumo 2,507·DC238 238, 위치 553, 보호 val280, 음성 288(종별 96), train plan 슬롯 32,000."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

d, e43d = Path(sys.argv[1]), Path(sys.argv[2])
ev = json.loads((d / "eval" / "eval63.json").read_text(encoding="utf-8"))
ev43 = json.loads((e43d / "eval43.json").read_text(encoding="utf-8"))
pairs = json.loads((d / "pairs63.json").read_text(encoding="utf-8"))
pre = json.loads((d / "prereg63.json").read_text(encoding="utf-8"))
tr = json.loads((d / "train" / "train63.json").read_text(encoding="utf-8"))
lines = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
B = {c: lines(d / "eval" / f"rows_{c}_B.jsonl") for c in ("datumo", "dc238")}
A = {c: lines(e43d / f"rows_{c}_REF.jsonl") for c in ("datumo", "dc238")}
NEG = ("no_meter", "off_lcd", "code")
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | eval63 {theirs}"))


def real_counts(rows):
    pos = [r for r in rows if r["positive"]]
    return dict(n=len(rows), correct=sum(r["outcome"] == "correct" for r in pos), wrong=sum(r["outcome"] == "wrong" for r in pos),
                unconfirmed=sum(r["outcome"] == "unconfirmed" for r in pos), mixed_confirmed=sum((not r["positive"]) and r["stage"] == "confirmed" for r in rows))


# ①② 실촬 — B 저장 행·REF(43차 저장 행) 에서 다시
for arm, R in (("B", B), ("REF", A)):
    for c in ("datumo", "dc238"):
        mine, t = real_counts(R[c]), ev["real"][arm]["dc238" if c == "dc238" else "datumo"]
        theirs = dict(n=(2507 if c == "datumo" else 238), correct=(t["positives"]["correct"] if c == "dc238" else t["correct"]),
                      wrong=(t["positives"]["wrong"] if c == "dc238" else t["wrong"]), mixed_confirmed=(t["unlabeled"]["confirmed"] if c == "dc238" else None))
        grp(f"real {arm} {c}", all(mine[k] == theirs[k] for k in theirs if theirs[k] is not None), mine, theirs)
# ③ 위치 553 — B 행의 position 필드, REF 는 43차 저장 후보
pb = [r["position"] for c in B for r in B[c] if r.get("position") is not None]
pc = json.loads((e43d / "position_candidates.json").read_text(encoding="utf-8"))["rows"]["REF"]
pr = [pc[i]["cands"][0] for i in pc]
for arm, pp in (("B", pb), ("REF", pr)):
    mine = dict(n=len(pp), iou50=sum(p["iou"] >= .5 for p in pp), gated=sum(p["iou"] >= .5 and p["gate"] for p in pp))
    theirs = ev["position"]["table"][arm]["all"]
    grp(f"position {arm}", (mine["n"], mine["iou50"], mine["gated"]) == (ev["position"]["n"], theirs["top1:iou50"], theirs["top1:iou50:gated"]), mine, theirs)
# ④ val280 — B 캐시 행, REF 는 43차 저장 행
vc = [o["row"] for o in lines(d / "eval" / "val_cache.jsonl")]
refv = list(ev43["synthetic"]["REF"]["rows_val280"].values())
for arm, rr in (("B", vc), ("REF", refv)):
    # B 캐시 행에는 stage 가 있고, 43차 REF 행(rows_val280) 에는 gate_pass 만 있다 — 같은 뜻(관문 거절)을 각 필드로 센다
    mine = dict(n=len(rr), correct=sum(r["outcome"] == "correct" for r in rr), wrong=sum(r["outcome"] == "wrong" for r in rr),
                rejected=(sum(r["stage"] == "detector_gate" for r in rr) if arm == "B" else sum(not r["gate_pass"] for r in rr)),
                iou50=sum(r["iou"] >= .5 for r in rr), iou0=sum(r["iou"] == 0 for r in rr))
    t = ev["synthetic"][arm]["val280"]
    theirs = dict(n=280, correct=t["final_exact"], wrong=t["final_wrong"], rejected=t["final_gate_rejected"], iou50=t["iou_ge_05"], iou0=t.get("iou0"))
    keys = ["n", "correct", "wrong", "iou50", "rejected"] + (["iou0"] if theirs["iou0"] is not None else [])
    grp(f"val280 {arm}", all(mine[k] == theirs[k] for k in keys), {k: mine[k] for k in keys}, {k: theirs[k] for k in keys})
# ⑤ 음성 288 — B 저장 행, REF 는 43차 기록과 eval63 사본이 같은가
neg = json.loads((d / "eval" / "neg_rows.json").read_text(encoding="utf-8"))
gateB, gateR, confB, confR = {}, {}, 0, 0
for k in NEG:
    rr = neg[k]["rows"]
    gateB[k], confB = sum(r["stage"] != "detector_gate" for r in rr), confB + sum(r["stage"] == "confirmed" for r in rr)
    mine = dict(n=len(rr), gate_pass=gateB[k], confirmed=sum(r["stage"] == "confirmed" for r in rr))
    t = ev["synthetic"]["B"]["negatives"][k]
    grp(f"negatives B {k}", (mine["n"], mine["gate_pass"], mine["confirmed"]) == (t["n"], t["gate_pass"], len(t["confirmed"])), mine, t)
    t43, cp = ev43["synthetic"]["REF"]["negatives"][k], ev["synthetic"]["REF"]["negatives"][k]
    gateR[k], confR = t43["gate_pass"], confR + len(t43["confirmed"])
    grp(f"negatives REF {k} 사본 = 43차 기록", (cp["n"], cp["gate_pass"], len(cp["confirmed"])) == (t43["n"], t43["gate_pass"], len(t43["confirmed"])))
# ⑥ 짝 전이 B 대 REF — 저장 행에서 다시
bm = {r["id"]: r for c in B for r in B[c]}
am = {r["id"]: r for c in A for r in A[c]}
for cname, ids in (("datumo", [i for i in am if am[i]["corpus"] == "datumo" and i in bm]), ("dc238_positive", [i for i in am if am[i]["corpus"] == "dc238" and am[i]["positive"] and i in bm])):
    mine = dict(n=len(ids), n_recovered=sum(am[i]["outcome"] != "correct" and bm[i]["outcome"] == "correct" for i in ids),
                n_regressed=sum(am[i]["outcome"] == "correct" and bm[i]["outcome"] != "correct" for i in ids),
                n_new_wrong=sum(am[i]["outcome"] != "wrong" and bm[i]["outcome"] == "wrong" for i in ids),
                n_resolved_wrong=sum(am[i]["outcome"] == "wrong" and bm[i]["outcome"] != "wrong" for i in ids))
    t = ev["transitions"][f"{cname}:B_vs_REF"]
    theirs = {k: t[k] for k in mine}
    grp(f"transitions {cname}", mine == theirs, mine, theirs)
# ⑦ 판정 c1~c5 — ①~⑤ 에서 다시 센 값으로 봉인 규칙을 다시 적용
dB, dR, cB_, cR_ = real_counts(B["datumo"]), real_counts(A["datumo"]), real_counts(B["dc238"]), real_counts(A["dc238"])
c = dict(c1_position_top1_iou50_gated_increases=sum(p["iou"] >= .5 and p["gate"] for p in pb) > sum(p["iou"] >= .5 and p["gate"] for p in pr),
         c2_value_correct=(dB["correct"] > dR["correct"] and cB_["correct"] >= cR_["correct"]),
         c3_positive_wrong_not_increases=(dB["wrong"] <= dR["wrong"] and cB_["wrong"] <= cR_["wrong"]),
         c4_negatives_not_increases=(all(gateB[k] <= gateR[k] for k in NEG) and confB <= confR),
         c5_protected_correct_not_decreases=sum(r["outcome"] == "correct" for r in vc) >= sum(r["outcome"] == "correct" for r in refv))
grp("판정 c1~c5 (저장 행 재계산 == 저장 조건)", c == ev["candidate"]["conditions"], c, ev["candidate"]["conditions"])
grp("판정 passed == c1~c5 전부", ev["candidate"]["passed"] == all(ev["candidate"]["conditions"].values()))
# ⑧ 짝·봉인·학습 기록 — 행 재판정·파일 해시·슬롯 재현
from offpair_63 import eligible, select_slots
rows = pairs["rows"]
grp("pairs: ok == 현행 규칙 재판정(전 행)", all(r["ok"] == eligible(r["checks"])[0] for r in rows))
grp("pairs: 적격 수 = 요약 = 프레임 수 = 봉인 기록", sum(r["ok"] for r in rows) == pairs["summary"]["n_eligible"] == pairs["files"]["n_frames"] == pre["inputs"]["n_eligible_pairs"])
grp("pairs: 적격 행은 숫자 획 0·LCD 밖 구조 차이 0", all(r["checks"]["strokes_px"]["b"] == 0 and r["checks"]["outside_struct_px"] == 0 for r in rows if r["ok"]))
grp("pairs: 제외 사유 집계 = 요약", dict(Counter(w for r in rows for w in r["why"])) == pairs["summary"]["exclusion_reasons"])
grp("pairs: A 복원 동치 전부", all(r["checks"]["a_gray_sha_ok"] and r["checks"]["a_quad_ok"] and r["checks"]["a_glass_quad_ok"] and r["checks"]["a_frame_sha_ok"] for r in rows))
grp("off_frames.npz sha = pairs 기록 = 봉인 기록 = 학습 기록", sha(d / "off_frames.npz") == pairs["files"]["off_frames_sha256"] == pre["inputs"]["off_frames_sha256"] == tr["hash_bindings"]["off_frames_npz_sha256"])
grp("prereg63 sha = 학습 기록 = 평가 기록", sha(d / "prereg63.json") == tr["hash_bindings"]["prereg63_sha256"] == ev["hash_bindings"]["prereg63_sha256"])
import compare_scale_2k as cs
import diagnose_w_3seed as d3
import train_rank_ab as tra
pool_rows = json.loads((d.parent / "scale_pool_20261123" / "pool.json").read_text(encoding="utf-8"))["rows"]
tr_idx = [r["i"] for r in pool_rows if r["split"] == "train"]
plan = d3.make_plan_seeded(tr_idx, tra.DECIDED, tra.SEED)
ok_i = {r["i"] for r in rows if r["ok"]}
slots_elig = [(s, p, int(i)) for s, b in enumerate(plan, 1) for p, i in enumerate(b) if int(i) in ok_i]
again, n_t = select_slots(slots_elig, tra.DECIDED * cs.BATCH)
sealed = [(x["step"], x["pos"], x["i"]) for x in pre["slots"]["selected"]]
grp("봉인 슬롯 재현(해시 순서) = 봉인, 정확히 10%", again == sealed and len(sealed) == n_t == pre["slots"]["n_selected"] == int(0.10 * tra.DECIDED * cs.BATCH), (len(again), len(sealed), n_t))
grp("봉인 슬롯은 plan·적격 짝과 일치·중복 없음", all(plan[s - 1][p] == i and i in ok_i for s, p, i in sealed) and len({(s, p) for s, p, i in sealed}) == len(sealed))
grp("plan 해시 = 봉인 기록", hashlib.sha256(json.dumps(plan).encode()).hexdigest() == pre["inputs"]["plan_sha256"])
grp("B 4000 체크포인트 파일 sha = 학습 기록 = 평가가 쓴 모델", sha(d / "train" / "ckpt" / "SEL_offB_4000.pt") == tr["arms"]["B"]["checkpoint_sha256"]["4000"] == ev["model"]["B"])
grp("학습 관문·fixture·제어 동치 참", bool(tr["gate"]["passed"] and tr["gate"]["fixtures"]["passed"] and tr["gate"]["parity_control"]["tensors_identical_to_25th_B_250"]))
grp("양성 제외량 = 봉인 슬롯 수 = 평가 기록(3,200/32,000)", tr["arms"]["B"]["training"]["n_off_items_in_run"] == pre["slots"]["n_selected"] == ev["training"]["off_slots"] == 3200 and ev["training"]["total_slots"] == 32000)
# ⑨ 판 — 파일·sha·개수
man = json.loads((d / "eval" / "panels" / "manifest_public.json").read_text(encoding="utf-8"))["rows"]
grp("panels 파일·sha·개수 ≤6", all((d / "eval" / "panels" / m["png"]).is_file() and sha(d / "eval" / "panels" / m["png"]) == m["sha256"] for m in man)
    and len(man) == ev["panels"]["n"] <= 6, len(man), ev["panels"]["n"])
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
