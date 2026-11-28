"""62차 저장 행 독립 재집계 — lcd_eval_62 의 요약·판정 코드를 부르지 않고 저장 행만으로 다시 센다.
사용(assets_dev/train): melotts python -B -u recount_62.py _diag/noise62_20261127 _diag/zoom_43_eval_20261126
불일치 그룹이 하나라도 있으면 종료 코드 1. 분모 — 실촬 Datumo 2,507·DC238 238, 위치 553, 보호 val280, 음성 288(종별 96)."""
import hashlib
import json
import sys
from pathlib import Path

d, e43d = Path(sys.argv[1]), Path(sys.argv[2])
ev = json.loads((d / "eval" / "eval62.json").read_text(encoding="utf-8"))
ev43 = json.loads((e43d / "eval43.json").read_text(encoding="utf-8"))
nz = json.loads((d / "noise62.json").read_text(encoding="utf-8"))
tr = json.loads((d / "train" / "train62.json").read_text(encoding="utf-8"))
lines = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
B = {c: lines(d / "eval" / f"rows_{c}_B.jsonl") for c in ("datumo", "dc238")}
A = {c: lines(e43d / f"rows_{c}_REF.jsonl") for c in ("datumo", "dc238")}
NEG = ("no_meter", "off_lcd", "code")
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | eval62 {theirs}"))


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
# ⑤ 음성 288 — B 저장 행, REF 는 43차 기록과 eval62 사본이 같은가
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
# ⑧ 변형·학습 기록 — 행 재계산·파일 해시
rows = nz["rows"]
up = sum(r["rms_after"] > r["rms_before"] for r in rows)
grp("noise: 계약 통과 장면 수 = 전부", sum(bool(r["contract"]) for r in rows) == len(rows) == nz["summary"]["n"] and nz["summary"]["n_contract_fail"] == 0)
grp("noise: RMS 오른 장면 비율 = 행 재계산", abs(up / len(rows) - nz["summary"]["rms_up_frac"]) < 1e-12, up, nz["summary"]["rms_up_frac"])
grp("noise: 바깥 비트 동일 전부", all(r["outside_identical"] for r in rows))
grp("noise_frames.npz sha = noise62 기록 = train62 기록", sha(d / "noise_frames.npz") == nz["hash_bindings"]["noise_frames_npz_sha256"] == tr["hash_bindings"]["noise_frames_npz_sha256"])
grp("B 4000 체크포인트 파일 sha = train62 기록 = 평가가 쓴 모델", sha(d / "train" / "ckpt" / "SEL_noiseB_4000.pt") == tr["arms"]["B"]["checkpoint_sha256"]["4000"] == ev["model"]["B"])
grp("관문 기록(변형·학습·제어 동치) 참", nz["gate"]["passed"] is True and tr["gate"]["passed"] is True and tr["gate"]["parity_control"]["tensors_identical_to_25th_B_250"] is True)
# ⑨ 판 — 파일·sha·개수
man = json.loads((d / "eval" / "panels" / "manifest_public.json").read_text(encoding="utf-8"))["rows"]
grp("panels 파일·sha·개수 ≤6", all((d / "eval" / "panels" / m["png"]).is_file() and sha(d / "eval" / "panels" / m["png"]) == m["sha256"] for m in man)
    and len(man) == ev["panels"]["n"] <= 6, len(man), ev["panels"]["n"])
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
