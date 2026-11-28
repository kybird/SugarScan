"""70차 저장 행 독립 재집계 — eval_reader_codebn_70·train_reader_codebn_70 의 요약 코드를 부르지 않고 결과 JSON·행 파일·원 입력에서 다시 센다
(고정 규칙 classify_v2·box_iou·oracle 행만 공용으로 부른다).
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_70.py _diag/reader_codebn70_20261128/eval
불일치가 하나라도 있으면 종료 코드 1. 분모 — 실촬 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·val280 280·음성 288(종별 96)·봉인 코드 크롭 457."""
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
d = Path(sys.argv[1]).resolve()
R = Path(__file__).resolve().parent
D70 = R / "_diag" / "reader_codebn70_20261128"
D69 = R / "_diag" / "reader_codeblank69_20261127"
D68 = R / "_diag" / "reader_ratio68_20261127"
D65 = R / "_diag" / "on_dedup65_20261127"
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
tsha = lambda a: hashlib.sha256(np.ascontiguousarray(np.asarray(a, np.float32)).tobytes()).hexdigest()
r = J(d / "reader70.json")
rows = [json.loads(l) for l in (d / "rows_real70.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
val = J(d / "val_rows70.json")
neg = J(d / "neg_rows70.json")["neg_out"]
REF, L25, A, PREV, B = "r5k", "ls55", "r12", "cb69", "cb70"
ARMS = (REF, L25, A, PREV, B)
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | reader70 {theirs}"))


def judge(r_, arm):
    return cps.classify_v2(r_["detector_score"], r_["detector_fraction"], r_[arm]["text"], r_[arm]["conf"], dict(source=r_["source"], value=r_["gt"]))


def jval(x, arm):
    return cps.classify_v2(x["score"], x["fraction"], x[arm]["text"], x[arm]["conf"], dict(source="human", value=x["value"]))


def jneg(x, arm):
    return cps.classify_v2(x["score"], x["fraction"], x[arm]["text"], x[arm]["conf"], dict(source="synthetic_negative", value=None))


def missing_cls(raw, gt):
    raw = "" if raw is None else str(raw).strip()
    g = "" if gt is None else str(gt)
    if not raw or not g or raw == g:
        return None
    if len(raw) == len(g) - 1 and raw == g[1:]:
        return "first_missing"
    if len(raw) == len(g) - 1 and raw == g[:-1]:
        return "last_missing"
    return None


def code_value_of(seed):
    cr = random.Random(f"{seed}:code")
    return cr.randint(601, 999) if cr.random() < 0.7 else cr.randint(1, 9)


# ① 해시·관문
hb_ = r["hash_bindings"]
grp("결과 자 해시 = 현재 파일", hb_["script_sha256"] == sha(R / "eval_reader_codebn_70.py"))
grp("입력 해시 = 파일(69차 행·캐시·npz·세 체크포인트·학습·제어·prereg·봉인)", hb_["rows_real69"] == sha(D69 / "eval" / "rows_real69.jsonl")
    and hb_["protected_cache69"] == sha(D69 / "eval" / "protected_cache69.json") and hb_["protected_crops69_npz"] == sha(D69 / "eval" / "protected_crops69.npz")
    and hb_["r12_ckpt"] == sha(D68 / "train" / "ckpt" / "RDR_r12_5000.pt") and hb_["cb69_ckpt"] == sha(D69 / "train" / "ckpt" / "RDR_cb69_5000.pt")
    and hb_["cb70_ckpt"] == sha(D70 / "train" / "ckpt" / "RDR_cb70_5000.pt") and hb_["train70_json"] == sha(D70 / "train" / "train70.json")
    and hb_["control70_json"] == sha(D70 / "control" / "control70.json") and hb_["prereg70_json"] == sha(D70 / "prereg70.json")
    and hb_["code_seal69_json"] == sha(D69 / "seal" / "code_seal69.json") and hb_["code_crops69_npz"] == sha(D69 / "seal" / "code_crops69.npz")
    and hb_["rows_datumo_C"] == sha(D65 / "eval" / "rows_datumo_C.jsonl"))
grp("관문 전부 참", all(v is True for v in r["gate"].values()))
grp("검출기 재추론 0·재렌더 0", all(r["detector_re_runs"][k] == 0 for k in ("real", "protected_val", "protected_neg", "re_render")))
grp("실촬 행 2,745·id 중복 0", len(rows) == 2745 == len({x["id"] for x in rows}))
# ② 행의 비교 팔 텍스트·검출 값·crop 상태 = 69차 행
rows69 = {x["id"]: x for x in (json.loads(l) for l in (D69 / "eval" / "rows_real69.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
grp("행의 r5k·ls55·r12·cb69 텍스트·확신도 = 69차 행", all(r_[a_]["text"] == rows69[r_["id"]][a_]["text"] and r_[a_]["conf"] == rows69[r_["id"]][a_]["conf"] for r_ in rows for a_ in (REF, L25, A, PREV)))
grp("행의 검출 점수·면적·상자·crop 상태 = 69차 행", all(r_["detector_score"] == rows69[r_["id"]]["detector_score"] and r_["detector_fraction"] == rows69[r_["id"]]["detector_fraction"]
    and r_["pred_box_display"] == rows69[r_["id"]]["pred_box_display"] and r_["crop_status"] == rows69[r_["id"]]["crop_status"] for r_ in rows))
grp("crop 복원 계약(same 2,691·recovered 54·불일치 0)", r["crop_sha_failed_n"] == 0 and r["crop_contract"] == {"same": 2691, "recovered": 54}
    and r["crop_status_mismatch_vs_69"] == 0 and Counter(x["crop_status"] for x in rows) == Counter({"same": 2691, "recovered": 54}))
# ②-2 보호집합 캐시 재사용 — 크롭 npz 의 SHA 가 69차 캐시 crop_sha 와 같다(재집계가 직접 확인)
z = np.load(D69 / "eval" / "protected_crops69.npz")
pc69 = J(D69 / "eval" / "protected_cache69.json")
grp("val280 캐시 크롭 280 SHA = 캐시", z["val"].shape[0] == 280 and all(tsha(z["val"][k]) == pc69["val"][str(int(i))]["crop_sha"] for k, i in enumerate(z["val_i"])))
k_, neg_ok = 0, True
for kind in pc69["neg"]:
    for x in pc69["neg"][kind]:
        if x["crop_sha"] is not None:
            neg_ok = neg_ok and tsha(z["neg"][k_]) == x["crop_sha"]
            k_ += 1
grp("음성 캐시 크롭 287 SHA = 캐시(순서대로)", neg_ok and k_ == 287)
# ③ 실촬 집계 재적용
dt = [x for x in rows if x["corpus"] == "datumo" and x["positive"]]
dp = [x for x in rows if x["corpus"] == "dc238" and x["positive"]]
trp = [x for x in rows if x["corpus"] == "dc238" and not x["positive"]]
grp("분모 Datumo 양성 2,507·DC238 양성 207·함정 31", (len(dt), len(dp), len(trp)) == (2507, 207, 31))
for arm in ARMS:
    cnt = Counter(judge(x, arm)["outcome"] for x in dt)
    miss = Counter(x for x in (missing_cls(x[arm]["text"], x["gt"]) for x in dt) if x)
    to2 = sum(1 for x in dt if (x[arm]["text"] or "").strip().isdigit() and len((x[arm]["text"] or "").strip()) == 2 and len(str(x["gt"])) == 3)
    t = r["by_corpus"]["datumo"]["positive"][arm]
    grp(f"Datumo 양성 {arm} 재적용", (t["correct"], t["wrong"], t["unconfirmed"], t["first_missing"], t["last_missing"], t["blank"], t["to2_3digit"])
        == (cnt.get("correct", 0), cnt.get("wrong", 0), cnt.get("unconfirmed", 0), miss.get("first_missing", 0), miss.get("last_missing", 0),
            sum(1 for x in dt if not (x[arm]["text"] or "").strip()), to2))
for arm in ARMS:
    cnt = Counter(judge(x, arm)["outcome"] for x in dp)
    t = r["by_corpus"]["dc238"]["positive"][arm]
    grp(f"DC238 양성 {arm} 재적용", (t["correct"], t["wrong"]) == (cnt.get("correct", 0), cnt.get("wrong", 0)))
for arm in ARMS:
    t = r["by_corpus"]["dc238"]["trap"][arm]
    grp(f"DC238 함정 31 {arm}", (t["n"], t["unlabeled_confirmed"], t["stage_confirmed"]) ==
        (len(trp), sum(judge(x, arm)["outcome"] == "unlabeled_confirmed" for x in trp), sum(judge(x, arm)["stage"] == "confirmed" for x in trp)))
# ④ 검증 가능 위치 오인(553 라벨) 재계산
import eval_confuse_39 as e39
import verify_path_contract_32 as vpc
hb = {x["id"]: [float(v) for v in x["verify"]["band_box"]] for x in e39.jsonl(R / "_diag/oracle_split_20261124/rows_oracle.jsonl") if x.get("limit") and x.get("verify", {}).get("band_box")}
grp("553 라벨 집합 = oracle", len(hb) == 553)
for c in ("datumo", "dc238"):
    for arm in ARMS:
        w = [x for x in rows if x["corpus"] == c and x["id"] in hb and judge(x, arm)["outcome"] == "wrong"]
        t = r["by_corpus"][c]["wrong_confirmed_553_position"][arm]
        grp(f"위치 오인 {c} {arm}", (t["wrong_confirmed_553"], t["position_ok"], t["position_mislocated"]) ==
            (len(w), sum(float(vpc.box_iou([float(v) for v in x["pred_box_display"]], hb[x["id"]])) >= .5 for x in w),
             sum(float(vpc.box_iou([float(v) for v in x["pred_box_display"]], hb[x["id"]])) < .5 for x in w)))
# ⑤ val280·음성 재적용
grp("val280 280·음성 종별 96", len(val) == 280 and all(len(neg[k]) == 96 for k in neg))
for arm in ARMS:
    cnt = Counter(jval(x, arm)["outcome"] for x in val)
    t = r["val280"][arm]
    grp(f"val280 {arm} 재적용", (t["correct"], t["wrong"], t["unconfirmed"], t["blank"]) == (cnt.get("correct", 0), cnt.get("wrong", 0), cnt.get("unconfirmed", 0),
                                                                                           sum(1 for x in val if not (x[arm]["text"] or "").strip())))
gp = lambda x: bool(x["score"] >= cps.GATE_SCORE and x["fraction"] >= cps.GATE_AREA)
tx = lambda x, arm: (x[arm]["text"] or "").strip()
grp("코드 라벨 계산식 = 보호 code 행의 기록 라벨", all(x["code_label3"] == f"{code_value_of(x['seed']):03d}" for x in neg["code"]))
for arm in ARMS:
    for kind in neg:
        jj = [jneg(x, arm) for x in neg[kind]]
        gpr = [x for x in neg[kind] if gp(x)]
        t2 = r["negatives"][arm][kind]
        ok = (t2["n"], t2["gate_pass"], t2["confirmed"], t2["rejected"], t2["stage"], t2["blank_all"], t2["gate_pass_blank"], t2["gate_pass_stage"]) == (
            len(jj), len(gpr), sum(x["stage"] == "confirmed" for x in jj), sum(x["outcome"] == "rejected" for x in jj), dict(Counter(x["stage"] for x in jj)),
            sum(1 for x in neg[kind] if not tx(x, arm)), sum(1 for x in gpr if not tx(x, arm)),
            dict(Counter(jneg(x, arm)["stage"] for x in gpr)))
        ok = ok and t2["confirmed_seeds"] == [x["seed"] for x, y in zip(neg[kind], jj) if y["stage"] == "confirmed"]
        ok = ok and t2["gate_pass_value_gate"] == sum(jneg(x, arm)["stage"] == "value_gate" for x in gpr)
        if gpr:
            ok = ok and abs(t2["gate_pass_mean_conf"] - float(np.mean([x[arm]["conf"] for x in gpr]))) < 1e-5
        if kind == "code":
            ok = ok and t2["gate_pass_code_exact"] == sum(1 for x in gpr if tx(x, arm) == x["code_label3"]) and t2["all_code_exact"] == sum(1 for x in neg[kind] if tx(x, arm) == x["code_label3"])
        grp(f"음성 {kind} {arm} 재적용(관문 통과·확정·거절·계층·빈·값 관문·정독·확신도)", ok)
cf = lambda x, arm: jneg(x, arm)["stage"] == "confirmed"
for kind in neg:
    for nm_, x in (("B_vs_A", A), ("B_vs_prev", PREV)):
        p = r["negative_pairs"][kind][nm_]
        ok = p["recovered_confirmed"] == [y["seed"] for y in neg[kind] if cf(y, x) and not cf(y, B)] and p["new_confirmed"] == [y["seed"] for y in neg[kind] if cf(y, B) and not cf(y, x)]
        ok = ok and p["gate_pass_to_blank"] == [y["seed"] for y in neg[kind] if gp(y) and tx(y, x) and not tx(y, B)]
        if kind == "code":
            ok = ok and p["gate_pass_exact_lost"] == [y["seed"] for y in neg[kind] if gp(y) and tx(y, x) == y["code_label3"] and tx(y, B) != y["code_label3"]]
        grp(f"음성 짝 {kind} {nm_} seed", ok)
gen = r["candidate"]["generalization"]
gA, gB = r["negatives"][A]["code"], r["negatives"][B]["code"]
grp("일반화 플래그 재적용(보호 code 관문 통과 빈 판독·정독)", gen["blank_increased_B_vs_A"] == (gB["gate_pass_blank"] > gA["gate_pass_blank"])
    and gen["code_exact_decreased_B_vs_A"] == (gB["gate_pass_code_exact"] < gA["gate_pass_code_exact"])
    and gen["generalization_evidence_on_protected_code"] == (gB["gate_pass_blank"] > gA["gate_pass_blank"] and gB["gate_pass_code_exact"] < gA["gate_pass_code_exact"]))
# ⑤-2 음성 학습 457장 BN 진단: eval 모드 행 = 학습 기록의 봉인 요약·69차 진디과 같음
dg = r["sealed_train_negatives_bn_diag"]["rows"]
t70, dg69 = J(D70 / "train" / "train70.json"), J(D69 / "eval" / "diag_bn_mode69.json")["sealed"]
grp("봉인 457 BN eval 행 = 학습 기록(A·이전팔·B)", dg[f"{A}|eval_running_stat"]["confirmed"] == t70["sealed_diag"]["A_r12"]["confirmed"] and dg[f"{A}|eval_running_stat"]["blank"] == t70["sealed_diag"]["A_r12"]["blank"]
    and dg[f"{PREV}|eval_running_stat"]["confirmed"] == t70["sealed_diag"]["prev_cb69"]["confirmed"] and dg[f"{PREV}|eval_running_stat"]["blank"] == t70["sealed_diag"]["prev_cb69"]["blank"]
    and dg[f"{B}|eval_running_stat"]["confirmed"] == t70["sealed_diag"]["B_cb70"]["confirmed"] and dg[f"{B}|eval_running_stat"]["blank"] == t70["sealed_diag"]["B_cb70"]["blank"]
    and all(dg[k] == dg69[k] for k in dg69) and all(dg[k]["n"] == 457 for k in dg))
# ⑥ 진단 집합 재적용
tr66 = J(R / "_diag/transition66_20261127/transition66.json")
jrow = {x["id"]: x for x in rows}
for key, ids in (("new_wrong_66", [x["id"] for x in tr66["new_wrong"]["rows"]]), ("datumo_3digit", [x["id"] for x in rows if x["corpus"] == "datumo" and x["positive"] and len(str(x["gt"])) == 3]),
                 ("dc238_lost_66", [x["id"] for x in tr66["dc238_positive"]["lost_correct_rows"]])):
    rs = [jrow[i] for i in ids if i in jrow]
    for arm in ARMS:
        jj = [judge(x, arm) for x in rs]
        t = r["diagnostics"][key][arm]
        grp(f"진단 {key} {arm}", t["correct"] == sum(x["outcome"] == "correct" for x in jj) and t["wrong"] == sum(x["outcome"] == "wrong" for x in jj))
    grp(f"진단 {key} B_vs_A", r["diagnostics"][key]["B_vs_A"] == dict(
        correcting=sum(1 for x in rs if judge(x, A)["outcome"] != "correct" and judge(x, B)["outcome"] == "correct"),
        breaking=sum(1 for x in rs if judge(x, A)["outcome"] == "correct" and judge(x, B)["outcome"] != "correct")))
# ⑦ 짝 전이
for c, items, jf, keyf in (("datumo", dt, judge, lambda x: x["id"]), ("dc238", dp, judge, lambda x: x["id"]), ("val280", val, jval, lambda x: x["i"])):
    j = {keyf(x): {a_: jf(x, a_)["outcome"] for a_ in ARMS} for x in items}
    for kname, x, y in (("B_vs_A", A, B), ("B_vs_prev", PREV, B), ("B_vs_r5k", REF, B), ("B_vs_ls55", L25, B)):
        mine = dict(new_wrong=[i for i, o in j.items() if o[y] == "wrong" and o[x] != "wrong"], recovered_wrong=[i for i, o in j.items() if o[x] == "wrong" and o[y] != "wrong"],
                    gained_correct=[i for i, o in j.items() if o[y] == "correct" and o[x] != "correct"], lost_correct=[i for i, o in j.items() if o[x] == "correct" and o[y] != "correct"])
        grp(f"짝 전이 {c} {kname}", r["paired_ids"][c][kname] == mine and r["paired_counts"][c][kname] == {kk: len(vv) for kk, vv in mine.items()} and r["paired_counts"][c]["n"] == len(items))
# ⑧ 판정 재적용 + 기준선 대조
agg = r["by_corpus"]
tot = lambda arm: sum(v["confirmed"] for v in r["negatives"][arm].values())
cond = dict(c1_protected_code_confirmed_decreases=r["negatives"][B]["code"]["confirmed"] < r["negatives"][A]["code"]["confirmed"],
            c2_protected_negatives_confirmed_not_increases=tot(B) <= tot(A),
            c3_datumo_correct_not_decreases=agg["datumo"]["positive"][B]["correct"] >= agg["datumo"]["positive"][A]["correct"],
            c4_datumo_wrong_not_increases=agg["datumo"]["positive"][B]["wrong"] <= agg["datumo"]["positive"][A]["wrong"],
            c5_dc238_positive_correct_not_decreases=agg["dc238"]["positive"][B]["correct"] >= agg["dc238"]["positive"][A]["correct"],
            c6_dc238_positive_wrong_not_increases=agg["dc238"]["positive"][B]["wrong"] <= agg["dc238"]["positive"][A]["wrong"],
            c7_val280_correct_not_decreases=r["val280"][B]["correct"] >= r["val280"][A]["correct"])
grp("판정 7조건 재적용 == 기록", cond == r["candidate"]["conditions"] and r["candidate"]["passed"] == (all(cond.values()) and all(r["candidate"]["baseline_recount_ok"].values()) and all(r["candidate"]["prev_69_recount_ok"].values())))
r69 = J(D69 / "eval" / "reader69.json")
grp("A(r12)·이전팔(cb69) 숫자 = 69차 정본 기록", all(agg["datumo"]["positive"][a_]["correct"] == r69["by_corpus"]["datumo"]["positive"][a_]["correct"]
    and agg["datumo"]["positive"][a_]["wrong"] == r69["by_corpus"]["datumo"]["positive"][a_]["wrong"] and agg["dc238"]["positive"][a_]["correct"] == r69["by_corpus"]["dc238"]["positive"][a_]["correct"]
    and r["val280"][a_]["correct"] == r69["val280"][a_]["correct"] and r["negatives"][a_]["code"]["confirmed"] == r69["negatives"][a_]["code"]["confirmed"]
    and tot(a_) == sum(v["confirmed"] for v in r69["negatives"][a_].values()) for a_ in (REF, L25, A, PREV)))
# ⑨ 학습 기록 — 제어·본학습·봉인 재사용
ctl, pre, sj = J(D70 / "control" / "control70.json"), J(D70 / "prereg70.json"), J(D69 / "seal" / "code_seal69.json")
grp("제어 관문 통과·prefix 1,000 텐서 동치·전 체크포인트 동치·69차 양성 SHA·69차 음성 계획", all(v is True for v in ctl["gate"].values() if isinstance(v, bool))
    and all(v["w0_vs_68"] and v["w0_vs_plain"] and v["plain_vs_68"] for v in ctl["checkpoints"].values()) and ctl["neg_log"]["n"] == 1000
    and ctl["pos_sha"]["n"] == 5000 and ctl["pos_sha"]["w0_eq_plain"] is True and ctl["pos_sha"]["plain_eq_69_control"] is True and ctl["neg_plan"]["neg_sequence_equal_69"] is True)
tr68 = J(D68 / "train" / "reader_ratio68.json")
grp("본학습 5,000 update·음성 1,000·노출 = 68차 기록·관문", t70["training"]["updates"] == 5000 and t70["negatives"]["n"] == 1000
    and t70["training"]["exposures"] == tr68["training"]["exposures"] and t70["training"]["replaced"] == tr68["replacement"]["n"] == 0 and all(v is True for v in t70["gate"].values()))
ps_c, ps_t, ps69 = J(D70 / "control" / "pos_sha_control70.json")["pos_sha"], J(D70 / "train" / "pos_sha_train70.json")["pos_sha"], J(D69 / "control" / "pos_sha_control.json")["pos_sha"]
grp("양성 배치 입력 SHA 5,000 = 제어 = 69차 제어", len(ps_c) == len(ps_t) == len(ps69) == 5000 and ps_c == ps_t == ps69)
nl = J(D70 / "train" / "neg_log_train70.json")["neg_log"]
order = list(range(sj["counts"]["distinct"]))
random.Random(pre["constants"]["neg_seed"]).shuffle(order)
grp("음성 순서 = 결정적 셔플 순환(prereg70 = 69차 계획)·step 5·(j+1)", [q["seal"] for q in pre["neg_sequence"]] == [order[j % len(order)] for j in range(1000)]
    and [q["seal"] for q in nl] == [q["seal"] for q in pre["neg_sequence"]] == [q["seal"] for q in J(D69 / "prereg69.json")["neg_sequence"]] == t70["negatives"]["order"]
    and all(q["step"] == 5 * (j + 1) for j, q in enumerate(nl)))
zs = np.load(D69 / "seal" / "code_crops69.npz")
crops = np.ascontiguousarray(zs["crops"]).astype(np.float32)
mine_sha = [tsha(c) for c in crops]
pc_all = {v["crop_sha"] for v in pc69["val"].values() if v["crop_sha"]} | {x["crop_sha"] for kind in pc69["neg"] for x in pc69["neg"][kind] if x["crop_sha"]}
grp("봉인 재사용: 개수 457·SHA 재계산 = 기록·서로 다름·보호 캐시 크롭과 충돌 0", len(crops) == sj["counts"]["distinct"] == 457
    and mine_sha == [x["crop_sha"] for x in sj["sealed"]] == [str(s) for s in zs["crop_sha"]] and len(set(mine_sha)) == len(mine_sha) and not (set(mine_sha) & pc_all))
# ⑩ 판
if r["panels"]["n"]:
    man = J(d / "panels" / "manifest_public.json")["rows"]
    grp("판 파일·sha·≤6", all((d / "panels" / m["png"]).is_file() and sha(d / "panels" / m["png"]) == m["sha256"] for m in man) and len(man) == r["panels"]["n"] <= 6)
grp("smoke 아님", r["smoke"] is False)
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
