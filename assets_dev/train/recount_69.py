"""69차 저장 행 독립 재집계 — eval_reader_codeblank_69·train_reader_codeblank_69·mine_code_neg_69 의 요약 코드를 부르지 않고
결과 JSON·행 파일·원 입력에서 다시 센다(고정 규칙 classify_v2·box_iou·oracle 행만 공용으로 부른다).
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_69.py _diag/reader_codeblank69_20261127/eval
불일치가 하나라도 있으면 종료 코드 1. 분모 — 실촬 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·val280 280·음성 288(종별 96)·봉인 크롭."""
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
D69 = R / "_diag" / "reader_codeblank69_20261127"
D68 = R / "_diag" / "reader_ratio68_20261127"
D65 = R / "_diag" / "on_dedup65_20261127"
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
r = J(d / "reader69.json")
rows = [json.loads(l) for l in (d / "rows_real69.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
val = J(d / "val_rows69.json")
neg = J(d / "neg_rows69.json")["neg_out"]
REF, L25, A, B = "r5k", "ls55", "r12", "cb69"
ARMS = (REF, L25, A, B)
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | reader69 {theirs}"))


def jreal(x, arm):
    return cps.classify_v2(x["detector_score"], x["detector_fraction"], x[arm]["text"], x[arm]["conf"], dict(source=x["source"], value=x["gt"]))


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


# ① 해시·관문
hb_ = r["hash_bindings"]
grp("결과 자 해시 = 현재 파일", hb_["script_sha256"] == sha(R / "eval_reader_codeblank_69.py"))
grp("입력 해시 = 파일(68차 행·두 체크포인트·학습·제어·prereg·봉인)", hb_["rows_real68"] == sha(D68 / "eval" / "rows_real68.jsonl")
    and hb_["r12_ckpt"] == sha(D68 / "train" / "ckpt" / "RDR_r12_5000.pt") and hb_["cb69_ckpt"] == sha(D69 / "train" / "ckpt" / "RDR_cb69_5000.pt")
    and hb_["train69_json"] == sha(D69 / "train" / "train69.json") and hb_["control69_json"] == sha(D69 / "control" / "control69.json")
    and hb_["prereg69_json"] == sha(D69 / "prereg69.json") and hb_["code_seal69_json"] == sha(D69 / "seal" / "code_seal69.json")
    and hb_["code_crops69_npz"] == sha(D69 / "seal" / "code_crops69.npz") and hb_["rows_datumo_C"] == sha(D65 / "eval" / "rows_datumo_C.jsonl"))
grp("관문 전부 참", all(v is True for v in r["gate"].values()))
grp("실촬 행 2,745·id 중복 0", len(rows) == 2745 == len({x["id"] for x in rows}))
# ② 행의 비교 팔 텍스트·검출 값·crop 상태 = 68차 행
rows68 = {x["id"]: x for x in (json.loads(l) for l in (D68 / "eval" / "rows_real68.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
grp("행의 r5k·ls55·r12 텍스트·확신도 = 68차 행", all(r_[a_]["text"] == rows68[r_["id"]][a_]["text"] and r_[a_]["conf"] == rows68[r_["id"]][a_]["conf"] for r_ in rows for a_ in (REF, L25, A)))
grp("행의 검출 점수·면적·상자·crop 상태 = 68차 행", all(r_["detector_score"] == rows68[r_["id"]]["detector_score"] and r_["detector_fraction"] == rows68[r_["id"]]["detector_fraction"]
    and r_["pred_box_display"] == rows68[r_["id"]]["pred_box_display"] and r_["crop_status"] == rows68[r_["id"]]["crop_status"] for r_ in rows))
grp("crop 복원 계약 = 68차(same 2,691·recovered 54·불일치 0)", r["crop_sha_failed_n"] == 0 and r["crop_contract"] == {"same": 2691, "recovered": 54}
    and r["crop_status_mismatch_vs_68"] == 0 and Counter(x["crop_status"] for x in rows) == Counter({"same": 2691, "recovered": 54}))
# ③ 실촬 집계 재적용
dt = [x for x in rows if x["corpus"] == "datumo" and x["positive"]]
dp = [x for x in rows if x["corpus"] == "dc238" and x["positive"]]
trp = [x for x in rows if x["corpus"] == "dc238" and not x["positive"]]
grp("분모 Datumo 양성 2,507·DC238 양성 207·함정 31", (len(dt), len(dp), len(trp)) == (2507, 207, 31))
for arm in ARMS:
    cnt = Counter(jreal(x, arm)["outcome"] for x in dt)
    miss = Counter(x for x in (missing_cls(x[arm]["text"], x["gt"]) for x in dt) if x)
    t = r["by_corpus"]["datumo"]["positive"][arm]
    grp(f"Datumo 양성 {arm} 재적용", (t["correct"], t["wrong"], t["unconfirmed"], t["first_missing"], t["last_missing"], t["blank"])
        == (cnt.get("correct", 0), cnt.get("wrong", 0), cnt.get("unconfirmed", 0), miss.get("first_missing", 0), miss.get("last_missing", 0), sum(1 for x in dt if not (x[arm]["text"] or "").strip())))
for arm in ARMS:
    cnt = Counter(jreal(x, arm)["outcome"] for x in dp)
    t = r["by_corpus"]["dc238"]["positive"][arm]
    grp(f"DC238 양성 {arm} 재적용", (t["correct"], t["wrong"]) == (cnt.get("correct", 0), cnt.get("wrong", 0)))
for arm in ARMS:
    t = r["by_corpus"]["dc238"]["trap"][arm]
    grp(f"DC238 함정 31 {arm}", (t["n"], t["unlabeled_confirmed"], t["stage_confirmed"]) ==
        (len(trp), sum(jreal(x, arm)["outcome"] == "unlabeled_confirmed" for x in trp), sum(jreal(x, arm)["stage"] == "confirmed" for x in trp)))
# ④ 검증 가능 위치 오인(553 라벨) 재계산
import eval_confuse_39 as e39
import verify_path_contract_32 as vpc
hb = {x["id"]: [float(v) for v in x["verify"]["band_box"]] for x in e39.jsonl(R / "_diag/oracle_split_20261124/rows_oracle.jsonl") if x.get("limit") and x.get("verify", {}).get("band_box")}
grp("553 라벨 집합 = oracle", len(hb) == 553)
for c in ("datumo", "dc238"):
    for arm in ARMS:
        w = [x for x in rows if x["corpus"] == c and x["id"] in hb and jreal(x, arm)["outcome"] == "wrong"]
        t = r["by_corpus"][c]["wrong_confirmed_553_position"][arm]
        grp(f"위치 오인 {c} {arm}", (t["wrong_confirmed_553"], t["position_ok"], t["position_mislocated"]) ==
            (len(w), sum(float(vpc.box_iou([float(v) for v in x["pred_box_display"]], hb[x["id"]])) >= .5 for x in w),
             sum(float(vpc.box_iou([float(v) for v in x["pred_box_display"]], hb[x["id"]])) < .5 for x in w)))
# ⑤ val280·음성 재적용
grp("val280 280·음성 종별 96", len(val) == 280 and all(len(neg[k]) == 96 for k in neg))
for arm in ARMS:
    cnt = Counter(jval(x, arm)["outcome"] for x in val)
    miss = Counter(x for x in (missing_cls(x[arm]["text"], x["value"]) for x in val) if x)
    t = r["val280"][arm]
    grp(f"val280 {arm} 재적용", (t["correct"], t["wrong"], t["unconfirmed"], t["first_missing"], t["last_missing"]) ==
        (cnt.get("correct", 0), cnt.get("wrong", 0), cnt.get("unconfirmed", 0), miss.get("first_missing", 0), miss.get("last_missing", 0)))
for arm in ARMS:
    for kind in neg:
        jj = [jneg(x, arm) for x in neg[kind]]
        t2 = r["negatives"][arm][kind]
        gpr = [x for x in neg[kind] if x["score"] >= cps.GATE_SCORE and x["fraction"] >= cps.GATE_AREA]
        grp(f"음성 {kind} {arm} 재적용(관문 통과·확정·계층·확정 seed)", (t2["n"], t2["gate_pass"], t2["confirmed"], t2["stage"]) ==
            (len(jj), len(gpr), sum(x["stage"] == "confirmed" for x in jj), dict(Counter(x["stage"] for x in jj)))
            and t2["confirmed_seeds"] == [x["seed"] for x, y in zip(neg[kind], jj) if y["stage"] == "confirmed"])
cf = lambda x, arm: jneg(x, arm)["stage"] == "confirmed"
for kind in neg:
    p = r["negative_pairs"][kind]["B_vs_A"]
    grp(f"음성 짝 {kind} B_vs_A seed", p["recovered_confirmed"] == [x["seed"] for x in neg[kind] if cf(x, A) and not cf(x, B)]
        and p["new_confirmed"] == [x["seed"] for x in neg[kind] if cf(x, B) and not cf(x, A)])
sr = J(D69 / "train" / "sealed_rows69.json")
t69 = J(D69 / "train" / "train69.json")
for arm, key in (("A", "A_r12"), ("B", "B_cb69")):
    t = r["sealed_train_negatives"][key]
    mine = (len(sr[arm]), sum(x["stage"] == "confirmed" for x in sr[arm]), sum(1 for x in sr[arm] if not x["text"].strip()), dict(Counter(x["stage"] for x in sr[arm])))
    grp(f"봉인(학습 음성) {arm} 요약 = 저장 행(필드별: n·확정·빈·계층·확신도 평균)", (t["n"], t["confirmed"], t["blank"], t["stage"]) == mine
        and (t69["sealed_diag"][key]["n"], t69["sealed_diag"][key]["confirmed"], t69["sealed_diag"][key]["blank"], t69["sealed_diag"][key]["stage"]) == mine
        and t["mean_conf"] == t69["sealed_diag"][key]["mean_conf"])
# ⑥ 캐시·검출기 재실행 기록
pc69, pc68 = J(d / "protected_cache69.json"), J(D68 / "eval" / "protected_cache68.json")
grp("보호집합 캐시 val 280·음성 288", len(pc69["val"]) == 280 and sum(len(v) for v in pc69["neg"].values()) == 288)
grp("음성 288 크롭 SHA = 68차 캐시(같은 리더 입력)", all(a["seed"] == b["seed"] and a["crop_sha"] == b["crop_sha"] and abs(a["score"] - b["score"]) <= 1e-9
    and abs(a["fraction"] - b["fraction"]) <= 1e-9 for kind in pc69["neg"] for a, b in zip(pc69["neg"][kind], pc68["neg"][kind])))
grp("val280 크롭 SHA = 68차 캐시", all(pc69["val"][k]["crop_sha"] == pc68["val"][k]["crop_sha"] and pc69["val"][k]["box"] == pc68["val"][k]["box"] for k in pc68["val"]))
grp("detector_re_runs 기록 = 실제(실촬 0·val 0·음성 288)", r["detector_re_runs"]["real"] == 0 and r["detector_re_runs"]["protected_val"] == 0 and r["detector_re_runs"]["protected_neg"] == 288)
# ⑦ 진단 집합 재적용
tr66 = J(R / "_diag/transition66_20261127/transition66.json")
jrow = {x["id"]: x for x in rows}
for key, ids in (("new_wrong_66", [x["id"] for x in tr66["new_wrong"]["rows"]]), ("datumo_3digit", [x["id"] for x in rows if x["corpus"] == "datumo" and x["positive"] and len(str(x["gt"])) == 3]),
                 ("dc238_lost_66", [x["id"] for x in tr66["dc238_positive"]["lost_correct_rows"]])):
    rs = [jrow[i] for i in ids if i in jrow]
    for arm in ARMS:
        jj = [jreal(x, arm) for x in rs]
        t = r["diagnostics"][key][arm]
        grp(f"진단 {key} {arm}", t["correct"] == sum(x["outcome"] == "correct" for x in jj) and t["wrong"] == sum(x["outcome"] == "wrong" for x in jj))
    grp(f"진단 {key} B_vs_A", r["diagnostics"][key]["B_vs_A"] == dict(
        correcting=sum(1 for x in rs if jreal(x, A)["outcome"] != "correct" and jreal(x, B)["outcome"] == "correct"),
        breaking=sum(1 for x in rs if jreal(x, A)["outcome"] == "correct" and jreal(x, B)["outcome"] != "correct")))
# ⑧ 짝 전이
for c, items, jf, keyf in (("datumo", dt, jreal, lambda x: x["id"]), ("dc238", dp, jreal, lambda x: x["id"]), ("val280", val, jval, lambda x: x["i"])):
    j = {keyf(x): {a_: jf(x, a_)["outcome"] for a_ in ARMS} for x in items}
    for kname, x, y in (("B_vs_A", A, B), ("B_vs_r5k", REF, B), ("B_vs_ls55", L25, B)):
        mine = dict(new_wrong=[i for i, o in j.items() if o[y] == "wrong" and o[x] != "wrong"], recovered_wrong=[i for i, o in j.items() if o[x] == "wrong" and o[y] != "wrong"],
                    gained_correct=[i for i, o in j.items() if o[y] == "correct" and o[x] != "correct"], lost_correct=[i for i, o in j.items() if o[x] == "correct" and o[y] != "correct"])
        grp(f"짝 전이 {c} {kname}", r["paired_ids"][c][kname] == mine and r["paired_counts"][c][kname] == {kk: len(vv) for kk, vv in mine.items()} and r["paired_counts"][c]["n"] == len(items))
# ⑨ 판정 재적용 + 68차 기준선 대조
agg = r["by_corpus"]
tot = lambda arm: sum(v["confirmed"] for v in r["negatives"][arm].values())
cond = dict(c1_protected_code_confirmed_decreases=r["negatives"][B]["code"]["confirmed"] < r["negatives"][A]["code"]["confirmed"],
            c2_protected_negatives_confirmed_not_increases=tot(B) <= tot(A),
            c3_datumo_correct_not_decreases=agg["datumo"]["positive"][B]["correct"] >= agg["datumo"]["positive"][A]["correct"],
            c4_datumo_wrong_not_increases=agg["datumo"]["positive"][B]["wrong"] <= agg["datumo"]["positive"][A]["wrong"],
            c5_dc238_positive_correct_not_decreases=agg["dc238"]["positive"][B]["correct"] >= agg["dc238"]["positive"][A]["correct"],
            c6_dc238_positive_wrong_not_increases=agg["dc238"]["positive"][B]["wrong"] <= agg["dc238"]["positive"][A]["wrong"],
            c7_val280_correct_not_decreases=r["val280"][B]["correct"] >= r["val280"][A]["correct"])
grp("판정 7조건 재적용 == 기록", cond == r["candidate"]["conditions"] and r["candidate"]["passed"] == all(cond.values()) and all(r["candidate"]["baseline_recount_ok"].values()))
r68 = J(D68 / "eval" / "reader68.json")
grp("A(r12) 숫자 = 68차 정본 기록(재집계 기준선)", agg["datumo"]["positive"][A]["correct"] == r68["by_corpus"]["datumo"]["positive"]["r12"]["correct"]
    and agg["datumo"]["positive"][A]["wrong"] == r68["by_corpus"]["datumo"]["positive"]["r12"]["wrong"]
    and agg["dc238"]["positive"][A]["correct"] == r68["by_corpus"]["dc238"]["positive"]["r12"]["correct"]
    and r["val280"][A]["correct"] == r68["val280"]["r12"]["correct"] and r["negatives"][A]["code"]["confirmed"] == r68["negatives"]["r12"]["code"]["confirmed"]
    and tot(A) == sum(v["confirmed"] for v in r68["negatives"]["r12"].values()))
grp("비교선 r5k·ls55 숫자 = 68차 정본 기록", all(r["val280"][a_]["correct"] == r68["val280"][a_]["correct"]
    and r["negatives"][a_]["code"]["confirmed"] == r68["negatives"][a_]["code"]["confirmed"] and tot(a_) == sum(v["confirmed"] for v in r68["negatives"][a_].values())
    and agg["datumo"]["positive"][a_]["correct"] == r68["by_corpus"]["datumo"]["positive"][a_]["correct"] for a_ in (REF, L25)))
# ⑩ 학습 기록 — 제어·본학습·봉인
ctl, pre, sj = J(D69 / "control" / "control69.json"), J(D69 / "prereg69.json"), J(D69 / "seal" / "code_seal69.json")
grp("제어 관문 통과·prefix 1,000 텐서 동치·전 체크포인트 동치", all(v is True for v in ctl["gate"].items() if isinstance(v, bool))
    and all(v["w0_vs_68"] and v["w0_vs_plain"] and v["plain_vs_68"] for v in ctl["checkpoints"].values()) and ctl["window_means"]["w0_eq_68"] is True
    and ctl["neg_log"]["n"] == 1000 and ctl["pos_sha"]["n"] == 5000 and ctl["pos_sha"]["w0_eq_plain"] is True)
tr68 = J(D68 / "train" / "reader_ratio68.json")
grp("본학습 5,000 update·음성 1,000·노출 = 68차 기록", t69["training"]["updates"] == 5000 and t69["negatives"]["n"] == 1000
    and t69["training"]["exposures"] == tr68["training"]["exposures"] and t69["training"]["replaced"] == tr68["replacement"]["n"] == 0
    and all(v is True for v in t69["gate"].values()))
ps_c, ps_t = J(D69 / "control" / "pos_sha_control.json")["pos_sha"], J(D69 / "train" / "pos_sha_train.json")["pos_sha"]
grp("양성 배치 입력 SHA 5,000 = 제어와 같음", len(ps_c) == len(ps_t) == 5000 and ps_c == ps_t)
nl = J(D69 / "train" / "neg_log_train.json")["neg_log"]
order = list(range(sj["counts"]["distinct"]))
random.Random(pre["constants"]["neg_seed"]).shuffle(order)
grp("음성 순서 = 결정적 셔플 순환(prereg)·step 5·(j+1)", [q["seal"] for q in pre["neg_sequence"]] == [order[j % len(order)] for j in range(1000)]
    and [q["seal"] for q in nl] == [q["seal"] for q in pre["neg_sequence"]] == t69["negatives"]["order"] and all(q["step"] == 5 * (j + 1) for j, q in enumerate(nl)))
z = np.load(D69 / "seal" / "code_crops69.npz")
crops = np.ascontiguousarray(z["crops"]).astype(np.float32)
mine_sha = [hashlib.sha256(np.ascontiguousarray(c).tobytes()).hexdigest() for c in crops]
pc_all = {v["crop_sha"] for v in pc68["val"].values() if v["crop_sha"]} | {x["crop_sha"] for kind in pc68["neg"] for x in pc68["neg"][kind] if x["crop_sha"]}
grp("봉인 크롭: 개수 ≥128·SHA 재계산 = 기록·서로 다름·보호 캐시 크롭과 충돌 0", len(crops) == sj["counts"]["distinct"] >= 128
    and mine_sha == [x["crop_sha"] for x in sj["sealed"]] == [str(s) for s in z["crop_sha"]] and len(set(mine_sha)) == len(mine_sha)
    and not (set(mine_sha) & pc_all) and all(v == 0 for v in sj["collisions"].values()))
# ⑩-2 BN 모드 진단(학습 없음) — eval 모드 행은 봉인 저장 행 요약과 같아야 한다
bn = J(d / "diag_bn_mode69.json")
grp("BN 모드 진단: eval 모드(running stat) 행 = 봉인 저장 행 요약(A·B)", bn["sealed"]["r12|eval_running_stat"]["confirmed"] == sum(x["stage"] == "confirmed" for x in sr["A"])
    and bn["sealed"]["r12|eval_running_stat"]["blank"] == sum(1 for x in sr["A"] if not x["text"].strip())
    and bn["sealed"]["cb69|eval_running_stat"]["confirmed"] == sum(x["stage"] == "confirmed" for x in sr["B"])
    and bn["sealed"]["cb69|eval_running_stat"]["blank"] == sum(1 for x in sr["B"] if not x["text"].strip())
    and all(bn["sealed"][k]["n"] == 457 for k in bn["sealed"]) and bn["hash_bindings"]["script_sha256"] == sha(R / "diag_bn_mode_69.py"))
# ⑪ 판
if r["panels"]["n"]:
    man = J(d / "panels" / "manifest_public.json")["rows"]
    grp("판 파일·sha·≤6", all((d / "panels" / m["png"]).is_file() and sha(d / "panels" / m["png"]) == m["sha256"] for m in man) and len(man) == r["panels"]["n"] <= 6)
grp("smoke 아님", r["smoke"] is False)
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
