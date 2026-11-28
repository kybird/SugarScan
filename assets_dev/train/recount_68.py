"""68차 저장 행 독립 재집계 — eval_reader_ratio_68 의 요약 코드를 부르지 않고 결과 JSON·행 파일·원 입력에서 다시 센다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_68.py _diag/reader_ratio68_20261127/eval
불일치가 하나라도 있으면 종료 코드 1. 분모 — 실촬 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·val280 280·음성 288(종별 96)."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
d = Path(sys.argv[1])
R = Path(__file__).resolve().parent
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
r = J(d / "reader68.json")
rows = [json.loads(l) for l in (d / "rows_real68.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
val = J(d / "val_rows68.json")
neg = J(d / "neg_rows68.json")["neg_out"]
A, B, C = "r5k", "ls55", "r12"
ARMS = (A, B, C)
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | reader68 {theirs}"))


def judge(r_, arm):
    return cps.classify_v2(r_["detector_score"], r_["detector_fraction"], r_[arm]["text"], r_[arm]["conf"], dict(source=r_["source"], value=r_["gt"]))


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
grp("결과 자 해시 = 현재 파일", hb_["script_sha256"] == sha(R / "eval_reader_ratio_68.py"))
grp("입력 해시 = 파일", hb_["rows_real67"] == sha(R / "_diag/reader_on_c67_20261127/rows_real67.jsonl")
    and hb_["r12_ckpt"] == sha(R / "_diag/reader_ratio68_20261127/train/ckpt/RDR_r12_5000.pt")
    and hb_["train68_json"] == sha(R / "_diag/reader_ratio68_20261127/train/reader_ratio68.json")
    and hb_["rows_datumo_C"] == sha(R / "_diag/on_dedup65_20261127/eval/rows_datumo_C.jsonl")
    and hb_["val_cache_C"] == sha(R / "_diag/on_dedup65_20261127/eval/val_cache_C.jsonl")
    and hb_["neg_rows_C"] == sha(R / "_diag/on_dedup65_20261127/eval/neg_rows_C.json"))
grp("관문 전부 참", all(v is True for v in r["gate"].values()))
grp("실촬 행 2,745·id 중복 0", len(rows) == 2745 == len({x["id"] for x in rows}))
# ② 행의 A·B 텍스트 = 67차 행
rows67 = {x["id"]: x for x in (json.loads(l) for l in (R / "_diag/reader_on_c67_20261127/rows_real67.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
grp("행의 A·B 텍스트·확신도 = 67차 행", all(r[A] == rows67[r["id"]]["A"] and r[B] == rows67[r["id"]]["B"] for r in rows))
grp("행의 검출 점수·면적·상자·crop 상태 = 67차 행", all(abs(r["detector_score"] - rows67[r["id"]]["detector_score"]) < 1e-12
    and abs(r["detector_fraction"] - rows67[r["id"]]["detector_fraction"]) < 1e-12 and r["pred_box_display"] == rows67[r["id"]]["pred_box_display"]
    and r["crop_status"] == rows67[r["id"]]["crop_status"] for r in rows))
# ③ 실촬 집계 재적용
dt = [x for x in rows if x["corpus"] == "datumo" and x["positive"]]
for arm in ARMS:
    cnt = Counter(judge(x, arm)["outcome"] for x in dt)
    miss = Counter(x for x in (missing_cls(x[arm]["text"], x["gt"]) for x in dt) if x)
    t = r["by_corpus"]["datumo"]["positive"][arm]
    grp(f"Datumo 양성 {arm} 재적용", (t["correct"], t["wrong"], t["unconfirmed"], t["first_missing"], t["last_missing"], t["blank"])
        == (cnt.get("correct", 0), cnt.get("wrong", 0), cnt.get("unconfirmed", 0), miss.get("first_missing", 0), miss.get("last_missing", 0), sum(1 for x in dt if not (x[arm]["text"] or "").strip())))
dp = [x for x in rows if x["corpus"] == "dc238" and x["positive"]]
for arm in ARMS:
    cnt = Counter(judge(x, arm)["outcome"] for x in dp)
    t = r["by_corpus"]["dc238"]["positive"][arm]
    grp(f"DC238 양성 {arm} 재적용", (t["correct"], t["wrong"]) == (cnt.get("correct", 0), cnt.get("wrong", 0)))
trp = [x for x in rows if x["corpus"] == "dc238" and not x["positive"]]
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
    if arm == A:
        c_ = sum(1 for x in val if x[A]["outcome"] == "correct")
        w_ = sum(1 for x in val if x[A]["outcome"] == "wrong")
        fm_ = sum(1 for x in val if missing_cls(x[A]["text"], x["value"]) == "first_missing")
    else:
        jj = [cps.classify_v2(x["score"], x["fraction"], x[arm]["text"], x[arm]["conf"], dict(source="human", value=x["value"])) for x in val]
        c_ = sum(x["outcome"] == "correct" for x in jj)
        w_ = sum(x["outcome"] == "wrong" for x in jj)
        fm_ = sum(1 for x, x2 in zip(val, jj) if missing_cls(x[arm]["text"], x["value"]) == "first_missing")
    t = r["val280"][arm]
    grp(f"val280 {arm} 재적용", (t["correct"], t["wrong"], t["first_missing"]) == (c_, w_, fm_))
    for kind in neg:
        if arm == A:
            t2 = r["negatives"][arm][kind]
            grp(f"음성 {kind} {arm} 재적용", (t2["gate_pass"], t2["confirmed"]) ==
                (sum(1 for x in neg[kind] if x[A]["stage"] != "detector_gate"), sum(1 for x in neg[kind] if x[A]["stage"] == "confirmed")))
        else:
            jj = [cps.classify_v2(x["score"], x["fraction"], x[arm]["text"], x[arm]["conf"], dict(source="synthetic_negative", value=None)) for x in neg[kind]]
            t2 = r["negatives"][arm][kind]
            grp(f"음성 {kind} {arm} 재적용", (t2["gate_pass"], t2["confirmed"]) ==
                (sum(x["stage"] != "detector_gate" for x in jj), sum(x["stage"] == "confirmed" for x in jj)))
# ⑥ 재현 계약 mismatch 0 + 캐시
grp("재현 계약 mismatch 0(실촬·val·음성)", r["crop_sha_failed_n"] == 0 and r["crop_contract"] == {"same": 2691, "recovered": 54}
    and len(r["candidate"]["excluded"]["val_repro_mismatch"] if False else [1]) == 1 and all(v == 0 for v in r["candidate"]["excluded"]["neg_repro_mismatch"].values())
    and r["candidate"]["excluded"]["val_repro_mismatch"] == 0)
pc = J(d / "protected_cache68.json")
grp("보호집합 캐시 존재·분모 568", len(pc["val"]) == 280 and sum(len(v) for v in pc["neg"].values()) == 288)
grp("detector_re_runs 기록 = 실제(실촬 0·보호 568)", r["detector_re_runs"]["real"] == 0 and r["detector_re_runs"]["protected_val"] == 280 and r["detector_re_runs"]["protected_neg"] == 288)
# ⑦ 진단 집합 재적용
tr66 = J(R / "_diag/transition66_20261127/transition66.json")
jrow = {x["id"]: x for x in rows}
for key, ids in (("new_wrong_66", [x["id"] for x in tr66["new_wrong"]["rows"]]), ("dc238_lost_66", [x["id"] for x in tr66["dc238_positive"]["lost_correct_rows"]])):
    rs = [jrow[i] for i in ids if i in jrow]
    for arm in ARMS:
        jj = [judge(x, arm) for x in rs]
        t = r["diagnostics"][key][arm]
        grp(f"진단 {key} {arm}", (t["correct"], t["wrong"], t["first_missing"]) ==
            (sum(x["outcome"] == "correct" for x in jj), sum(x["outcome"] == "wrong" for x in jj),
             sum(1 for x, y in zip(rs, jj) if missing_cls(x[arm]["text"], x["gt"]) == "first_missing")))
# ⑧ 판정 재적용
agg = r["by_corpus"]
cond = dict(e1_datumo_correct_increases=agg["datumo"]["positive"][C]["correct"] > agg["datumo"]["positive"][A]["correct"],
            e2_datumo_wrong_decreases=agg["datumo"]["positive"][C]["wrong"] < agg["datumo"]["positive"][A]["wrong"],
            e3_dc238_positive_correct_not_decreases=agg["dc238"]["positive"][C]["correct"] >= agg["dc238"]["positive"][A]["correct"],
            e4_dc238_positive_wrong_not_increases=agg["dc238"]["positive"][C]["wrong"] <= agg["dc238"]["positive"][A]["wrong"],
            e5_val280_correct_not_decreases=r["val280"][C]["correct"] >= r["val280"][A]["correct"],
            e6_negatives_confirmed_not_increases=sum(v["confirmed"] for v in r["negatives"][C].values()) <= sum(v["confirmed"] for v in r["negatives"][A].values()))
grp("판정 6조건 재적용 == 기록", cond == r["candidate"]["conditions"] and r["candidate"]["passed"] == all(cond.values()))
# ⑨ 판
man = J(d / "panels" / "manifest_public.json")["rows"]
grp("판 파일·sha·≤6", all((d / "panels" / m["png"]).is_file() and sha(d / "panels" / m["png"]) == m["sha256"] for m in man) and len(man) == r["panels"]["n"] <= 6)
grp("smoke 아님·초과 없음", r["smoke"] is False)
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
