"""67차 저장 행 독립 재집계 — reader_on_c67 의 요약 코드를 부르지 않고 결과 JSON(reader67.json)·원 입력(C 저장 행·55차 기록)에서 다시 센다.
B 판정은 classify_v2(저장 검출 점수·면적, B 텍스트·확신도)를 다시 적용한다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_67.py _diag/reader_on_c67_20261127
불일치 그룹이 하나라도 있으면 종료 코드 1. 분모 — 실촬 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·val280·음성 288(종별 96)."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
d = Path(sys.argv[1])
R = Path(__file__).resolve().parent.parent.parent
sys.stdout.reconfigure(encoding="utf-8")
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
res = J(d / "reader67.json")
C65 = R / "assets_dev" / "train" / "_diag" / "on_dedup65_20261127"
A, B = "A", "B"
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | reader67 {theirs}"))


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


Crow = {r["id"]: r for c in ("datumo", "dc238") for r in (json.loads(l) for l in (C65 / "eval" / f"rows_{c}_C.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
# 결과 JSON 에 실촬 행이 통째로 있진 않다 — rows 는 reader67.json 안 panels/diagnostics 만. 그러므로 재계산은 결과 JSON 의 arm 요약이 아니라
# 'reader67.json 이 실촬 행을 파일로 남겼는가' 확인이 필요하다 → 스크립트가 rows_real.json 을 남기지 않았다면 여기서 실패시킨다.
rp = d / "rows_real67.jsonl"
grp("실촬 행 파일(rows_real67.jsonl) 존재", rp.exists())
if not rp.exists():
    print("mismatch groups", 1)
    sys.exit(1)
rows = [json.loads(l) for l in rp.read_text(encoding="utf-8").splitlines() if l.strip()]
grp("행 수 2,745·id = C 저장 행·중복 0", len(rows) == 2745 == len(Crow) and {r["id"] for r in rows} == set(Crow) and len({r["id"] for r in rows}) == 2745)
grp("행의 A 텍스트·확신도·판정 = C 저장 행", all(r[A]["text"] == Crow[r["id"]]["reader_text"] and abs(r[A]["conf"] - Crow[r["id"]]["reader_confidence"]) < 1e-12
    and r[A]["outcome"] == Crow[r["id"]]["outcome"] and abs(r["detector_score"] - Crow[r["id"]]["detector_score"]) < 1e-12 for r in rows))
grp("행의 검출 점수·면적·상자 = C 저장 행", all(abs(r["detector_fraction"] - Crow[r["id"]]["detector_fraction"]) < 1e-12 and r["pred_box_display"] == Crow[r["id"]]["pred_box_display"] for r in rows))
# B 판정 재적용
def judge(r, arm):
    return cps.classify_v2(r["detector_score"], r["detector_fraction"], r[arm]["text"], r[arm]["conf"], dict(source=r["source"], value=r["gt"]))


for c, pos in (("datumo", True), ("dc238", True)):
    rs = [r for r in rows if r["corpus"] == c and r["positive"] == pos]
    t = res["by_corpus"][c]["positive"]
    for arm in (A, B):
        cnt = Counter(judge(r, arm)["outcome"] for r in rs)
        miss = Counter(x for r in rs for x in [missing_cls(r[arm]["text"], r["gt"])] if x)
        ok = (t[arm]["correct"], t[arm]["wrong"], t[arm]["unconfirmed"], t[arm]["first_missing"], t[arm]["last_missing"], t[arm]["blank"]) == \
             (cnt.get("correct", 0), cnt.get("wrong", 0), cnt.get("unconfirmed", 0), miss.get("first_missing", 0), miss.get("last_missing", 0), sum(1 for r in rs if not (r[arm]["text"] or "").strip()))
        grp(f"{c} 양성 {arm} 재적용(classify_v2)", ok)
trap = [r for r in rows if r["corpus"] == "dc238" and not r["positive"]]
t = res["by_corpus"]["dc238"]["trap"]
for arm in (A, B):
    grp(f"dc238 함정 31 {arm} unlabeled_confirmed·stage confirmed", (t[arm]["n"], t[arm]["unlabeled_confirmed"], t[arm]["stage_confirmed"]) ==
        (len(trap), sum(judge(r, arm)["outcome"] == "unlabeled_confirmed" for r in trap), sum(judge(r, arm)["stage"] == "confirmed" for r in trap)))
# 관문·계약
g = res["gate"]
hb_ = res["hash_bindings"]
grp("결과 자 해시 = 현재 파일", hb_["script_sha256"] == sha(Path(__file__).resolve().parent / "reader_on_c67.py") if (Path(__file__).resolve().parent / "reader_on_c67.py").exists() else hb_["script_sha256"] == sha(R / "assets_dev" / "train" / "reader_on_c67.py"))
grp("입력 해시 기록 = 현재 파일", hb_["rows_datumo_C"] == sha(C65 / "eval" / "rows_datumo_C.jsonl") and hb_["rows_dc238_C"] == sha(C65 / "eval" / "rows_dc238_C.jsonl")
    and hb_["val_cache_C"] == sha(C65 / "eval" / "val_cache_C.jsonl") and hb_["neg_rows_C"] == sha(C65 / "eval" / "neg_rows_C.json")
    and hb_["b55_ckpt"] == sha(R / "assets_dev" / "train" / "_diag" / "lowsided55_20261126" / "ckpt" / "RDR_ls55_5000.pt") == "55e03e0138ad88cd960f69b50feee7fe3e5ab0d461aba9c3028a6d67230740c5")
# 진단 집합
tr66 = J(R / "assets_dev" / "train" / "_diag" / "transition66_20261127" / "transition66.json")
nw = [x["id"] for x in tr66["new_wrong"]["rows"]]
lost = [x["id"] for x in tr66["dc238_positive"]["lost_correct_rows"]]
jrow = {r["id"]: r for r in rows}
dg = res["diagnostics"]
grp("진단 집합 id = 66차 기록", dg["new_wrong_66"]["n"] == 36 and sorted(dg["new_wrong_66"]["ids"] if "ids" in dg["new_wrong_66"] else nw) == sorted(nw) and dg["dc238_lost_66"]["n"] == 2)
d3 = [r["id"] for r in rows if r["corpus"] == "datumo" and r["positive"] and len(str(r["gt"])) == 3]
grp("Datumo 3자리 층 n", dg["datumo_3digit"]["n"] == len(d3))
for key, ids in (("new_wrong_66", nw), ("datumo_3digit", d3), ("dc238_lost_66", lost)):
    rs = [jrow[i] for i in ids if i in jrow]
    for arm in (A, B):
        mine = (sum(judge(r, arm)["outcome"] == "correct" for r in rs), sum(judge(r, arm)["outcome"] == "wrong" for r in rs),
                sum(1 for r in rs if missing_cls(r[arm]["text"], r["gt"]) == "first_missing"),
                sum(1 for r in rs if (r[arm]["text"] or "").strip().isdigit() and len((r[arm]["text"] or "").strip()) == 2 and len(str(r["gt"])) == 3))
        grp(f"진단 {key} {arm}", (dg[key][arm]["correct"], dg[key][arm]["wrong"], dg[key][arm]["first_missing"], dg[key][arm]["to2"]) == mine)
# 판정
cd = res["candidate"]
agg = res["by_corpus"]
cond = dict(e1_datumo_correct_increases=agg["datumo"]["positive"][B]["correct"] > agg["datumo"]["positive"][A]["correct"],
            e2_datumo_wrong_decreases=agg["datumo"]["positive"][B]["wrong"] < agg["datumo"]["positive"][A]["wrong"],
            e3_dc238_positive_correct_not_decreases=agg["dc238"]["positive"][B]["correct"] >= agg["dc238"]["positive"][A]["correct"],
            e4_val280_correct_not_decreases=res["val280_arms"][B]["correct"] >= res["val280_arms"][A]["correct"],
            e5_negatives_confirmed_not_increases=sum(v["confirmed"] for v in res["negatives_arms"][B].values()) <= sum(v["confirmed"] for v in res["negatives_arms"][A].values()))
grp("판정 5조건 재적용 == 기록", cond == cd["conditions"] and cd["passed"] == all(cond.values()))
# val280·음성 요약(재현 계약 mismatch 0 확인)
grp("재현 계약 mismatch 0", res["val280"]["mismatch"] == 0 and all(v == 0 for v in res["negatives"]["mismatch"].values()))
grp("val280 n=280·음성 종별 96", res["val280"]["n"] == 280 and all(v == 96 for v in res["negatives"]["n"].values()))
va = res["val280_arms"]
for arm in (A, B):
    cnt = Counter(r[arm]["outcome"] for r in J(d / "val_rows67.json") if d.joinpath("val_rows67.json").exists()) if (d / "val_rows67.json").exists() else None
    if cnt is not None:
        grp(f"val280 {arm} 재적용", (va[arm]["correct"], va[arm]["wrong"]) == (cnt.get("correct", 0), cnt.get("wrong", 0)))
# 판
man = J(d / "panels" / "manifest_public.json")["rows"]
grp("판 파일·sha·≤6", all((d / "panels" / m["png"]).is_file() and sha(d / "panels" / m["png"]) == m["sha256"] for m in man) and len(man) == res["panels"]["n"] <= 6)
print("mismatch groups", bad)
sys.exit(1 if bad else 0)
