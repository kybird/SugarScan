"""75차 독립 재집계 — shadow_eval75 의 집계·판정 코드를 부르지 않고 행 파일(rows75.jsonl)·짝 기록·72/74차 저장 행에서 다시 센다
(고정 규칙 classify_v2 만 공용으로 부른다). 추론은 하지 않는다. 불일치가 하나라도 있으면 종료 코드 1.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount75.py [_diag/shadow_effect75_20261129]
"""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
sys.stdout.reconfigure(encoding="utf-8")
d = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else R / "_diag" / "shadow_effect75_20261129"
D72 = R / "_diag" / "wide_lcd_glyph72_20261128"
D74 = R / "_diag" / "wide_lcd_resolution74_20261128"
import candidate_paths_smoke as cps

ROOT75 = R / "_diag" / "shadow_effect75_20261129"

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
bad = []
SMOKE = not (d / "eval75.json").exists() and (d / "eval75_smoke.json").exists()
EVAL_NAME = "eval75_smoke.json" if SMOKE else "eval75.json"
e = J(d / EVAL_NAME)
pj = J(d / ("pairs75_smoke.json" if SMOKE else "pairs75.json"))
rows = jsonl(d / ("rows75_smoke.jsonl" if SMOKE else "rows75.jsonl"))
CK = ("B20K_256", "R20K_384")


def grp(name, ok):
    if not ok:
        bad.append(name)
    print(("OK   " if ok else "FAIL ") + name)


def eq(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def kind_of(raw, value):
    if raw == value:
        return "exact"
    if raw == "":
        return "blank"
    return "wrong_same" if len(raw) == len(value) else "wrong_short" if len(raw) < len(value) else "wrong_long"


def wc_of(raw, value, conf):
    """오답 확신 — 값과 다른 비어 있지 않은 판독이 confirmed(classify_v2, 점수·면적 통과 고정) 다. 정답·확정은 세지 않는다."""
    return raw != "" and raw != value and cps.classify_v2(cps.GATE_SCORE, cps.GATE_AREA, raw, conf, dict(source="human", value=0))["stage"] == "confirmed"


def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2.0 * sum(math.comb(n, j) for j in range(min(b, c) + 1)) / 2.0 ** n))


# ① 해시·관문
hb = e["hash_bindings"]
files = dict(script_sha256=R / "shadow_eval75.py", shadow_pairs75=R / "shadow_pairs75.py", shadow_build75=R / "shadow_build75.py",
             pairs_json=d / ("pairs75_smoke.json" if SMOKE else "pairs75.json"), pairs_npz=d / ("pairs75_smoke.npz" if SMOKE else "pairs75.npz"), rows75=d / ("rows75_smoke.jsonl" if SMOKE else "rows75.jsonl"),
             prereg75_settings=ROOT75 / "prereg75_settings.json", prereg75_amend1=ROOT75 / "prereg75_amend1.json",
             RDR_B_20000=D72 / "ckpt" / "RDR_B_20000.pt", RDR_R_20000=D74 / "ckpt74" / "RDR_R_20000.pt",
             curve_rows72_jsonl=D72 / "eval" / "curve_rows72.jsonl", curve_rows74_jsonl=D74 / "eval" / "curve_rows74.jsonl")
grp("결과 자·짝·행·체크포인트·봉인 파일 해시 12종 = 기록·현재 파일", set(hb) == set(files) and all(hb[k] == sha(p) for k, p in files.items()))
print("mode", "smoke" if SMOKE else "정본")
grp("평가 관문 전부 참(짝 생성 포함)·A 동치 세 항목 × 두 체크포인트·smoke 표시 일치", all(v is True for k, v in e["gate"].items() if k != "a_equivalence")
    and e["smoke"] is SMOKE and pj["smoke"] is SMOKE and pj["gate"]["passed"] is True
    and all(v["input_bits_equal_stored"] is True and v["a_text_equal_stored"] is True and v["a_conf_within_tol"] is True and v["a_conf_max_abs_diff"] <= v["conf_tol"]
            for v in e["gate"]["a_equivalence"].values()))
z = np.load(d / ("pairs75_smoke.npz" if SMOKE else "pairs75.npz"))
el = [x for x in pj["rows"] if x.get("eligible")]
grp("npz idx = 적격 행 순서·크기 (n,160,256)/(n,240,384)", [int(v) for v in z["idx"]] == [x["i"] for x in el]
    and all(z[k].shape == (len(el), 160, 256) for k in ("a256", "b256", "c256")) and all(z[k].shape == (len(el), 240, 384) for k in ("a384", "b384", "c384")))
grp("적격 수 = 요약 = 평가 기록, 적격 행에 제외 사유 없음, 비적격 행은 사유 있음", len(el) == pj["summary"]["n_eligible"] == e["n_eligible"]
    and all(not x["reasons"] for x in el) and all(x["reasons"] for x in pj["rows"] if not x.get("eligible")))
# 적격 규칙 E4~E9 를 기록 필드로 재적용
grp("적격 행 E4~E9 기록 전부 참(유리 안·접촉·요소 비겹침·동치·봉인 영역·최대 감쇠)", all(
    x["b"]["E4_in_glass"] and x["contact"] in ("both", "one") and not x["b"]["overlap_rect_kinds"] and x["c"]["in_glass"] and not x["c"]["touch_exclusion"]
    and x["equivalence"]["area_rel_diff"] <= 1e-6 and x["equivalence"]["max_abs_diff"] <= 1e-7 and all(x["equivalence"]["confinement"].values())
    and 0.15 - 1e-4 <= x["b"]["max_atten"] <= 0.15 + 1e-6 and 0.15 - 1e-4 <= x["c"]["max_atten"] <= 0.15 + 1e-6 for x in el))
c256 = np.ascontiguousarray(z["a256"]).astype(np.float32)
c384 = np.ascontiguousarray(z["a384"]).astype(np.float32)
grp("npz A 크롭 sha = 행 기록(256·384) 전부", all(hashlib.sha256(c256[j].tobytes()).hexdigest() == x["sha_a256"] and hashlib.sha256(c384[j].tobytes()).hexdigest() == x["sha_a384"] for j, x in enumerate(el)))
# ② 행 — 키·A 저장 행 동치
keys = [(r["ckpt"], r["arm"], r["k"]) for r in rows]
grp("행 키 중복 0·수 = 적격 × 2 체크포인트 × 3 팔", len(set(keys)) == len(rows) == 3 * len(el) * 2)
stored = dict(B20K_256={int(r["k"]): r for r in jsonl(D72 / "eval" / "curve_rows72.jsonl") if r["arm"] == "B" and r["step"] == 20000 and r["set"] == "val280"},
              R20K_384={int(r["k"]): r for r in jsonl(D74 / "eval" / "curve_rows74.jsonl") if r["arm"] == "R_20000" and r["set"] == "val280"})
grp("A 행 판독문·conf(≤1e-6) = 72·74차 저장 행, 값 = 짝 기록", all(
    r["text"] == stored[r["ckpt"]][r["k"]]["text"] and abs(r["conf"] - stored[r["ckpt"]][r["k"]]["conf"]) <= 1e-6 for r in rows if r["arm"] == "A")
    and all(r["value"] == next(x["value"] for x in el if x["i"] == r["k"]) for r in rows))
prow = {x["i"]: x for x in el}
# ③ 재집계
for ck in CK:
    res = e["results"][ck]
    by = {}
    for r in rows:
        if r["ckpt"] == ck:
            by.setdefault(r["k"], {})[r["arm"]] = r
    recs = []
    for k, a in by.items():
        rec = dict(k=k, value=a["A"]["value"], A={}, B={}, C={})
        for arm in "ABC":
            raw = a[arm]["text"]
            rec[arm] = dict(raw=raw, kind=kind_of(raw, rec["value"]), exact=raw == rec["value"], blank=raw == "", wrong=(raw != "" and raw != rec["value"]),
                            wc=wc_of(raw, rec["value"], a[arm]["conf"]), conf=a[arm]["conf"])
        rec.update(contact=prow[k]["contact"], zone=prow[k]["c"]["zone"], inv=prow[k]["inverted"], dn=prow[k]["digit_n"], td=prow[k]["time_or_date_included"])
        recs.append(rec)
    fl_ok = True
    for x in recs:
        for arm in "ABC":
            r = by[x["k"]][arm]
            fl_ok = fl_ok and r["kind"] == x[arm]["kind"] and bool(r["exact"]) == x[arm]["exact"] and bool(r["wrong_confident"]) == x[arm]["wc"]
    grp(f"{ck} 행 분류 표시(kind·exact·오답 확신) = 재계산", fl_ok)
    marg = {arm: dict(n=len(recs), exact=sum(x[arm]["exact"] for x in recs), wrong=sum(x[arm]["wrong"] for x in recs), blank=sum(x[arm]["blank"] for x in recs),
                      wrong_confident=sum(x[arm]["wc"] for x in recs), kinds=dict(Counter(x[arm]["kind"] for x in recs))) for arm in "ABC"}
    grp(f"{ck} 한계 분포(A·B·C 정답·오답·빈·오답 확신·종류) = 기록", all(eq(marg[arm], {k2: v2 for k2, v2 in res["marginal"][arm].items() if k2 != "mean_conf"}) for arm in "ABC")
         and all(abs(res["marginal"][arm]["mean_conf"] - float(np.mean([x[arm]["conf"] for x in recs]))) <= 1e-6 for arm in "ABC"))
    ae = [x for x in recs if x["A"]["exact"]]
    nb, nc = sum(not x["B"]["exact"] for x in ae), sum(not x["C"]["exact"] for x in ae)
    dbc = sum((not x["B"]["exact"]) and x["C"]["exact"] for x in ae)
    dcb = sum((not x["C"]["exact"]) and x["B"]["exact"] for x in ae)
    p = mcn(dbc, dcb)
    j1, j2 = nb > nc, (dbc > dcb and p < 0.05)
    verdict = "supported" if (j1 and j2) else ("direction_only" if j1 else "not_supported")
    pr = res["primary_A_exact"]
    grp(f"{ck} 주 판정(A 정답 {len(ae)}장: B 로 깨짐 {nb}·C 로 깨짐 {nc}·d_BC {dbc}·d_CB {dcb}·McNemar p {p:.6f}·{verdict}) = 기록",
        len(ae) == pr["n"] == res["n_A_exact"] and (nb, nc, dbc, dcb) == (pr["broken_by_B"], pr["broken_by_C"], pr["d_BC_B_wrong_C_right"], pr["d_CB_C_wrong_B_right"])
        and abs(p - pr["mcnemar_p"]) <= 1e-6 and (j1, j2, verdict) == (pr["J1"], pr["J2"], pr["verdict"])
        and pr["both_broken"] == sum((not x["B"]["exact"]) and (not x["C"]["exact"]) for x in ae)
        and eq(pr["broken_kinds"]["B"], dict(Counter(x["B"]["kind"] for x in ae if not x["B"]["exact"]))) and eq(pr["broken_kinds"]["C"], dict(Counter(x["C"]["kind"] for x in ae if not x["C"]["exact"])))
        and pr["new_wrong_confident"] == dict(B=sum(x["B"]["wc"] for x in ae), C=sum(x["C"]["wc"] for x in ae)) and pr["new_blank"] == dict(B=sum(x["B"]["blank"] for x in ae), C=sum(x["C"]["blank"] for x in ae)))
    for arm in "BC":
        a_ = res["all_scenes"][arm]
        t_ = dict(exact_kept=sum(x["A"]["exact"] and x[arm]["exact"] for x in recs), exact_lost=sum(x["A"]["exact"] and not x[arm]["exact"] for x in recs),
                  exact_gained=sum((not x["A"]["exact"]) and x[arm]["exact"] for x in recs), still_not_exact=sum((not x["A"]["exact"]) and (not x[arm]["exact"]) for x in recs),
                  blank_new=sum((not x["A"]["blank"]) and x[arm]["blank"] for x in recs), blank_recovered=sum(x["A"]["blank"] and not x[arm]["blank"] for x in recs),
                  wrong_confident_new=sum((not x["A"]["wc"]) and x[arm]["wc"] for x in recs), wrong_confident_resolved=sum(x["A"]["wc"] and not x[arm]["wc"] for x in recs),
                  kind_changes=dict(sorted(Counter(f'{x["A"]["kind"]}->{x[arm]["kind"]}' for x in recs if x[arm]["kind"] != x["A"]["kind"]).items())),
                  text_changed=sum(x[arm]["raw"] != x["A"]["raw"] for x in recs))
        grp(f"{ck} 전체 장면 A→{arm} 전이(유지·상실·획득·빈·오답 확신·종류·판독문 변경) = 기록", eq(t_, {k2: v2 for k2, v2 in a_.items() if not k2.startswith("conf_")})
             and abs(a_["conf_abs_delta_mean"] - float(np.mean([abs(x[arm]["conf"] - x["A"]["conf"]) for x in recs]))) <= 2e-6
             and abs(a_["conf_abs_delta_median"] - float(np.median([abs(x[arm]["conf"] - x["A"]["conf"]) for x in recs]))) <= 2e-6
             and abs(a_["conf_abs_delta_max"] - max(abs(x[arm]["conf"] - x["A"]["conf"]) for x in recs)) <= 2e-6)
    pa = res["paired_B_vs_C_all"]
    grp(f"{ck} 전체 장면 B 대 C 짝 = 기록· insensitive 판정 재적용", pa["d_BC"] == sum((not x["B"]["exact"]) and x["C"]["exact"] for x in recs) and pa["d_CB"] == sum((not x["C"]["exact"]) and x["B"]["exact"] for x in recs)
         and pa["texts_differ"] == sum(x["B"]["raw"] != x["C"]["raw"] for x in recs) and abs(pa["mcnemar_p"] - mcn(pa["d_BC"], pa["d_CB"])) <= 1e-6
         and res["insensitive"] == (max(res["all_scenes"]["B"]["text_changed"], res["all_scenes"]["C"]["text_changed"]) == 0))
    for name, keyf in (("contact", lambda x: str(x["contact"])), ("c_zone", lambda x: x["zone"]), ("inverted", lambda x: str(x["inv"])), ("digit_n", lambda x: str(x["dn"])), ("time_or_date", lambda x: str(x["td"]))):
        g = {}
        for x in recs:
            g.setdefault(keyf(x), []).append(x)
        st = {}
        for nm, rs in sorted(g.items()):
            a2 = [x for x in rs if x["A"]["exact"]]
            st[nm] = dict(n=len(rs), n_A_exact=len(a2), broken_by_B=sum(not x["B"]["exact"] for x in a2), broken_by_C=sum(not x["C"]["exact"] for x in a2),
                          d_BC=sum((not x["B"]["exact"]) and x["C"]["exact"] for x in a2), d_CB=sum((not x["C"]["exact"]) and x["B"]["exact"] for x in a2),
                          text_changed_B=sum(x["B"]["raw"] != x["A"]["raw"] for x in rs), text_changed_C=sum(x["C"]["raw"] != x["A"]["raw"] for x in rs))
        grp(f"{ck} 층 {name} = 기록", eq(st, res["strata"][name]))
    grp(f"{ck} 최소 적격 80 판정 = 기록", e["min_eligible_80"] == (len(el) >= 80))
print("mismatch groups", len(bad), bad if bad else "")
sys.exit(1 if bad else 0)
