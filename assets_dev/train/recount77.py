"""77차 독립 재집계 — shadow_build77·shadow_eval77 의 집계 코드를 부르지 않고 저장 기록에서 다시 센다(추론은 하지 않는다).
분기: eval77.json 이 없으면(n<60) 기하·적격·전수 검산·판 선정·해시만, 있으면(n≥60) 75차 와 같은 판독 재집계(고정 규칙 classify_v2 만 공용)를 더한다.
전 위치 탐색의 재검증: 새 적격 장면의 선택 이동을 직접 연산(np.roll 없이 슬라이스 복사)으로 다시 보고, 대표 6장은 FFT 없는 전수 탐색을 다시 돌려 저장 값과 맞춘다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount77.py
불일치가 하나라도 있으면 종료 코드 1.
"""
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
sys.stdout.reconfigure(encoding="utf-8")
ROOT77 = R / "_diag" / "shadow_fullplacement77_20261129"
ROOT76 = R / "_diag" / "shadow_profile76_20261129"
ROOT75 = R / "_diag" / "shadow_effect75_20261129"
D72 = R / "_diag" / "wide_lcd_glyph72_20261128"
D74 = R / "_diag" / "wide_lcd_resolution74_20261128"
import candidate_paths_smoke as cps
import certify_glyph_masks as cgm
import shadow_pairs75 as sp
import shadow_profile76 as s76
import shadow_fullplacement77 as f

SETTINGS_NOW = f.SETTINGS                                   # shadow_fullplacement77 을 import 하며 엔진이 8%·36% 로 bind 된다(두 번 부르면 봉인값 검사에 걸린다)
bad = []
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
CK = ("B20K_256", "R20K_384")


def grp(name, ok):
    if not ok:
        bad.append(name)
    print(("OK   " if ok else "FAIL ") + name)


def eq(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


pre, seal, pj = J(ROOT77 / "prereg77_settings.json"), J(ROOT77 / "prereg77_seal.json"), J(ROOT77 / "pairs77.json")
rows = pj["rows"]
SMOKE = pj["smoke"]
EVAL = ROOT77 / "eval77.json"
HAS_EVAL = EVAL.is_file()
print("mode", "n>=60 판독" if HAS_EVAL else "n<60 판독 없음", "| n", len([x for x in rows if x.get("eligible")]))
# ① 봉인·해시·관문
h = seal["hashes"]
files = dict(prereg77_settings=ROOT77 / "prereg77_settings.json", pairs77_json=ROOT77 / "pairs77.json", pairs77_npz=ROOT77 / "pairs77.npz", build77_log=ROOT77 / "build77.log",
             **{"shadow_pairs75.py": R / "shadow_pairs75.py", "shadow_profile76.py": R / "shadow_profile76.py", "shadow_fullplacement77.py": R / "shadow_fullplacement77.py", "shadow_build77.py": R / "shadow_build77.py"})
grp("판독 전 봉인(seal) 기록 해시 8종 = 현재 파일", set(h) == set(files) and all(sha(files[k]) == h[k] for k in files))
grp("엔진 = 75차 빌드 기록 해시·입력 37종 현재 해시 = 봉인", sha(R / "shadow_pairs75.py") == J(ROOT75 / "pairs75.json")["hash_bindings"]["code"]["shadow_pairs75.py"]
    and all(sha(R / v["path"]) == v["sha256"] for v in pre["inputs"].values()))
grp("설정 = 76차 설정 그대로(프로파일 8%·36% 포함 16키)", eq(pre["settings"], J(ROOT76 / "prereg76_settings.json")["settings"]) and len(pre["settings"]) == 16)
g = pj["gate"]
grp("빌드 관문 참(전수 검산·직접 검사·76차 유지 위치·재현 280장)", all(g[k] is True for k in ("settings_eq_live", "inputs_eq_prereg", "engine_eq_75", "exhaustive_all_equal", "direct_check_pass_all",
                                                                                                        "kept_76_positions_and_crops_equal", "E1_all", "stored_original_eq_all", "E2_all", "a256_eq_stored_all", "a384_eq_stored_all", "passed")))
el = [x for x in rows if x.get("eligible")]
kept = [x for x in el if x["source"] == "kept_76"]
new = [x for x in el if x["source"] == "full_search"]
fs = [x for x in rows if x["source"] == "full_search" and "n_admissible_shifts" in x]
n = len(el)
grp(f"분기 판정 = 봉인 n({seal['branch']['n']})·적격 {n} = 유지 {len(kept)} + 신규 {len(new)}·n<60 이면 판독 산출 없음, n>=60 이면 판독 산출 있음",
    seal["branch"]["n"] == n == pj["summary"]["n_eligible"] and n == len(kept) + len(new) and len(kept) == sum(1 for x in rows if x["source"] == "kept_76")
    and ((n < 60 and not HAS_EVAL) or (n >= 60 and HAS_EVAL)))
p76 = {int(r["i"]): r for r in J(ROOT76 / "pairs76.json")["rows"]}
grp("76차 유지 22장(또는 연기 부분집합)의 C 위치·크롭 sha = 76차 기록", all((x["c"]["dx"], x["c"]["dy"], x["c"]["zone"]) == (p76[x["i"]]["c"]["dx"], p76[x["i"]]["c"]["dy"], p76[x["i"]]["c"]["zone"])
    and all(x[f"sha_{k}"] == p76[x["i"]][f"sha_{k}"] for k in ("a256", "b256", "c256", "a384", "b384", "c384")) for x in kept)
    and all(not p76[x["i"]].get("eligible") and "E7_no_control_position" in p76[x["i"]]["reasons"] for x in new))
grp("전 위치 탐색 대상 = 76차 E7 장면과 정확히 같다·나머지(76차 E7b·E6 단독)는 76차 기록 그대로",
    sorted(x["i"] for x in fs) == sorted(i for i, r in p76.items() if "E7_no_control_position" in r["reasons"])
    and all(x["source"] == "unchanged_76_out_of_scope" and x["reasons"] == p76[x["i"]]["reasons"] for x in rows if x["source"] == "unchanged_76_out_of_scope"))
grp("E7 254장: 적격 이동 있음·없음 집계 = 기록·없는 장면은 모두 제외·대상 밖 제외 사유는 E7_full",
    sum(1 for x in fs if x["n_admissible_shifts"] > 0) == pj["summary"]["full_search_has_admissible_shift"] and sum(1 for x in fs if x["n_admissible_shifts"] == 0) == pj["summary"]["full_search_no_shift"]
    and all(not x.get("eligible") for x in fs if x["n_admissible_shifts"] == 0) and all("E7_no_control_position_full_search" in x["reasons"] for x in fs if x["n_admissible_shifts"] == 0))
z = np.load(ROOT77 / "pairs77.npz")
grp("npz idx = 적격 행 순서·크기·A 크롭 sha = 행 기록", [int(v) for v in z["idx"]] == [x["i"] for x in el]
    and all(z[k].shape == (n, 160, 256) for k in ("a256", "b256", "c256")) and all(z[k].shape == (n, 240, 384) for k in ("a384", "b384", "c384"))
    and all(hashlib.sha256(np.ascontiguousarray(z["a256"][j], np.float32).tobytes()).hexdigest() == x["sha_a256"] for j, x in enumerate(el)))
# ② 적격 판정 재적용(기록 필드)
def re_eligible(x):
    if not x.get("c") or x["source"] == "unchanged_76_out_of_scope":
        return False
    fl, b, c, e = x["flags"], x["b"], x["c"], x["equivalence"]
    base = (b["E4_in_glass"] and x["contact"] in ("both", "one") and not b["overlap_rect_kinds"] and c["support_in_crop"] == 1.0 and c["in_glass"] and not c["touch_exclusion"]
            and e["area_rel_diff"] <= 1e-6 and e["max_abs_diff"] <= 1e-7 and all(e["confinement"].values())
            and 0.08 - 1e-4 <= b["max_atten"] <= 0.08 + 1e-6 and 0.08 - 1e-4 <= c["max_atten"] <= 0.08 + 1e-6 and fl["E1"] and fl["stored_original_eq"] and fl["E2"])
    return bool(base and (x["source"] == "kept_76" or f.passed(x["direct_check"])))
grp("적격 판정을 행 기록 필드로 재적용 = 기록(전 장면)", all(bool(x.get("eligible", False)) == re_eligible(x) for x in rows))
grp("적격 장면은 사유 없음·비적격은 사유 있음·제외 사유 집계 = 기록", all(not x["reasons"] for x in el) and all(x["reasons"] for x in rows if not x.get("eligible"))
    and dict(Counter(k for x in rows for k in x["reasons"])) == pj["summary"]["exclusion_reasons"])
# ③ 선택 이동 직접 재검증(독립 연산) + 대표 6장 전수 탐색 재실행
pool = {r["i"]: r for r in J(D72 / "pool" / "wide_pool.json")["rows"]}
cgm.SCENE = "device"
chk_ok, ex_ok = True, True
for x in new + [r for r in fs if r.get("c") and not r.get("eligible")][:10]:
    row = pool[x["i"]]
    o = cgm.render_cert(row["seed"])
    geo = sp.b_geometry(o)
    soft_b = s76.rect_soft(o["panel"].shape, geo["cx"], geo["cy"], geo["L"], geo["wdt"], geo["t"], ang=geo["angle"])
    glass = sp.glass_mask(o["panel"].shape, o["glass_quad"])
    rects = sp.element_rects_frame(o)
    excl = sp.exclusion_mask(o, rects)
    inbox = np.zeros(o["panel"].shape, bool)
    PX0, PY0, PX1, PY1 = row["range"][:4]
    inbox[PY0:PY1, PX0:PX1] = True
    dx, dy = x["c"]["dx"], x["c"]["dy"]
    moved = np.zeros_like(soft_b)                               # 슬라이스 복사로 직접 평행 이동(verify_shift 를 부르지 않는다)
    moved[max(0, dy):moved.shape[0] + min(0, dy), max(0, dx):moved.shape[1] + min(0, dx)] = soft_b[max(0, -dy):soft_b.shape[0] + min(0, -dy), max(0, -dx):soft_b.shape[1] + min(0, -dx)]
    sup = moved > 0
    ok = (not (sup & ~glass).any()) and (not (sup & ~inbox).any()) and (not (sup & excl).any()) and abs(moved.sum() - soft_b.sum()) / soft_b.sum() <= 1e-6 \
        and abs(moved.max() - soft_b.max()) <= 1e-7 and (moved > 0).sum() == (soft_b > 0).sum()
    chk_ok = chk_ok and bool(ok) and x["c"]["support_stroke_px"] == 0
grp("새 C 위치 직접 재검증(슬라이스 이동·유리·크롭·제외 구역·알파 동치·획 접촉 0) 전부 참", chk_ok)
reps = [x for x in fs if (x.get("exhaustive_check") or {}).get("is_representative")]
for x in reps:
    row = pool[x["i"]]
    o = cgm.render_cert(row["seed"])
    geo = sp.b_geometry(o)
    soft_b = s76.rect_soft(o["panel"].shape, geo["cx"], geo["cy"], geo["L"], geo["wdt"], geo["t"], ang=geo["angle"])
    glass = sp.glass_mask(o["panel"].shape, o["glass_quad"])
    inbox = np.zeros(o["panel"].shape, bool)
    PX0, PY0, PX1, PY1 = row["range"][:4]
    inbox[PY0:PY1, PX0:PX1] = True
    free = f.free_region(glass, inbox, sp.exclusion_mask(o, sp.element_rects_frame(o)))
    ex = f.exhaustive_shifts(soft_b, free)
    sel = f.select_shift(ex)
    ex_ok = ex_ok and len(ex) == x["n_admissible_shifts"] == x["exhaustive_check"]["exhaustive_n"] and ((sel == (x["c"]["dx"], x["c"]["dy"])) if x.get("c") else True)
grp(f"대표 {len(reps)}장 전수 탐색 재실행 = 저장 적격 이동 수·선택 이동", ex_ok and len(reps) > 0)
grp("cspace76 기하 후보 40장 중 전 위치 탐색으로 C 가 생긴 수·적격이 된 수 = 기록", pj["summary"]["cspace76_comparison"]["has_space_now_with_C"] == sum(1 for x in fs if x["n_admissible_shifts"] > 0 and x["i"] in set(pj["summary"]["cspace76_comparison"]["cspace_has_space"]))
    and pj["summary"]["cspace76_comparison"]["has_space_now_eligible"] == sum(1 for x in new if x["i"] in set(pj["summary"]["cspace76_comparison"]["cspace_has_space"])))
# ④ 판
man = J(ROOT77 / "panels" / "manifest.json") if (ROOT77 / "panels" / "manifest.json").is_file() else None
if man is not None:
    mb = man["hash_bindings"]
    grp("판 매니페스트 해시 = 현재 파일·자동 검사 전부 참", mb["script_sha256"] == sha(R / "make_panels77.py") and all(sha(ROOT77 / fn) == mb[k] for k, fn in (("pairs77_json", "pairs77.json"), ("pairs77_npz", "pairs77.npz"), ("prereg77_seal", "prereg77_seal.json")))
         and man["all_checks_ok"] is True and 0 < man["n"] <= 6)
    grp("판 파일 SHA = 매니페스트", all(sha(ROOT77 / "panels" / r["file"]) == r["sha256"] for r in man["rows"]))
# ⑤ 판독 재집계(n>=60)
if HAS_EVAL:
    e = J(EVAL)
    rws = jsonl(ROOT77 / "rows77.jsonl")
    hb = e["hash_bindings"]
    f2 = dict(script_sha256=R / "shadow_eval77.py", shadow_pairs75=R / "shadow_pairs75.py", shadow_build77=R / "shadow_build77.py", shadow_fullplacement77=R / "shadow_fullplacement77.py",
              pairs_json=ROOT77 / "pairs77.json", pairs_npz=ROOT77 / "pairs77.npz", rows77=ROOT77 / "rows77.jsonl", prereg77_settings=ROOT77 / "prereg77_settings.json", prereg77_seal=ROOT77 / "prereg77_seal.json",
              RDR_B_20000=D72 / "ckpt" / "RDR_B_20000.pt", RDR_R_20000=D74 / "ckpt74" / "RDR_R_20000.pt",
              curve_rows72_jsonl=D72 / "eval" / "curve_rows72.jsonl", curve_rows74_jsonl=D74 / "eval" / "curve_rows74.jsonl")
    grp("평가 결과 자·행·체크포인트·봉인 파일 해시 13종 = 기록·현재 파일", set(hb) == set(f2) and all(hb[k] == sha(p) for k, p in f2.items()))
    grp("평가 관문 전부 참·A 동치·봉인된 짝과 같음", all(v is True for k, v in e["gate"].items() if k != "a_equivalence")
        and all(v["input_bits_equal_stored"] is True and v["a_text_equal_stored"] is True and v["a_conf_within_tol"] is True for v in e["gate"]["a_equivalence"].values()))

    def kind_of(raw, value):
        return "exact" if raw == value else "blank" if raw == "" else "wrong_same" if len(raw) == len(value) else "wrong_short" if len(raw) < len(value) else "wrong_long"

    def wc_of(raw, value, conf):
        return raw != "" and raw != value and cps.classify_v2(cps.GATE_SCORE, cps.GATE_AREA, raw, conf, dict(source="human", value=0))["stage"] == "confirmed"

    def mcn(b, c):
        nn = b + c
        return 1.0 if nn == 0 else float(min(1.0, 2.0 * sum(math.comb(nn, j) for j in range(min(b, c) + 1)) / 2.0 ** nn))
    grp("행 키 중복 0·수 = 적격 × 2 × 3", len({(r["ckpt"], r["arm"], r["k"]) for r in rws}) == len(rws) == 6 * n)
    stored = dict(B20K_256={int(r["k"]): r for r in jsonl(D72 / "eval" / "curve_rows72.jsonl") if r["arm"] == "B" and r["step"] == 20000 and r["set"] == "val280"},
                  R20K_384={int(r["k"]): r for r in jsonl(D74 / "eval" / "curve_rows74.jsonl") if r["arm"] == "R_20000" and r["set"] == "val280"})
    grp("A 행 판독문·conf(<=1e-6) = 72·74차 저장 행", all(r["text"] == stored[r["ckpt"]][r["k"]]["text"] and abs(r["conf"] - stored[r["ckpt"]][r["k"]]["conf"]) <= 1e-6 for r in rws if r["arm"] == "A"))
    for ck in CK:
        res = e["results"][ck]
        by = {}
        for r in rws:
            if r["ckpt"] == ck:
                by.setdefault(r["k"], {})[r["arm"]] = r
        for label, keys in (("전체", list(by)), ("유지", [k for k in by if by[k]["A"]["source"] == "kept_76"]), ("신규", [k for k in by if by[k]["A"]["source"] == "full_search"])):
            recs = []
            for k in keys:
                a = by[k]
                v = a["A"]["value"]
                rec = {arm: dict(raw=a[arm]["text"], kind=kind_of(a[arm]["text"], v), exact=a[arm]["text"] == v, blank=a[arm]["text"] == "", wrong=(a[arm]["text"] != "" and a[arm]["text"] != v),
                                 wc=wc_of(a[arm]["text"], v, a[arm]["conf"]), conf=a[arm]["conf"]) for arm in "ABC"}
                recs.append(rec)
            tgt = res if label == "전체" else res["aux_by_source"]["kept_76" if label == "유지" else "full_search"]
            ae = [x for x in recs if x["A"]["exact"]]
            nb, nc = sum(not x["B"]["exact"] for x in ae), sum(not x["C"]["exact"] for x in ae)
            dbc = sum((not x["B"]["exact"]) and x["C"]["exact"] for x in ae)
            dcb = sum((not x["C"]["exact"]) and x["B"]["exact"] for x in ae)
            p = mcn(dbc, dcb)
            j1, j2 = nb > nc, (dbc > dcb and p < 0.05)
            verdict = "supported" if (j1 and j2) else ("direction_only" if j1 else "not_supported")
            pr = tgt["primary_A_exact"]
            marg_ok = all(tgt["marginal"][arm]["exact"] == sum(x[arm]["exact"] for x in recs) and tgt["marginal"][arm]["wrong_confident"] == sum(x[arm]["wc"] for x in recs)
                          and tgt["marginal"][arm]["blank"] == sum(x[arm]["blank"] for x in recs) for arm in "ABC")
            tr_ok = all(tgt["all_scenes"][arm]["exact_kept"] == sum(x["A"]["exact"] and x[arm]["exact"] for x in recs) and tgt["all_scenes"][arm]["exact_lost"] == sum(x["A"]["exact"] and not x[arm]["exact"] for x in recs)
                        and tgt["all_scenes"][arm]["exact_gained"] == sum((not x["A"]["exact"]) and x[arm]["exact"] for x in recs)
                        and tgt["all_scenes"][arm]["wrong_confident_new"] == sum((not x["A"]["wc"]) and x[arm]["wc"] for x in recs)
                        and tgt["all_scenes"][arm]["blank_new"] == sum((not x["A"]["blank"]) and x[arm]["blank"] for x in recs)
                        and tgt["all_scenes"][arm]["text_changed"] == sum(x[arm]["raw"] != x["A"]["raw"] for x in recs) for arm in "BC")
            grp(f"{ck} [{label}] n·A정답·깨짐 B/C {nb}/{nc}·d {dbc}/{dcb}·p {p:.4f}·{verdict}·한계·전이 = 기록", tgt["n"] == len(recs) and pr["n"] == len(ae) and (nb, nc, dbc, dcb) == (pr["broken_by_B"], pr["broken_by_C"], pr["d_BC_B_wrong_C_right"], pr["d_CB_C_wrong_B_right"])
                 and abs(p - pr["mcnemar_p"]) <= 1e-6 and verdict == pr["verdict"] and marg_ok and tr_ok)
        st_ok = True
        for name, keyf in (("contact", lambda r: r["A"].get("contact")), ("c_zone", lambda r: r["A"].get("c_zone")), ("inverted", None), ("digit_n", None), ("time_or_date", None)):
            if keyf is None:
                continue
            g_ = {}
            for r in rws:
                if r["ckpt"] == ck and r["arm"] == "A":
                    g_.setdefault(str(keyf(r)), []).append(r["k"])
            st_ok = st_ok and eq({k_: v_["n"] for k_, v_ in res["strata"][name].items()}, {k_: len(v_) for k_, v_ in g_.items()})
        grp(f"{ck} 층 접촉·C 위치 n = 기록", st_ok)
    grp("75차 사전 판정 조건 문구가 평가 기록에 그대로 있다", eq(e["not_claimed"], pre["analysis"]["not_claimed"]))
print("mismatch groups", len(bad), bad if bad else "")
sys.exit(1 if bad else 0)
