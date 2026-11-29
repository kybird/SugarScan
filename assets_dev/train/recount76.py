"""76차 독립 재집계 — n<60 분기(판독 없음). shadow_build76·make_panels76 의 코드를 부르지 않고 저장 기록에서 다시 센다. 추론은 하지 않는다.
하는 일: ①봉인·코드·입력·산출 해시 대조 ②판독 산출이 없음을 확인 ③적격 판정을 장면별 기록 필드에서 재적용(E4~E9·E7b) ④제외 사유·75차 적격군과의 교집합 재계산
⑤C 자리 진단·판 선정(유사도 순위·75차 판 순서) 재확인 ⑥설정이 75차 봉인+수정록에서 K·W 만 바뀌었는지. 불일치가 하나라도 있으면 종료 코드 1.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount76.py
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
sys.stdout.reconfigure(encoding="utf-8")
ROOT76 = R / "_diag" / "shadow_profile76_20261129"
ROOT75 = R / "_diag" / "shadow_effect75_20261129"
bad = []
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def grp(name, ok):
    if not ok:
        bad.append(name)
    print(("OK   " if ok else "FAIL ") + name)


def eq(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


import numpy as np

pre, seal, pj, cs, man = J(ROOT76 / "prereg76_settings.json"), J(ROOT76 / "prereg76_seal.json"), J(ROOT76 / "pairs76.json"), J(ROOT76 / "cspace76.json"), J(ROOT76 / "panels" / "manifest.json")
pre75, am75, p75 = J(ROOT75 / "prereg75_settings.json"), J(ROOT75 / "prereg75_amend1.json"), J(ROOT75 / "pairs75.json")
# ① 해시
h = seal["hashes"]
files = dict(prereg76_settings=ROOT76 / "prereg76_settings.json", pairs76_json=ROOT76 / "pairs76.json", pairs76_npz=ROOT76 / "pairs76.npz", build76_log=ROOT76 / "build76.log",
             **{"shadow_pairs75.py": R / "shadow_pairs75.py", "shadow_profile76.py": R / "shadow_profile76.py", "shadow_build76.py": R / "shadow_build76.py"})
grp("봉인(seal) 기록 해시 7종 = 현재 파일", set(h) == set(files) and all(sha(files[k]) == h[k] for k in files))
grp("엔진 shadow_pairs75.py = 75차 빌드 기록 해시·75차 입력 24종 해시 = 75차 봉인", sha(R / "shadow_pairs75.py") == p75["hash_bindings"]["code"]["shadow_pairs75.py"]
    and all(pre["inputs"][k]["sha256"] == v["sha256"] for k, v in pre75["inputs"].items()) and pre["inputs_same_as_75"] is True)
grp("입력 32종 현재 파일 해시 = 76차 봉인", all(sha(R / v["path"]) == v["sha256"] for v in pre["inputs"].values()))
grp("빌드 관문 참(설정·입력·엔진 동치)·min_eligible_60 거짓·n<60 분기 기록", all(pj["gate"][k] is True for k in ("settings_eq_live", "inputs_eq_prereg", "engine_eq_75", "passed"))
    and pj["gate"]["min_eligible_60"] is False and seal["branch"]["decision"].startswith("n<60") and seal["branch"]["eval_run"] is False and pj["smoke"] is False)
# ② 판독 산출 없음
grp("판독 산출 없음(eval76.json·rows76.jsonl·shadow_eval76.py 부재)·행 기록에 판독 필드 없음", not (ROOT76 / "eval76.json").exists() and not (ROOT76 / "rows76.jsonl").exists()
    and not (R / "shadow_eval76.py").exists() and not any(k in r for r in pj["rows"] for k in ("text", "conf", "readings")))
# ③ 적격 재적용
def re_eligible(x):
    if "c" not in x:
        return False
    f, b, c, e = x["flags"], x["b"], x["c"], x["equivalence"]
    return bool(b["E4_in_glass"] and x["contact"] in ("both", "one") and not b["overlap_rect_kinds"] and c["support_in_crop"] == 1.0 and c["in_glass"] and not c["touch_exclusion"]
                and e["area_rel_diff"] <= 1e-6 and e["max_abs_diff"] <= 1e-7 and all(e["confinement"].values())
                and 0.08 - 1e-4 <= b["max_atten"] <= 0.08 + 1e-6 and 0.08 - 1e-4 <= c["max_atten"] <= 0.08 + 1e-6
                and f["E1"] and f["stored_original_eq"] and f["E2"])
rows = pj["rows"]
grp("적격 22장 = 기록 필드로 재적용·전 장면 일치", sum(re_eligible(x) for x in rows) == 22 == pj["summary"]["n_eligible"] == seal["branch"]["n_eligible"] and all(bool(x.get("eligible", False)) == re_eligible(x) for x in rows))
def re_75rule(x):
    if "c" not in x:
        return False
    f, b, c, e = x["flags"], x["b"], x["c"], x["equivalence"]
    return bool(b["E4_in_glass"] and x["contact"] in ("both", "one") and not b["overlap_rect_kinds"] and c["core_in_crop"] == 1.0 and c["in_glass"] and not c["touch_exclusion"]
                and e["area_rel_diff"] <= 1e-6 and e["max_abs_diff"] <= 1e-7 and all(e["confinement"].values())
                and 0.08 - 1e-4 <= b["max_atten"] <= 0.08 + 1e-6 and 0.08 - 1e-4 <= c["max_atten"] <= 0.08 + 1e-6 and f["E1"] and f["stored_original_eq"] and f["E2"])
grp("75차 규칙(핵만 크롭 안) 적격 25장 = 재적용", sum(re_75rule(x) for x in rows) == 25 == pj["summary"]["n_eligible_75_rule"] and all(bool(x.get("eligible_75_rule", False)) == re_75rule(x) for x in rows))
grp("280장 재현 관문 전부 참(E1·원본·E2·A 256·A 384 비트 동치)", all(all(x["flags"].values()) for x in rows) and len(rows) == 280)
rc = Counter(k for x in rows for k in x["reasons"])
grp("제외 사유 집계 = 기록(E7 254·E7b 3·E6 4)·비적격 258장은 사유 있음·적격은 사유 없음", dict(rc) == pj["summary"]["exclusion_reasons"] == {"E7_no_control_position": 254, "E7b_c_support_outside_crop": 3, "E6_b_support_overlaps_element": 4}
    and all(x["reasons"] for x in rows if not x.get("eligible")) and all(not x["reasons"] for x in rows if x.get("eligible")))
grp("C 후보 26장(C 키 있음)·지지집합 전체가 크롭 안 23장 = 기록", sum(1 for x in rows if "c" in x) == pj["summary"]["c_found"] == 26
    and sum(1 for x in rows if "c" in x and x["c"]["support_in_crop"] == 1.0) == pj["summary"]["c_found_support_fully_in_crop"] == 23)
el = [x for x in rows if x.get("eligible")]
grp("적격 층(접촉 both 20·one 2, C 위치 below 21·left 1, 반전 10, 2자리 2·3자리 20)·최대 감쇠 0.08 전부·C 획 접촉 0", eq(dict(Counter(x["contact"] for x in el)), {"both": 20, "one": 2})
    and eq(dict(Counter(x["c"]["zone"] for x in el)), {"below": 21, "left": 1}) and sum(x["inverted"] for x in el) == 10 and eq(dict(Counter(x["digit_n"] for x in el)), {3: 20, 2: 2})
    and all(x["b"]["max_atten"] == 0.08 and x["c"]["max_atten"] == 0.08 and x["c"]["support_stroke_px"] == 0 for x in el))
z = np.load(ROOT76 / "pairs76.npz")
grp("npz idx = 적격 행 순서·크기 (22,160,256)/(22,240,384)·A 크롭 sha = 행 기록", [int(v) for v in z["idx"]] == [x["i"] for x in el]
    and all(z[k].shape == (22, 160, 256) for k in ("a256", "b256", "c256")) and all(z[k].shape == (22, 240, 384) for k in ("a384", "b384", "c384"))
    and all(hashlib.sha256(np.ascontiguousarray(z["a256"][j], np.float32).tobytes()).hexdigest() == x["sha_a256"] for j, x in enumerate(el)))
# ④ 75차 와의 교집합
el75 = {int(r["i"]) for r in p75["rows"] if r.get("eligible")}
i76 = {x["i"] for x in el}
grp("75차 적격 94·교집합 20·76 만 2·75 만 74·75 만의 사유(E7 71·E7b 3·E6 1)", len(el75) == 94 and len(el75 & i76) == 20 and len(i76 - el75) == 2 and len(el75 - i76) == 74
    and eq(dict(Counter(k for x in rows if x["in75_eligible"] and not x.get("eligible") for k in x["reasons"])), {"E7_no_control_position": 71, "E7b_c_support_outside_crop": 3, "E6_b_support_overlaps_element": 1})
    and all(x["in75_eligible"] == (x["i"] in el75) for x in rows))
# ⑤ C 자리 진단·판 선정
e7 = [x for x in rows if "E7_no_control_position" in x["reasons"]]
grp("C 자리 진단: E7 254장 전부 한 번씩·어느 위치에도 없음 214·탐색 틈 40", sorted(x["i"] for x in cs["rows"]) == sorted(x["i"] for x in e7)
    and cs["summary"]["n_E7"] == 254 and cs["summary"]["no_space"] == sum(1 for x in cs["rows"] if not x["has_space"]) == 214 and cs["summary"]["has_space"] == 40)
grp("C 자리 진단 스크립트·입력 해시 = 기록", cs["hash_bindings"]["script_sha256"] == sha(R / "shadow_cspace76.py") and cs["hash_bindings"]["pairs76_json"] == sha(ROOT76 / "pairs76.json"))
mb = man["hash_bindings"]
grp("판 매니페스트 해시 9종 = 현재 파일·자동 검사 전부 참·6장(194 대 합성 3·제외 근거 3)", mb["script_sha256"] == sha(R / "make_panels76.py") and mb["shadow_pairs75"] == sha(R / "shadow_pairs75.py")
    and mb["shadow_profile76"] == sha(R / "shadow_profile76.py")
    and all(sha(ROOT76 / f) == mb[k] for k, f in (("pairs76_json", "pairs76.json"), ("pairs76_npz", "pairs76.npz"), ("prereg76_seal", "prereg76_seal.json"), ("cspace76_json", "cspace76.json")))
    and sha(ROOT75 / "real194_211" / "real_cases75.json") == mb["real_cases75_json"]

    and man["all_checks_ok"] is True and man["n"] == 6 and Counter(r["category"] for r in man["rows"]) == {"real194_vs_synthetic": 3, "excluded_no_control_position": 3})
_r194 = next(r for r in J(ROOT75 / "real194_211" / "real_cases75.json")["rows"] if r["gt"] == "194")
grp("194 저장 입력 뷰 PNG 2장(256·384) = 매니페스트·75차 기록 SHA", all(sha(ROOT75 / "real194_211" / _r194["reader_inputs"][k]["png"]) == mb[f"real194_view_{k}"] == _r194["reader_inputs"][k]["png_sha256"] for k in ("256", "384")))
grp("판 파일 6장 SHA = 매니페스트·판독 없음 표시", all((ROOT76 / "panels" / r["file"]).is_file() and sha(ROOT76 / "panels" / r["file"]) == r["sha256"] and r["readings"] is None for r in man["rows"]))
top3 = [r["i"] for r in man["similarity_ranking"][:3]]
grp("194 대 합성 3장 = 유사도 순위 상위 3(비반전·3자리·밴드 95백분위수≈147)·제외 근거 3장 = 75차 판 순서의 E7 장면", [r["i"] for r in man["rows"][:3]] == top3
    and all(not prow_ for prow_ in [prow["inverted"] for prow in (next(x for x in el if x["i"] == i) for i in top3)]) and [r["i"] for r in man["rows"][3:]] == [i for i in [r["i"] for r in J(ROOT75 / "panels" / "manifest.json")["rows"]] if "E7_no_control_position" in next(x for x in rows if x["i"] == i)["reasons"]][:3])
# ⑥ 설정 = 75차 봉인+수정록에서 K·W 만
want = dict(am75["settings_after"], K_DEPTH=0.08, W_FRAC=0.36)
grp("설정 = 75차(봉인+수정록 1)에서 K_DEPTH 0.15→0.08·W_FRAC 0.18→0.36 만 바뀜(나머지 14키 동일)", eq(pre["settings"], want) and eq(pj["settings"], want) and len(want) == 16)
print("mismatch groups", len(bad), bad if bad else "")
sys.exit(1 if bad else 0)
