"""78차 독립 재집계 — aux_rows78_eval 의 집계·판정 코드를 부르지 않고 행 파일·짝 기록·봉인에서 다시 센다(추론은 하지 않는다).
① 해시·관문·A 저장 행 동치 ② 판독 결과를 행에서 다시 분류·집계(한계·주 판정 gains/losses·McNemar·전이·보조 숫자 일치·층·기하) ③ 적격 198장을
다시 그려 저장 기록과 맞추고(결정성), 12장은 이 파일의 독립 연산으로 영향 범위 검증을 다시 한다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount78.py
불일치가 하나라도 있으면 종료 코드 1.
"""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
sys.stdout.reconfigure(encoding="utf-8")
ROOT78 = R / "_diag" / "wide_aux_rows78_20261129"
D72 = R / "_diag" / "wide_lcd_glyph72_20261128"
import candidate_paths_smoke as cps
import certify_glyph_masks as cgm
import wide_lcd_pool_72 as wp

bad = []
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def grp(name, ok):
    if not ok:
        bad.append(name)
    print(("OK   " if ok else "FAIL ") + name)


def eq(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


pre, seal, pj, e = J(ROOT78 / "prereg78_settings.json"), J(ROOT78 / "prereg78_seal.json"), J(ROOT78 / "pairs78.json"), J(ROOT78 / "eval78.json")
rows78 = jsonl(ROOT78 / "rows78.jsonl")
# ① 해시·관문
hb = e["hash_bindings"]
files = dict(script_sha256=R / "aux_rows78_eval.py", shadow_eval75=R / "shadow_eval75.py", aux_rows78=R / "aux_rows78.py", aux_rows78_build=R / "aux_rows78_build.py",
             pairs_json=ROOT78 / "pairs78.json", pairs_npz=ROOT78 / "pairs78.npz", rows78=ROOT78 / "rows78.jsonl", prereg78_settings=ROOT78 / "prereg78_settings.json",
             prereg78_seal=ROOT78 / "prereg78_seal.json", RDR_B_20000=D72 / "ckpt" / "RDR_B_20000.pt", curve_rows72_jsonl=D72 / "eval" / "curve_rows72.jsonl")
grp("결과 자·행·짝·봉인·체크포인트·저장 행 해시 11종 = 기록·현재 파일", set(hb) == set(files) and all(hb[k] == sha(p) for k, p in files.items()))
grp("봉인(seal) 해시 = 현재 파일(짝·설정·생성자 3종·코드 2종)", all(sha(p) == seal["hashes"][k] for k, p in (("pairs78_json", ROOT78 / "pairs78.json"), ("pairs78_npz", ROOT78 / "pairs78.npz"),
                                                                                                                 ("prereg78_settings", ROOT78 / "prereg78_settings.json"), ("synth_panel.py", R / "synth_panel.py"),
                                                                                                                 ("confuse_axis_38.py", R / "confuse_axis_38.py"), ("device_scene.py", R / "device_scene.py"),
                                                                                                                 ("aux_rows78.py", R / "aux_rows78.py"), ("aux_rows78_build.py", R / "aux_rows78_build.py"))))
grp("생성자 5종 = 봉인 해시(변경 0)·판독 전 봉인 n=198 = 적격 수", all(sha(R / k) == v for k, v in pre["generator_hashes"].items()) and seal["branch"]["n"] == 198 == pj["summary"]["n_eligible"])
g = e["gate"]
grp("평가 관문 전부 참·A 저장 동치 세 항목", all(v is True for k, v in g.items() if k != "a_equivalence") and g["a_equivalence"]["a_input_bits_equal_stored"] is True
    and g["a_equivalence"]["a_text_equal_stored"] is True and g["a_equivalence"]["a_conf_within_tol"] is True and e["smoke"] is False)
grp("짝 생성 관문 참·판독 한 번(행 수 = 198×2)", pj["gate"]["passed"] is True and len(rows78) == 396 and len({(r["arm"], r["k"]) for r in rows78}) == 396)
stored = {int(r["k"]): r for r in jsonl(D72 / "eval" / "curve_rows72.jsonl") if r["arm"] == "B" and r["step"] == 20000 and r["set"] == "val280"}
grp("A 행 판독문·conf(<=1e-6) = 72차 저장 행", all(r["text"] == stored[r["k"]]["text"] and abs(r["conf"] - stored[r["k"]]["conf"]) <= 1e-6 for r in rows78 if r["arm"] == "A"))
z = np.load(ROOT78 / "pairs78.npz")
z72 = np.load(D72 / "pool" / "wide_inputs.npz")
c72, pos = z72["crops"], {int(v): k for k, v in enumerate(z72["idx"])}
el = [x for x in pj["rows"] if x["eligible"]]
grp("npz idx = 적격 행·A 입력 = 72차 저장 크롭(비트)", [int(v) for v in z["idx"]] == [x["i"] for x in el]
    and all(bool(np.array_equal(z["a256"][j], c72[pos[x["i"]]])) for j, x in enumerate(el)) and z["a256"].shape == (198, 160, 256) and z["b256"].shape == (198, 160, 256))
# ② 판독 재집계(자체 분류·자체 McNemar·자체 LCS)
def kind_of(raw, value):
    return "exact" if raw == value else "blank" if raw == "" else "wrong_same" if len(raw) == len(value) else "wrong_short" if len(raw) < len(value) else "wrong_long"


def wc_of(raw, value, conf):
    return raw != "" and raw != value and cps.classify_v2(cps.GATE_SCORE, cps.GATE_AREA, raw, conf, dict(source="human", value=0))["stage"] == "confirmed"


def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2.0 * sum(math.comb(n, j) for j in range(min(b, c) + 1)) / 2.0 ** n))


def share(text, rowd):
    t = "".join(ch for ch in text if ch.isdigit())
    return any(t[i:i + 2] in rowd for i in range(len(t) - 1))


by = {}
for r in rows78:
    by.setdefault(r["k"], {})[r["arm"]] = r
recs = []
for x in el:
    a = by[x["i"]]
    v = a["A"]["value"]
    rec = {arm: dict(raw=a[arm]["text"], kind=kind_of(a[arm]["text"], v), exact=a[arm]["text"] == v, blank=a[arm]["text"] == "", wrong=(a[arm]["text"] != "" and a[arm]["text"] != v),
                     wc=wc_of(a[arm]["text"], v, a[arm]["conf"]), conf=a[arm]["conf"]) for arm in "AB"}
    rec.update(k=x["i"], value=v, rowd=x["row_digits"], side=x["geometry_in"]["side"].split("_")[0], inv=x["inverted"], dn=x["digit_n"], prof=x["profile"],
               hr=x["geometry_in"]["h_ratio"], rh=x["geometry_in"]["row_h"], gh=x["geometry_in"]["glu_h"], dy=x["geometry_in"]["dy_glu_h"], dx=x["geometry_in"]["dx_band_w"], ch=x["visibility"]["input_changed_px"])
    texts = [r["text"] for r in x["rows"]]
    ht = any((":" in t) or (len(t.split()) == 2 and all(p.isdigit() and len(p) == 2 for p in t.split())) for t in texts)
    hd = any(("-" in t) or ("." in t) for t in texts)
    rec["rs"] = "both" if (ht and hd) else "time_only" if ht else "date_only"
    recs.append(rec)
res = e["results"]
Aw = [r for r in recs if not r["A"]["exact"]]
gains = [r for r in Aw if r["B"]["exact"]]
losses = [r for r in recs if r["A"]["exact"] and not r["B"]["exact"]]
p = mcn(len(gains), len(losses))
verdict = "supported" if (len(gains) > len(losses) and p < 0.05) else ("direction_only" if len(gains) > len(losses) else "not_supported")
bw = [r for r in Aw if not r["B"]["exact"]]
grp(f"한계 분포(A 정답 {sum(r['A']['exact'] for r in recs)}·B 정답 {sum(r['B']['exact'] for r in recs)}·오답·빈·높은 확신 오독·종류) = 기록",
    all(res["marginal"][arm]["exact"] == sum(r[arm]["exact"] for r in recs) and res["marginal"][arm]["wrong"] == sum(r[arm]["wrong"] for r in recs)
        and res["marginal"][arm]["blank"] == sum(r[arm]["blank"] for r in recs) and res["marginal"][arm]["wrong_confident"] == sum(r[arm]["wc"] for r in recs)
        and eq(res["marginal"][arm]["kinds"], dict(Counter(r[arm]["kind"] for r in recs))) for arm in "AB"))
grp(f"주 판정 gains {len(gains)} losses {len(losses)} p {p:.4f} {verdict}·목록 = 기록(봉인 규칙 그대로)",
    (len(gains), len(losses)) == (res["primary"]["gains"], res["primary"]["losses"]) and abs(p - res["primary"]["mcnemar_p"]) <= 1e-6 and verdict == res["primary"]["verdict"]
    and sorted(r["k"] for r in gains) == res["primary"]["gain_ids"] and sorted(r["k"] for r in losses) == res["primary"]["loss_ids"])
grp("전이(빈 출력·높은 확신 오독 신규/해소·종류 변경·판독문 변경·|dconf|) = 기록",
    res["transitions"]["blank_new"] == sum((not r["A"]["blank"]) and r["B"]["blank"] for r in recs) and res["transitions"]["blank_resolved"] == sum(r["A"]["blank"] and not r["B"]["blank"] for r in recs)
    and res["transitions"]["wrong_confident_new"] == sum((not r["A"]["wc"]) and r["B"]["wc"] for r in recs) and res["transitions"]["wrong_confident_resolved"] == sum(r["A"]["wc"] and not r["B"]["wc"] for r in recs)
    and eq(res["transitions"]["kind_changes"], dict(sorted(Counter(f'{r["A"]["kind"]}->{r["B"]["kind"]}' for r in recs if r["A"]["kind"] != r["B"]["kind"]).items())))
    and res["transitions"]["text_changed"] == sum(r["A"]["raw"] != r["B"]["raw"] for r in recs) and res["both_wrong"]["text_changed"] == sum(r["A"]["raw"] != r["B"]["raw"] for r in bw)
    and abs(res["transitions"]["conf_abs_delta_mean"] - float(np.mean([abs(r["B"]["conf"] - r["A"]["conf"]) for r in recs]))) <= 2e-6)
grp("보조 숫자 일치(A 오답 중·B 오답 중·A 일치가 B 정답으로) = 기록",
    res["aux_match"]["A_misreads"] == dict(n=len(Aw), matched=sum(share(r["A"]["raw"], r["rowd"]) for r in Aw))
    and res["aux_match"]["B_misreads"] == dict(n=len(bw), matched=sum(share(r["B"]["raw"], r["rowd"]) for r in bw))
    and res["aux_match"]["A_matched_then_B_exact"] == sum(1 for r in Aw if share(r["A"]["raw"], r["rowd"]) and r["B"]["exact"]))
st_ok = True
for key, name in (("rs", "row_set"), ("side", "side"), ("inv", "inverted"), ("dn", "digit_n")):
    g_ = {}
    for r in recs:
        g_.setdefault(str(r[key]), []).append(r)
    want = {k: dict(n=len(v), A_exact=sum(r["A"]["exact"] for r in v), B_exact=sum(r["B"]["exact"] for r in v), gains=sum((not r["A"]["exact"]) and r["B"]["exact"] for r in v),
                    losses=sum(r["A"]["exact"] and not r["B"]["exact"] for r in v)) for k, v in sorted(g_.items())}
    st_ok = st_ok and eq(want, res[f"by_{name}"])
grp("층(줄 구성·위치·반전·자릿수) n·정답·획득·상실 = 기록", st_ok)
geo = res["geometry"]
grp("기하(높이 비율·위치·입력 변화 px 분위) = 기록 행에서 재계산",
    all(abs(geo[k][s] - v) <= 1e-3 for k, col in (("h_ratio", "hr"), ("row_h_in", "rh"), ("glu_h_in", "gh"), ("dy_glu_h", "dy"), ("dx_band_w", "dx"), ("input_changed_px", "ch"))
        for s, v in zip(("min", "p5", "p50", "p95", "max"), np.quantile([r[col] for r in recs], [0, .05, .5, .95, 1]))))
grp("판정 문구·주장하지 않는 목록 = 봉인 그대로", eq(e["not_claimed"], pre["analysis"]["not_claimed"]))
# ③ 적격 198장 재렌더 대조(결정성) + 12장 독립 영향 범위 검증
import aux_rows78 as ax
import aux_rows78_build as b78

cgm.SCENE = "device"
cv2.setNumThreads(1)
pool = {r["i"]: r for r in J(D72 / "pool" / "wide_pool.json")["rows"]}
same = 0
for x in el:
    rec2, _ = b78.build_one(pool[x["i"]], c72[pos[x["i"]]])
    same += int(rec2["eligible"] and rec2["reasons"] == x["reasons"] and rec2["lcd"] == x["lcd"] and rec2["frame"]["changed_px"] == x["frame"]["changed_px"]
                 and rec2["crop256"] == x["crop256"] and rec2["overlap"] == x["overlap"] and rec2["visibility"] == x["visibility"] and rec2["row_digits"] == x["row_digits"])
grp(f"적격 198장 다시 그려 저장 기록과 같음(자격·사유·LCD/프레임/입력 차리·겹침·가시성·줄 숫자) {same}/198", same == 198)
ind_ok, ind_n = True, 0
for x in el[::16][:12]:
    A, oA, auxA, _, compA = ax.render(pool[x["i"]]["seed"], False)
    B, oB, auxB, _, compB = ax.render(pool[x["i"]]["seed"], True)
    rowsx = [r for r, q in zip(auxA, auxB) if r.get("box") and q["pattern"]]
    M = ax.pre_to_frame(oA) @ ax.lcd_to_pre(oA, compA)
    reg = np.zeros(A.shape, bool)
    for r in rowsx:
        x0, y0, x1, y1 = r["rect_body"]
        pts = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), M)[0]
        bx0, by0 = int(np.floor(pts[:, 0].min())) - 3, int(np.floor(pts[:, 1].min())) - 3
        bx1, by1 = int(np.ceil(pts[:, 0].max())) + 4, int(np.ceil(pts[:, 1].max())) + 4
        reg[max(0, by0):by1, max(0, bx0):bx1] = True
    PX0, PY0, PX1, PY1 = pool[x["i"]]["range"][:4]
    inbox = np.zeros(A.shape, bool)
    inbox[PY0:PY1, PX0:PX1] = True
    d = (A != B)
    ok = (not (d & ~reg).any()) and bool(np.array_equal(oA["stroke_plane"], oB["stroke_plane"])) and A.tobytes() == wp.wide_crop(A, pool[x["i"]]["range"]).tobytes() is False
    ok = bool((not (d & ~reg).any()) and np.array_equal(oA["stroke_plane"], oB["stroke_plane"]) and (float((reg & inbox).sum() / max(1, reg.sum())) >= 0.5)
              and not (reg & (oA["stroke_plane"] > 0)).any() and hashlib.sha256(A.tobytes()).hexdigest() == pool[x["i"]]["gray_sha256"])
    ind_ok = ind_ok and ok
    ind_n += 1
grp(f"독립 영향 범위 검증(12장 — 상자의 프레임 외접 상자 +3px 안에서만 변화·획 평면 동치·가시·획 비겹침·A = 저장) {ind_n}장", ind_ok and ind_n == 12)
man = J(ROOT78 / "panels" / "manifest.json") if (ROOT78 / "panels" / "manifest.json").is_file() else None
if man is not None:
    mb = man["hash_bindings"]
    grp("판 매니페스트 해시 = 현재 파일·자동 검사 전부 참·최대 6장", mb["script_sha256"] == sha(R / "make_panels78.py") and mb["pairs78_json"] == sha(ROOT78 / "pairs78.json")
         and mb["eval78_json"] == sha(ROOT78 / "eval78.json") and mb["prereg78_seal"] == sha(ROOT78 / "prereg78_seal.json") and man["all_checks_ok"] is True and 0 < man["n"] <= 6)
    grp("판 파일 SHA = 매니페스트", all(sha(ROOT78 / "panels" / r["file"]) == r["sha256"] for r in man["rows"]))
print("mismatch groups", len(bad), bad if bad else "")
sys.exit(1 if bad else 0)
