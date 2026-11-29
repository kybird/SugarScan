"""79차 독립 재집계 — eval_wide_regions79 의 집계·판정 코드를 부르지 않고 결과 JSON·행 파일·72차 저장 행에서 다시 센다
(고정 규칙 classify_v2 만 공용으로 부른다). 추론은 하지 않는다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount79.py [_diag/wide_vertical_regions79_20261129/eval]
불일치가 하나라도 있으면 종료 코드 1. 연기 폴더도 읽는다(reader79_smoke.json).
분모 — 보호 합성 val280 280·사람 위치 실촬 553·실경로 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·보호 음성 288(종별 96),
팔 B256(72차 B20K 저장 행 재집계)·G 5K/10K/20K."""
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
d = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else R / "_diag" / "wide_vertical_regions79_20261129" / "eval"
D72 = R / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
D71 = R / "_diag" / "reader_budget_curve71_20261128" / "eval"
D79 = R / "_diag" / "wide_vertical_regions79_20261129"
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
B = "B256"
AKS = (B,) + tuple(f"G_{p}" for p in ("5000", "10000", "20000"))
KINDS = ("no_meter", "off_lcd", "code")
KEYS = ("blank", "exact", "wrong", "more_digits", "fewer_digits", "first_missing", "last_missing")
bad = []
r = J(d / ("reader79_smoke.json" if (d / "reader79_smoke.json").is_file() and not (d / "reader79.json").is_file() else "reader79.json"))
SMOKE = bool(r["smoke"])
NN = dict(val280=280, human=553, real=2745, neg=96)
if SMOKE:
    lim = int(r["human553"]["G_20000"]["raw"]["n"])
    NN = dict(val280=min(280, lim), human=lim, real=lim, neg=min(96, lim))
tr79, pre79, r72 = J(D79 / "train79.json"), J(D79 / "prereg79.json"), J(E72 / "reader72.json")
wrows = {x["i"]: x for x in J(D72 / "pool" / "wide_pool.json")["rows"]}


def grp(name, ok):
    if not ok:
        bad.append(name)
    print(("OK   " if ok else "FAIL ") + name)


def flags(texts, values):
    out = []
    for raw, g in zip(texts, values):
        raw = ("" if raw is None else str(raw)).strip()
        g = "" if g is None else str(g)
        f = dict(blank=raw == "", exact=raw == g, wrong=(raw != "" and raw != g), more_digits=len(raw) > len(g), fewer_digits=(raw != "" and len(raw) < len(g)))
        f["first_missing"] = bool(raw and g and raw != g and len(raw) == len(g) - 1 and raw == g[1:])
        f["last_missing"] = bool(raw and g and raw != g and len(raw) == len(g) - 1 and raw == g[:-1])
        out.append(f)
    return out


def met(fl):
    return dict(n=len(fl), **{k: sum(1 for f in fl if f[k]) for k in KEYS})


def strat(items, fl, keyf):
    out = {}
    for it, f in zip(items, fl):
        dd = out.setdefault(str(keyf(it)), dict(n=0, exact=0, wrong=0, blank=0))
        dd["n"] += 1
        dd["exact"] += int(f["exact"])
        dd["wrong"] += int(f["wrong"])
        dd["blank"] += int(f["blank"])
    return dict(sorted(out.items()))


def eq(a, b):
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def td(i):
    return any(("time" in e["kind"] or "date" in e["kind"]) and e["included"] for e in wrows[i]["elements"])


def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else float(min(1.0, 2.0 * sum(math.comb(n, j) for j in range(min(b, c) + 1)) / 2.0 ** n))


# ① 해시·관문·학습 기록
hb_ = r["hash_bindings"]
files = dict(script_sha256=R / "eval_wide_regions79.py", eval_wide_glyph_72=R / "eval_wide_glyph_72.py", wide_regions79=R / "wide_regions79.py", train79_json=D79 / "train79.json",
             prereg79_json=D79 / "prereg79.json", curve_rows79=d / "curve_rows79.jsonl", human_rows79=d / "human_rows79.jsonl", neg_rows79=d / "neg_rows79.json",
             reader72_json=E72 / "reader72.json", human553_wide_npz=E72 / "human553_wide.npz", real_wide_crops_npz=E72 / "real_wide_crops.npz", neg_wide_crops_npz=E72 / "neg_wide_crops.npz",
             wide_inputs_npz=D72 / "pool" / "wide_inputs.npz", curve_rows72=E72 / "curve_rows72.jsonl", human_rows72=E72 / "human_rows72.jsonl",
             rows_real72_B_20000=E72 / "rows_real72_B_20000.jsonl", neg_rows72=E72 / "neg_rows72.json")
files.update({f"RDR_G_{p}": D79 / "ckpt" / f"RDR_G_{p}.pt" for p in ("5000", "10000", "20000")})
files.update({f"rows_real79_{ak}": d / f"rows_real79_{ak}.jsonl" for ak in AKS if ak != B})
grp(f"결과 자·행·체크포인트·봉인·72차 저장 파일 해시 {len(files)}종 = 기록·현재 파일", set(hb_) == set(files) and all(hb_[k] == sha(p) for k, p in files.items()))
grp("평가 관문 전부 참·smoke 표시 일치", all(v is True for v in r["gate"].values()) and r["smoke"] is SMOKE)
g79 = tr79["gate"]
grp("학습 기록 — 하위 조건 전부 참(control_status·passed 제외)·제어 5K 텐서 동치·G 20K updates", all(v is True for k, v in g79.items() if k not in ("control_status", "passed")) and g79["control_status"] == "identical"
    and tr79["control"]["n_equal"] == tr79["control"]["n"] and tr79["control"]["max_abs"] == 0.0 and tr79["arm_G"]["updates"] == 20000 and tr79["smoke"] is False)
b72 = J(D72 / "train72.json")["arms"]["B"]
grp("G 팔 = 72차 B 와 같은 초기 텐서·입력 해시·target 해시·노출(.gt 포함)", tr79["arm_G"]["init_sha256"] == b72["init_sha256"] and tr79["arm_G"]["input_sha256"] == b72["input_sha256"]
    and tr79["arm_G"]["target_sha256"] == b72["target_sha256"] and tr79["arm_G"]["exposures"] == b72["exposures"])
# ② 보호 합성 val280 — 팔별(행·층)
crow = jsonl(d / "curve_rows79.jsonl")
grp("곡선 행 키 중복 0", len({(x["arm"], x["set"], x["k"]) for x in crow}) == len(crow))
va = [int(i) for i in np.load(D72 / "pool" / "wide_inputs.npz")["idx"] if wrows[int(i)]["split"] == "val"][:NN["val280"]]
vb72 = [x for x in jsonl(E72 / "curve_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000 and x["set"] == "val280"]
vb72 = vb72[:NN["val280"]] if SMOKE else vb72
for ak, rs in ((B, vb72),) + tuple((f"G_{p}", [x for x in crow if x["arm"] == f"G_{p}" and x["set"] == "val280"]) for p in ("5000", "10000", "20000")):
    fl = flags([x["text"] for x in rs], [x["value"] for x in rs])
    st = r["synthetic_val280"][ak]
    grp(f"보호 280 {ak} 행 순서·n·exact·오답·빈·자릿수", [x.get("k", x.get("i")) for x in rs] == va and met(fl)["n"] == NN["val280"] and eq(met(fl), st["raw"]))
    grp(f"보호 280 {ak} 층(회전·날짜/시간·프로파일·자릿수·클립)", eq(strat(rs, fl, lambda x: wrows[x["k"]]["rot"]), st["by_rot"])
         and eq(strat(rs, fl, lambda x: "time_or_date_included" if td(x["k"]) else "without"), st["by_time_date"]) and eq(strat(rs, fl, lambda x: wrows[x["k"]]["profile"]), st["by_profile"])
         and eq(strat(rs, fl, lambda x: len(str(x["value"]))), st["by_digit_n"]) and eq(strat(rs, fl, lambda x: "clipped" if any(wrows[x["k"]]["clipped"]) else "unclipped"), st["by_clipped"]))
# ③ 사람 553 — 팔별
hrows = jsonl(d / "human_rows79.jsonl")
hrows72_B = [x for x in jsonl(E72 / "human_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000]
hrows72_S = hrows72_B[:NN["human"]] if SMOKE else hrows72_B
for ak, rs in ((B, hrows72_S),) + tuple((f"G_{p}", [x for x in hrows if x["arm"] == f"G_{p}"]) for p in ("5000", "10000", "20000")):
    fl = flags([x["text"] for x in rs], [x["gt"] for x in rs])
    st = r["human553"][ak]
    grp(f"사람 553 {ak} n·exact·오답·빈·자릿수·코퍼스·자릿수 층", eq(met(fl), st["raw"]) and met(fl)["n"] == NN["human"] and eq(strat(rs, fl, lambda x: x["corpus"]), st["by_corpus"]) and eq(strat(rs, fl, lambda x: len(x["gt"])), st["by_digit_n"]))
grp("사람 553 행 id 순서 = 72차 저장 행", [x["id"] for x in hrows if x["arm"] == "G_20000"] == [x["id"] for x in hrows72_S])
# ④ 실경로 — 고정 문턱 classify_v2 로 재계산
rows72B = jsonl(E72 / "rows_real72_B_20000.jsonl")
rows72B_S = rows72B[:NN["real"]] if SMOKE else rows72B
b2 = {x["id"]: x for x in rows72B}
jr = lambda x: cps.classify_v2(x["detector_score"], x["detector_fraction"], x["text"], x["conf"], dict(source=x["source"], value=x["gt"]))
jneg = lambda x: cps.classify_v2(x["score"], x["fraction"], x["text"], x["conf"], dict(source="synthetic_negative", value=None))


def agg_rec(rows_):
    out = {}
    for c in ("datumo", "dc238"):
        rs = [x for x in rows_ if x["corpus"] == c]
        posr, trp = [x for x in rs if x["positive"]], [x for x in rs if not x["positive"]]
        jj = [jr(x) for x in posr]
        fl = flags([x["text"] for x in posr], [x["gt"] for x in posr])
        out[c] = dict(n=len(rs), positive=dict(n=len(posr), correct=sum(x["outcome"] == "correct" for x in jj), wrong=sum(x["outcome"] == "wrong" for x in jj),
                                               unconfirmed=sum(x["outcome"] == "unconfirmed" for x in jj), stage=dict(Counter(x["stage"] for x in jj))), raw=met(fl),
                      trap=dict(n=len(trp), confirmed=sum(jr(x)["stage"] == "confirmed" for x in trp)))
    out["real"] = dict(correct=out["datumo"]["positive"]["correct"] + out["dc238"]["positive"]["correct"], wrong=out["datumo"]["positive"]["wrong"] + out["dc238"]["positive"]["wrong"])
    return out


for ak in AKS:
    if ak == B:
        continue
    real = jsonl(d / f"rows_real79_{ak}.jsonl")
    ids = [x["id"] for x in real]
    grp(f"실경로 행 {ak} {NN['real']:,}·id 중복 0·검출 필드 = 72차 B20K 저장 행", len(real) == NN["real"] == len(set(ids)) and all(
        x["detector_score"] == b2[x["id"]]["detector_score"] and x["detector_fraction"] == b2[x["id"]]["detector_fraction"]
        and x["pred_box_display"] == b2[x["id"]]["pred_box_display"] and (x["corpus"], x["positive"], x["gt"], x["source"]) ==
        (b2[x["id"]]["corpus"], b2[x["id"]]["positive"], b2[x["id"]]["gt"], b2[x["id"]]["source"]) for x in real))
    grp(f"실경로 {ak} 재집계 = reader79 기록", eq(agg_rec(real), r["real_path"][ak]))
grp("실경로 B256 재집계 = 72차 저장 행 = reader72 기록(같은 하위 키 datumo·dc238·real)", eq(agg_rec(rows72B_S), r["real_path"][B])
    and (SMOKE or eq(agg_rec(rows72B_S), {k: r72["real_path"]["B"]["20000"][k] for k in ("datumo", "dc238", "real")})))     # reader72 의 B 실경로에는 부속 키 raw_exact 도 있다 — 79차 평가와 같은 하위 집합으로 맞춘다
if not SMOKE:
    grp("정본 분모 — Datumo 2,507·DC238 238(양성 207+함정 31)", agg_rec(rows72B)["datumo"]["n"] == 2507 and agg_rec(rows72B)["dc238"]["n"] == 238
         and agg_rec(rows72B)["dc238"]["positive"]["n"] == 207 and agg_rec(rows72B)["dc238"]["trap"]["n"] == 31)
# ⑤ 보호 음성 288 — 팔별 재계산
neg79 = J(d / "neg_rows79.json")["neg_out"]
neg72o = J(E72 / "neg_rows72.json")["neg_out"]


def agg_neg_rec(rows_):
    jj = [jneg(x) for x in rows_]
    return dict(n=len(jj), confirmed=sum(x["stage"] == "confirmed" for x in jj), rejected=sum(x["outcome"] == "rejected" for x in jj),
                gate_pass=sum(x["stage"] != "detector_gate" for x in jj), stage=dict(Counter(x["stage"] for x in jj)),
                confirmed_seeds=[x["seed"] for x, y in zip(rows_, jj) if y["stage"] == "confirmed"])


for ak in AKS:
    if ak == B:
        continue
    tot = 0
    for kind in KINDS:
        rr = [dict(seed=x["seed"], score=x["score"], fraction=x["fraction"], text=x[ak]["text"], conf=x[ak]["conf"]) for x in neg79[kind]]
        t2 = r["negatives"][ak][kind]
        jj = [jneg(x) for x in rr]
        ok = (t2["n"], t2["confirmed"], t2["rejected"], t2["gate_pass"], t2["stage"]) == (NN["neg"], sum(x["stage"] == "confirmed" for x in jj), sum(x["outcome"] == "rejected" for x in jj),
                                                                                          sum(x["stage"] != "detector_gate" for x in jj), dict(Counter(x["stage"] for x in jj)))
        ok = ok and t2["confirmed_seeds"] == [x["seed"] for x, y in zip(rr, jj) if y["stage"] == "confirmed"]
        grp(f"보호 음성 {kind} {ak}", ok)
        tot += t2["confirmed"]
    grp(f"보호 음성 합 {ak}", r["negatives"][ak]["total_confirmed"] == tot)
grp("대조 B256 음성 = 72차 저장 B_20000 재계산 = reader72 기록", eq({k: agg_neg_rec([dict(seed=x["seed"], score=x["score"], fraction=x["fraction"], text=x["B_20000"]["text"], conf=x["B_20000"]["conf"]) for x in neg72o[k][:NN["neg"]]]) for k in KINDS}
                                                                     | {"total_confirmed": sum(agg_neg_rec([dict(seed=x["seed"], score=x["score"], fraction=x["fraction"], text=x["B_20000"]["text"], conf=x["B_20000"]["conf"]) for x in neg72o[k][:NN["neg"]]])["confirmed"] for k in KINDS)}, r["negatives"][B])
     and (SMOKE or eq(r["negatives"][B], r72["negatives"]["B"]["20000"])))
grp("음성 행 입력 = 72차 저장(점수·면적·seed, 종별 96)", all(len(neg79[k]) == NN["neg"] and all(x["score"] == neg72o[k][j]["score"] and x["fraction"] == neg72o[k][j]["fraction"] and x["seed"] == neg72o[k][j]["seed"]
                                                                                                 for j, x in enumerate(neg79[k])) for k in KINDS))
# ⑥ 짝 전이(20K G 대 B256)·⑦ 판정 재적용
def trans_(base, cur, key, ex):
    b = {key(x): ex(x) for x in base}
    c = {key(x): ex(x) for x in cur}
    return dict(n=len(b), gained=sum(c[k] and not b[k] for k in b), lost=sum(b[k] and not c[k] for k in b))


hw = {ak: [x for x in hrows if x["arm"] == ak] for ak in AKS if ak != B}
vw = {ak: [x for x in crow if x["arm"] == ak and x["set"] == "val280"] for ak in AKS if ak != B}
rw20 = jsonl(d / "rows_real79_G_20000.jsonl")[:NN["real"]]
isdp = lambda x: x["corpus"] == "datumo"
isdcp = lambda x: x["corpus"] == "dc238" and x["positive"]
negzip = {k: list(zip(neg72o[k][:NN["neg"]], neg79[k][:NN["neg"]])) for k in KINDS}
pd = dict(
    human_exact=trans_(hrows72_S, hw["G_20000"], lambda x: x["id"], lambda x: x["text"] == x["gt"]),
    val280_exact=trans_(vb72, vw["G_20000"], lambda x: x["k"], lambda x: x["text"] == x["value"]),
    datumo_correct=trans_([x for x in rows72B_S if isdp(x)], [x for x in rw20 if isdp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
    datumo_wrong=trans_([x for x in rows72B_S if isdp(x)], [x for x in rw20 if isdp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"),
    dc238_positive_correct=trans_([x for x in rows72B_S if isdcp(x)], [x for x in rw20 if isdcp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
    dc238_positive_wrong=trans_([x for x in rows72B_S if isdcp(x)], [x for x in rw20 if isdcp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"),
    negatives={k: dict(n=len(neg72o[k][:NN["neg"]]), new_confirmed=sum(1 for bx, wx in negzip[k] if bx["B_20000"]["stage"] != "confirmed" and wx["G_20000"]["stage"] == "confirmed"),
                       recovered_confirmed=sum(1 for bx, wx in negzip[k] if bx["B_20000"]["stage"] == "confirmed" and wx["G_20000"]["stage"] != "confirmed")) for k in KINDS})
pd["negatives"]["total"] = dict(new_confirmed=sum(v["new_confirmed"] for k, v in pd["negatives"].items() if k in KINDS),
                                recovered_confirmed=sum(v["recovered_confirmed"] for k, v in pd["negatives"].items() if k in KINDS))
grp("짝 전이(20K G 대 B256) = 기록", eq(pd, r["paired_vs_72B"]))
hB = met(flags([x["text"] for x in hrows72_S], [x["gt"] for x in hrows72_S]))["exact"]
hG = met(flags([x["text"] for x in hw["G_20000"]], [x["gt"] for x in hw["G_20000"]]))["exact"]
vB = met(flags([x["text"] for x in vb72], [x["value"] for x in vb72]))["exact"]
vG = met(flags([x["text"] for x in vw["G_20000"]], [x["value"] for x in vw["G_20000"]]))["exact"]
nB = sum(1 for k in KINDS for x in neg72o[k][:NN["neg"]] if x["B_20000"]["stage"] == "confirmed")
nG = sum(1 for k in KINDS for x in neg79[k][:NN["neg"]] if x["G_20000"]["stage"] == "confirmed")
rB, rG = agg_rec(rows72B_S), agg_rec(rw20)
pe = pd["human_exact"]
p_m = mcn(pe["gained"], pe["lost"])
cond = dict(c1a_human553_raw_exact_gain_ge_28=bool(hG - hB >= 28), c1b_human553_mcnemar_p_lt_0_05=bool(p_m < 0.05),
            c2_datumo_confirmed_correct_increases=bool(rG["datumo"]["positive"]["correct"] > rB["datumo"]["positive"]["correct"]),
            c3a_datumo_confirmed_wrong_not_increases=bool(rG["datumo"]["positive"]["wrong"] <= rB["datumo"]["positive"]["wrong"]),
            c3b_dc238_confirmed_wrong_not_increases=bool(rG["dc238"]["positive"]["wrong"] <= rB["dc238"]["positive"]["wrong"]),
            c4_dc238_positive_confirmed_correct_not_decreases=bool(rG["dc238"]["positive"]["correct"] >= rB["dc238"]["positive"]["correct"]),
            c5_val280_exact_not_decreases=bool(vG >= vB), c6a_negatives_confirmed_not_increases=bool(nG <= nB),
            c6b_dc238_trap_confirmed_not_increases=bool(rG["dc238"]["trap"]["confirmed"] <= rB["dc238"]["trap"]["confirmed"]))
cond["all_pass"] = all(cond.values())
grp(f"후보 조건(20K G 대 B256, 카드 문구 그대로) 재적용 = 기록 — 사람 {hB}→{hG}(+{hG - hB})·짝 {pe['gained']}/{pe['lost']}·p {p_m:.6f}", cond == r["candidate"]
    and abs(p_m - r["mcnemar"]["p"]) <= 1e-6 and r["mcnemar"]["human553_gained"] == pe["gained"] and r["mcnemar"]["human553_lost"] == pe["lost"])
c71 = J(D71 / "curve71.json")
grp("참고선 71차 좁은 리더 b0 20K = curve71.json 재조회", r["reference_narrow_71"]["val280_exact"] == c71["curves"]["b0"]["20000"]["val280"]["exact"]
     and r["reference_narrow_71"]["human553_exact"] == c71["curves"]["b0"]["20000"]["human553"]["exact"])
grp("판정 문구 = 학습 전 봉인(prereg79) 그대로", r["judge_rule"] == pre79["judge"])
print("mismatch groups", len(bad), bad if bad else "")
sys.exit(1 if bad else 0)
