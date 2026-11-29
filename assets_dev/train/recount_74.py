"""74차 저장 행 독립 재집계 — eval_wide_res74 의 요약·판정 코드를 부르지 않고 결과 JSON·행 파일·72차 저장 행·원 입력에서 다시 센다
(고정 규칙 classify_v2 만 공용으로 부른다). 추론은 하지 않는다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_74.py _diag/wide_lcd_resolution74_20261128/eval
불일치가 하나라도 있으면 종료 코드 1. 연기 폴더도 읽는다(reader74_smoke.json).
분모 — 보호 합성 val280 280·사람 위치 실촬 553·실경로 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·보호 음성 288(종별 96),
팔 B256(72차 B20K 저장 행 재집계)·B384up(20K 확대 짝 대조)·R 5K/10K/20K(384 직접)."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
sys.stdout.reconfigure(encoding="utf-8")
d = Path(sys.argv[1]).resolve()
D74 = R / "_diag" / "wide_lcd_resolution74_20261128"
D72 = R / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
E71 = R / "_diag" / "reader_budget_curve71_20261128" / "eval"
ORACLE = R / "_diag" / "oracle_split_20261124" / "rows_oracle.jsonl"
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
B, UP = "B256", "B384up"
AKS = (B, UP) + tuple(f"R_{p}" for p in ("5000", "10000", "20000"))
KINDS = ("no_meter", "off_lcd", "code")
KEYS = ("blank", "exact", "wrong", "more_digits", "fewer_digits", "first_missing", "last_missing")
bad = []
r = J(d / ("reader74_smoke.json" if (d / "reader74_smoke.json").is_file() and not (d / "reader74.json").is_file() else "reader74.json"))
SMOKE = bool(r["smoke"])
NN = dict(val280=280, human=553, real=2745, neg=96)
if SMOKE:
    lim = int(r["human553"]["R_20000"]["raw"]["n"])
    NN = dict(val280=min(280, lim), human=lim, real=lim, neg=min(96, lim))
tr74, pre74, r72 = J(D74 / "train74.json"), J(D74 / "prereg74.json"), J(E72 / "reader72.json")
wrows = {x["i"]: x for x in J(D72 / "pool" / "wide_pool.json")["rows"]}
orc = {x["id"]: x for x in jsonl(ORACLE) if x.get("limit") and x.get("verify", {}).get("band_box")}


def clipped_h(i):
    x0, y0, x1, y1 = orc[i]["verify"]["band_box"]
    w_, h_ = x1 - x0, y1 - y0
    return "clipped" if (x0 - .35 * w_ < 0 or y0 - .75 * h_ < 0 or x1 + .35 * w_ > orc[i]["disp_w"] or y1 + .75 * h_ > orc[i]["disp_h"]) else "unclipped"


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

# ① 해시·관문·학습 기록
hb_ = r["hash_bindings"]
files = dict(script_sha256=R / "eval_wide_res74.py", eval_wide_glyph_72=R / "eval_wide_glyph_72.py", train74_json=D74 / "train74.json", prereg74_json=D74 / "prereg74.json",
             curve_rows74=d / "curve_rows74.jsonl", human_rows74=d / "human_rows74.jsonl", neg_rows74=d / "neg_rows74.json",
             reader72_json=E72 / "reader72.json", human553_wide_npz=E72 / "human553_wide.npz", real_wide_crops_npz=E72 / "real_wide_crops.npz", neg_wide_crops_npz=E72 / "neg_wide_crops.npz",
             wide_inputs_npz=D72 / "pool" / "wide_inputs.npz", curve_rows72=E72 / "curve_rows72.jsonl", human_rows72=E72 / "human_rows72.jsonl",
             rows_real72_B_20000=E72 / "rows_real72_B_20000.jsonl", neg_rows72=E72 / "neg_rows72.json", train72_json=D72 / "train72.json",
             train73_json=R / "_diag" / "wide_lcd_weighted73_20261128" / "train73.json", curve71_json=E71 / "curve71.json", rows_oracle=ORACLE,
             pool74_json=D74 / "pool" / "pool74.json", wide_inputs74_npz=D74 / "pool" / "wide_inputs74.npz", neg_wide_crops74_npz=D74 / "pool" / "neg_wide_crops74.npz",
             human553_wide74_npz=d / "human553_wide74.npz", real_wide_crops74_npz=d / "real_wide_crops74.npz")
files.update({f"RDR_R_{p}": D74 / "ckpt74" / f"RDR_R_{p}.pt" for p in ("5000", "10000", "20000")})
files.update({f"rows_real74_{ak}": d / f"rows_real74_{ak}.jsonl" for ak in AKS if ak != B})
grp("결과 자·입력·행 파일 해시 32종 = 기록·현재 파일", len(files) == 32 and set(hb_) == set(files) and all(hb_[k] == sha(p) for k, p in files.items()))
grp("평가 관문 전부 참·smoke 표시 일치", all(v is True for v in r["gate"].values()) and r["smoke"] is SMOKE)
g74 = tr74["gate"]
b72exp = J(D72 / "train72.json")["arms"]["B"]["exposures"]
grp("학습 기록 — 하위 조건 전부 참(control_status·passed 제외)·지터 수락·거절 수 = 72차 B·target 해시 같음·제어 5K 동치 34/34(gt 카운터 기록 누락은 학습 자 오류 — 순서 동일성은 위 조건들로 증명)", 
    all(v is True for k, v in g74.items() if k not in ("control_status", "passed", "exposures_eq_72B")) and g74["control_status"] == "identical"
    and tr74["control"]["n_equal"] == tr74["control"]["n"] == 34 and tr74["control"]["max_abs"] == 0.0 and tr74["arm_R"]["updates"] == 20000 and tr74["smoke"] is False
    and all(tr74["arm_R"]["exposures"].get(k2) == v2 for k2, v2 in b72exp.items() if k2 != "gt") and "gt" not in tr74["arm_R"]["exposures"])
# ② 보호 합성 val280 — 팔별(행·층)
crow = jsonl(d / "curve_rows74.jsonl")
grp("곡선 행 키 중복 0", len({(x["arm"], x["set"], x["k"]) for x in crow}) == len(crow))
va = [int(i) for i in __import__("numpy").load(D74 / "pool" / "wide_inputs74.npz")["idx"] if wrows[int(i)]["split"] == "val"][:NN["val280"]]
for ak in AKS:
    if ak == B:
        continue
    rs = [x for x in crow if x["arm"] == ak and x["set"] == "val280"]
    fl = flags([x["text"] for x in rs], [x["value"] for x in rs])
    st = r["synthetic_val280"][ak]
    grp(f"보호 280 {ak} 행 순서·n·exact·오답·빈·자릿수", [x["k"] for x in rs] == va and met(fl)["n"] == NN["val280"] and eq(met(fl), st["raw"]))
    grp(f"보호 280 {ak} 층(회전·날짜/시간·프로파일·자릿수·클립)", eq(strat(rs, fl, lambda x: wrows[x["k"]]["rot"]), st["by_rot"])
         and eq(strat(rs, fl, lambda x: "time_or_date_included" if td(x["k"]) else "without"), st["by_time_date"]) and eq(strat(rs, fl, lambda x: wrows[x["k"]]["profile"]), st["by_profile"])
         and eq(strat(rs, fl, lambda x: len(str(x["value"]))), st["by_digit_n"]) and eq(strat(rs, fl, lambda x: "clipped" if any(wrows[x["k"]]["clipped"]) else "unclipped"), st["by_clipped"]))

# ③ 사람 553 — 팔별
hrows = jsonl(d / "human_rows74.jsonl")
hz = np.load(E72 / "human553_wide.npz")
hz74 = np.load(d / "human553_wide74.npz")
grp("사람 npz 256·384 크기·행 id 순서 = 72차 저장 npz", hz["crops"].shape == (len(hz["id"]), 160, 256) and hz74["crops"].shape == (NN["human"], 240, 384)
     and [x["id"] for x in hrows if x["arm"] == "R_5000"] == [str(s) for s in hz["id"]][:NN["human"]])
hrows72 = jsonl(E72 / "human_rows72.jsonl")
hrows72_B = [x for x in hrows72 if x["arm"] == "B" and x["step"] == 20000]
hrows72_S = hrows72_B[:NN["human"]] if SMOKE else hrows72_B
for ak in AKS:
    if ak == B:
        continue
    rs = [x for x in hrows if x["arm"] == ak]
    fl = flags([x["text"] for x in rs], [x["gt"] for x in rs])
    st = r["human553"][ak]
    grp(f"사람 553 {ak} n·exact·오답·빈·자릿수", eq(met(fl), st["raw"]) and met(fl)["n"] == NN["human"])
    grp(f"사람 553 층 {ak} 코퍼스·자릿수·클립", eq(strat(rs, fl, lambda x: x["corpus"]), st["by_corpus"])
         and eq(strat(rs, fl, lambda x: len(x["gt"])), st["by_digit_n"]) and eq(strat(rs, fl, lambda x: clipped_h(x["id"])), st["by_clipped"]))
fl = flags([x["text"] for x in hrows72_S], [x["gt"] for x in hrows72_S])
grp("대조 B256 사람 553 = 72차 저장 행 재집계(= reader72 기록, smoke 가드)", eq(met(fl), r["human553"][B]["raw"]) and (SMOKE or eq(met(fl), r72["human553"]["B"]["20000"]["raw"])) and met(fl)["n"] == NN["human"])
# ④ 실경로 — 고정 문턱 classify_v2 로 재계산
rows72B = jsonl(E72 / "rows_real72_B_20000.jsonl")
rows72B_S = rows72B[:NN["real"]] if SMOKE else rows72B
rows70 = {x["id"]: x for x in jsonl(E71 / "rows_real71_b0_5000.jsonl")}
b2 = {x["id"]: x for x in rows72B}
jr = lambda x: cps.classify_v2(x["detector_score"], x["detector_fraction"], x["text"], x["conf"], dict(source=x["source"], value=x["gt"]))
jneg = lambda x: cps.classify_v2(x["score"], x["fraction"], x["text"], x["conf"], dict(source="synthetic_negative", value=None))
pc69 = J(R / "_diag/reader_codeblank69_20261127/eval/protected_cache69.json")["neg"]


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
    out["real"] = dict(correct=out["datumo"]["positive"]["correct"] + out["dc238"]["positive"]["correct"],
                       wrong=out["datumo"]["positive"]["wrong"] + out["dc238"]["positive"]["wrong"])
    return out


def raw_exact_rec(rows_):
    posr = [x for x in rows_ if x["positive"]]
    fl = flags([x["text"] for x in posr], [x["gt"] for x in posr])
    return dict(real_pos=sum(jr(x)["raw_correct"] for x in posr), first_missing=sum(f["first_missing"] for f in fl),
                last_missing=sum(f["last_missing"] for f in fl), more_digits=sum(f["more_digits"] for f in fl), blank=sum(f["blank"] for f in fl))


for ak in AKS:
    if ak == B:
        continue
    real = jsonl(d / f"rows_real74_{ak}.jsonl")
    ids = [x["id"] for x in real]
    grp(f"실경로 행 {ak} {NN['real']:,}·id 중복 0·검출 필드 = 72차 B20K 저장 행", len(real) == NN["real"] == len(set(ids)) and all(
        x["detector_score"] == b2[x["id"]]["detector_score"] and x["detector_fraction"] == b2[x["id"]]["detector_fraction"]
        and x["pred_box_display"] == b2[x["id"]]["pred_box_display"] and (x["corpus"], x["positive"], x["gt"], x["source"]) ==
        (b2[x["id"]]["corpus"], b2[x["id"]]["positive"], b2[x["id"]]["gt"], b2[x["id"]]["source"]) for x in real))
    grp(f"실경로 {ak} 재집계 = reader74 기록", eq({**agg_rec(real), "raw_exact": raw_exact_rec(real)}, r["real_path"][ak]))
grp("실경로 B256 재집계 = 72차 저장 행 = reader72 기록", eq({**agg_rec(rows72B_S), "raw_exact": raw_exact_rec(rows72B_S)}, r["real_path"][B])
     and (SMOKE or eq({**agg_rec(rows72B_S), "raw_exact": raw_exact_rec(rows72B_S)}, r72["real_path"]["B"]["20000"])))
grp("72차 B20K 저장 행 검출 필드 = 71차 b0 5K 저장 행", all(
    x["detector_score"] == rows70[x["id"]]["detector_score"] and x["detector_fraction"] == rows70[x["id"]]["detector_fraction"]
    and x["pred_box_display"] == rows70[x["id"]]["pred_box_display"] and (x["corpus"], x["positive"], x["gt"], x["source"]) ==
    (rows70[x["id"]]["corpus"], rows70[x["id"]]["positive"], rows70[x["id"]]["gt"], rows70[x["id"]]["source"]) for x in rows72B))
if not SMOKE:
    grp("정본 분모 — Datumo 2,507·DC238 238(양성 207+함정 31)", agg_rec(rows72B)["datumo"]["n"] == 2507 and agg_rec(rows72B)["dc238"]["n"] == 238
         and agg_rec(rows72B)["dc238"]["positive"]["n"] == 207 and agg_rec(rows72B)["dc238"]["trap"]["n"] == 31)

# ⑤ 보호 음성 288 — 팔별 재계산 + 69차 캐시 입력 일치
neg74 = J(d / "neg_rows74.json")["neg_out"]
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
        src = neg74[kind]
        kk = ak
        rr = [dict(seed=x["seed"], score=x["score"], fraction=x["fraction"], text=x[kk]["text"], conf=x[kk]["conf"]) for x in src]
        t2 = r["negatives"][ak][kind]
        jj = [jneg(x) for x in rr]
        ok = (t2["n"], t2["confirmed"], t2["rejected"], t2["gate_pass"], t2["stage"]) == (NN["neg"], sum(x["stage"] == "confirmed" for x in jj), sum(x["outcome"] == "rejected" for x in jj),
                                                                                          sum(x["stage"] != "detector_gate" for x in jj), dict(Counter(x["stage"] for x in jj)))
        ok = ok and t2["confirmed_seeds"] == [x["seed"] for x, y in zip(rr, jj) if y["stage"] == "confirmed"]
        grp(f"보호 음성 {kind} {ak}", ok)
        tot += t2["confirmed"]
    grp(f"보호 음성 합 {ak}", r["negatives"][ak]["total_confirmed"] == tot)
grp("대조 B256 음성 = 72차 저장 B_20000 재계산 = reader72 기록", eq({k: agg_neg_rec([dict(seed=x["seed"], score=x["score"], fraction=x["fraction"], text=x["B_20000"]["text"], conf=x["B_20000"]["conf"]) for x in neg72o[k][:NN["neg"]]]) for k in KINDS} | {"total_confirmed": sum(agg_neg_rec([dict(seed=x["seed"], score=x["score"], fraction=x["fraction"], text=x["B_20000"]["text"], conf=x["B_20000"]["conf"]) for x in neg72o[k][:NN["neg"]]])["confirmed"] for k in KINDS)}, r["negatives"][B])
     and (SMOKE or eq(r["negatives"][B], r72["negatives"]["B"]["20000"])))
grp("음성 행 입력 = 69차 캐시(점수·면적·seed, 종별 96)", all(len(neg74[k]) == NN["neg"] and all(x["score"] == pc69[k][j]["score"] and x["fraction"] == pc69[k][j]["fraction"] and x["seed"] == pc69[k][j]["seed"]
                                                                     for j, x in enumerate(neg74[k])) for k in KINDS))

# ⑥ 사전 고정 6장 — prereg74 봉인
pre_pc = pre74["prefixed"]
pfx = r["prefixed_cases"]
if not SMOKE:
    grp("사전 고정 6장 = prereg74 봉인(ID·정답)", set(pfx) == set(pre_pc) and all(pfx[i]["gt"] == v for i, v in pre_pc.items()))
    hum72_by = {x["id"]: x for x in hrows72_B}
    real74_by = {ak: {x["id"]: x for x in jsonl(d / f"rows_real74_{ak}.jsonl")} for ak in AKS if ak != B}
    for i, v in pre_pc.items():
        rec = pfx[i]
        hb2 = hum72_by[i]
        st = lambda t2: "blank" if not t2 else ("correct" if t2 == v else "misread")
        grp(f"사전 고정 {i}({v}) B256 사람 크롭 = 72차 저장 행", rec["human_wide"]["B256_20000"] is not None and rec["human_wide"]["B256_20000"]["text"] == hb2["text"]
             and rec["human_wide"]["B256_20000"]["conf"] == hb2["conf"] and rec["human_wide"]["B256_20000"]["status"] == st(hb2["text"]))
        for ak in AKS:
            if ak == B:
                continue
            x = next((x2 for x2 in hrows if x2["arm"] == ak and x2["id"] == i), None)
            grp(f"사전 고정 {i} {ak} 사람 크롭 = 기록", x is not None and rec["human_wide"][ak]["text"] == x["text"] and rec["human_wide"][ak]["conf"] == x["conf"]
                 and rec["human_wide"][ak]["status"] == st(x["text"]))
        if i in real74_by["R_20000"] and i in real74_by["B384up"]:
            cb = b2[i]
            jjb = jr(cb)
            grp(f"사전 고정 {i} B256 C 크롭 = 72차 저장 행·계층 재계산", rec["c_crop"]["B256_20000"]["text"] is not None and rec["c_crop"]["B256_20000"]["text"] == cb["text"]
                 and rec["c_crop"]["B256_20000"]["conf"] == cb["conf"] and rec["c_crop"]["B256_20000"]["stage"] == jjb["stage"] and rec["c_crop"]["B256_20000"]["outcome"] == jjb["outcome"]
                 and rec["c_crop"]["B256_20000"]["status"] == st(cb["text"]))
            for ak in ("B384up", "R_20000"):
                xw = real74_by[ak][i]
                B_ = jr(xw)
                grp(f"사전 고정 {i} {ak} C 크롭 = 기록·계층", rec["c_crop"][ak]["text"] == xw["text"] and rec["c_crop"][ak]["conf"] == xw["conf"]
                     and rec["c_crop"][ak]["stage"] == B_["stage"] and rec["c_crop"][ak]["outcome"] == B_["outcome"] and rec["c_crop"][ak]["status"] == st(xw["text"]))
# ⑦ 짝 전이(20K R 대 B256)·⑧ 판정 재적용
def trans_(base, cur, key, ex):
    b = {key(x): ex(x) for x in base}
    c = {key(x): ex(x) for x in cur}
    return dict(n=len(b), gained=sum(c[k] and not b[k] for k in b), lost=sum(b[k] and not c[k] for k in b))

hw = {ak: [x for x in hrows if x["arm"] == ak] for ak in AKS}
vb72 = [x for x in jsonl(E72 / "curve_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000 and x["set"] == "val280"]
vb72 = vb72[:NN["val280"]] if SMOKE else vb72
vw = {ak: [x for x in crow if x["arm"] == ak and x["set"] == "val280"] for ak in AKS}
rw20 = jsonl(d / "rows_real74_R_20000.jsonl")
rw20 = rw20[:NN["real"]] if SMOKE else rw20
isd = lambda x: x["corpus"] == "datumo"
isdc = lambda x: x["corpus"] == "dc238" and x["positive"]
negzip = {k: list(zip(neg72o[k][:NN["neg"]], neg74[k][:NN["neg"]])) for k in KINDS}
pd = dict(
    human_exact=trans_(hrows72_S, hw["R_20000"], lambda x: x["id"], lambda x: x["text"] == x["gt"]),
    val280_exact=trans_(vb72, vw["R_20000"], lambda x: x["k"], lambda x: x["text"] == x["value"]),
    datumo_correct=trans_([x for x in rows72B_S if isd(x)], [x for x in rw20 if isd(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
    datumo_wrong=trans_([x for x in rows72B_S if isd(x)], [x for x in rw20 if isd(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"),
    dc238_positive_correct=trans_([x for x in rows72B_S if isdc(x)], [x for x in rw20 if isdc(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
    dc238_positive_wrong=trans_([x for x in rows72B_S if isdc(x)], [x for x in rw20 if isdc(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"),
    negatives={k: dict(n=len(neg74[k][:NN["neg"]]), new_confirmed=sum(1 for bx, wx in negzip[k] if bx["B_20000"]["stage"] != "confirmed" and wx["R_20000"]["stage"] == "confirmed"),
                       recovered_confirmed=sum(1 for bx, wx in negzip[k] if bx["B_20000"]["stage"] == "confirmed" and wx["R_20000"]["stage"] != "confirmed")) for k in KINDS})

pd["negatives"]["total"] = dict(new_confirmed=sum(v["new_confirmed"] for k, v in pd["negatives"].items() if k in KINDS),
                                recovered_confirmed=sum(v["recovered_confirmed"] for k, v in pd["negatives"].items() if k in KINDS))
grp("짝 전이(20K R 대 B256) = 기록", eq(pd, r["paired_vs_72B"]))
# ⑧ 후보 조건 재적용 = 기록 + 참고선 71차 재조회
nB = sum(1 for k in KINDS for x in neg72o[k][:NN["neg"]] if x["B_20000"]["stage"] == "confirmed")
nR = sum(1 for k in KINDS for x in neg74[k][:NN["neg"]] if x["R_20000"]["stage"] == "confirmed")
hB = met(flags([x["text"] for x in hrows72_S], [x["gt"] for x in hrows72_S]))["exact"]
hR = met(flags([x["text"] for x in hw["R_20000"]], [x["gt"] for x in hw["R_20000"]]))["exact"]
vB = met(flags([x["text"] for x in vb72], [x["value"] for x in vb72]))["exact"]
vR = met(flags([x["text"] for x in vw["R_20000"]], [x["value"] for x in vw["R_20000"]]))["exact"]
rB, rR = agg_rec(rows72B_S), agg_rec(rw20)
cond = dict(c1_human553_raw_exact_increases=hR > hB,
            c2_datumo_confirmed_correct_increases=rR["datumo"]["positive"]["correct"] > rB["datumo"]["positive"]["correct"],
            c3a_datumo_misconfirm_not_increases=rR["datumo"]["positive"]["wrong"] <= rB["datumo"]["positive"]["wrong"],
            c3b_dc238_misconfirm_not_increases=rR["dc238"]["positive"]["wrong"] <= rB["dc238"]["positive"]["wrong"],
            c4a_dc238_positive_correct_not_decreases=rR["dc238"]["positive"]["correct"] >= rB["dc238"]["positive"]["correct"],
            c4b_val280_exact_not_decreases=vR >= vB, c5_negatives_misconfirm_not_increases=nR <= nB)
cond["all_pass"] = all(cond.values())
grp("후보 조건(20K R 대 B256, 카드 문구 그대로) 재적용 = 기록", cond == r["candidate"])
c71 = J(E71 / "curve71.json")
s71 = c71["real_path"]["b0"]["20000"]["summary"]
grp("참고선 71차 좁은 리더 b0 20K = curve71.json 재조회", r["reference_narrow_71"]["val280_exact"] == c71["curves"]["b0"]["20000"]["val280"]["exact"]
     and r["reference_narrow_71"]["human553_exact"] == c71["curves"]["b0"]["20000"]["human553"]["exact"]
     and r["reference_narrow_71"]["real_correct"] == s71["real"]["correct"] and r["reference_narrow_71"]["real_wrong"] == s71["real"]["wrong"])
print("mismatch groups", len(bad), bad if bad else "")
sys.exit(1 if bad else 0)
