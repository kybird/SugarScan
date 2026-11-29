"""73차 저장 행 독립 재집계 — eval_wide_weighted_73 의 요약·판정 코드를 부르지 않고 결과 JSON·행 파일·72차 저장 행·원 입력에서 다시 센다
(고정 규칙 classify_v2 만 공용으로 부른다). 추론은 하지 않는다. 보조 헤드 IoU 는 저장 확률 맵이 없어 대상이 아니다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_73.py _diag/wide_lcd_weighted73_20261128/eval
불일치가 하나라도 있으면 종료 코드 1. 연기(smoke) 폴더도 읽는다(reader73_smoke.json — 그 경우 분모는 앞 N 장).
분모 — 보호 합성 val280 280·사람 위치 실촬 553·실경로 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·보호 음성 288(종별 96), 가중 팔 W 5K/10K/20K, 대조 72차 B20K 저장 행."""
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
d = Path(sys.argv[1]).resolve()
D73 = R / "_diag" / "wide_lcd_weighted73_20261128"
D72 = R / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
E71 = R / "_diag" / "reader_budget_curve71_20261128" / "eval"
ORACLE = R / "_diag" / "oracle_split_20261124" / "rows_oracle.jsonl"
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
W, B = "W", "B72"
PT, KINDS = ("5000", "10000", "20000"), ("no_meter", "off_lcd", "code")
KEYS = ("blank", "exact", "wrong", "more_digits", "fewer_digits", "first_missing", "last_missing")
bad = []
r = J(d / ("reader73_smoke.json" if (d / "reader73_smoke.json").is_file() and not (d / "reader73.json").is_file() else "reader73.json"))
SMOKE = bool(r["smoke"])
NN = dict(val280=280, human=553, real=2745, neg=96)
if SMOKE:
    lim = int(r["human553"]["W"]["20000"]["raw"]["n"])
    NN = dict(val280=min(280, lim), human=lim, real=lim, neg=min(96, lim))
tr73, r72 = J(D73 / "train73.json"), J(E72 / "reader72.json")
wz = np.load(D72 / "pool" / "wide_inputs.npz")
heads_all, idx_all = wz["heads"], wz["idx"]
pos = {int(i): k for k, i in enumerate(idx_all)}
wrows = {x["i"]: x for x in J(D72 / "pool" / "wide_pool.json")["rows"]}
va = [int(i) for i in idx_all if wrows[int(i)]["split"] == "val"][:NN["val280"]]
z73 = np.load(d / "weights73.npz")
orc = {x["id"]: x for x in jsonl(ORACLE) if x.get("limit") and x.get("verify", {}).get("band_box")}


def clipped_h(i):
    x0, y0, x1, y1 = orc[i]["verify"]["band_box"]
    w_, h_ = x1 - x0, y1 - y0
    return "clipped" if (x0 - .35 * w_ < 0 or y0 - .75 * h_ < 0 or x1 + .35 * w_ > orc[i]["disp_w"] or y1 + .75 * h_ > orc[i]["disp_h"]) else "unclipped"


def td(i):
    return any(("time" in e["kind"] or "date" in e["kind"]) and e["included"] for e in wrows[i]["elements"])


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


def wsum(w, target=None):
    """세로 가중치 분포 재계산 — w: (N,H,W)."""
    n, H, Wd = w.shape
    prof = w.mean(axis=(0, 2))
    ent = float((-(w * np.log(np.clip(w, 1e-12, None))).sum(axis=1)).mean())
    d = dict(uniform_weight=round(1.0 / H, 6), mean_col_max_weight=round(float(w.max(axis=1).mean()), 6), mean_col_entropy=round(ent, 6),
             uniform_entropy=round(math.log(H), 6), mean_col_entropy_ratio=round(ent / math.log(H), 6), row_profile=[round(float(v), 6) for v in prof],
             top_rows=[int(x) for x in sorted(range(H), key=lambda x: -prof[x])[:3]], col_argmax_row_hist=[int(v) for v in np.bincount(w.argmax(axis=1).reshape(-1), minlength=H)])
    if target is not None:
        mass = (w * target).sum(axis=(1, 2))
        base = target.sum(axis=(1, 2)) / H
        has = target.any(axis=1)
        am = w.argmax(axis=1)
        hit = (target[np.arange(n)[:, None], am, np.arange(Wd)[None, :]] & has).sum()
        d.update(mass_in_target_mean=round(float(mass.mean()), 6), uniform_mass_in_target_mean=round(float(base.mean()), 6),
                 gain_mean=round(float((mass / np.maximum(base, 1e-12)).mean()), 6), gain_median=round(float(np.median(mass / np.maximum(base, 1e-12))), 6),
                 col_argmax_in_target_frac=round(float(hit / max(int(has.sum()), 1)), 6), n_cols_with_target=int(has.sum()))
    return d


# ① 해시·관문·학습 기록
hb_ = r["hash_bindings"]
files = dict(script_sha256=R / "eval_wide_weighted_73.py", eval_wide_glyph_72=R / "eval_wide_glyph_72.py", train73_json=D73 / "train73.json", prereg73_json=D73 / "prereg73.json",
             curve_rows73=d / "curve_rows73.jsonl", human_rows73=d / "human_rows73.jsonl", neg_rows73=d / "neg_rows73.json", weights73_npz=d / "weights73.npz",
             reader72_json=E72 / "reader72.json", human553_wide_npz=E72 / "human553_wide.npz", real_wide_crops_npz=E72 / "real_wide_crops.npz", neg_wide_crops_npz=E72 / "neg_wide_crops.npz",
             wide_inputs_npz=D72 / "pool" / "wide_inputs.npz", curve_rows72=E72 / "curve_rows72.jsonl", human_rows72=E72 / "human_rows72.jsonl",
             rows_real72_B_20000=E72 / "rows_real72_B_20000.jsonl", neg_rows72=E72 / "neg_rows72.json", train72_json=D72 / "train72.json", curve71_json=E71 / "curve71.json", rows_oracle=ORACLE)
files.update({f"RDR_W_{p}": D73 / "ckpt" / f"RDR_W_{p}.pt" for p in PT})
files.update({f"rows_real73_W_{p}": d / f"rows_real73_W_{p}.jsonl" for p in PT})
grp("결과 자·입력·행 파일 해시 26종 = 기록·현재 파일", len(files) == 26 and set(hb_) == set(files) and all(hb_[k] == sha(p) for k, p in files.items()))
grp("평가 관문 전부 참·smoke 표시 일치", all(v is True for v in r["gate"].values()) and r["smoke"] is SMOKE)
g73 = tr73["gate"]
grp("학습 기록 — 하위 조건 전부 참(control_status 문자열 제외)·control_status identical·control_tensor_identity 참·봉인 해시 같음(최상위 passed 는 집계 버그 거짓 음성)", 
    all(v is True for k, v in g73.items() if k not in ("control_status", "control_tensor_identity", "passed")) and g73["control_status"] == "identical" and g73["control_tensor_identity"] is True
     and tr73["control"]["status"] == "identical" and tr73["control"]["cmp_control1_vs_72B"]["n_equal"] == tr73["control"]["cmp_control1_vs_72B"]["n"] == 34
     and tr73["control"]["cmp_control1_vs_72B"]["max_abs"] == 0.0 and tr73["arm_W"]["updates"] == 20000 and tr73["smoke"] is False)
w72 = J(D72 / "train72.json")["arms"]["B"]
grp("입력·CTC target·초기화·노출 해시 = 72차 B 기록, 5K 접두 = 제어, 마스크 5K = 제어", g73["inputs_eq_72B"] is True and g73["targets_eq_72B"] is True and g73["prefix5k_input_eq_control"] is True
     and g73["prefix5k_target_eq_control"] is True and g73["mask5k_eq_control"] is True and g73["init_eq_72B"] is True and g73["exposures_eq_72B"] is True
     and tr73["arm_W"]["input_sha256"] == w72["input_sha256"] and tr73["arm_W"]["target_sha256"] == w72["target_sha256"] and tr73["arm_W"]["init_sha256"] == w72["init_sha256"])
if not SMOKE:
    grp("72차 저장 행 재사용 점검(72차 기록 = 다시 집계)", r["reuse72_check"]["ok"] is True)
# ② 보호 합성 280 — 가중 팔 W (행·층·가중치)
crow = jsonl(d / "curve_rows73.jsonl")
grp("곡선 행 키 중복 0", len({(x["arm"], str(x["step"]), x["set"], x["k"]) for x in crow}) == len(crow))
for p in PT:
    rs = [x for x in crow if x["arm"] == W and str(x["step"]) == p and x["set"] == "val280"]
    fl = flags([x["text"] for x in rs], [x["value"] for x in rs])
    st = r["synthetic_val280"][W][p]
    grp(f"보호 280 W {p} 행 순서·n·exact·오답·빈·자릿수", [x["k"] for x in rs] == va and met(fl)["n"] == NN["val280"] and eq(met(fl), st["raw"]))
    grp(f"보호 280 W {p} 층(회전·날짜/시간·프로파일·자릿수·클립)·분모 합", eq(strat(rs, fl, lambda x: wrows[x["k"]]["rot"]), st["by_rot"])
         and eq(strat(rs, fl, lambda x: "time_or_date_included" if td(x["k"]) else "without"), st["by_time_date"]) and eq(strat(rs, fl, lambda x: wrows[x["k"]]["profile"]), st["by_profile"])
         and eq(strat(rs, fl, lambda x: len(str(x["value"]))), st["by_digit_n"]) and eq(strat(rs, fl, lambda x: "clipped" if any(wrows[x["k"]]["clipped"]) else "unclipped"), st["by_clipped"])
         and all(sum(v["n"] for v in st[k].values()) == NN["val280"] for k in ("by_rot", "by_time_date", "by_profile", "by_digit_n", "by_clipped")))
    w = z73[f"val280_w_{p}"]                                   # float32 그대로 — 평가 자와 같은 계산 정밀도
    tg = np.stack([heads_all[pos[i]] for i in va]) > 0
    grp(f"보호 280 W {p} 세로 가중치 — 열 합 1·행 주변·엔트로피·타깃 질량·열 최대행 적중", w.shape == (NN["val280"], 20, 32) and bool(np.abs(w.sum(axis=1) - 1).max() < 1e-6)
         and eq(wsum(w, tg), {k: v for k, v in st["weights"].items() if k != "n"}))
# ③ 사람 위치 실촬 553 — 가중 팔 W(행·층·가중치)·대조 B72 = 72차 저장 행 재집계
hrows = jsonl(d / "human_rows73.jsonl")
hz = np.load(E72 / "human553_wide.npz")
hum_idx = {x["id"]: j for j, x in enumerate([x for x in hrows if str(x["step"]) == "5000"])}
grp("사람 553 npz 크기·입력 크기 160×256·행 id 순서 = 72차 저장 npz", hz["crops"].shape == (len(hz["id"]), 160, 256)
     and [x["id"] for x in hrows if str(x["step"]) == "5000"] == [str(s) for s in hz["id"]][:NN["human"]])
for p in PT:
    rs = [x for x in hrows if str(x["step"]) == p]
    fl = flags([x["text"] for x in rs], [x["gt"] for x in rs])
    st = r["human553"][W][p]
    grp(f"사람 553 W {p} n·exact·오답·빈·자릿수", eq(met(fl), st["raw"]) and met(fl)["n"] == NN["human"])
    grp(f"사람 553 층 {p} 코퍼스·자릿수·클립", eq(strat(rs, fl, lambda x: x["corpus"]), st["by_corpus"])
         and eq(strat(rs, fl, lambda x: len(x["gt"])), st["by_digit_n"]) and eq(strat(rs, fl, lambda x: clipped_h(x["id"])), st["by_clipped"]))
    w = z73[f"human_w_{p}"]
    grp(f"사람 553 W {p} 세로 가중치(행 주변·엔트로피·열 최대행 히스토그램) = 기록", w.shape == (NN["human"], 20, 32)
         and eq(wsum(w), {k: v for k, v in st["weights"].items() if k != "n"}))
hrows72 = jsonl(E72 / "human_rows72.jsonl")
hrows72_B = [x for x in hrows72 if x["arm"] == "B" and x["step"] == 20000]
hrows72_S = hrows72_B[:NN["human"]] if SMOKE else hrows72_B
fl = flags([x["text"] for x in hrows72_S], [x["gt"] for x in hrows72_S])
grp("대조 B72 사람 553 = 72차 저장 행 재집계 = reader72 기록", eq(met(fl), r["human553"][B]["raw"])
     and (SMOKE or eq(met(fl), r72["human553"]["B"]["20000"]["raw"])) and met(fl)["n"] == NN["human"])
# ④ 실경로 — 72차 저장 C 검출 상자의 저장 넓은 크롭(2745)·고정 문턱 classify_v2 로 재계산
rows72B = jsonl(E72 / "rows_real72_B_20000.jsonl")
rows72B_S = rows72B[:NN["real"]] if SMOKE else rows72B
rows70 = {x["id"]: x for x in jsonl(E71 / "rows_real71_b0_5000.jsonl")}
b2 = {x["id"]: x for x in rows72B}
jr = lambda x: cps.classify_v2(x["detector_score"], x["detector_fraction"], x["text"], x["conf"], dict(source=x["source"], value=x["gt"]))
jneg = lambda x: cps.classify_v2(x["score"], x["fraction"], x["text"], x["conf"], dict(source="synthetic_negative", value=None))
pc69 = J(R / "_diag/reader_codeblank69_20261127/eval/protected_cache69.json")["neg"]


def agg_rec(rows_):
    """e72.agg_real 재구현 — classify_v2 로 outcome·stage 재계산(고정 규칙만 공용으로 부른다)."""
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


for p in PT:
    real = jsonl(d / f"rows_real73_W_{p}.jsonl")
    ids = [x["id"] for x in real]
    grp(f"실경로 행 W {p} {NN['real']:,}·id 중복 0·검출 점수·면적·상자·라벨 = 72차 B20K 저장 행", len(real) == NN["real"] == len(set(ids)) and all(
        x["detector_score"] == b2[x["id"]]["detector_score"] and x["detector_fraction"] == b2[x["id"]]["detector_fraction"]
        and x["pred_box_display"] == b2[x["id"]]["pred_box_display"] and (x["corpus"], x["positive"], x["gt"], x["source"]) ==
        (b2[x["id"]]["corpus"], b2[x["id"]]["positive"], b2[x["id"]]["gt"], b2[x["id"]]["source"]) for x in real))
    grp(f"72차 B20K 저장 행 검출 필드 = 71차 b0 5K 저장 행(id 매칭)", all(
        x["detector_score"] == rows70[x["id"]]["detector_score"] and x["detector_fraction"] == rows70[x["id"]]["detector_fraction"]
        and x["pred_box_display"] == rows70[x["id"]]["pred_box_display"] and (x["corpus"], x["positive"], x["gt"], x["source"]) ==
        (rows70[x["id"]]["corpus"], rows70[x["id"]]["positive"], rows70[x["id"]]["gt"], rows70[x["id"]]["source"]) for x in rows72B))
    grp(f"실경로 W {p} 재집계 = reader73 기록", eq({**agg_rec(real), "raw_exact": raw_exact_rec(real)}, r["real_path"][W][p]))
    lz73 = sum(1 for x in [r2 for r2 in real if r2["positive"]] if x["text"] and x["text"].isdigit() and len(x["text"]) > len(str(x["gt"])) and x["text"].lstrip("0") == str(x["gt"]))
    print(f"INFO 실경로 양성 W {p} — 수치 같음 {raw_exact_rec(real)['real_pos']} · 문자열 exact {sum(1 for x in real if x['positive'] and str(x['text']).strip() == str(x['gt']))} · 앞자리 0 판독 {lz73}")
grp("실경로 B72 재집계 = reader73 기록 = reader72 기록", eq({**agg_rec(rows72B_S), "raw_exact": raw_exact_rec(rows72B_S)}, r["real_path"][B])
     and (SMOKE or eq({**agg_rec(rows72B_S), "raw_exact": raw_exact_rec(rows72B_S)}, r72["real_path"]["B"]["20000"])))
if not SMOKE:
    grp(f"정본 분모 — Datumo {agg_rec(rows72B)['datumo']['n']:,}·DC238 {agg_rec(rows72B)['dc238']['n']}(양성 {agg_rec(rows72B)['dc238']['positive']['n']}+함정 {agg_rec(rows72B)['dc238']['trap']['n']})", not SMOKE
         and agg_rec(rows72B)["datumo"]["n"] == 2507 and agg_rec(rows72B)["dc238"]["n"] == 238 and agg_rec(rows72B)["dc238"]["positive"]["n"] == 207 and agg_rec(rows72B)["dc238"]["trap"]["n"] == 31)
# ⑤ 보호 음성 288 — 종별 96, W 팔 재계산 + 69차 보호 캐시 입력 일치
neg73 = J(d / "neg_rows73.json")["neg_out"]
neg72o = J(E72 / "neg_rows72.json")["neg_out"]


def agg_neg_rec(rows_):
    jj = [jneg(x) for x in rows_]
    return dict(n=len(jj), confirmed=sum(x["stage"] == "confirmed" for x in jj), rejected=sum(x["outcome"] == "rejected" for x in jj),
                gate_pass=sum(x["stage"] != "detector_gate" for x in jj), stage=dict(Counter(x["stage"] for x in jj)),
                confirmed_seeds=[x["seed"] for x, y in zip(rows_, jj) if y["stage"] == "confirmed"])


for p in PT:
    tot = 0
    for kind in KINDS:
        rr = [dict(seed=x["seed"], score=x["score"], fraction=x["fraction"], text=x[f"W_{p}"]["text"], conf=x[f"W_{p}"]["conf"]) for x in neg73[kind]]
        jj = [jneg(x) for x in rr]
        t2 = r["negatives"][W][p][kind]
        ok = (t2["n"], t2["confirmed"], t2["rejected"], t2["gate_pass"], t2["stage"]) == (NN["neg"], sum(x["stage"] == "confirmed" for x in jj), sum(x["outcome"] == "rejected" for x in jj),
                                                                                          sum(x["stage"] != "detector_gate" for x in jj), dict(Counter(x["stage"] for x in jj)))
        ok = ok and t2["confirmed_seeds"] == [x["seed"] for x, y in zip(rr, jj) if y["stage"] == "confirmed"]
        grp(f"보호 음성 {kind} W {p}(관문 통과·확정·거절·계층·seed)", ok)
        tot += t2["confirmed"]
    grp(f"보호 음성 합 W {p}", r["negatives"][W][p]["total_confirmed"] == tot)
def b72_neg_rows(kind):
    return [dict(seed=x["seed"], score=x["score"], fraction=x["fraction"], text=x["B_20000"]["text"], conf=x["B_20000"]["conf"]) for x in neg72o[kind][:NN["neg"]]]


grp("대조 B72 음성 = 72차 저장 B_20000 재계산 = reader72 기록", eq({k: agg_neg_rec(b72_neg_rows(k)) for k in KINDS} | {"total_confirmed": sum(agg_neg_rec(b72_neg_rows(k))["confirmed"] for k in KINDS)}, r["negatives"][B])
     and (SMOKE or eq(r["negatives"][B], r72["negatives"]["B"]["20000"])))
pre73 = J(D73 / "prereg73.json")
pfx = r["prefixed_cases"]
if not SMOKE:
    grp("사전 고정 4장 = prereg73 봉인(ID·정답)", set(pfx) == set(pre73["prefixed_cases"])
         and all(pfx[i]["gt"] == v for i, v in pre73["prefixed_cases"].items()))
grp("음성 행 입력 = 69차 캐시(점수·면적·seed, 종별 96)", all(len(neg73[k]) == NN["neg"] and all(x["score"] == pc69[k][j]["score"] and x["fraction"] == pc69[k][j]["fraction"] and x["seed"] == pc69[k][j]["seed"]
                                                                             for j, x in enumerate(neg73[k])) for k in KINDS))
# ⑥ 사전 고정 4장 사례별 — 사람 넓은 크롭(B72·W) 판독·가중치, C 크롭(B72·W) 판독·계층·가중치
hum72_by = {x["id"]: x for x in hrows72_B}
real72_by = b2
real73_by = {p: {x["id"]: x for x in jsonl(d / f"rows_real73_W_{p}.jsonl")} for p in PT}
widx = list(pre73["prefixed_cases"])
for i, v in (pre73["prefixed_cases"] if not SMOKE else {}).items():
    rec = pfx[i]
    hb2 = hum72_by[i]
    st = lambda t_: "blank" if not t_ else ("correct" if t_ == v else "misread")
    grp(f"사전 고정 {i}({v}) B72 사람 넓은 크롭 = 72차 저장 행", rec["human_wide"]["B72_20000"]["text"] == hb2["text"] and rec["human_wide"]["B72_20000"]["conf"] == hb2["conf"]
         and rec["human_wide"]["B72_20000"]["status"] == st(hb2["text"]))
    for p in PT:
        x = next(x for x in hrows if str(x["step"]) == p and x["id"] == i)
        grp(f"사전 고정 {i} W_{p} 사람 넓은 크롭 = 기록·자", rec["human_wide"][f"W_{p}"]["text"] == x["text"] and rec["human_wide"][f"W_{p}"]["conf"] == x["conf"]
             and rec["human_wide"][f"W_{p}"]["status"] == st(x["text"])
             and eq(wsum(z73[f"human_w_{p}"][hum_idx[i]][None]), {k2: v2 for k2, v2 in rec["human_wide"][f"W_{p}"]["weights"].items() if k2 != "n"}))
        if i in real72_by and i in real73_by[p]:
            k = widx.index(i)
            xb = real72_by[i]
            jj = jr(xb)
            grp(f"사전 고정 {i} B72 C 크롭 = 72차 저장 행·계층 재계산", rec["c_crop"]["B72_20000"]["text"] == xb["text"] and rec["c_crop"]["B72_20000"]["conf"] == xb["conf"]
                 and rec["c_crop"]["B72_20000"]["stage"] == jj["stage"] and rec["c_crop"]["B72_20000"]["outcome"] == jj["outcome"]
                 and rec["c_crop"]["B72_20000"]["status"] == st(xb["text"]) and rec["c_crop"]["B72_20000"]["detector_score"] == xb["detector_score"]
                 and rec["c_crop"]["B72_20000"]["detector_fraction"] == xb["detector_fraction"])
            xw = real73_by[p][i]
            jjw = jr(xw)
            grp(f"사전 고정 {i} W_{p} C 크롭 = 기록·계층·가중치", rec["c_crop"][f"W_{p}"]["text"] == xw["text"] and rec["c_crop"][f"W_{p}"]["conf"] == xw["conf"]
                 and rec["c_crop"][f"W_{p}"]["stage"] == jjw["stage"] and rec["c_crop"][f"W_{p}"]["outcome"] == jjw["outcome"]
                 and rec["c_crop"][f"W_{p}"]["status"] == st(xw["text"])
                 and eq(wsum(z73[f"real_w_{p}_{k}"][None]), {k2: v2 for k2, v2 in rec["c_crop"][f"W_{p}"]["weights"].items() if k2 != "n"}))
# ⑦ 짝 전이(20K W 대 72차 B20K) — 사람 exact·보호 exact·실경로 정답·오답·음성 신규 확정·회복
def trans_(base, cur, key, ex):
    b = {key(x): ex(x) for x in base}
    c = {key(x): ex(x) for x in cur}
    return dict(n=len(b), gained=sum(c[k] and not b[k] for k in b), lost=sum(b[k] and not c[k] for k in b))


hw = [x for x in hrows if str(x["step"]) == "20000"]
vb = [x for x in jsonl(E72 / "curve_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000 and x["set"] == "val280"]
vb = vb[:NN["val280"]] if SMOKE else vb
vw = [x for x in crow if x["arm"] == W and str(x["step"]) == "20000" and x["set"] == "val280"]
rw73 = jsonl(d / f"rows_real73_W_20000.jsonl")
isd = lambda x: x["corpus"] == "datumo"
isdc = lambda x: x["corpus"] == "dc238" and x["positive"]
pd = dict(
    human_exact=trans_(hrows72_S, hw, lambda x: x["id"], lambda x: x["text"] == x["gt"]),
    val280_exact=trans_(vb, vw, lambda x: x["k"], lambda x: x["text"] == x["value"]),
    datumo_correct=trans_([x for x in rows72B_S if isd(x)], [x for x in rw73 if isd(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
    datumo_wrong=trans_([x for x in rows72B_S if isd(x)], [x for x in rw73 if isd(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"),
    dc238_positive_correct=trans_([x for x in rows72B_S if isdc(x)], [x for x in rw73 if isdc(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
    dc238_positive_wrong=trans_([x for x in rows72B_S if isdc(x)], [x for x in rw73 if isdc(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"),
    negatives={k: dict(n=len(neg73[k][:NN["neg"]]), new_confirmed=sum(1 for bx, wx in zip(neg72o[k][:NN["neg"]], neg73[k][:NN["neg"]]) if bx["B_20000"]["stage"] != "confirmed" and wx["W_20000"]["stage"] == "confirmed"),
                       recovered_confirmed=sum(1 for bx, wx in zip(neg72o[k][:NN["neg"]], neg73[k][:NN["neg"]]) if bx["B_20000"]["stage"] == "confirmed" and wx["W_20000"]["stage"] != "confirmed")) for k in KINDS})
pd["negatives"]["total"] = dict(new_confirmed=sum(v["new_confirmed"] for k, v in pd["negatives"].items() if k in KINDS),
                                recovered_confirmed=sum(v["recovered_confirmed"] for k, v in pd["negatives"].items() if k in KINDS))
grp("짝 전이(20K W 대 72차 B20K) = 기록", eq(pd, r["paired_vs_72B"]))
# ⑧ 후보 조건 재적용 = 기록 + 참고선 71차 재조회
nB = sum(1 for k in KINDS for x in neg72o[k][:NN["neg"]] if x["B_20000"]["stage"] == "confirmed")
nW = sum(1 for k in KINDS for x in neg73[k] if x["W_20000"]["stage"] == "confirmed")
hB = met(flags([x["text"] for x in hrows72_B], [x["gt"] for x in hrows72_B]))["exact"]
hW = met(flags([x["text"] for x in hw], [x["gt"] for x in hw]))["exact"]
vB = met(flags([x["text"] for x in vb], [x["value"] for x in vb]))["exact"]
vW = met(flags([x["text"] for x in vw], [x["value"] for x in vw]))["exact"]
rB, rW = agg_rec(rows72B), agg_rec(rw73)
cond = dict(c1_human553_raw_exact_increases=hW > hB, c2_datumo_confirmed_correct_increases=rW["datumo"]["positive"]["correct"] > rB["datumo"]["positive"]["correct"],
            c3a_datumo_misconfirm_not_increases=rW["datumo"]["positive"]["wrong"] <= rB["datumo"]["positive"]["wrong"],
            c3b_dc238_misconfirm_not_increases=rW["dc238"]["positive"]["wrong"] <= rB["dc238"]["positive"]["wrong"],
            c4a_dc238_positive_correct_not_decreases=rW["dc238"]["positive"]["correct"] >= rB["dc238"]["positive"]["correct"],
            c4b_val280_exact_not_decreases=vW >= vB, c5_negatives_misconfirm_not_increases=nW <= nB)
cond["all_pass"] = all(cond.values())
grp("후보 조건(20K W 대 72차 B20K, 카드 문구 그대로) 재적용 = 기록", cond == r["candidate"])
c71 = J(E71 / "curve71.json")
s71 = c71["real_path"]["b0"]["20000"]["summary"]
grp("참고선 71차 좁은 리더 b0 20K = curve71.json 재조회", r["reference_narrow_71"]["val280_exact"] == c71["curves"]["b0"]["20000"]["val280"]["exact"]
     and r["reference_narrow_71"]["human553_exact"] == c71["curves"]["b0"]["20000"]["human553"]["exact"]
     and r["reference_narrow_71"]["real_correct"] == s71["real"]["correct"] and r["reference_narrow_71"]["real_wrong"] == s71["real"]["wrong"])
print("mismatch groups", len(bad), bad if bad else "")
sys.exit(1 if bad else 0)
