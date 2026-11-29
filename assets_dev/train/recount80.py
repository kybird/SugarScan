"""80차 독립 재집계 — eval_wide_regions80_core 의 집계·판정 코드를 부르지 않고 결과 JSON·행 파일·학습 기록·72차 저장 행에서 다시 센다
(고정 규칙 classify_v2 만 공용으로 부른다). 추론은 하지 않는다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount80.py [_diag/wide_regions_replication80_20261129/eval | …/eval_smoke]
불일치가 하나라도 있으면 종료 코드 1.
분모 — 보호 합성 val280 280·사람 위치 실촬 553·실경로 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·보호 음성 288(종별 96),
팔 B(새 시드 10K 균등 평균)·G(새 시드 10K 세로 구획)·B72_20K_stored(72차 B20K 저장 행 재집계). 연기 폴더(reader80_smoke.json)도 읽는다."""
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
d = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else R / "_diag" / "wide_regions_replication80_20261129" / "eval"
D72 = R / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
D79 = R / "_diag" / "wide_vertical_regions79_20261129"
D80 = R / "_diag" / "wide_regions_replication80_20261129"
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
ARMS, ST = ("B", "G"), "B72_20K_stored"
KINDS = ("no_meter", "off_lcd", "code")
KEYS = ("blank", "exact", "wrong", "more_digits", "fewer_digits", "first_missing", "last_missing")
SEEDS = dict(init=20261130, plan=20261201, jitter=20261204)
GAIN_MIN, P_MAX, OPS_CORRECT_MIN, OPS_WRONG_MAX = 28, 0.05, 27, 14      # 카드 문구에서 옮긴 판정 상수 — 평가 자를 부르지 않고 여기서 다시 쓴다
bad = []
SMOKE = (d / "reader80_smoke.json").is_file() and not (d / "reader80.json").is_file()
r = J(d / ("reader80_smoke.json" if SMOKE else "reader80.json"))
STEP = 200 if SMOKE else 10000
SRC = D80 / "smoke80" if SMOKE else D80
REC = SRC / ("smoke80.json" if SMOKE else "train80.json")
tr, pre, r72, r79 = J(REC), J(D80 / "prereg80.json"), J(E72 / "reader72.json"), J(D79 / "eval" / "reader79.json")
wrows = {x["i"]: x for x in J(D72 / "pool" / "wide_pool.json")["rows"]}
lim = int(r["limit"])
NN = dict(val280=280, human=553, real=2745, neg=96) if not SMOKE else dict(val280=min(280, lim), human=lim, real=lim, neg=min(96, lim))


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


def trans_(base, cur, key, ex):
    b = {key(x): ex(x) for x in base}
    c = {key(x): ex(x) for x in cur}
    return dict(n=len(b), gained=sum(c[k] and not b[k] for k in b), lost=sum(b[k] and not c[k] for k in b))

# ① 해시·관문·학습 기록
hb_ = r["hash_bindings"]
files = dict(script_sha256=R / "eval_wide_regions80_core.py", eval_wide_glyph_72=R / "eval_wide_glyph_72.py", wide_regions79=R / "wide_regions79.py",
             train_wide_glyph_72=R / "train_wide_glyph_72.py", train_wide_regions80=R / "train_wide_regions80.py", train_record=REC, prereg80_json=D80 / "prereg80.json",
             curve_rows80=d / "curve_rows80.jsonl", human_rows80=d / "human_rows80.jsonl", neg_rows80=d / "neg_rows80.json",
             reader72_json=E72 / "reader72.json", reader79_json=D79 / "eval" / "reader79.json", human553_wide_npz=E72 / "human553_wide.npz", real_wide_crops_npz=E72 / "real_wide_crops.npz",
             neg_wide_crops_npz=E72 / "neg_wide_crops.npz", wide_inputs_npz=D72 / "pool" / "wide_inputs.npz", curve_rows72=E72 / "curve_rows72.jsonl", human_rows72=E72 / "human_rows72.jsonl",
             rows_real72_B_20000=E72 / "rows_real72_B_20000.jsonl", neg_rows72=E72 / "neg_rows72.json")
files.update({f"RDR_{k}_{STEP}": SRC / "ckpt" / f"RDR_{k}_{STEP}.pt" for k in ARMS})
files.update({f"rows_real80_{k}": d / f"rows_real80_{k}.jsonl" for k in ARMS})
grp(f"결과 자·행·체크포인트·봉인·학습 기록·72·79차 저장 파일 해시 {len(files)}종 = 기록·현재 파일", set(hb_) == set(files) and all(hb_[k] == sha(p) for k, p in files.items()))
grp("평가 관문 전부 참(model_code_sha 정보칸 제외)·smoke 표시·단계 일치", all(v is True for k, v in r["gate"].items() if k != "model_code_sha") and r["smoke"] is SMOKE and r["step"] == STEP)
g = tr["gate"]
grp("학습 기록 — failed 목록 비었음·passed·두 팔 update 수·smoke 표시", g["failed"] == [] and g["passed"] is True and all(tr["arms"][k]["updates"] == STEP for k in ARMS) and tr["smoke"] is SMOKE)
a, b = tr["arms"]["B"], tr["arms"]["G"]
grp("두 팔 전 학습 추적 — 초기 텐서(전체 state)·배치 SHA·타깃 해시·1,000step 창·노출 같음", a["init_full_sha256"] == b["init_full_sha256"] and a["input_sha256"] == b["input_sha256"]
    and a["target_sha256"] == b["target_sha256"] and a["input_sha256_per_1000"] == b["input_sha256_per_1000"] and a["target_sha256_per_1000"] == b["target_sha256_per_1000"]
    and a["exposures"] == b["exposures"] and len(a["input_sha256_per_1000"]) == STEP // 1000 and all(g["arms_same"].values()))
grp("시드 = 카드 지정(초기화 20261130·계획 20261201·지터 20261204) = 봉인", all({k_: tr["arms"][x]["seeds"][k_] for k_ in SEEDS} == SEEDS for x in ARMS)
    and pre["constants"]["seeds"]["init"] == SEEDS["init"] and pre["constants"]["seeds"]["plan"] == SEEDS["plan"] and pre["constants"]["seeds"]["jitter"] == SEEDS["jitter"]
    and pre["constants"]["steps"] == 10000 and pre["constants"]["aux_weight"] == 0.10)
if not SMOKE:
    grp("정본 학습 기록 — 봉인 sha·계획 sha·스모크 통과·체크포인트 sha 일치", tr["prereg_sha256"] == sha(D80 / "prereg80.json") and g["plan_sha_eq_prereg"] is True and g["smoke_passed"] is True
         and g["input_set_eq_prereg"] is True and all(tr["arms"][k]["checkpoints"]["10000"]["sha256"] == sha(D80 / "ckpt" / f"RDR_{k}_10000.pt") for k in ARMS))
    grp("봉인 문구에 판정 상수가 그대로 있다(+28건 이상·p<0.05·≥ 27·≤ 14)", "+28건 이상" in pre["judge"]["main"] and "p<0.05" in pre["judge"]["main"]
         and "≥ 27" in pre["judge"]["operational"] and "≤ 14" in pre["judge"]["operational"])
# ② 보호 합성 val280 — 팔별(행·층)
crow = jsonl(d / "curve_rows80.jsonl")
grp("곡선 행 키 중복 0", len({(x["arm"], x["set"], x["k"]) for x in crow}) == len(crow))
va = [int(i) for i in np.load(D72 / "pool" / "wide_inputs.npz")["idx"] if wrows[int(i)]["split"] == "val"][:NN["val280"]]
vb72 = [x for x in jsonl(E72 / "curve_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000 and x["set"] == "val280"]
vb72 = vb72[:NN["val280"]] if SMOKE else vb72
for ak, rs in ((ST, vb72),) + tuple((k, [x for x in crow if x["arm"] == k and x["set"] == "val280"]) for k in ARMS):
    fl = flags([x["text"] for x in rs], [x["value"] for x in rs])
    st = r["synthetic_val280"][ak]
    grp(f"보호 280 {ak} 행 순서·n·exact·오답·빈·자릿수", [x.get("k", x.get("i")) for x in rs] == va and met(fl)["n"] == NN["val280"] and eq(met(fl), st["raw"]))
    grp(f"보호 280 {ak} 층(회전·날짜/시간·프로파일·자릿수·클립)", eq(strat(rs, fl, lambda x: wrows[x["k"]]["rot"]), st["by_rot"])
         and eq(strat(rs, fl, lambda x: "time_or_date_included" if td(x["k"]) else "without"), st["by_time_date"]) and eq(strat(rs, fl, lambda x: wrows[x["k"]]["profile"]), st["by_profile"])
         and eq(strat(rs, fl, lambda x: len(str(x["value"]))), st["by_digit_n"]) and eq(strat(rs, fl, lambda x: "clipped" if any(wrows[x["k"]]["clipped"]) else "unclipped"), st["by_clipped"]))
# ③ 사람 553 — 팔별
hrows = jsonl(d / "human_rows80.jsonl")
hrows72_B = [x for x in jsonl(E72 / "human_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000]
hrows72_S = hrows72_B[:NN["human"]] if SMOKE else hrows72_B
hw = {k: [x for x in hrows if x["arm"] == k] for k in ARMS}
for ak, rs in ((ST, hrows72_S),) + tuple((k, hw[k]) for k in ARMS):
    fl = flags([x["text"] for x in rs], [x["gt"] for x in rs])
    st = r["human553"][ak]
    grp(f"사람 553 {ak} n·exact·오답·빈·자릿수·코퍼스·자릿수 층", eq(met(fl), st["raw"]) and met(fl)["n"] == NN["human"]
         and eq(strat(rs, fl, lambda x: x["corpus"]), st["by_corpus"]) and eq(strat(rs, fl, lambda x: len(x["gt"])), st["by_digit_n"]))
grp("사람 553 행 id 순서 = 72차 저장 행(두 팔)", all([x["id"] for x in hw[k]] == [x["id"] for x in hrows72_S] for k in ARMS))
# ④ 실경로 — 고정 문턱 classify_v2 로 재계산
rows72B = jsonl(E72 / "rows_real72_B_20000.jsonl")
rows72B_S = rows72B[:NN["real"]] if SMOKE else rows72B
b2 = {x["id"]: x for x in rows72B}
jr = lambda x: cps.classify_v2(x["detector_score"], x["detector_fraction"], x["text"], x["conf"], dict(source=x["source"], value=x["gt"]))


def jneg(x, k):
    return cps.classify_v2(x["score"], x["fraction"], x[k]["text"], x[k]["conf"], dict(source="synthetic_negative", value=None))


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


rw = {}
for k in ARMS:
    rw[k] = jsonl(d / f"rows_real80_{k}.jsonl")
    ids = [x["id"] for x in rw[k]]
    grp(f"실경로 행 {k} {NN['real']:,}·id 중복 0·검출 필드 = 72차 B20K 저장 행", len(rw[k]) == NN["real"] == len(set(ids)) and all(
        x["detector_score"] == b2[x["id"]]["detector_score"] and x["detector_fraction"] == b2[x["id"]]["detector_fraction"]
        and x["pred_box_display"] == b2[x["id"]]["pred_box_display"] and (x["corpus"], x["positive"], x["gt"], x["source"]) ==
        (b2[x["id"]]["corpus"], b2[x["id"]]["positive"], b2[x["id"]]["gt"], b2[x["id"]]["source"]) for x in rw[k]))
    grp(f"실경로 {k} 행 판정(stage·outcome) = classify_v2 재계산", all(jr(x)["stage"] == x["stage"] and jr(x)["outcome"] == x["outcome"] for x in rw[k]))
    grp(f"실경로 {k} 재집계 = reader80 기록", eq(agg_rec(rw[k]), r["real_path"][k]))
grp("실경로 B72_20K_stored 재집계 = reader80 기록 = reader72 기록(같은 하위 키 datumo·dc238·real)", eq(agg_rec(rows72B_S), r["real_path"][ST])
    and (SMOKE or eq(agg_rec(rows72B_S), {k: r72["real_path"]["B"]["20000"][k] for k in ("datumo", "dc238", "real")})))
if not SMOKE:
    grp("정본 분모 — Datumo 2,507·DC238 238(양성 207+함정 31)·저장 행 27정답·29오답", agg_rec(rows72B)["datumo"]["n"] == 2507 and agg_rec(rows72B)["dc238"]["n"] == 238
         and agg_rec(rows72B)["dc238"]["positive"]["n"] == 207 and agg_rec(rows72B)["dc238"]["trap"]["n"] == 31
         and (agg_rec(rows72B)["datumo"]["positive"]["correct"], agg_rec(rows72B)["datumo"]["positive"]["wrong"]) == (27, 29))
# ⑤ 보호 음성 288 — 팔별 재계산
neg80 = J(d / "neg_rows80.json")["neg_out"]
neg72o = J(E72 / "neg_rows72.json")["neg_out"]


def neg_rec(kind, k):
    xs = neg80[kind] if k in ARMS else neg72o[kind][:NN["neg"]]          # 저장 대조는 72차 행의 B_20000 칸
    jj = [jneg(x, k) for x in xs]
    return dict(n=len(jj), confirmed=sum(x["stage"] == "confirmed" for x in jj), rejected=sum(x["outcome"] == "rejected" for x in jj),
                gate_pass=sum(x["stage"] != "detector_gate" for x in jj), stage=dict(Counter(x["stage"] for x in jj)),
                confirmed_seeds=[x["seed"] for x, y in zip(xs, jj) if y["stage"] == "confirmed"])


for k in ARMS + (ST,):
    for kind in KINDS:
        grp(f"보호 음성 {kind} {k}", eq(neg_rec(kind, "B_20000" if k == ST else k), r["negatives"][k][kind]))
    grp(f"보호 음성 합 {k}", r["negatives"][k]["total_confirmed"] == sum(r["negatives"][k][kind]["confirmed"] for kind in KINDS))
if not SMOKE:
    grp("대조 저장 B20K 음성 = reader72 기록", eq(r["negatives"][ST], r72["negatives"]["B"]["20000"]))
grp("음성 행 입력 = 72차 저장(점수·면적·seed, 종별)", all(len(neg80[kind]) == NN["neg"] and all(x["score"] == neg72o[kind][j]["score"] and x["fraction"] == neg72o[kind][j]["fraction"]
                                                                                                 and x["seed"] == neg72o[kind][j]["seed"] for j, x in enumerate(neg80[kind])) for kind in KINDS))
# ⑥ 짝 전이(G10K 대 B10K)·저장 72차 B20K 대비
isdp = lambda x: x["corpus"] == "datumo"
isdcp = lambda x: x["corpus"] == "dc238" and x["positive"]
vw = {k: [x for x in crow if x["arm"] == k and x["set"] == "val280"] for k in ARMS}
pd = dict(
    human_exact=trans_(hw["B"], hw["G"], lambda x: x["id"], lambda x: x["text"] == x["gt"]),
    val280_exact=trans_(vw["B"], vw["G"], lambda x: x["k"], lambda x: x["text"] == x["value"]),
    datumo_correct=trans_([x for x in rw["B"] if isdp(x)], [x for x in rw["G"] if isdp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
    datumo_wrong=trans_([x for x in rw["B"] if isdp(x)], [x for x in rw["G"] if isdp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"),
    dc238_positive_correct=trans_([x for x in rw["B"] if isdcp(x)], [x for x in rw["G"] if isdcp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
    dc238_positive_wrong=trans_([x for x in rw["B"] if isdcp(x)], [x for x in rw["G"] if isdcp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"),
    negatives={kind: dict(n=len(neg80[kind]), new_confirmed=sum(1 for x in neg80[kind] if jneg(x, "B")["stage"] != "confirmed" and jneg(x, "G")["stage"] == "confirmed"),
                          recovered_confirmed=sum(1 for x in neg80[kind] if jneg(x, "B")["stage"] == "confirmed" and jneg(x, "G")["stage"] != "confirmed")) for kind in KINDS})
pd["negatives"]["total"] = dict(new_confirmed=sum(v["new_confirmed"] for kind, v in pd["negatives"].items() if kind in KINDS),
                                recovered_confirmed=sum(v["recovered_confirmed"] for kind, v in pd["negatives"].items() if kind in KINDS))
grp("짝 전이(G10K 대 B10K) = 기록", eq(pd, r["paired_G_vs_B"]))
pds = dict(n=len(rows72B_S), datumo_correct=trans_([x for x in rows72B_S if isdp(x)], [x for x in rw["G"] if isdp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
           datumo_wrong=trans_([x for x in rows72B_S if isdp(x)], [x for x in rw["G"] if isdp(x)], lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"))
grp("짝 전이(G10K 대 72차 B20K 저장 행·Datumo) = 기록", eq(pds, {k: r["paired_G_vs_72B20K_stored"][k] for k in pds}))
# ⑦ 판정 재적용
hB = met(flags([x["text"] for x in hw["B"]], [x["gt"] for x in hw["B"]]))["exact"]
hG = met(flags([x["text"] for x in hw["G"]], [x["gt"] for x in hw["G"]]))["exact"]
vB = met(flags([x["text"] for x in vw["B"]], [x["value"] for x in vw["B"]]))["exact"]
vG = met(flags([x["text"] for x in vw["G"]], [x["value"] for x in vw["G"]]))["exact"]
nB = sum(1 for kind in KINDS for x in neg80[kind] if jneg(x, "B")["stage"] == "confirmed")
nG = sum(1 for kind in KINDS for x in neg80[kind] if jneg(x, "G")["stage"] == "confirmed")
rB, rG = agg_rec(rw["B"]), agg_rec(rw["G"])
pe = pd["human_exact"]
p_m = mcn(pe["gained"], pe["lost"])
cond = dict(c1a_human553_raw_exact_gain_ge_28=bool(hG - hB >= GAIN_MIN), c1b_human553_mcnemar_p_lt_0_05=bool(p_m < P_MAX),
            c2_datumo_confirmed_correct_increases=bool(rG["datumo"]["positive"]["correct"] > rB["datumo"]["positive"]["correct"]),
            c3a_datumo_confirmed_wrong_not_increases=bool(rG["datumo"]["positive"]["wrong"] <= rB["datumo"]["positive"]["wrong"]),
            c4_dc238_positive_confirmed_correct_not_decreases=bool(rG["dc238"]["positive"]["correct"] >= rB["dc238"]["positive"]["correct"]),
            c3b_dc238_confirmed_wrong_not_increases=bool(rG["dc238"]["positive"]["wrong"] <= rB["dc238"]["positive"]["wrong"]),
            c5_val280_exact_not_decreases=bool(vG >= vB), c6a_negatives_confirmed_not_increases=bool(nG <= nB),
            c6b_dc238_trap_confirmed_not_increases=bool(rG["dc238"]["trap"]["confirmed"] <= rB["dc238"]["trap"]["confirmed"]))
cond["all_pass"] = all(cond.values())
grp(f"주 판정(G10K 대 B10K, 카드 문구 그대로) 재적용 = 기록 — 사람 {hB}→{hG}·보호 {vB}→{vG}·Datumo 정/오 {rB['datumo']['positive']['correct']}/{rB['datumo']['positive']['wrong']}→"
    f"{rG['datumo']['positive']['correct']}/{rG['datumo']['positive']['wrong']}·짝 {pe['gained']}/{pe['lost']}·p {p_m:.6f}",
    cond == r["candidate_main"] and abs(p_m - r["mcnemar"]["p"]) <= 1e-6 and r["mcnemar"]["human553_gained"] == pe["gained"] and r["mcnemar"]["human553_lost"] == pe["lost"])
ops = dict(ops_datumo_correct_ge_27=bool(rG["datumo"]["positive"]["correct"] >= OPS_CORRECT_MIN), ops_datumo_wrong_le_14=bool(rG["datumo"]["positive"]["wrong"] <= OPS_WRONG_MAX))
grp(f"추가 운영 관문(72차 B20K 저장 27·29 대비 ≥{OPS_CORRECT_MIN}·≤{OPS_WRONG_MAX}) 재적용 = 기록",
    r["operational_gate"]["ops_datumo_correct_ge_27"] == ops["ops_datumo_correct_ge_27"] and r["operational_gate"]["ops_datumo_wrong_le_14"] == ops["ops_datumo_wrong_le_14"]
    and r["operational_gate"]["ops_pass"] == all(ops.values()) and r["operational_gate"]["G_datumo_correct"] == rG["datumo"]["positive"]["correct"]
    and r["operational_gate"]["G_datumo_wrong"] == rG["datumo"]["positive"]["wrong"])


def refq(rp, hs, vs, ns, arm, st=None):
    get = lambda dd: dd[arm] if st is None else dd[arm][st]
    x = get(rp)
    return dict(human553_exact=get(hs)["raw"]["exact"], val280_exact=get(vs)["raw"]["exact"], datumo=dict(correct=x["datumo"]["positive"]["correct"], wrong=x["datumo"]["positive"]["wrong"]),
                dc238_positive=dict(correct=x["dc238"]["positive"]["correct"], wrong=x["dc238"]["positive"]["wrong"]), dc238_trap_confirmed=x["dc238"]["trap"]["confirmed"],
                negatives_confirmed=get(ns)["total_confirmed"])


rs_ = r["reference_stored"]
grp("과거 시드 참고선 = reader72·reader79 재조회(재추론 0)", rs_["b72_10k"] == refq(r72["real_path"], r72["human553"], r72["synthetic_val280"], r72["negatives"], "B", "10000")
     and rs_["b72_20k"] == refq(r72["real_path"], r72["human553"], r72["synthetic_val280"], r72["negatives"], "B", "20000")
     and rs_["g79_10k"] == refq(r79["real_path"], r79["human553"], r79["synthetic_val280"], r79["negatives"], "G_10000")
     and rs_["g79_20k"] == refq(r79["real_path"], r79["human553"], r79["synthetic_val280"], r79["negatives"], "G_20000"))
print("mismatch groups", len(bad), bad if bad else "")
sys.exit(1 if bad else 0)
