"""72차 저장 행 독립 재집계 — eval_wide_glyph_72 의 요약·판정 코드를 부르지 않고 결과 JSON·행 파일·원 입력에서 다시 센다
(고정 규칙 classify_v2 만 공용으로 부른다). 추론은 하지 않는다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_72.py _diag/wide_lcd_glyph72_20261128/eval
불일치가 하나라도 있으면 종료 코드 1.
분모 — 보호 합성 val280 280·train slice 256·사람 밴드 위치 553·실경로 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·보호 음성 288(종별 96),
체크포인트 5K/10K/20K × 두 팔(A 보조 가중치 0·B 0.10)."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
d = Path(sys.argv[1]).resolve()
R = Path(__file__).resolve().parent
D72 = R / "_diag" / "wide_lcd_glyph72_20261128"
D71 = R / "_diag" / "reader_budget_curve71_20261128"
D70 = R / "_diag" / "reader_codebn70_20261128"
D69 = R / "_diag" / "reader_codeblank69_20261127"
D65 = R / "_diag" / "on_dedup65_20261127"
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
A, B = "A", "B"
ARMS, PT, KINDS = (A, B), ("5000", "10000", "20000"), ("no_meter", "off_lcd", "code")
KEYS = ("blank", "exact", "wrong", "more_digits", "fewer_digits", "first_missing", "last_missing")
bad = []
# 정본은 reader72.json, 연기(스모크)는 reader72_smoke.json — 스모크 폴더로도 이 자 자체를 검증할 수 있게 둘 다 읽는다.
r = J(d / ("reader72_smoke.json" if (d / "reader72_smoke.json").is_file() and not (d / "reader72.json").is_file() else "reader72.json"))
SMOKE = bool(r["smoke"])
# 분모 — 정본은 고정값. 스모크(--limit N)는 집합마다 앞 N 장만 본다.
NN = dict(val280=280, train256=256, human=553, real=2745, neg_kind=96)
if SMOKE:
    lim = int(r["human_input"]["n"])
    NN = dict(val280=min(280, lim), train256=min(256, lim), human=lim, real=lim, neg_kind=min(96, lim))
tr, wpj = J(D72 / "train72.json"), J(D72 / "pool" / "wide_pool.json")
wrows = {x["i"]: x for x in wpj["rows"]}


def grp(name, ok, mine=None, theirs=None):
    global bad
    if not ok:
        bad.append(name)
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | reader72 {theirs}"))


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


# ① 해시·관문·학습 기록
hb_ = r["hash_bindings"]
files = dict(script_sha256=R / "eval_wide_glyph_72.py", train72_json=D72 / "train72.json", prereg72_json=D72 / "prereg72.json",
             wide_pool_json=D72 / "pool" / "wide_pool.json", wide_inputs_npz=D72 / "pool" / "wide_inputs.npz",
             rows_oracle=R / "_diag/oracle_split_20261124/rows_oracle.jsonl", rows_real71=D71 / "eval" / "rows_real71_b0_5000.jsonl",
             rows_datumo_C=D65 / "eval" / "rows_datumo_C.jsonl", rows_dc238_C=D65 / "eval" / "rows_dc238_C.jsonl", protected_cache69=D69 / "eval" / "protected_cache69.json",
             human553_wide_npz=d / "human553_wide.npz", real_wide_crops_npz=d / "real_wide_crops.npz", neg_wide_crops_npz=d / "neg_wide_crops.npz",
             human_rows72=d / "human_rows72.jsonl", curve_rows72=d / "curve_rows72.jsonl", neg_rows72=d / "neg_rows72.json", tm_rows72=d / "tm_rows72.jsonl")
files.update({f"RDR_{a}_{p}": D72 / "ckpt" / f"RDR_{a}_{p}.pt" for a in ARMS for p in PT})
files.update({f"rows_real72_{a}_{p}": d / f"rows_real72_{a}_{p}.jsonl" for a in ARMS for p in PT})
grp("결과 자·입력·행 파일 해시 29종 = 기록·현재 파일", len(files) == 29 and set(hb_) == set(files) and all(hb_[k] == sha(p) for k, p in files.items()))
grp("관문 전부 참·smoke 표시 일치", all(v is True for v in r["gate"].values()) and r["input_gate"]["passed"] is True and r["smoke"] is SMOKE)
tg_ = tr["gate"]
grp("학습 기록 — 관문·두 팔 20,000 update·입력·타깃·초기화 해시 같음·체크포인트 6", all(tg_[k] is True for k in ("setup", "fixtures_ok", "ckpts_saved", "passed"))
     and isinstance(tg_["arms_same"], dict) and bool(tg_["arms_same"]) and all(v is True for v in tg_["arms_same"].values()) and tr["smoke"] is False
     and all(tr["arms"][a]["updates"] == 20000 and tr["arms"][a]["exposures"] == tr["arms"][A]["exposures"] for a in ARMS)
     and all(tr["arms"][A][k] == tr["arms"][B][k] for k in ("input_sha256", "target_sha256", "init_sha256"))
     and all(tr["arms"][a]["checkpoints"][p]["sha256"] == hb_[f"RDR_{a}_{p}"] for a in ARMS for p in PT)
     and tr["arms"][A]["aux_weight"] == 0.0 and tr["arms"][B]["aux_weight"] == 0.10)
fx = tr["fixtures"]
grp("학습 전 스모크 기록(초기화 동치·손실 참조 일치·가중치 0 기울기 0·헤드 타깃·유한)", fx["init_equal_CandidateBReader"] is True and fx["aux_matches_reference"] is True
     and fx["zero_weight_aux_grad_all_zero"] is True and fx["weighted_encoder_grads_differ"] is True and fx["weighted_aux_head_grad_nonzero"] is True
     and fx["head_target_equals_maxpool"] is True and fx["feature_hw"] == [20, 32])
# ② 보호 합성 곡선 행
crow = jsonl(d / "curve_rows72.jsonl")
grp("곡선 행 키 중복 0", len({(x["arm"], str(x["step"]), x["set"], x["k"]) for x in crow}) == len(crow))
td = lambda i: any(("time" in e["kind"] or "date" in e["kind"]) and e["included"] for e in wrows[i]["elements"])
for a in ARMS:
    for p in PT:
        for sname, ref in (("val280", "raw"), ("train256", "train256")):
            rs = [x for x in crow if x["arm"] == a and str(x["step"]) == p and x["set"] == sname]
            fl = flags([x["text"] for x in rs], [x["value"] for x in rs])
            grp(f"보호 합성 {a} {p} {sname} n·exact·오답·빈·자릿수", eq(met(fl), r["synthetic_val280"][a][p][ref]) and met(fl)["n"] == NN[sname])
        rs = [x for x in crow if x["arm"] == a and str(x["step"]) == p and x["set"] == "val280"]
        fl = flags([x["text"] for x in rs], [x["value"] for x in rs])
        st = r["synthetic_val280"][a][p]
        grp(f"보호 합성 층 {a} {p} 회전·날짜/시간·프로파일·자릿수·클립(분모 고정)", eq(strat(rs, fl, lambda x: wrows[x["k"]]["rot"]), st["by_rot"])
             and eq(strat(rs, fl, lambda x: "time_or_date_included" if td(x["k"]) else "without"), st["by_time_date"])
             and eq(strat(rs, fl, lambda x: wrows[x["k"]]["profile"]), st["by_profile"]) and eq(strat(rs, fl, lambda x: len(str(x["value"]))), st["by_digit_n"])
             and eq(strat(rs, fl, lambda x: "clipped" if any(wrows[x["k"]]["clipped"]) else "unclipped"), st["by_clipped"]))
        grp(f"층 분모 합 = {NN['val280']} ({a} {p})", all(sum(v["n"] for v in st[k].values()) == NN["val280"] for k in ("by_rot", "by_time_date", "by_profile", "by_digit_n", "by_clipped")))
# ③ 사람 밴드 위치 553
hrows = jsonl(d / "human_rows72.jsonl")
orc = {x["id"]: x for x in jsonl(R / "_diag/oracle_split_20261124/rows_oracle.jsonl") if x.get("limit") and x.get("verify", {}).get("band_box")}


def clipped_h(i):
    x0, y0, x1, y1 = orc[i]["verify"]["band_box"]
    w, h = x1 - x0, y1 - y0
    return "clipped" if (x0 - .35 * w < 0 or y0 - .75 * h < 0 or x1 + .35 * w > orc[i]["disp_w"] or y1 + .75 * h > orc[i]["disp_h"]) else "unclipped"


for a in ARMS:
    for p in PT:
        rs = [x for x in hrows if x["arm"] == a and str(x["step"]) == p]
        fl = flags([x["text"] for x in rs], [x["gt"] for x in rs])
        grp(f"사람 553 {a} {p} n·exact·오답·빈·자릿수(사람 크롭과 C 크롭을 합치지 않는다)", eq(met(fl), r["human553"][a][p]["raw"]) and met(fl)["n"] == NN["human"])
        grp(f"사람 553 층 {a} {p} 코퍼스·자릿수·클립", eq(strat(rs, fl, lambda x: x["corpus"]), r["human553"][a][p]["by_corpus"])
             and eq(strat(rs, fl, lambda x: len(x["gt"])), r["human553"][a][p]["by_digit_n"]) and eq(strat(rs, fl, lambda x: clipped_h(x["id"])), r["human553"][a][p]["by_clipped"]))
hz = np.load(d / "human553_wide.npz")
grp(f"사람 넓은 크롭 npz {NN['human']}·입력 크기 160×256·id·SHA 순서", hz["crops"].shape == (NN["human"], 160, 256) and [x["id"] for x in hrows if x["arm"] == A and x["step"] == 5000] == [str(s) for s in hz["id"]])
# ④ 실경로(저장 C 검출 상자 확장)
rows70 = {x["id"]: x for x in jsonl(D71 / "eval" / "rows_real71_b0_5000.jsonl")}
jr = lambda x: cps.classify_v2(x["detector_score"], x["detector_fraction"], x["text"], x["conf"], dict(source=x["source"], value=x["gt"]))
nd, ndc = (2507, 238) if not SMOKE else (sum(1 for x in list(rows70.values())[:NN["real"]] if x["corpus"] == "datumo"), sum(1 for x in list(rows70.values())[:NN["real"]] if x["corpus"] == "dc238"))
ndcp, ndct = (207, 31) if not SMOKE else (sum(1 for x in list(rows70.values())[:NN["real"]] if x["corpus"] == "dc238" and x["positive"]), sum(1 for x in list(rows70.values())[:NN["real"]] if x["corpus"] == "dc238" and not x["positive"]))
for a in ARMS:
    for p in PT:
        real = jsonl(d / f"rows_real72_{a}_{p}.jsonl")
        ids = [x["id"] for x in real]
        grp(f"실경로 행 {a} {p} {NN['real']:,}·id 중복 0·검출 점수·면적·상자·라벨 = 71차 저장 행", len(real) == NN["real"] == len(set(ids)) and all(
            x["detector_score"] == rows70[x["id"]]["detector_score"] and x["detector_fraction"] == rows70[x["id"]]["detector_fraction"]
            and x["pred_box_display"] == rows70[x["id"]]["pred_box_display"] and (x["corpus"], x["positive"], x["gt"], x["source"]) ==
            (rows70[x["id"]]["corpus"], rows70[x["id"]]["positive"], rows70[x["id"]]["gt"], rows70[x["id"]]["source"]) for x in real))
        t = r["real_path"][a][p]
        m = {}
        for c in ("datumo", "dc238"):
            rs = [x for x in real if x["corpus"] == c]
            pos, trp = [x for x in rs if x["positive"]], [x for x in rs if not x["positive"]]
            cnt = Counter(jr(x)["outcome"] for x in pos)
            fl = flags([x["text"] for x in pos], [x["gt"] for x in pos])
            m[c] = dict(n=len(rs), pos=(len(pos), cnt["correct"], cnt["wrong"], cnt["unconfirmed"]), raw=met(fl),
                        trap=(len(trp), sum(jr(x)["stage"] == "confirmed" for x in trp)))
        tp = t["datumo"]["positive"]
        grp(f"실경로 Datumo {a} {p} {nd:,}·확정 정답·확정 오답·미확정", (m["datumo"]["n"], m["datumo"]["pos"]) == (nd, (tp["n"], tp["correct"], tp["wrong"], tp["unconfirmed"])))
        grp(f"실경로 Datumo {a} {p} 원판독(게이트 없음) n·exact·오답·빈·자릿수", eq(m["datumo"]["raw"], t["datumo"]["raw"]))
        tp = t["dc238"]["positive"]
        grp(f"실경로 DC238 {a} {p} {ndc:,}(양성 {ndcp}·함정 {ndct})·확정 정답·확정 오답·미확정·함정 확정", (m["dc238"]["n"], m["dc238"]["pos"], m["dc238"]["trap"]) == (ndc, (ndcp, tp["correct"], tp["wrong"], tp["unconfirmed"]), (ndct, t["dc238"]["trap"]["confirmed"])))
        grp(f"실경로 DC238 {a} {p} 원판독(게이트 없음)", eq(m["dc238"]["raw"], t["dc238"]["raw"]))
        pos_all = [x for x in real if x["positive"]]
        fl_all = flags([x["text"] for x in pos_all], [x["gt"] for x in pos_all])
        # real_pos 는 classify_v2 의 수치 같음 정의('088' = 88, 71차 와 같다) — 문자열 exact 와 따로 센다
        grp(f"실경로 양성 합산 원판독 {a} {p} — 수치 같음·끝자리 누락·첫자리 누락·자리 추가·빈", t["raw_exact"] == dict(real_pos=sum(jr(x)["raw_correct"] for x in pos_all), first_missing=sum(f["first_missing"] for f in fl_all),
                                                                                                               last_missing=sum(f["last_missing"] for f in fl_all), more_digits=sum(f["more_digits"] for f in fl_all), blank=sum(f["blank"] for f in fl_all)))
        lz = sum(1 for x in pos_all if x["text"] and x["text"].isdigit() and len(x["text"]) > len(str(x["gt"])) and x["text"].lstrip("0") == str(x["gt"]))
        print(f"INFO 실경로 양성 {a} {p} — 수치 같음 {sum(jr(x)['raw_correct'] for x in pos_all)} · 문자열 exact {sum(f['exact'] for f in fl_all)} · 그 차이(앞자리 0 판독) {lz}")
        if not SMOKE:
            grp(f"정본 분모 {a} {p} — Datumo 2,507·DC238 238=양성 207+함정 31", (m["datumo"]["n"], m["dc238"]["n"], m["dc238"]["pos"][0], m["dc238"]["trap"][0]) == (2507, 238, 207, 31))
        grp(f"실경로 합 {a} {p}", t["real"] == dict(correct=m["datumo"]["pos"][1] + m["dc238"]["pos"][1], wrong=m["datumo"]["pos"][2] + m["dc238"]["pos"][2]))
# ⑤ 보호 음성 288
neg = J(d / "neg_rows72.json")["neg_out"]
pc69 = J(D69 / "eval" / "protected_cache69.json")["neg"]
jneg = lambda x: cps.classify_v2(x["score"], x["fraction"], x["text"], x["conf"], dict(source="synthetic_negative", value=None))
for a in ARMS:
    for p in PT:
        tot = 0
        for kind in KINDS:
            rr = [dict(seed=x["seed"], score=x["score"], fraction=x["fraction"], text=x[f"{a}_{p}"]["text"], conf=x[f"{a}_{p}"]["conf"]) for x in neg[kind]]
            jj = [jneg(x) for x in rr]
            t2 = r["negatives"][a][p][kind]
            ok = (t2["n"], t2["confirmed"], t2["rejected"], t2["gate_pass"], t2["stage"]) == (NN["neg_kind"], sum(x["stage"] == "confirmed" for x in jj), sum(x["outcome"] == "rejected" for x in jj),
                                                                                             sum(x["stage"] != "detector_gate" for x in jj), dict(Counter(x["stage"] for x in jj)))
            ok = ok and t2["confirmed_seeds"] == [x["seed"] for x, y in zip(rr, jj) if y["stage"] == "confirmed"]
            grp(f"보호 음성 {kind} {a} {p}(관문 통과·확정·거절·계층·seed)", ok)
            tot += t2["confirmed"]
        grp(f"보호 음성 합 {a} {p}", r["negatives"][a][p]["total_confirmed"] == tot)
grp("음성 행 입력 = 69차 캐시(점수·면적·seed, 종별 96)", all(len(neg[k]) == NN["neg_kind"] and all(x["score"] == pc69[k][j]["score"] and x["fraction"] == pc69[k][j]["fraction"] and x["seed"] == pc69[k][j]["seed"]
                                                                                     for j, x in enumerate(neg[k])) for k in KINDS))
# ⑤-보조 배치 통계 읽기(train 모드) — 보조 진단, 판정에 쓰지 않는다. 행 파일에서 다시 센다
tm_rows = jsonl(d / "tm_rows72.jsonl")
grp("배치 통계 읽기 행 키 중복 0·집합 val280·human553·real", len({(x["arm"], str(x["step"]), x["set"], x.get("k", x.get("id"))) for x in tm_rows}) == len(tm_rows)
     and all(sum(1 for x in tm_rows if x["arm"] == a and str(x["step"]) == p and x["set"] == s) == n for a in ARMS for p in PT for s, n in (("val280", NN["val280"]), ("human553", NN["human"]), ("real", NN["real"]))))
for a in ARMS:
    for p in PT:
        tmm = r["diag_bn_train_mode"][a][p]
        rs = [x for x in tm_rows if x["arm"] == a and str(x["step"]) == p and x["set"] == "val280"]
        grp(f"배치 통계 읽기 val280 {a} {p} n·exact·오답·빈·자릿수", eq(met(flags([x["text"] for x in rs], [wrows[x["k"]]["value"] for x in rs])), tmm["val280"]))
        rs = [x for x in tm_rows if x["arm"] == a and str(x["step"]) == p and x["set"] == "human553"]
        hv = {x["id"]: x["gt"] for x in hrows if x["arm"] == a and x["step"] == int(p)}
        grp(f"배치 통계 읽기 human553 {a} {p}", eq(met(flags([x["text"] for x in rs], [hv[x["id"]] for x in rs])), tmm["human553"]))
        rs = [x for x in tm_rows if x["arm"] == a and str(x["step"]) == p and x["set"] == "real"]
        base = {x["id"]: x for x in jsonl(d / f"rows_real72_{a}_{p}.jsonl")}
        jjt = {x["id"]: cps.classify_v2(base[x["id"]]["detector_score"], base[x["id"]]["detector_fraction"], x["text"], x["conf"], dict(source=base[x["id"]]["source"], value=base[x["id"]]["gt"])) for x in rs}
        grp(f"배치 통계 읽기 실경로 {a} {p} 정답·오답·함정 확정", tmm["real"] == dict(
            correct=sum(jjt[x["id"]]["outcome"] == "correct" for x in rs if base[x["id"]]["positive"]), wrong=sum(jjt[x["id"]]["outcome"] == "wrong" for x in rs if base[x["id"]]["positive"]),
            trap_confirmed=sum(jjt[x["id"]]["stage"] == "confirmed" for x in rs if not base[x["id"]]["positive"])))
# ⑥ 짝 전이(5K 대비)·후보 조건
def tr_(base, cur, key, ex):
    b = {key(x): ex(x) for x in base}
    c = {key(x): ex(x) for x in cur}
    return dict(n=len(b), gained=sum(c[k] and not b[k] for k in b), lost=sum(b[k] and not c[k] for k in b))


for a in ARMS:
    for p in PT[1:]:
        pp = r["paired_vs_5k"][a][p]
        h5, hp = [x for x in hrows if x["arm"] == a and x["step"] == 5000], [x for x in hrows if x["arm"] == a and x["step"] == int(p)]
        r5, rp = jsonl(d / f"rows_real72_{a}_5000.jsonl"), jsonl(d / f"rows_real72_{a}_{p}.jsonl")
        v5, vp = ([x for x in crow if x["arm"] == a and x["step"] == 5000 and x["set"] == "val280"], [x for x in crow if x["arm"] == a and x["step"] == int(p) and x["set"] == "val280"])
        grp(f"짝 전이 {a} {p}(사람 exact·실경로 정답·오답·보호 exact)", pp == dict(
            human_exact=tr_(h5, hp, lambda x: x["id"], lambda x: x["text"] == x["gt"]), real_correct=tr_(r5, rp, lambda x: x["id"], lambda x: jr(x)["outcome"] == "correct"),
            real_wrong=tr_(r5, rp, lambda x: x["id"], lambda x: jr(x)["outcome"] == "wrong"), val280_exact=tr_(v5, vp, lambda x: x["k"], lambda x: x["text"] == x["value"])))
h, rp_, v, ng = ({a: r["human553"][a]["20000"]["raw"]["exact"] for a in ARMS}, {a: r["real_path"][a]["20000"] for a in ARMS},
                 {a: r["synthetic_val280"][a]["20000"]["raw"]["exact"] for a in ARMS}, {a: r["negatives"][a]["20000"]["total_confirmed"] for a in ARMS})
cond = dict(c1_human_wide_raw_exact_increases=h[B] > h[A], c2a_realpath_datumo_correct_increases=rp_[B]["datumo"]["positive"]["correct"] > rp_[A]["datumo"]["positive"]["correct"],
            c2b_realpath_datumo_wrong_not_increases=rp_[B]["datumo"]["positive"]["wrong"] <= rp_[A]["datumo"]["positive"]["wrong"],
            c3a_realpath_dc238_positive_correct_not_decreases=rp_[B]["dc238"]["positive"]["correct"] >= rp_[A]["dc238"]["positive"]["correct"],
            c3b_protected_synthetic_exact_not_decreases=v[B] >= v[A], c4a_trap_confirmed_not_increases=rp_[B]["dc238"]["trap"]["confirmed"] <= rp_[A]["dc238"]["trap"]["confirmed"],
            c4b_negatives_confirmed_not_increases=ng[B] <= ng[A])
cond["all_pass"] = all(cond.values())
grp("후보 조건(20K B 대 A, 카드 문구 그대로) 재적용 = 기록", cond == r["candidate"])
grp("사전 고정 사례 71차 204/119/158 기록", set(r["prefixed_cases_71"]) <= {"glucose_batch2/2503", "glucose_batch1/1050", "glucose_batch1/1066"} and all(v["gt"] in ("204", "119", "158") for v in r["prefixed_cases_71"].values()))
print("mismatch groups", len(bad), bad if bad else "")
sys.exit(1 if bad else 0)
