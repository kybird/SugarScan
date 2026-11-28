"""71차 저장 행 독립 재집계 — eval_budget_curve_71 의 요약·판정 코드를 부르지 않고 curve71.json·curve_rows71.jsonl·실경로 행 파일·원 입력에서 다시 센다
(고정 규칙 classify_v2·box_iou·oracle 행·Pool 로더만 공용으로 부른다). 추론은 하지 않는다.
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_71.py _diag/reader_budget_curve71_20261128/eval
불일치가 하나라도 있으면 종료 코드 1.
분모 — 곡선: 22차 train slice 256·train 1,585·보호 280·사람 크롭 553 × 체크포인트 7 × 팔 2.
실경로: 실촬 2,745(Datumo 2,507·DC238 238=양성 207+함정 31)·val280 280·음성 288(종별 96) × 점 5K·10K·20K × 팔 2."""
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
D71 = R / "_diag" / "reader_budget_curve71_20261128"
D70 = R / "_diag" / "reader_codebn70_20261128"
D69 = R / "_diag" / "reader_codeblank69_20261127"
D65 = R / "_diag" / "on_dedup65_20261127"
RB = R / "_diag" / "reader_budget_20261125"
import candidate_paths_smoke as cps

J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
tsha = lambda a: hashlib.sha256(np.ascontiguousarray(np.asarray(a, np.float32)).tobytes()).hexdigest()
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
digest = lambda items: hashlib.sha256("\n".join(str(x) for x in items).encode()).hexdigest()
r = J(d / "curve71.json")
crow = jsonl(d / "curve_rows71.jsonl")
A, B = "b0", "b12"
ARMS = (A, B)
COL5 = {A: "r5k", B: "r12"}
CK = ("1000", "2500", "5000", "7500", "10000", "15000", "20000")
PT = ("5000", "10000", "20000")
SETS = {"train256_22": 256, "train1585": 1585, "val280": 280, "human553": 553}
KINDS = ("no_meter", "off_lcd", "code")
bad = 0


def grp(name, ok, mine=None, theirs=None):
    global bad
    bad += not ok
    print(("OK   " if ok else "FAIL ") + name + ("" if ok else f" | 재계산 {mine} | curve71 {theirs}"))


def judge(x):
    return cps.classify_v2(x["detector_score"], x["detector_fraction"], x["text"], x["conf"], dict(source=x["source"], value=x["gt"]))


def jval(x):
    return cps.classify_v2(x["score"], x["fraction"], x["text"], x["conf"], dict(source="human", value=x["value"]))


def jneg(x):
    return cps.classify_v2(x["score"], x["fraction"], x["text"], x["conf"], dict(source="synthetic_negative", value=None))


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


def rows_of(arm, p):
    return jsonl(d / f"rows_real71_{arm}_{p}.jsonl"), J(d / f"val_rows71_{arm}_{p}.json"), J(d / f"neg_rows71_{arm}_{p}.json")


def crs(arm, step, s):
    return [x for x in crow if x["arm"] == arm and str(x["step"]) == str(step) and x["set"] == s]


# ① 해시·관문
hb_ = r["hash_bindings"]
files = dict(script_sha256=R / "eval_budget_curve_71.py", train71_json=D71 / "train71.json", prereg71_json=D71 / "prereg71.json",
             human553_crops_npz=D71 / "human553_crops.npz", seal_gate_json=D71 / "seal_gate.json",
             rows_real70=D70 / "eval" / "rows_real70.jsonl", val_rows70=D70 / "eval" / "val_rows70.json", neg_rows70=D70 / "eval" / "neg_rows70.json",
             reader70_json=D70 / "eval" / "reader70.json", protected_cache69=D69 / "eval" / "protected_cache69.json",
             protected_crops69_npz=D69 / "eval" / "protected_crops69.npz", reader_budget_json=RB / "reader_budget.json",
             rows_datumo_C=D65 / "eval" / "rows_datumo_C.jsonl", rows_dc238_C=D65 / "eval" / "rows_dc238_C.jsonl", rows_oracle=R / "_diag/oracle_split_20261124/rows_oracle.jsonl")
grp("결과 자·입력 해시 15종 = 현재 파일", len(files) == 15 and all(hb_[k] == sha(p) for k, p in files.items()))
outf = {f"rows_real71_{a}_{p}": d / f"rows_real71_{a}_{p}.jsonl" for a in ARMS for p in PT}
outf |= {f"val_rows71_{a}_{p}": d / f"val_rows71_{a}_{p}.json" for a in ARMS for p in PT}
outf |= {f"neg_rows71_{a}_{p}": d / f"neg_rows71_{a}_{p}.json" for a in ARMS for p in PT}
outf["curve_rows71"] = d / "curve_rows71.jsonl"
grp("결과 행 파일 해시 19종 = 현재 파일", all(hb_[k] == sha(p) for k, p in outf.items()))
grp("관문 전부 참", all(v is True for v in r["gate"].values()) and r["gate"]["passed"] is True)
grp("집합 동일성(6)·22차 대조·70차 대조 전부 참", len(r["set_identity"]["equal_to_prereg"]) == 6 and all(v is True for v in r["set_identity"]["equal_to_prereg"].values())
    and r["curve22_check"]["ok"] is True and r["xcheck70"]["ok"] is True)
grp("검출기 재추론 0·재렌더 0·실촬 학습 0", all(r["detector_re_runs"][k] == 0 for k in ("real", "protected_val", "protected_neg", "re_render", "real_training")))
grp("크롭 복원 계약(same 2,691·recovered 54·실패 0)", r["crop_restore"] == dict(status={"same": 2691, "recovered": 54}, sha_fail=0, vs_70={"same": 2691, "recovered": 54, "same_as_70": True}))
grp("smoke 아님", r["smoke"] is False)
pre = J(D71 / "eval_prereg71.json")
grp("실행 전 기록의 자 해시 = 결과 자 해시·읽기 선 5 가 결과 전에 고정", pre["script"]["sha256"] == hb_["script_sha256"] and pre["rise_rule"]["rise_min"] == r["rise_rule"]["rise_min"] == 5)
pr = J(D71 / "prereg71.json")
tr = J(D71 / "train71.json")
grp("학습 기록 관문·두 팔 20,000 update·첫 5K 참조 동치", all(v is True for v in tr["gate"].values())
    and all(tr["arms"][a]["updates"] == 20000 and tr["arms"][a]["checkpoints"]["5000"]["reference"]["all_equal"] is True
            and tr["arms"][a]["checkpoints"]["5000"]["reference"]["max_abs_diff"] == 0.0 for a in ARMS))
grp("체크포인트 파일 해시 14 = 학습 기록", all(sha(D71 / "ckpt" / f"RDR_{a}_{c}.pt") == tr["arms"][a]["checkpoints"][c]["ckpt_sha256"] == r["real_path"][a][p]["ckpt_sha256"]
                                                for a in ARMS for c in CK for p in (p for p in PT if p == c)))
# ② 곡선 — 행 파일에서 다시 센다
grp("곡선 행 키 중복 0·행 수 37,436", len({(x["arm"], str(x["step"]), x["set"], x["i"]) for x in crow}) == len(crow) == 2 * 7 * (256 + 1585 + 280 + 553))
for a in ARMS:
    for c in CK:
        for s, n in SETS.items():
            rs = crs(a, c, s)
            ex = [x["text"] == x["value"] for x in rs]
            wrong = [x["text"] != "" and not e for x, e in zip(rs, ex)]
            miss = Counter(m for x in rs if (m := missing_cls(x["text"], x["value"])))
            t = r["curves"][a][c][s]
            mine = (n, sum(ex), wrong.count(True), sum(x["text"] == "" for x in rs), miss["first_missing"], miss["last_missing"],
                    sum(e and x["conf"] >= cps.READ_CONF for x, e in zip(rs, ex)), sum(w and x["conf"] >= cps.READ_CONF for x, w in zip(rs, wrong)))
            theirs = (t["n"], t["exact"], t["wrong"], t["blank"], t["first_missing"], t["last_missing"], t["exact_conf"], t["wrong_conf"])
            # 행 파일의 손실은 장별 6자리 반올림값이라 평균·중앙값은 기록(전체 정밀도 평균을 6자리 반올림)과 ±1e-6 안에서만 같을 수 있다
            loss = (round(float(np.mean([x["loss"] for x in rs])), 6), round(float(np.median([x["loss"] for x in rs])), 6))
            loss_ok = abs(float(np.mean([x["loss"] for x in rs])) - t["ctc_loss_mean"]) <= 1e-6 and abs(float(np.median([x["loss"] for x in rs])) - t["ctc_loss_median"]) <= 1e-6
            grp(f"곡선 {a} {c} {s}(n·exact·오답·빈·첫·끝 누락·확정 정답·확정 오답 동치, 손실 평균·중앙값 ±1e-6)", len(rs) == n and mine == theirs and loss_ok, (mine, loss), (theirs, (t["ctc_loss_mean"], t["ctc_loss_median"])))
        grp(f"곡선 {a} {c} 학습 시간 = 학습 기록", all(r["curves"][a][c][s]["seconds_since_start"] == tr["arms"][a]["checkpoints"][c]["seconds_since_start"] for s in SETS))
tr_i = [x["i"] for x in crs(A, 1000, "train1585")]
va_i = [x["i"] for x in crs(A, 1000, "val280")]
hu = crs(A, 1000, "human553")
grp("train 1,585 idx = prereg71 봉인·val 280 idx = 봉인·교집합 0", len(tr_i) == 1585 and digest(tr_i) == pr["curves"]["train_slice"]["idx_digest"]
    and len(va_i) == 280 and digest(va_i) == pr["curves"]["val280"]["idx_digest"] and not set(tr_i) & set(va_i))
grp("22차 train slice 256 = train 1,585 의 앞 256", [x["i"] for x in crs(A, 1000, "train256_22")] == tr_i[:256])
grp("사람 크롭 553 값 = prereg71 행의 gt(순서 포함)", [x["value"] for x in hu] == [h["gt"] for h in pr["curves"]["human553"]["rows"]] and [x["i"] for x in hu] == list(range(553)))
grp("두 팔의 집합·값·순서 같음", all([ (x["i"], x["value"]) for x in crs(A, c, s)] == [(x["i"], x["value"]) for x in crs(B, c, s)] for c in CK for s in SETS))
# ③ 곡선 짝(5K 대비 raw exact 획득·상실)·22차 기록 직접 대조·집합 크롭 SHA
for a in ARMS:
    for s in SETS:
        b = {x["i"]: x["text"] == x["value"] for x in crs(a, 5000, s)}
        for c in CK:
            if c == "5000":
                continue
            x = {q["i"]: q["text"] == q["value"] for q in crs(a, c, s)}
            t = r["paired_curve"][a][s][c]
            grp(f"곡선 짝 {a} {c} {s}", (t["gained_exact"], t["lost_exact"], t["delta_exact"]) == (sum(x[k] and not b[k] for k in b), sum(b[k] and not x[k] for k in b), sum(x.values()) - sum(b.values())))
rb = J(RB / "reader_budget.json")
for c in ("1000", "2500", "5000"):
    e, v, t_ = rb["eval"][c], crs(A, c, "val280"), crs(A, c, "train256_22")
    grp(f"A {c} 보호 280·train slice 256 = 22차 기록(exact·오답·빈)", (e["gt_val280"]["exact"], e["gt_val280"]["wrong_nonblank"], e["gt_val280"]["blank"], e["gt_train_slice"]["exact"]) ==
        (sum(x["text"] == x["value"] for x in v), sum(x["text"] != "" and x["text"] != x["value"] for x in v), sum(x["text"] == "" for x in v), sum(x["text"] == x["value"] for x in t_)))
import compare_scale_2k as cs
pool = cs.Pool(R / "_diag/scale_pool_20261123")
pc = pool.crops
grp("합성 train 1,585·val 280 크롭 픽셀 SHA = pool 행 기록·봉인 digests", all(tsha(pc[i]) == pool.rows[i]["crop_tensor_sha256"] for i in tr_i + va_i)
    and digest(pool.rows[i]["crop_tensor_sha256"] for i in tr_i) == pr["curves"]["train_slice"]["crop_sha_digest"] and digest(pool.rows[i]["crop_tensor_sha256"] for i in va_i) == pr["curves"]["val280"]["crop_sha_digest"])
hc = np.ascontiguousarray(np.load(D71 / "human553_crops.npz")["crops"]).astype(np.float32)
grp("사람 크롭 553 픽셀 SHA = prereg71 행", hc.shape == (553, 96, 144) and all(tsha(hc[k]) == h["crop_sha"] for k, h in enumerate(pr["curves"]["human553"]["rows"])))
# ④ 실경로 — 행 파일에서 다시 적용·집계
rows70 = {x["id"]: x for x in jsonl(D70 / "eval" / "rows_real70.jsonl")}
val70 = {x["i"]: x for x in J(D70 / "eval" / "val_rows70.json")}
neg70f = J(D70 / "eval" / "neg_rows70.json")["neg_out"]
neg70 = {(kind, x["seed"]): x for kind, rr in neg70f.items() for x in rr}
r70 = J(D70 / "eval" / "reader70.json")
pc69 = J(D69 / "eval" / "protected_cache69.json")
z9 = np.load(D69 / "eval" / "protected_crops69.npz")
zv = np.ascontiguousarray(z9["val"]).astype(np.float32)
grp("val280 캐시 크롭 280 SHA = 69차 캐시", zv.shape[0] == 280 and all(tsha(zv[k]) == pc69["val"][str(int(i))]["crop_sha"] for k, i in enumerate(z9["val_i"])))
zn = np.ascontiguousarray(z9["neg"]).astype(np.float32)
k_, neg_ok = 0, True
for kind in KINDS:
    for x in pc69["neg"][kind]:
        if x["crop_sha"] is not None:
            neg_ok = neg_ok and tsha(zn[k_]) == x["crop_sha"]
            k_ += 1
grp("음성 캐시 크롭 287 SHA = 69차 캐시(순서대로)", neg_ok and k_ == 287 and len(zn) == 287)
import eval_confuse_39 as e39
import verify_path_contract_32 as vpc
hb = {x["id"]: [float(v) for v in x["verify"]["band_box"]] for x in e39.jsonl(R / "_diag/oracle_split_20261124/rows_oracle.jsonl") if x.get("limit") and x.get("verify", {}).get("band_box")}
grp("553 라벨 집합 = oracle", len(hb) == 553)


def summ(real, val, neg):
    """행에 고정 규칙을 다시 적용해 세 요약 — 평가 자 요약과 항목별로 비교한다."""
    out = {}
    for c in ("datumo", "dc238"):
        rs = [x for x in real if x["corpus"] == c]
        pos, trp = [x for x in rs if x["positive"]], [x for x in rs if not x["positive"]]
        cnt = Counter(judge(x)["outcome"] for x in pos)
        miss = Counter(m for x in pos if (m := missing_cls(x["text"], x["gt"])))
        out[c] = dict(positive=(len(pos), cnt["correct"], cnt["wrong"], cnt["unconfirmed"], sum(x["text"] == "" for x in pos), miss["first_missing"], miss["last_missing"]),
                      trap=(len(trp), sum(judge(x)["stage"] == "confirmed" for x in trp), sum(judge(x)["outcome"] == "unlabeled_confirmed" for x in trp)))
    cnt = Counter(jval(x)["outcome"] for x in val)
    miss = Counter(m for x in val if (m := missing_cls(x["text"], x["value"])))
    out["val280"] = (len(val), cnt["correct"], cnt["wrong"], cnt["unconfirmed"], sum(x["text"] == "" for x in val), miss["first_missing"], miss["last_missing"])
    out["neg"] = {k: (len(neg[k]), sum(jneg(x)["stage"] == "confirmed" for x in neg[k]), sum(jneg(x)["stage"] != "detector_gate" for x in neg[k]), dict(Counter(jneg(x)["stage"] for x in neg[k]))) for k in neg}
    return out


def theirs(t):
    out = {}
    for c in ("datumo", "dc238"):
        p = t[c]["positive"]
        out[c] = dict(positive=(p["n"], p["correct"], p["wrong"], p["unconfirmed"], p["blank"], p["first_missing"], p["last_missing"]),
                      trap=(t[c]["trap"]["n"], t[c]["trap"]["confirmed"], t[c]["trap"]["unlabeled_confirmed"]))
    out["val280"] = tuple(t["val280"][k] for k in ("n", "correct", "wrong", "unconfirmed", "blank", "first_missing", "last_missing"))
    out["neg"] = {k: (v["n"], v["confirmed"], v["gate_pass"], v["stage"]) for k, v in t["negatives"]["kinds"].items()}
    return out


def pos553(real, c):
    w = [x for x in real if x["corpus"] == c and x["id"] in hb and judge(x)["outcome"] == "wrong"]
    iou = lambda x: float(vpc.box_iou([float(v) for v in x["pred_box_display"]], hb[x["id"]]))
    return (len(w), sum(iou(x) >= .5 for x in w), sum(iou(x) < .5 for x in w))


S = {}
for a in ARMS:
    for p in PT:
        real, val, neg = S[(a, p)] = rows_of(a, p)
        grp(f"실촬 행 {a} {p} 2,745·id 중복 0·검출 점수·면적·상자·라벨 = 70차 행", len(real) == 2745 == len({x["id"] for x in real}) and all(
            x["detector_score"] == rows70[x["id"]]["detector_score"] and x["detector_fraction"] == rows70[x["id"]]["detector_fraction"] and x["pred_box_display"] == rows70[x["id"]]["pred_box_display"]
            and (x["corpus"], x["positive"], x["gt"], x["source"]) == (rows70[x["id"]]["corpus"], rows70[x["id"]]["positive"], rows70[x["id"]]["gt"], rows70[x["id"]]["source"]) for x in real))
        grp(f"분모 {a} {p} Datumo 양성 2,507·DC238 양성 207·함정 31·val280 280·음성 종별 96",
            (len([x for x in real if x["corpus"] == "datumo" and x["positive"]]), len([x for x in real if x["corpus"] == "dc238" and x["positive"]]),
             len([x for x in real if x["corpus"] == "dc238" and not x["positive"]]), len(val), [len(neg[k]) for k in KINDS]) == (2507, 207, 31, 280, [96, 96, 96]))
        t, m = r["real_path"][a][p]["summary"], summ(real, val, neg)
        for key in ("datumo", "dc238", "val280"):
            grp(f"실경로 재적용 {a} {p} {key}", m[key] == theirs(t)[key], m[key], theirs(t)[key])
        grp(f"실경로 재적용 {a} {p} 음성 종별(관문 통과·확정·계층)", m["neg"] == theirs(t)["neg"], m["neg"], theirs(t)["neg"])
        for c in ("datumo", "dc238"):
            q = t[c]["wrong_confirmed_553_position"]
            grp(f"위치 오인 {a} {p} {c}", (q["wrong_confirmed_553"], q["position_ok"], q["position_mislocated"]) == pos553(real, c))
        grp(f"실경로 합계·음성 합·원판독 정답 {a} {p}", (t["real"]["correct"], t["real"]["wrong"], t["real"]["unconfirmed"]) == (m["datumo"]["positive"][1] + m["dc238"]["positive"][1], m["datumo"]["positive"][2] + m["dc238"]["positive"][2], m["datumo"]["positive"][3] + m["dc238"]["positive"][3])
            and t["negatives"]["confirmed"] == sum(v[1] for v in m["neg"].values()) and t["negatives"]["gate_pass"] == sum(v[2] for v in m["neg"].values())
            and t["raw_exact"] == dict(real_pos=sum(judge(x)["raw_correct"] for x in real if x["positive"]), val280=sum(jval(x)["raw_correct"] for x in val)))
        grp(f"val280·음성 행 입력 {a} {p} = 69차 캐시(점수·면적·값·seed)", all(x["score"] == pc69["val"][str(x["i"])]["score"] and x["fraction"] == pc69["val"][str(x["i"])]["fraction"] and x["value"] == val70[x["i"]]["value"] for x in val)
            and all(x["score"] == pc69["neg"][k][j]["score"] and x["fraction"] == pc69["neg"][k][j]["fraction"] and x["seed"] == pc69["neg"][k][j]["seed"] for k in KINDS for j, x in enumerate(neg[k])))
# ⑤ 5K 저장 행 재사용 — 행·요약·70차 정본 기록
for a in ARMS:
    col = COL5[a]
    real, val, neg = S[(a, "5000")]
    grp(f"5K 행 {a} 판독문·확신도 = 70차 저장 열 {col}", all(x["text"] == rows70[x["id"]][col]["text"] and x["conf"] == rows70[x["id"]][col]["conf"] for x in real)
        and all(x["text"] == val70[x["i"]][col]["text"] and x["conf"] == val70[x["i"]][col]["conf"] for x in val)
        and all(x["text"] == neg70[(k, x["seed"])][col]["text"] and x["conf"] == neg70[(k, x["seed"])][col]["conf"] for k in KINDS for x in neg[k]))
    u = r["real_path"][a]["5000"]["reuse5k"]
    grp(f"5K 재사용 확인 {a} 전부 참(2,745·280·288 판독문 일치·참조 체크포인트 텐서 동치)·10K·20K 은 재사용 없음", u["ok"] is True and u["real"]["text_equal"] == 2745 and u["val280"]["text_equal"] == 280
        and sum(v["text_equal"] for v in u["negatives"].values()) == 288 and u["ckpt_tensor_identity_vs_reference"]["all_equal"] is True and r["real_path"][a]["10000"]["reuse5k"] is None)
    real70 = [dict(x, text=x[col]["text"], conf=x[col]["conf"]) for x in rows70.values()]
    val70r = [dict(x, text=x[col]["text"], conf=x[col]["conf"]) for x in val70.values()]
    neg70r = {k: [dict(x, text=x[col]["text"], conf=x[col]["conf"]) for x in rr] for k, rr in neg70f.items()}
    grp(f"5K {a}: 70차 원 저장 행에서 다시 센 집계 = 71차 5K 요약", summ(real70, val70r, neg70r) == theirs(r["real_path"][a]["5000"]["summary"]))
    b, t5 = r70, r["real_path"][a]["5000"]["summary"]
    grp(f"5K {a}: 71차 5K 요약 = 70차 정본 기록 reader70 의 {col} 열", all(t5[c]["positive"][k] == b["by_corpus"][c]["positive"][col][k] for c in ("datumo", "dc238") for k in ("n", "correct", "wrong", "unconfirmed", "blank", "first_missing", "last_missing"))
        and all(t5[c]["trap"]["confirmed"] == b["by_corpus"][c]["trap"][col]["stage_confirmed"] for c in ("datumo", "dc238"))
        and all(t5["val280"][k] == b["val280"][col][k] for k in ("n", "correct", "wrong", "unconfirmed", "blank"))
        and all(t5["negatives"]["kinds"][k]["confirmed"] == b["negatives"][col][k]["confirmed"] and t5["negatives"]["kinds"][k]["gate_pass"] == b["negatives"][col][k]["gate_pass"] for k in KINDS))
# ⑥ 짝 전이·실경로 4조건·넷 가르기 재적용
def trans(b, c):
    return dict(n=len(b), gained_correct=sum(o == "correct" and b[k] != "correct" for k, o in c.items()), lost_correct=sum(b[k] == "correct" and o != "correct" for k, o in c.items()),
                new_wrong=sum(o == "wrong" and b[k] != "wrong" for k, o in c.items()), recovered_wrong=sum(b[k] == "wrong" and o != "wrong" for k, o in c.items()),
                new_confirmed=sum(o is True and b[k] is not True for k, o in c.items()), recovered_confirmed=sum(b[k] is True and o is not True for k, o in c.items()))


for a in ARMS:
    base = S[(a, "5000")]
    pos = lambda rs, c: [x for x in rs if x["corpus"] == c and x["positive"]]
    for p in ("10000", "20000"):
        cur, v = S[(a, p)], r["verdict"][a][p]
        mine = dict(real=trans({x["id"]: judge(x)["outcome"] for x in base[0]}, {x["id"]: judge(x)["outcome"] for x in cur[0]}),
                    val280=trans({x["i"]: jval(x)["outcome"] for x in base[1]}, {x["i"]: jval(x)["outcome"] for x in cur[1]}),
                    negatives={k: trans({x["seed"]: jneg(x)["stage"] == "confirmed" for x in base[2][k]}, {x["seed"]: jneg(x)["stage"] == "confirmed" for x in cur[2][k]}) for k in KINDS},
                    datumo=trans({x["id"]: judge(x)["outcome"] for x in pos(base[0], "datumo")}, {x["id"]: judge(x)["outcome"] for x in pos(cur[0], "datumo")}),
                    dc238=trans({x["id"]: judge(x)["outcome"] for x in pos(base[0], "dc238")}, {x["id"]: judge(x)["outcome"] for x in pos(cur[0], "dc238")}))
        grp(f"짝 전이 {a} {p}(실촬·Datumo·DC238·val280·음성 종별)", v["transitions"] == mine)
        s5, sp = r["real_path"][a]["5000"]["summary"], r["real_path"][a][p]["summary"]
        cond = dict(real_correct_increases=sp["real"]["correct"] > s5["real"]["correct"], real_wrong_not_increases=sp["real"]["wrong"] <= s5["real"]["wrong"],
                    val280_correct_not_decreases=sp["val280"]["correct"] >= s5["val280"]["correct"], negatives_confirmed_not_increases=sp["negatives"]["confirmed"] <= s5["negatives"]["confirmed"])
        cond["all_pass"] = all(cond.values())
        grp(f"실경로 4조건 {a} {p} 재적용 = 기록(네 조건+모두)", all(v["conditions"][k] == q for k, q in cond.items()), cond, {k: v["conditions"][k] for k in cond})
        grp(f"코퍼스별 정답 증가 {a} {p} = 기록", v["conditions"]["by_corpus"] == {kk: dict(base=s5[c]["positive"]["correct"], cur=sp[c]["positive"]["correct"], increases=sp[c]["positive"]["correct"] > s5[c]["positive"]["correct"])
                                                                                     for kk, c in (("datumo_correct", "datumo"), ("dc238_correct", "dc238"))})
        grp(f"함정 확정 {a} {p} = 기록", v["trap_confirmed"] == dict(base=s5["dc238"]["trap"]["confirmed"], cur=sp["dc238"]["trap"]["confirmed"]))
        dd = {s: sum(x["text"] == x["value"] for x in crs(a, p, s)) - sum(x["text"] == x["value"] for x in crs(a, 5000, s)) for s in SETS}
        d_real = sp["real"]["correct"] - s5["real"]["correct"]

        def lab(m):
            if dd["val280"] >= m and dd["human553"] >= m:
                return "늦은 상승(미사용 합성·실촬 사람 크롭)" if d_real > 0 else "실경로만 막힘"
            if dd["val280"] >= m:
                return "미사용 합성만"
            if dd["human553"] >= m:
                return "실촬 사람 크롭만 상승(네 가지 밖)"
            return "평평"

        rs_ = r["rise"][a][p]
        grp(f"넷 가르기 {a} {p} 재적용 = 기록(선 5·1·10)", rs_["delta_exact"] == dd and rs_["delta_real_confirmed_correct"] == d_real and rs_["label"] == lab(5)
            and rs_["label_at_rise_min"] == {"1": lab(1), "5": lab(5), "10": lab(10)} and rs_["real_path_improved"] == cond["all_pass"], (dd, d_real, lab(5)), rs_)


print("mismatch groups", bad)
sys.exit(1 if bad else 0)
