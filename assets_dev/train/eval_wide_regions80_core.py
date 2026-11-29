"""80차 평가 공용부 — 새 시드 B10K(균등 평균)·G10K(세로 구획) 를 79차 고정 크롭·같은 평가 자·분모·라벨·확정문턱으로 읽는다 (카드 AC#2, 2026-11-29).
입력은 72차 저장 그대로다(재빌드 0): 보호 합성 280(wide_inputs.npz val 슬라이스)·사람 위치 실촬 553(human553_wide.npz)·
실경로 2,745(real_wide_crops.npz — 71차 저장 C 검출 상자·점수·면적·기존 문턱 classify_v2)·보호 음성 288(neg_wide_crops.npz).
정본과 연기는 진입 스크립트가 나뉜다(물리적 분리): eval_wide_regions80.py(정본 — 전량, --limit 없음)·
eval_wide_regions80_smoke.py(연기 — --limit 필수, eval_smoke/ 에만 쓴다). 이 모듈은 run(out, limit, smoke) 하나를 준다.
연기는 학습 스모크 체크포인트(smoke80/ckpt/RDR_{B,G}_200.pt)로 코드 경로만 돌린다 — 판정 수치는 의미 없다.
"""
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import eval_wide_glyph_72 as e72
from candidate_paths_smoke import set_deterministic
from train_wide_glyph_72 import WideReader
from wide_regions79 import RegionReader

D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
D79 = HERE / "_diag" / "wide_vertical_regions79_20261129"
D80 = HERE / "_diag" / "wide_regions_replication80_20261129"
CANON, SMOKEDIR = (D80 / "eval").resolve(), (D80 / "eval_smoke").resolve()
ARMS = ("B", "G")
STEP_CANON, STEP_SMOKE = 10000, 200
GAIN_MIN, P_MAX, OPS_CORRECT_MIN, OPS_WRONG_MAX = 28, 0.05, 27, 14
KINDS = e72.KINDS
READER = {"B": WideReader, "G": RegionReader}
T0 = time.perf_counter()
J = e72.J
sha_file, write_json = e72.sha_file, e72.write_json
eq_json = lambda a, b: json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
h16 = lambda p: sha_file(p)[:16]
REUSE = dict(wide_inputs_npz=D72 / "pool" / "wide_inputs.npz", human553_wide_npz=E72 / "human553_wide.npz", real_wide_crops_npz=E72 / "real_wide_crops.npz",
             neg_wide_crops_npz=E72 / "neg_wide_crops.npz", curve_rows72=E72 / "curve_rows72.jsonl", human_rows72=E72 / "human_rows72.jsonl",
             rows_real72_B_20000=E72 / "rows_real72_B_20000.jsonl", neg_rows72=E72 / "neg_rows72.json")


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{round(time.perf_counter() - T0, 1)}s] {msg}", flush=True)


def load(kind, step, dev, ck_dir):
    m = READER[kind]().to(dev).eval()
    ck = torch.load(ck_dir / f"RDR_{kind}_{step}.pt", map_location=dev)
    m.load_state_dict(ck["state"])
    assert ck["step"] == step and ck["arm"] == kind
    return m


def read(m, crops, dev, label=""):
    """직렬 한 장씩 forward — 72·74·79차 와 같은 경로(비트 동일). 배치화는 cuDNN 알고리즘 선택이 달라 conf 를 흔든다(74차 기각)."""
    import compare_ab_real_path as car
    import diagnose_bn_stats as dbn
    ts, cs_ = [], []
    with torch.no_grad():
        for j2, crop in enumerate(crops):
            seq = m.forward(torch.from_numpy(np.ascontiguousarray(crop, np.float32)).to(dev).reshape(1, 1, 160, 256))
            s_ = seq[0].cpu().numpy()
            ts.append(car.greedy(s_))
            cs_.append(float(dbn.ctc_conf(s_)))
            if label and (j2 + 1) % 500 == 0:
                stamp(f"{label} {j2 + 1}/{len(crops)} forward")
    return ts, np.array(cs_, np.float64)


def mcnemar_exact(b, c):
    """정확 McNemar — 이항 검정 two-sided: p = min(1, 2·Σ_{k≤min(b,c)} C(n,k)·0.5^n), n=b+c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) / 2.0 ** n))


def gate_of(out, lim, smoke):
    """진입 검사 — 연기는 eval_smoke/ + --limit, 정본은 eval/ + 전량. 학습 기록·체크포인트·입력·코드 해시를 본다."""
    out = Path(out).resolve()
    if smoke:
        assert out == SMOKEDIR and lim > 0, "연기는 eval_smoke/ 에 --limit 과 함께만 쓴다"
    else:
        assert out == CANON and lim == 0, "정본은 eval/ 에 전량으로만 쓴다"
    name = "reader80_smoke.json" if smoke else "reader80.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다")
    out.mkdir(parents=True, exist_ok=True)
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    src, step = (D80 / "smoke80", STEP_SMOKE) if smoke else (D80, STEP_CANON)
    rec = J(src / ("smoke80.json" if smoke else "train80.json"))
    hb72 = J(E72 / "reader72.json")["hash_bindings"]
    g = dict(train_gate_ok=bool(rec["gate"]["passed"] is True and rec["smoke"] is smoke),
             ckpt_sha_ok=bool(all(sha_file(src / "ckpt" / f"RDR_{k}_{step}.pt") == rec["arms"][k]["checkpoints"][str(step)]["sha256"] for k in ARMS)),
             inputs72_hash_ok=bool(all(sha_file(p) == hb72[k] for k, p in REUSE.items())))
    if not smoke:
        pre = J(D80 / "prereg80.json")
        g["prereg_ok"] = bool(sha_file(D80 / "prereg80.json") == rec["prereg_sha256"])
        g["arms_same_ok"] = bool(all(v is True for v in rec["gate"]["arms_same"].values()))
        g["model_code_ok"] = bool(sha_file(HERE / "wide_regions79.py") == pre["hash_bindings"]["wide_regions79"]
                                  and sha_file(HERE / "train_wide_glyph_72.py") == pre["hash_bindings"]["train_wide_glyph_72"]
                                  and sha_file(HERE / "train_wide_regions80.py") == pre["hash_bindings"]["script_sha256"])
    g["model_code_sha"] = dict(wide_regions79=sha_file(HERE / "wide_regions79.py"), train_wide_glyph_72=sha_file(HERE / "train_wide_glyph_72.py"))
    g["passed"] = bool(all(v is True for k, v in g.items() if k != "passed" and k != "model_code_sha"))
    write_json(out / "gate.json", g)
    print("gate", json.dumps(g, ensure_ascii=False), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 평가를 시작하지 않는다 (gate.json)")
    return out, name, dev, src, step, rec

def run(out, lim, smoke):
    """두 팔(B·G)을 네 집합에서 읽고 짝 전이·주 판정·추가 운영 관문을 계산한다. 72차 B20K 저장 행은 다시 모아 reader72.json 기록과 같은지 먼저 본다."""
    out, name, dev, src, step, rec = gate_of(out, lim, smoke)
    ck_dir = src / "ckpt"
    hum72_rows = [x for x in jsonl(E72 / "human_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000]
    hum72 = {x["id"]: x for x in hum72_rows}
    val72 = {x["k"]: x for x in jsonl(E72 / "curve_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000 and x["set"] == "val280"}
    real72_rows = jsonl(E72 / "rows_real72_B_20000.jsonl")
    neg72 = J(E72 / "neg_rows72.json")["neg_out"]
    wrows = {r["i"]: r for r in J(D72 / "pool" / "wide_pool.json")["rows"]}
    z72 = np.load(D72 / "pool" / "wide_inputs.npz")
    crops72_all, idx72 = z72["crops"], z72["idx"]                      # NpzFile 멤버는 1회만 읽는다
    pos72 = {int(i): k for k, i in enumerate(idx72)}
    va_idx = [int(i) for i in idx72 if wrows[int(i)]["split"] == "val"]
    va_idx = va_idx[:lim] if lim else va_idx
    hz = np.load(E72 / "human553_wide.npz")
    hz_n = lim or len(hz["id"])
    hum_id = [str(s) for s in hz["id"][:hz_n]]
    hum_gt = [str(s) for s in hz["gt"][:hz_n]]
    assert hum_id == [x["id"] for x in hum72_rows][:hz_n], "사람 553 행 순서가 72차 npz 와 다르다"
    hum_corpus = [hum72[i]["corpus"] for i in hum_id]
    rz = np.load(E72 / "real_wide_crops.npz")
    rz_n = lim or len(rz["id"])
    real_meta = real72_rows[:rz_n]
    assert [str(s) for s in rz["id"]] == [x["id"] for x in real72_rows], "실경로 npz id 순서가 72차 행과 다르다"
    neg_n = lim or 96
    nz = np.load(E72 / "neg_wide_crops.npz")
    neg_c = {k: np.ascontiguousarray(nz[f"crops_{k}"][:neg_n]).astype(np.float32) for k in KINDS}
    neg_meta = {k: [dict(seed=x["seed"], score=x["score"], fraction=x["fraction"]) for x in neg72[k][:neg_n]] for k in KINDS}

    # ── 72차 B20K 저장 행 재집계(참고·운영 관문 기준) ──
    vb = [val72[i] for i in va_idx]
    fl = [e72.cls(x["text"], x["value"]) for x in vb]
    strat_v = lambda fl_: dict(by_rot=e72.strat(vb, fl_, lambda x: wrows[x["k"]]["rot"]),
                               by_time_date=e72.strat(vb, fl_, lambda x: "time_or_date_included" if e72.td_of(wrows[x["k"]]) else "without"),
                               by_profile=e72.strat(vb, fl_, lambda x: wrows[x["k"]]["profile"]), by_digit_n=e72.strat(vb, fl_, lambda x: len(str(wrows[x["k"]]["value"]))),
                               by_clipped=e72.strat(vb, fl_, lambda x: "clipped" if any(wrows[x["k"]]["clipped"]) else "unclipped"))
    res = dict(scope="80차 평가 — 새 시드 B10K(균등 평균)·G10K(세로 구획) 짝 비교. 72차 저장 크롭·같은 평가 자·분모·라벨·확정문턱.", device=dev, smoke=bool(smoke), limit=lim,
               step=step, gate=J(out / "gate.json"), synthetic_val280={}, human553={}, real_path={}, negatives={})
    res["synthetic_val280"]["B72_20K_stored"] = dict(raw=e72.metrics(fl, None), **strat_v(fl))
    hb_ = [hum72[i] for i in hum_id]
    flh = [e72.cls(x["text"], x["gt"]) for x in hb_]
    res["human553"]["B72_20K_stored"] = dict(raw=e72.metrics(flh, None), by_corpus=e72.strat(hb_, flh, lambda x: x["corpus"]), by_digit_n=e72.strat(hb_, flh, lambda x: len(x["gt"])))
    res["real_path"]["B72_20K_stored"] = dict(e72.agg_real(real72_rows[:rz_n]))
    neg_rows_b = {k: [dict(seed=m["seed"], score=m["score"], fraction=m["fraction"], text=x["B_20000"]["text"], conf=x["B_20000"]["conf"]) for m, x in zip(neg_meta[k], neg72[k][:neg_n])] for k in KINDS}
    res["negatives"]["B72_20K_stored"] = e72.agg_neg(neg_rows_b)
    if not lim:
        r72j = J(E72 / "reader72.json")
        chk = dict(val280=eq_json(res["synthetic_val280"]["B72_20K_stored"]["raw"], r72j["synthetic_val280"]["B"]["20000"]["raw"]),
                   human=eq_json(res["human553"]["B72_20K_stored"]["raw"], r72j["human553"]["B"]["20000"]["raw"]),
                   real=eq_json({k: res["real_path"]["B72_20K_stored"][k] for k in ("datumo", "dc238")}, {k: r72j["real_path"]["B"]["20000"][k] for k in ("datumo", "dc238")}),
                   negatives=eq_json(res["negatives"]["B72_20K_stored"], r72j["negatives"]["B"]["20000"]))
        res["reuse72_check"] = dict(ok=bool(all(chk.values())), **chk)
        if not res["reuse72_check"]["ok"]:
            write_json(out / "reuse72_failed.json", res["reuse72_check"])
            raise SystemExit("72차 저장 행 재집계가 reader72.json 기록과 다르다 — 평가를 시작하지 않는다")

    # ── 두 팔 판독(직렬) ──
    import candidate_paths_smoke as cps
    curve_rows, hum_rows, neg_out = [], [], {k: [dict(seed=mt["seed"], score=mt["score"], fraction=mt["fraction"]) for mt in neg_meta[k]] for k in KINDS}
    val_c = np.stack([np.ascontiguousarray(crops72_all[pos72[i]], np.float32) for i in va_idx])
    hum_c = np.ascontiguousarray(hz["crops"][:hz_n], np.float32)
    real_c = np.ascontiguousarray(rz["crops"][:rz_n], np.float32)
    real_rows = {}
    for k in ARMS:
        m = load(k, step, dev, ck_dir)
        stamp(f"arm {k}{step} 시작")
        t, c = read(m, val_c, dev, f"{k} val280")                                    # 1) 보호 합성 val280
        fl = [e72.cls(t_, wrows[i]["value"]) for i, t_ in zip(va_idx, t)]
        curve_rows += [dict(arm=k, step=step, set="val280", k=i, value=wrows[i]["value"], text=t_, conf=float(c_)) for i, t_, c_ in zip(va_idx, t, c)]
        res["synthetic_val280"][k] = dict(raw=e72.metrics(fl, None), **strat_v(fl))
        t, c = read(m, hum_c, dev, f"{k} human")                                     # 2) 사람 위치 553(위치를 제공한 진단 crop)
        fl = [e72.cls(t_, g_) for t_, g_ in zip(t, hum_gt)]
        rows_h = [dict(arm=k, step=step, id=i, corpus=cp, gt=g_, text=t_, conf=float(c_)) for i, cp, g_, t_, c_ in zip(hum_id, hum_corpus, hum_gt, t, c)]
        hum_rows += rows_h
        res["human553"][k] = dict(raw=e72.metrics(fl, None), by_corpus=e72.strat(rows_h, fl, lambda x: x["corpus"]), by_digit_n=e72.strat(rows_h, fl, lambda x: len(x["gt"])))
        t, c = read(m, real_c, dev, f"{k} real")                                     # 3) 실경로 2,745 — 저장 검출 상자·문턱·반환 규칙 classify_v2
        rr = []
        for x, t_, c_ in zip(real_meta, t, c):
            jj = cps.classify_v2(x["detector_score"], x["detector_fraction"], t_, c_, dict(source=x["source"], value=x["gt"]))
            rr.append(dict(id=x["id"], corpus=x["corpus"], positive=x["positive"], gt=x["gt"], source=x["source"], detector_score=x["detector_score"],
                           detector_fraction=x["detector_fraction"], pred_box_display=x["pred_box_display"], text=t_, conf=float(c_), stage=jj["stage"], outcome=jj["outcome"],
                           raw_correct=bool(jj["raw_correct"]), **e72.cls(t_, x["gt"])))
        real_rows[k] = rr
        with open(out / f"rows_real80_{k}.jsonl", "w", encoding="utf-8") as f:
            for r2 in rr:
                f.write(json.dumps(r2, ensure_ascii=False) + chr(10))
        res["real_path"][k] = dict(e72.agg_real(rr))
        for kind in KINDS:                                                            # 4) 보호 음성 288
            t, c = read(m, neg_c[kind], dev, f"{k} neg")
            for j, (mt, t_, c_) in enumerate(zip(neg_meta[kind], t, c)):
                jj = cps.classify_v2(mt["score"], mt["fraction"], t_, c_, dict(source="synthetic_negative", value=None))
                neg_out[kind][j][k] = dict(text=t_, conf=round(float(c_), 6), stage=jj["stage"], outcome=jj["outcome"])
        neg_rows_arm = {kind: [dict(seed=mt["seed"], score=mt["score"], fraction=mt["fraction"], text=q[k]["text"], conf=q[k]["conf"]) for mt, q in zip(neg_meta[kind], neg_out[kind][:neg_n])] for kind in KINDS}
        res["negatives"][k] = e72.agg_neg(neg_rows_arm)
        ag = res["real_path"][k]
        print(f"  {k}{step}: val280 {res['synthetic_val280'][k]['raw']['exact']}/{len(va_idx)} · human {res['human553'][k]['raw']['exact']}/{hz_n} · "
              f"Datumo {ag['datumo']['positive']['correct']}/{ag['datumo']['positive']['wrong']} · DC238 {ag['dc238']['positive']['correct']}/{ag['dc238']['positive']['wrong']} · neg {res['negatives'][k]['total_confirmed']}", flush=True)
    stamp("두 팔 완료 — 행 저장")
    write_json(out / "neg_rows80.json", dict(neg_in={k: neg_meta[k] for k in KINDS}, neg_out=neg_out))
    with open(out / "human_rows80.jsonl", "w", encoding="utf-8") as f:
        for r2 in hum_rows:
            f.write(json.dumps(r2, ensure_ascii=False) + chr(10))
    with open(out / "curve_rows80.jsonl", "w", encoding="utf-8") as f:
        for r2 in curve_rows:
            f.write(json.dumps(r2, ensure_ascii=False) + chr(10))

    # ── 짝 전이·판정(G10K 대 B10K) ──
    hB, hG = [r2 for r2 in hum_rows if r2["arm"] == "B"], [r2 for r2 in hum_rows if r2["arm"] == "G"]
    vB, vG = [r2 for r2 in curve_rows if r2["arm"] == "B"], [r2 for r2 in curve_rows if r2["arm"] == "G"]
    rB, rG = real_rows["B"], real_rows["G"]
    sub = lambda rows_, f_: [r2 for r2 in rows_ if f_(r2)]
    isd = lambda r2: r2["corpus"] == "datumo"
    isdc = lambda r2: r2["corpus"] == "dc238" and r2["positive"]
    negzip = {k: neg_out[k][:neg_n] for k in KINDS}                              # 행마다 두 팔의 stage 를 담고 있다
    paired = dict(
        human_exact=e72.trans(hB, hG, lambda r2: r2["id"], lambda r2: r2["text"] == r2["gt"]),
        val280_exact=e72.trans(vB, vG, lambda r2: r2["k"], lambda r2: r2["text"] == r2["value"]),
        datumo_correct=e72.trans(sub(rB, isd), sub(rG, isd), lambda r2: r2["id"], lambda r2: r2["outcome"] == "correct"),
        datumo_wrong=e72.trans(sub(rB, isd), sub(rG, isd), lambda r2: r2["id"], lambda r2: r2["outcome"] == "wrong"),
        dc238_positive_correct=e72.trans(sub(rB, isdc), sub(rG, isdc), lambda r2: r2["id"], lambda r2: r2["outcome"] == "correct"),
        dc238_positive_wrong=e72.trans(sub(rB, isdc), sub(rG, isdc), lambda r2: r2["id"], lambda r2: r2["outcome"] == "wrong"),
        negatives={k: dict(n=neg_n, new_confirmed=sum(1 for bx in negzip[k] if bx["B"]["stage"] != "confirmed" and bx["G"]["stage"] == "confirmed"),
                           recovered_confirmed=sum(1 for bx in negzip[k] if bx["B"]["stage"] == "confirmed" and bx["G"]["stage"] != "confirmed")) for k in KINDS})
    paired["negatives"]["total"] = dict(new_confirmed=sum(v["new_confirmed"] for k, v in paired["negatives"].items() if k in KINDS),
                                        recovered_confirmed=sum(v["recovered_confirmed"] for k, v in paired["negatives"].items() if k in KINDS))
    res["paired_G_vs_B"] = paired
    real72S = real72_rows[:rz_n]
    res["paired_G_vs_72B20K_stored"] = dict(
        note="72차 B20K 저장 행과 같은 사진 — 운영 관문의 참고(판정은 개수 기준)", n=len(real72S),
        datumo_correct=e72.trans(sub(real72S, isd), sub(rG, isd), lambda r2: r2["id"], lambda r2: r2["outcome"] == "correct"),
        datumo_wrong=e72.trans(sub(real72S, isd), sub(rG, isd), lambda r2: r2["id"], lambda r2: r2["outcome"] == "wrong"))
    hBe, hGe = res["human553"]["B"]["raw"]["exact"], res["human553"]["G"]["raw"]["exact"]
    vBe, vGe = res["synthetic_val280"]["B"]["raw"]["exact"], res["synthetic_val280"]["G"]["raw"]["exact"]
    rB_, rG_ = res["real_path"]["B"], res["real_path"]["G"]
    nB_, nG_ = res["negatives"]["B"]["total_confirmed"], res["negatives"]["G"]["total_confirmed"]
    pe = paired["human_exact"]
    p_m = mcnemar_exact(pe["gained"], pe["lost"])
    cond = dict(c1a_human553_raw_exact_gain_ge_28=bool(hGe - hBe >= GAIN_MIN),
                c1b_human553_mcnemar_p_lt_0_05=bool(p_m < P_MAX),
                c2_datumo_confirmed_correct_increases=bool(rG_["datumo"]["positive"]["correct"] > rB_["datumo"]["positive"]["correct"]),
                c3a_datumo_confirmed_wrong_not_increases=bool(rG_["datumo"]["positive"]["wrong"] <= rB_["datumo"]["positive"]["wrong"]),
                c4_dc238_positive_confirmed_correct_not_decreases=bool(rG_["dc238"]["positive"]["correct"] >= rB_["dc238"]["positive"]["correct"]),
                c3b_dc238_confirmed_wrong_not_increases=bool(rG_["dc238"]["positive"]["wrong"] <= rB_["dc238"]["positive"]["wrong"]),
                c5_val280_exact_not_decreases=bool(vGe >= vBe),
                c6a_negatives_confirmed_not_increases=bool(nG_ <= nB_),
                c6b_dc238_trap_confirmed_not_increases=bool(rG_["dc238"]["trap"]["confirmed"] <= rB_["dc238"]["trap"]["confirmed"]))
    cond["all_pass"] = bool(all(cond.values()))
    res["candidate_main"] = cond
    ops = dict(rule=f"G10K Datumo 실경로 확정 정답 ≥ {OPS_CORRECT_MIN} AND 확정 오답 ≤ {OPS_WRONG_MAX} (72차 고정 B20K 저장 행 27정답·29오답 대비) — 주 판정과 별도",
               G_datumo_correct=rG_["datumo"]["positive"]["correct"], G_datumo_wrong=rG_["datumo"]["positive"]["wrong"],
               ops_datumo_correct_ge_27=bool(rG_["datumo"]["positive"]["correct"] >= OPS_CORRECT_MIN),
               ops_datumo_wrong_le_14=bool(rG_["datumo"]["positive"]["wrong"] <= OPS_WRONG_MAX))
    ops["ops_pass"] = bool(ops["ops_datumo_correct_ge_27"] and ops["ops_datumo_wrong_le_14"])
    res["operational_gate"] = ops
    res["mcnemar"] = dict(human553_gained=pe["gained"], human553_lost=pe["lost"], p=round(p_m, 6), rule="exact McNemar(이항 two-sided)")

    # ── 과거 시드 저장 행 참고선(재추론 0) ──
    r72j, r79j = J(E72 / "reader72.json"), J(D79 / "eval" / "reader79.json")

    def ref(rp, hs, vs, ns, arm, st=None):
        """72차 기록은 [팔][단계], 79차 기록은 팔 키에 단계가 붙어 있다('G_10000') — st None 이면 단계 칸을 거친다."""
        get = lambda d: d[arm] if st is None else d[arm][st]
        x = get(rp)
        return dict(human553_exact=get(hs)["raw"]["exact"], val280_exact=get(vs)["raw"]["exact"],
                    datumo=dict(correct=x["datumo"]["positive"]["correct"], wrong=x["datumo"]["positive"]["wrong"]),
                    dc238_positive=dict(correct=x["dc238"]["positive"]["correct"], wrong=x["dc238"]["positive"]["wrong"]), dc238_trap_confirmed=x["dc238"]["trap"]["confirmed"],
                    negatives_confirmed=get(ns)["total_confirmed"])
    res["reference_stored"] = dict(note="과거 시드 저장 행(재추론 0) — 참고선이며 판정 기준이 아니다. 79차 G10K 의 숫자는 재현 가설일 뿐이다.",
                                   b72_10k=ref(r72j["real_path"], r72j["human553"], r72j["synthetic_val280"], r72j["negatives"], "B", "10000"),
                                   b72_20k=ref(r72j["real_path"], r72j["human553"], r72j["synthetic_val280"], r72j["negatives"], "B", "20000"),
                                   g79_10k=ref(r79j["real_path"], r79j["human553"], r79j["synthetic_val280"], r79j["negatives"], "G_10000"),
                                   g79_20k=ref(r79j["real_path"], r79j["human553"], r79j["synthetic_val280"], r79j["negatives"], "G_20000"))
    res["hash_bindings"] = dict(
        script_sha256=sha_file(Path(__file__)), eval_wide_glyph_72=sha_file(HERE / "eval_wide_glyph_72.py"), wide_regions79=sha_file(HERE / "wide_regions79.py"),
        train_wide_glyph_72=sha_file(HERE / "train_wide_glyph_72.py"), train_wide_regions80=sha_file(HERE / "train_wide_regions80.py"),
        train_record=sha_file(src / ("smoke80.json" if smoke else "train80.json")), prereg80_json=sha_file(D80 / "prereg80.json"),
        **{f"RDR_{k}_{step}": sha_file(ck_dir / f"RDR_{k}_{step}.pt") for k in ARMS},
        **{f"rows_real80_{k}": sha_file(out / f"rows_real80_{k}.jsonl") for k in ARMS},
        curve_rows80=sha_file(out / "curve_rows80.jsonl"), human_rows80=sha_file(out / "human_rows80.jsonl"), neg_rows80=sha_file(out / "neg_rows80.json"),
        reader72_json=sha_file(E72 / "reader72.json"), reader79_json=sha_file(D79 / "eval" / "reader79.json"), **{k: sha_file(p2) for k, p2 in REUSE.items()})
    res["environment"] = dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
    res["reproduce"] = ["cd assets_dev/train", "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_wide_regions80.py",
                        "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount80.py _diag/wide_regions_replication80_20261129/eval"]
    res["not_claimed"] = ["사람 위치 실촬 553 의 넓은 crop 은 위치를 제공한 진단 평가다 — 자동 검출 성적이 아니다.",
                          "새 시드라도 기존 개발 사진을 재사용한다 — 외부 일반화·배포 성적이 아니다.",
                          "72차·79차 10K/20K 수치는 과거 시드 참고선이며 재추론하지 않았다. 판정은 개발 코호트의 후보 조건이다.",
                          "검출기 재추론 0·재렌더 0 — 실경로 미확정의 대부분은 검출 관문이라 리더와 무관하다."]
    res["seconds"] = round(time.perf_counter() - T0, 1)
    res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(out / name, res)
    print("candidate_main", json.dumps(res["candidate_main"], ensure_ascii=False), "| operational", json.dumps(ops, ensure_ascii=False),
          "| mcnemar", res["mcnemar"], "| sha", h16(out / name), f"{res['seconds']}s", flush=True)
