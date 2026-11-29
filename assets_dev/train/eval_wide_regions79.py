"""79차 평가 — 세로 구획 풀링 G(5K/10K/20K) 대 72차 B20K 저장 행, 같은 256×160 입력·같은 사진·같은 크롭 SHA (카드 AC#3, 2026-11-29).
카드 "넓은 LCD 리더가 세로 위치를 유지하도록 학습한다".

입력은 72차 저장 그대로다(재빌드 0): 보호 합성 280 은 wide_inputs.npz(val 슬라이스), 사람 위치 실촬 553 은 eval/human553_wide.npz,
실경로 2,745 는 eval/real_wide_crops.npz(71차 저장 C 검출 상자·점수·면적·기존 문턱 classify_v2), 보호 음성 288 은 eval/neg_wide_crops.npz.
대조 72차 B20K 는 저장 행 그대로 — 다시 모아 reader72.json 기록과 같은지 먼저 본다. 검출기 재추론 0·재렌더 0·분모·게이트·후처리 동일.
주 판정(20K G 대 B20K, 학습 전 봉인 prereg79.json 그대로): ① 사람 553 raw exact +28건 이상 ∧ exact McNemar p<0.05 ② Datumo 실경로 확정 정답 증가
③ 확정 오답 비증가(Datumo·DC238) ④ DC238 양성 확정 정답 비감소 ⑤ 보호 합성 280 정답 비감소 ⑥ 보호 음성·함정 각각 오확정 비증가. 모두 참이어야 한다.
5/10K 는 곡선만. 합성/사람 위치/실경로 행을 분리하고 앱 채택 여부는 결론짓지 않는다.

사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_wide_regions79.py [--smoke --limit N]
출력 _diag/wide_vertical_regions79_20261129/eval/ — reader79.json·curve_rows79.jsonl·human_rows79.jsonl·rows_real79_G_{step}.jsonl·neg_rows79.json
"""
import argparse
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
from wide_regions79 import RegionReader

D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
D79 = HERE / "_diag" / "wide_vertical_regions79_20261129"
PT = [5000, 10000, 20000]
KINDS = e72.KINDS
T0 = time.perf_counter()
J = e72.J
sha_file, write_json = e72.sha_file, e72.write_json
eq_json = lambda a, b: json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
h16 = lambda p: sha_file(p)[:16]
GAIN_MIN, P_MAX = 28, 0.05


def stamp(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{round(time.perf_counter() - T0, 1)}s] {msg}", flush=True)


def load_G(step, dev):
    m = RegionReader().to(dev).eval()
    ck = torch.load(D79 / "ckpt" / f"RDR_G_{step}.pt", map_location=dev)
    m.load_state_dict(ck["state"])
    assert ck["step"] == step
    return m


def read(m, crops, dev, label=""):
    """직렬 한 장씩 forward — 72·74차 와 같은 경로(비트 동일). 배치화는 cuDNN 알고리즘 선택이 달라 conf 를 흔들린다(74차 기각)."""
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="연기 — 집합마다 앞 N장만(0 은 전체, 정본)")
    args = ap.parse_args()
    out = (D79 / ("eval_smoke" if args.smoke else "eval")).resolve()
    name = "reader79_smoke.json" if args.smoke else "reader79.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr79, pre79 = J(D79 / "train79.json"), J(D79 / "prereg79.json")
    r72 = J(E72 / "reader72.json")
    hb72 = r72["hash_bindings"]
    reuse = dict(wide_inputs_npz=E72.parent / "pool" / "wide_inputs.npz", human553_wide_npz=E72 / "human553_wide.npz", real_wide_crops_npz=E72 / "real_wide_crops.npz",
                 neg_wide_crops_npz=E72 / "neg_wide_crops.npz", curve_rows72=E72 / "curve_rows72.jsonl", human_rows72=E72 / "human_rows72.jsonl",
                 rows_real72_B_20000=E72 / "rows_real72_B_20000.jsonl", neg_rows72=E72 / "neg_rows72.json")
    g = dict(train_gate_ok=bool(tr79["gate"]["passed"] is True and tr79["smoke"] is False and tr79["gate"]["control_tensor_identity"] is True),
             prereg_ok=sha_file(D79 / "prereg79.json") == tr79["prereg_sha256"],
             ckpt_sha_ok=bool(all(sha_file(D79 / "ckpt" / f"RDR_G_{p}.pt") == tr79["hash_bindings"][f"RDR_G_{p}"] for p in PT)),
             control_identical=bool(tr79["control"]["n_equal"] == tr79["control"]["n"] and tr79["control"]["max_abs"] == 0.0),
             inputs72_hash_ok=bool(all(sha_file(p) == hb72[k] for k, p in reuse.items())),
             model_code_ok=bool(sha_file(HERE / "wide_regions79.py") == tr79["hash_bindings"]["wide_regions79"]
                                and sha_file(HERE / "train_wide_glyph_72.py") == tr79["hash_bindings"]["train_wide_glyph_72"]))
    g["passed"] = bool(all(g.values()))
    write_json(out / "gate.json", g)
    print("gate", json.dumps(g, ensure_ascii=False), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 평가를 시작하지 않는다 (gate.json)")

    lim = args.limit or 0
    if lim and not args.smoke:
        raise SystemExit('--limit 는 --smoke 와 함께만 쓴다 — 정본은 전체 분모여야 한다(첫 실행 결함 방지)')
    hum72_rows = [x for x in jsonl(E72 / "human_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000]
    hum72 = {x["id"]: x for x in hum72_rows}
    val72 = {x["k"]: x for x in jsonl(E72 / "curve_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000 and x["set"] == "val280"}
    real72_rows = jsonl(E72 / "rows_real72_B_20000.jsonl")
    real72 = {x["id"]: x for x in real72_rows}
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
    hum_c_all = hz["crops"]
    rz = np.load(E72 / "real_wide_crops.npz")
    rz_n = lim or len(rz["id"])
    real_meta = real72_rows[:rz_n]
    assert [str(s) for s in rz["id"]] == [x["id"] for x in real72_rows], "실경로 npz id 순서가 72차 행과 다르다"
    real_c_all = rz["crops"]
    neg_n = lim or 96
    nz = np.load(E72 / "neg_wide_crops.npz")
    neg_c = {k: np.ascontiguousarray(nz[f"crops_{k}"][:neg_n]).astype(np.float32) for k in KINDS}
    neg_meta = {k: [dict(seed=x["seed"], score=x["score"], fraction=x["fraction"]) for x in neg72[k][:neg_n]] for k in KINDS}

    # ── 대조 B20K = 72차 저장 행 재집계 ──
    vb = [val72[i] for i in va_idx]
    fl = [e72.cls(x["text"], x["value"]) for x in vb]
    strat_v = lambda fl_: dict(by_rot=e72.strat(vb, fl_, lambda x: wrows[x["k"]]["rot"]),
                               by_time_date=e72.strat(vb, fl_, lambda x: "time_or_date_included" if e72.td_of(wrows[x["k"]]) else "without"),
                               by_profile=e72.strat(vb, fl_, lambda x: wrows[x["k"]]["profile"]), by_digit_n=e72.strat(vb, fl_, lambda x: len(str(wrows[x["k"]]["value"]))),
                               by_clipped=e72.strat(vb, fl_, lambda x: "clipped" if any(wrows[x["k"]]["clipped"]) else "unclipped"))
    res = dict(scope="79차 평가 — 세로 구획 풀링 G(5K/10K/20K) 대 72차 B20K 저장 행. 20K 고정 주 비교.", device=dev, smoke=bool(args.smoke), gate=g,
               synthetic_val280={}, human553={}, real_path={}, negatives={}, judge_rule=pre79["judge"])
    res["synthetic_val280"]["B256"] = dict(raw=e72.metrics(fl, None), **strat_v(fl))
    hb_ = [hum72[i] for i in hum_id]
    flh = [e72.cls(x["text"], x["gt"]) for x in hb_]
    res["human553"]["B256"] = dict(raw=e72.metrics(flh, None), by_corpus=e72.strat(hb_, flh, lambda x: x["corpus"]), by_digit_n=e72.strat(hb_, flh, lambda x: len(x["gt"])))
    import candidate_paths_smoke as cps
    jr = lambda r: cps.classify_v2(r["detector_score"], r["detector_fraction"], r["text"], r["conf"], dict(source=r["source"], value=r["gt"]))
    res["real_path"]["B256"] = dict(e72.agg_real(real72_rows[:rz_n]))
    neg_rows_b = {k: [dict(seed=m["seed"], score=m["score"], fraction=m["fraction"], text=x["B_20000"]["text"], conf=x["B_20000"]["conf"]) for m, x in zip(neg_meta[k], neg72[k][:neg_n])] for k in KINDS}
    res["negatives"]["B256"] = e72.agg_neg(neg_rows_b)
    if not lim:
        chk = dict(val280=eq_json(res["synthetic_val280"]["B256"]["raw"], r72["synthetic_val280"]["B"]["20000"]["raw"]),
                   human=eq_json(res["human553"]["B256"]["raw"], r72["human553"]["B"]["20000"]["raw"]),
                   real=eq_json({k: res["real_path"]["B256"][k] for k in ("datumo", "dc238")}, {k: r72["real_path"]["B"]["20000"][k] for k in ("datumo", "dc238")}),
                   negatives=eq_json(res["negatives"]["B256"], r72["negatives"]["B"]["20000"]))
        res["reuse72_check"] = dict(ok=bool(all(chk.values())), **chk)
        if not res["reuse72_check"]["ok"]:
            write_json(out / "reuse72_failed.json", res["reuse72_check"])
            raise SystemExit("72차 저장 행 재집계가 reader72.json 기록과 다르다 — 평가를 시작하지 않는다")
    for a in PT:
        res["synthetic_val280"][f"G_{a}"] = {}
        res["human553"][f"G_{a}"] = {}
        res["real_path"][f"G_{a}"] = {}
        res["negatives"][f"G_{a}"] = {}
    curve_rows, hum_rows, neg_out = [], [], {}
    val_c = np.stack([np.ascontiguousarray(crops72_all[pos72[i]], np.float32) for i in va_idx])
    hum_c = np.ascontiguousarray(hum_c_all[:hz_n], np.float32)
    real_c = np.ascontiguousarray(real_c_all[:rz_n], np.float32)
    for p in PT:
        m = load_G(p, dev)
        ak = f"G_{p}"
        stamp(f"arm {ak} 시작")
        # 1) 보호 합성 val280
        t, c = read(m, val_c, dev, f"{ak} val280")
        fl = [e72.cls(t_, wrows[i]["value"]) for i, t_ in zip(va_idx, t)]
        curve_rows += [dict(arm=ak, step=p, set="val280", k=i, value=wrows[i]["value"], text=t_, conf=float(c_)) for i, t_, c_ in zip(va_idx, t, c)]
        res["synthetic_val280"][ak] = dict(raw=e72.metrics(fl, None), **strat_v(fl))
        # 2) 사람 553(위치를 제공한 진단 crop)
        t, c = read(m, hum_c, dev, f"{ak} human")
        fl = [e72.cls(t_, g_) for t_, g_ in zip(t, hum_gt)]
        rows_h = [dict(arm=ak, step=p, id=i, corpus=hum72[i]["corpus"], gt=g_, text=t_, conf=float(c_)) for i, g_, t_, c_ in zip(hum_id, hum_gt, t, c)]
        hum_rows += rows_h
        res["human553"][ak] = dict(raw=e72.metrics(fl, None), by_corpus=e72.strat(rows_h, fl, lambda x: x["corpus"]), by_digit_n=e72.strat(rows_h, fl, lambda x: len(x["gt"])))
        # 3) 실경로 2,745 — 저장 검출 상자·문턱·반환 규칙 classify_v2
        t, c = read(m, real_c, dev, f"{ak} real")
        rr = []
        for x, t_, c_ in zip(real_meta, t, c):
            jj = cps.classify_v2(x["detector_score"], x["detector_fraction"], t_, c_, dict(source=x["source"], value=x["gt"]))
            rr.append(dict(id=x["id"], corpus=x["corpus"], positive=x["positive"], gt=x["gt"], source=x["source"], detector_score=x["detector_score"],
                           detector_fraction=x["detector_fraction"], pred_box_display=x["pred_box_display"], text=t_, conf=float(c_), stage=jj["stage"], outcome=jj["outcome"],
                           raw_correct=bool(jj["raw_correct"]), **e72.cls(t_, x["gt"])))
        with open(out / f"rows_real79_{ak}.jsonl", "w", encoding="utf-8") as f:
            for r2 in rr:
                f.write(json.dumps(r2, ensure_ascii=False) + chr(10))
        res["real_path"][ak] = dict(e72.agg_real(rr))
        # 4) 보호 음성 288
        for kind in KINDS:
            t, c = read(m, neg_c[kind], dev, f"{ak} neg")
            neg_out.setdefault(kind, [dict(seed=mt["seed"], score=mt["score"], fraction=mt["fraction"]) for mt in neg_meta[kind]])
            for j, (mt, t_, c_) in enumerate(zip(neg_meta[kind], t, c)):
                jj = cps.classify_v2(mt["score"], mt["fraction"], t_, c_, dict(source="synthetic_negative", value=None))
                neg_out[kind][j][ak] = dict(text=t_, conf=round(float(c_), 6), stage=jj["stage"], outcome=jj["outcome"])
        neg_rows_arm = {kind: [dict(seed=mt["seed"], score=mt["score"], fraction=mt["fraction"], text=q[ak]["text"], conf=q[ak]["conf"]) for mt, q in zip(neg_meta[kind], neg_out[kind][:neg_n])] for kind in KINDS}
        res["negatives"][ak] = e72.agg_neg(neg_rows_arm)
        ag = res["real_path"][ak]
        print(f"  {ak}: val280 {res['synthetic_val280'][ak]['raw']['exact']}/{len(va_idx)} · human {res['human553'][ak]['raw']['exact']}/{hz_n} · real {ag['real']['correct']}/{ag['real']['wrong']} · neg {res['negatives'][ak]['total_confirmed']}", flush=True)
    stamp("전 팔 완료 — 행·판정 저장")
    write_json(out / "neg_rows79.json", dict(neg_in={k: [dict(seed=q["seed"], score=q["score"], fraction=q["fraction"]) for q in neg_meta[k]] for k in KINDS}, neg_out=neg_out))
    with open(out / "human_rows79.jsonl", "w", encoding="utf-8") as f:
        for r2 in hum_rows:
            f.write(json.dumps(r2, ensure_ascii=False) + chr(10))
    with open(out / "curve_rows79.jsonl", "w", encoding="utf-8") as f:
        for r2 in curve_rows:
            f.write(json.dumps(r2, ensure_ascii=False) + chr(10))

    # ── 짝 전이·판정(20K G 대 B20K) ──
    real_by = {ak: {r2["id"]: r2 for r2 in jsonl(out / f"rows_real79_{ak}.jsonl")} for ak in (f"G_{q}" for q in PT)}
    hw = {ak: [r2 for r2 in hum_rows if r2["arm"] == ak] for ak in (f"G_{q}" for q in PT)}
    vw = {ak: [r2 for r2 in curve_rows if r2["arm"] == ak and r2["set"] == "val280"] for ak in (f"G_{q}" for q in PT)}
    real72S = real72_rows[:rz_n]
    rw20 = real_by["G_20000"]
    sub = lambda rows_, f_: [r2 for r2 in rows_ if f_(r2)]
    isd = lambda r2: r2["corpus"] == "datumo"
    isdc = lambda r2: r2["corpus"] == "dc238" and r2["positive"]
    negzip = {k: list(zip(neg72[k][:neg_n], neg_out[k][:neg_n])) for k in KINDS}
    paired = dict(
        human_exact=e72.trans(hb_, hw["G_20000"], lambda r2: r2["id"], lambda r2: r2["text"] == r2["gt"]),
        val280_exact=e72.trans(vb, vw["G_20000"], lambda r2: r2["k"], lambda r2: r2["text"] == r2["value"]),
        datumo_correct=e72.trans(sub(real72S, isd), sub(rw20.values(), isd), lambda r2: r2["id"], lambda r2: jr(r2)["outcome"] == "correct"),
        datumo_wrong=e72.trans(sub(real72S, isd), sub(rw20.values(), isd), lambda r2: r2["id"], lambda r2: jr(r2)["outcome"] == "wrong"),
        dc238_positive_correct=e72.trans(sub(real72S, isdc), sub(rw20.values(), isdc), lambda r2: r2["id"], lambda r2: jr(r2)["outcome"] == "correct"),
        dc238_positive_wrong=e72.trans(sub(real72S, isdc), sub(rw20.values(), isdc), lambda r2: r2["id"], lambda r2: jr(r2)["outcome"] == "wrong"),
        negatives={k: dict(n=neg_n, new_confirmed=sum(1 for bx, wx in negzip[k] if bx["B_20000"]["stage"] != "confirmed" and wx["G_20000"]["stage"] == "confirmed"),
                           recovered_confirmed=sum(1 for bx, wx in negzip[k] if bx["B_20000"]["stage"] == "confirmed" and wx["G_20000"]["stage"] != "confirmed")) for k in KINDS})
    paired["negatives"]["total"] = dict(new_confirmed=sum(v["new_confirmed"] for k, v in paired["negatives"].items() if k in KINDS),
                                        recovered_confirmed=sum(v["recovered_confirmed"] for k, v in paired["negatives"].items() if k in KINDS))
    res["paired_vs_72B"] = paired
    hB, hG = res["human553"]["B256"]["raw"]["exact"], res["human553"]["G_20000"]["raw"]["exact"]
    rB, rG = res["real_path"]["B256"], res["real_path"]["G_20000"]
    vB, vG = res["synthetic_val280"]["B256"]["raw"]["exact"], res["synthetic_val280"]["G_20000"]["raw"]["exact"]
    nB, nG = res["negatives"]["B256"]["total_confirmed"], res["negatives"]["G_20000"]["total_confirmed"]
    pe = paired["human_exact"]
    p_m = mcnemar_exact(pe["gained"], pe["lost"])
    cond = dict(c1a_human553_raw_exact_gain_ge_28=bool(hG - hB >= GAIN_MIN),
                c1b_human553_mcnemar_p_lt_0_05=bool(p_m < P_MAX),
                c2_datumo_confirmed_correct_increases=bool(rG["datumo"]["positive"]["correct"] > rB["datumo"]["positive"]["correct"]),
                c3a_datumo_confirmed_wrong_not_increases=bool(rG["datumo"]["positive"]["wrong"] <= rB["datumo"]["positive"]["wrong"]),
                c3b_dc238_confirmed_wrong_not_increases=bool(rG["dc238"]["positive"]["wrong"] <= rB["dc238"]["positive"]["wrong"]),
                c4_dc238_positive_confirmed_correct_not_decreases=bool(rG["dc238"]["positive"]["correct"] >= rB["dc238"]["positive"]["correct"]),
                c5_val280_exact_not_decreases=bool(vG >= vB),
                c6a_negatives_confirmed_not_increases=bool(nG <= nB),
                c6b_dc238_trap_confirmed_not_increases=bool(rG["dc238"]["trap"]["confirmed"] <= rB["dc238"]["trap"]["confirmed"]))
    cond["all_pass"] = bool(all(cond.values()))
    res["candidate"] = cond
    res["mcnemar"] = dict(human553_gained=pe["gained"], human553_lost=pe["lost"], p=round(p_m, 6), rule="exact McNemar(이항 two-sided)")
    c71 = J(D71 / "eval" / "curve71.json")
    res["reference_narrow_71"] = dict(note="71차 좁은 밴드 크롭 리더 b0 20K — 참고선일 뿐이다(입력 크기·학습 축이 다른 리더).", val280_exact=c71["curves"]["b0"]["20000"]["val280"]["exact"],
                                      human553_exact=c71["curves"]["b0"]["20000"]["human553"]["exact"])
    res["hash_bindings"] = dict(
        script_sha256=sha_file(Path(__file__)), eval_wide_glyph_72=sha_file(HERE / "eval_wide_glyph_72.py"), wide_regions79=sha_file(HERE / "wide_regions79.py"), train79_json=sha_file(D79 / "train79.json"),
        prereg79_json=sha_file(D79 / "prereg79.json"),
        **{f"RDR_G_{q}": sha_file(D79 / "ckpt" / f"RDR_G_{q}.pt") for q in PT},
        **{f"rows_real79_{ak}": sha_file(out / f"rows_real79_{ak}.jsonl") for ak in (f"G_{q}" for q in PT)},
        curve_rows79=sha_file(out / "curve_rows79.jsonl"), human_rows79=sha_file(out / "human_rows79.jsonl"), neg_rows79=sha_file(out / "neg_rows79.json"),
        reader72_json=sha_file(E72 / "reader72.json"), **{k: sha_file(p2) for k, p2 in reuse.items()})
    res["environment"] = dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
    res["reproduce"] = ["cd assets_dev/train", "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_wide_regions79.py",
                        "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount79.py _diag/wide_vertical_regions79_20261129/eval"]
    res["not_claimed"] = ["사람 위치 실촬 553 의 넓은 crop 은 위치를 제공한 진단 평가다 — 자동 검출 성적이 아니다.",
                          "대조 72차 B20K 는 72차 저장 행이다(같은 입력·같은 규칙). 검출기 재추론 0·재렌더 0.",
                          "단일 시드·20K·같은 개발 코호트(69~78차)라 독립 실촬 일반화 성적이 아니다. 앱 채택 여부는 결론짓지 않는다.",
                          "판정은 개발 코호트의 후보 조건이다."]
    res["seconds"] = round(time.perf_counter() - T0, 1)
    res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(out / name, res)
    print("candidate", json.dumps(res["candidate"], ensure_ascii=False), "| mcnemar", res["mcnemar"], "| sha", h16(out / name), f"{res['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
