"""73차 평가 — 세로 집계를 획 위치 가중치로 바꾼 가중 팔 W(5K/10K/20K) 대 72차 B20K 저장 행 (AC#3, 2026-11-28).
카드 "넓은 LCD 판독에서 혈당 획 위치로 특징을 모은다".

입력은 72차 저장 입력을 그대로 쓴다(검출기 재추론 0·재렌더 0·사진 디코드 0): 보호 합성 280 은 72차 입력 집합 NPZ(GT 넓은 wide-input NPZ, GT 넓은 크롭·헤드 타깃),
사람 위치 실촬 553·C 검출 상자 실경로 2,745·보호 음성 288 은 72차 eval 폴더의 npz(해시를 72차 reader72.json 기록과 대조). 대조는 72차 B20K
저장 행(해시 대조 뒤 재사용, 72차 기록과 다시 집계해 같은지도 본다). 집계 함수는 eval_wide_glyph_72 의 것을 그대로 쓴다(두 회차 같은 규칙).
주 판정(20K W 대 72차 B20K, 사후 변경 없음): ① 사람 위치 실촬 553 raw exact 증가 ② Datumo 실경로 정답 확정 증가 ③ Datumo·DC238 오확정 비증가
④ DC238 양성 정답·보호 합성 exact 비열화 ⑤ 보호 음성 최종 오확정 비증가. 71차 좁은 리더는 참고선만 적는다.
평가 관문의 train_gate_subchecks_ok 는 train73.json gate 의 하위 조건을 직접 검사한다 — 최상위 passed 는 집계 버그(문자열 control_status 가
v is True 검사에 섞여 전부 true 임에도 false 로 계산됨)로 거짓 음성이라 읽지 않는다(재실행 없이 같은 조건의 직접 검사, 완화 아님).
세로 가중치 분포: w(20×32)의 행 주변 평균·열 엔트로피·열 최대 가중치, 보호 280 에서는 타깃 획 셀에 놓인 질량(균일 기준 대비). 사전 고정 4장
(204/119/158/114 — 사진 ID 는 prereg73 에 봉인)의 정답·오독·빈 출력과 가중치 분포를 기록한다. 개별 사진의 원인은 확정하지 않는다.

사용(assets_dev/train, melotts): python -B -u eval_wide_weighted_73.py [--smoke --limit N]
출력 _diag/wide_lcd_weighted73_20261128/eval/ — reader73.json·curve_rows73.jsonl·human_rows73.jsonl·rows_real73_W_{step}.jsonl·neg_rows73.json·weights73.npz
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
D73 = HERE / "_diag" / "wide_lcd_weighted73_20261128"
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
E72 = D72 / "eval"
E71 = HERE / "_diag" / "reader_budget_curve71_20261128" / "eval"
ORACLE = HERE / "_diag" / "oracle_split_20261124" / "rows_oracle.jsonl"
import eval_wide_glyph_72 as e72
import wide_lcd_pool_72 as wp

B, W = "B72", "W"
PT = [5000, 10000, 20000]
KINDS = e72.KINDS
T0 = time.perf_counter()
J = e72.J
sha_file = e72.sha_file
write_json = e72.write_json
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
h16 = lambda p: sha_file(p)[:16]


def load_w(step, dev):
    from train_wide_weighted_73 import WeightedReader
    m = WeightedReader().to(dev).eval()
    ck = torch.load(D73 / "ckpt" / f"RDR_W_{step}.pt", map_location=dev)
    m.load_state_dict(ck["state"])
    assert ck["step"] == step and ck["agg"] == "weighted"
    return m, ck


def read_w(m, crops, dev):
    """한 장씩 forward_weighted(eval 모드) — 판독문·확신도·세로 가중치 w(N,H,W)·보조 획 확률(N,H,W)."""
    import compare_ab_real_path as car
    import diagnose_bn_stats as dbn
    ts, cs, ws, ps = [], [], [], []
    with torch.no_grad():
        for crop in crops:
            seq, lg, w = m.forward_weighted(torch.from_numpy(np.ascontiguousarray(crop, np.float32)).to(dev).reshape(1, 1, wp.H_IN, wp.W_IN))
            s_ = seq[0].cpu().numpy()
            ts.append(car.greedy(s_))
            cs.append(float(dbn.ctc_conf(s_)))
            ws.append(w[0].cpu().numpy())
            ps.append(torch.sigmoid(lg)[0].cpu().numpy())
    n = len(ts)
    emp = np.zeros((0, *wp.HEAD), np.float32)
    return ts, cs, (np.stack(ws) if n else emp), (np.stack(ps) if n else emp)


def w_stats(w, target=None):
    """세로 가중치 분포 — w: (N,H,W). target: (N,H,W) bool (보호 합성만)."""
    n, H, Wd = w.shape
    prof = w.mean(axis=(0, 2))
    ent = float((-(w * np.log(np.clip(w, 1e-12, None))).sum(axis=1)).mean())
    d = dict(n=int(n), uniform_weight=round(1.0 / H, 6), mean_col_max_weight=round(float(w.max(axis=1).mean()), 6),
             mean_col_entropy=round(ent, 6), uniform_entropy=round(math.log(H), 6), mean_col_entropy_ratio=round(ent / math.log(H), 6),
             row_profile=[round(float(v), 6) for v in prof], top_rows=[int(r) for r in sorted(range(H), key=lambda r: -prof[r])[:3]],
             col_argmax_row_hist=[int(v) for v in np.bincount(w.argmax(axis=1).reshape(-1), minlength=H)])
    if target is not None:
        mass = (w * target).sum(axis=(1, 2))
        base = target.sum(axis=(1, 2)) / H                                  # 균일 가중치일 때 타깃 셀 질량 = 셀 수/H
        has = target.any(axis=1)                                             # (N,W) 타깃 셀이 있는 열
        am = w.argmax(axis=1)
        hit = (target[np.arange(n)[:, None], am, np.arange(Wd)[None, :]] & has).sum()
        d.update(mass_in_target_mean=round(float(mass.mean()), 6), uniform_mass_in_target_mean=round(float(base.mean()), 6),
                 gain_mean=round(float((mass / np.maximum(base, 1e-12)).mean()), 6), gain_median=round(float(np.median(mass / np.maximum(base, 1e-12))), 6),
                 col_argmax_in_target_frac=round(float(hit / max(int(has.sum()), 1)), 6), n_cols_with_target=int(has.sum()))
    return d


def status(text, gt):
    return "blank" if not text else ("correct" if text == gt else "misread")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="연기 — 보호 280·사람 553·실경로·음성 종별 앞 N 장")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = (args.out or (D73 / ("eval_smoke" if args.smoke else "eval"))).resolve()
    name = "reader73_smoke.json" if args.smoke else "reader73.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    import candidate_paths_smoke as cps
    from candidate_paths_smoke import set_deterministic
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # ── 관문: 학습 관문·봉인·체크포인트·72차 입력·행 파일 해시 = 72차 기록 ──
    tr, pre, r72 = J(D73 / "train73.json"), J(D73 / "prereg73.json"), J(E72 / "reader72.json")
    hb = r72["hash_bindings"]
    reuse = dict(human553_wide_npz=E72 / "human553_wide.npz", real_wide_crops_npz=E72 / "real_wide_crops.npz", neg_wide_crops_npz=E72 / "neg_wide_crops.npz",
                 wide_inputs_npz=D72 / "pool" / "wide_inputs.npz", curve_rows72=E72 / "curve_rows72.jsonl", human_rows72=E72 / "human_rows72.jsonl",
                 rows_real72_B_20000=E72 / "rows_real72_B_20000.jsonl", neg_rows72=E72 / "neg_rows72.json")
    # 학습 gate 의 최상위 passed 는 집계 버그(문자열 control_status 가 v is True 검사에 섞임 — 73차 학습 기록 전부 true 임에도 false 로 계산됨)로
    # 거짓 음성이다. 재실행 없이 동일 조건을 하위 항목에서 직접 검사한다(완화가 아니라 같은 조건의 직접 검사. control_tensor_identity 도 요구).
    g73 = tr["gate"]
    g = dict(train_gate_subchecks_ok=bool(all(g73[k] is True for k in
                                              ("setup", "fixtures_ok", "inputs_eq_72B", "targets_eq_72B", "prefix5k_input_eq_control", "prefix5k_target_eq_control",
                                               "mask5k_eq_control", "init_eq_72B", "exposures_eq_72B", "ckpts_saved"))
                                          and g73["control_status"] == "identical" and g73["control_tensor_identity"] is True
                                          and tr["control"]["status"] == "identical" and tr["smoke"] is False),
             prereg_ok=sha_file(D73 / "prereg73.json") == tr["prereg_sha256"],
             ckpt_sha_ok=bool(all(sha_file(D73 / "ckpt" / f"RDR_W_{p}.pt") == tr["arm_W"]["checkpoints"][str(p)]["sha256"] for p in PT)),
             inputs72_hash_ok=bool(all(sha_file(p) == hb[k] for k, p in reuse.items())), train72_json_ok=sha_file(D72 / "train72.json") == tr["hash_bindings"]["train72_json"])
    g["passed"] = bool(all(g.values()))
    write_json(out / "gate.json", g)
    print("gate", json.dumps(g), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 평가를 시작하지 않는다 (gate.json)")
    lim = args.limit or 0
    # ── 72차 B20K 저장 행(대조) ──
    hum72_rows = [x for x in jsonl(E72 / "human_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000]
    hum72 = {x["id"]: x for x in hum72_rows}
    val72 = {x["k"]: x for x in jsonl(E72 / "curve_rows72.jsonl") if x["arm"] == "B" and x["step"] == 20000 and x["set"] == "val280"}
    real72_rows = jsonl(E72 / "rows_real72_B_20000.jsonl")
    real72 = {x["id"]: x for x in real72_rows}
    neg72 = J(E72 / "neg_rows72.json")["neg_out"]
    # ── 입력(72차 저장) ──
    z = np.load(D72 / "pool" / "wide_inputs.npz")
    crops, heads, idx = np.ascontiguousarray(z["crops"]).astype(np.float32), z["heads"], z["idx"]
    pos = {int(i): k for k, i in enumerate(idx)}
    wrows = {r["i"]: r for r in J(D72 / "pool" / "wide_pool.json")["rows"]}
    va_idx = [int(i) for i in idx if wrows[int(i)]["split"] == "val"]
    va_idx = va_idx[:lim] if lim else va_idx
    hz = np.load(E72 / "human553_wide.npz")
    hz_n = lim or len(hz["id"])
    hum_c, hum_id, hum_gt = np.ascontiguousarray(hz["crops"][:hz_n]).astype(np.float32), [str(s) for s in hz["id"][:hz_n]], [str(s) for s in hz["gt"][:hz_n]]
    assert hum_id == [x["id"] for x in hum72_rows][:hz_n], "사람 553 행 순서가 72차 npz 와 다르다"
    orc = {x["id"]: x for x in jsonl(ORACLE) if x.get("limit") and x.get("verify", {}).get("band_box")}

    def clipped_h(i):
        x0, y0, x1, y1 = orc[i]["verify"]["band_box"]
        w_, h_ = x1 - x0, y1 - y0
        return "clipped" if (x0 - .35 * w_ < 0 or y0 - .75 * h_ < 0 or x1 + .35 * w_ > orc[i]["disp_w"] or y1 + .75 * h_ > orc[i]["disp_h"]) else "unclipped"
    rz = np.load(E72 / "real_wide_crops.npz")
    rz_n = lim or len(rz["id"])
    real_c = np.ascontiguousarray(rz["crops"][:rz_n]).astype(np.float32)
    assert [str(s) for s in rz["id"]] == [x["id"] for x in real72_rows], "실경로 npz id 순서가 72차 행과 다르다"
    real_meta = real72_rows[:rz_n]
    nz = np.load(E72 / "neg_wide_crops.npz")
    neg_n = lim or 96
    neg_c = {k: np.ascontiguousarray(nz[f"crops_{k}"][:neg_n]).astype(np.float32) for k in KINDS}
    neg_meta = {k: [dict(seed=x["seed"], score=x["score"], fraction=x["fraction"]) for x in neg72[k][:neg_n]] for k in KINDS}
    td_of = e72.td_of
    cell = lambda d: d["exact"]
    res = dict(scope="73차 평가 — 세로 집계를 획 위치 가중치(0.25/H + 0.75×softmax)로 바꾼 가중 팔 W(5K/10K/20K), 대조 72차 B20K 저장 행. 20K 고정 주 비교.",
               device=dev, smoke=bool(args.smoke), gate=g, synthetic_val280={}, human553={}, real_path={}, negatives={},
               weights_note="세로 가중치 w(20×32): 열 합 1, 균일 가중치는 1/20 = 0.05. 보호 280 에서 타깃 질량 = 타깃 획 셀에 놓인 w 의 합(균일이면 셀 수/20). "
                            "사람 위치 크롭에는 타깃 획 마스크가 없어 행 주변 분포·열 엔트로피·열 최대값만 적는다. 개별 사진의 원인 확정에는 쓰지 않는다.")
    curve_rows, hum_rows, neg_out, wnp = [], [], {}, {}
    prefixed = pre["prefixed_cases"]
    # ── 대조: 72차 B20K 저장 행을 같은 함수로 다시 집계(72차 기록과 같아야 한다) ──
    vb = [val72[i] for i in va_idx]
    fl = [e72.cls(x["text"], x["value"]) for x in vb]
    strat_v = lambda rows_, fl_: dict(by_rot=e72.strat(va_idx, fl_, lambda i: wrows[i]["rot"]),
                                     by_time_date=e72.strat(va_idx, fl_, lambda i: "time_or_date_included" if td_of(wrows[i]) else "without"),
                                     by_profile=e72.strat(va_idx, fl_, lambda i: wrows[i]["profile"]), by_digit_n=e72.strat(va_idx, fl_, lambda i: len(str(wrows[i]["value"]))),
                                     by_clipped=e72.strat(va_idx, fl_, lambda i: "clipped" if any(wrows[i]["clipped"]) else "unclipped"))
    res["synthetic_val280"][B] = dict(raw=e72.metrics(fl, None), **strat_v(vb, fl), aux_head=r72["synthetic_val280"]["B"]["20000"]["aux_head"])
    hb_ = [hum72[i] for i in hum_id]
    fl = [e72.cls(x["text"], x["gt"]) for x in hb_]
    res["human553"][B] = dict(raw=e72.metrics(fl, None), by_corpus=e72.strat(hb_, fl, lambda x: x["corpus"]), by_digit_n=e72.strat(hb_, fl, lambda x: len(x["gt"])),
                              by_clipped=e72.strat(hb_, fl, lambda x: clipped_h(x["id"])))

    def raw_exact_of(rows_):
        posr = [r for r in rows_ if r["positive"]]
        return dict(real_pos=sum(r["raw_correct"] for r in posr), first_missing=sum(r["first_missing"] for r in posr), last_missing=sum(r["last_missing"] for r in posr),
                    more_digits=sum(r["more_digits"] for r in posr), blank=sum(r["blank"] for r in posr))
    res["real_path"][B] = dict(e72.agg_real(real72_rows[:rz_n]), raw_exact=raw_exact_of(real72_rows[:rz_n]))
    neg_rows_b = {k: [dict(seed=m["seed"], score=m["score"], fraction=m["fraction"], text=x["B_20000"]["text"], conf=x["B_20000"]["conf"]) for m, x in zip(neg_meta[k], neg72[k][:neg_n])] for k in KINDS}
    res["negatives"][B] = e72.agg_neg(neg_rows_b)
    if not lim:
        chk = dict(val280=res["synthetic_val280"][B]["raw"] == r72["synthetic_val280"]["B"]["20000"]["raw"], human=res["human553"][B]["raw"] == r72["human553"]["B"]["20000"]["raw"],
                   real={k: res["real_path"][B][k] for k in ("datumo", "dc238", "real", "raw_exact")} == {k: r72["real_path"]["B"]["20000"][k] for k in ("datumo", "dc238", "real", "raw_exact")},
                   negatives=res["negatives"][B] == r72["negatives"]["B"]["20000"])
        res["reuse72_check"] = dict(ok=bool(all(chk.values())), **chk)
    real_pos = [x["id"] for x in real_meta]
    res["synthetic_val280"][W] = {}
    res["human553"][W] = {}
    res["real_path"][W] = {}
    res["negatives"][W] = {}
    for p in PT:
        m, ck = load_w(p, dev)
        # 1) 보호 합성 val280 — 입력 집합의 GT 넓은 크롭·헤드 타깃
        t, c, w, pr = read_w(m, np.stack([crops[pos[i]] for i in va_idx]), dev)
        fl = [e72.cls(t_, wrows[i]["value"]) for i, t_ in zip(va_idx, t)]
        curve_rows += [dict(arm=W, step=p, set="val280", k=i, value=wrows[i]["value"], text=t_, conf=c_) for i, t_, c_ in zip(va_idx, t, c)]
        tg = np.stack([heads[pos[i]] for i in va_idx]) > 0
        prb = pr > .5
        iou = (prb & tg).sum(axis=(1, 2)) / np.maximum((prb | tg).sum(axis=(1, 2)), 1)
        res["synthetic_val280"][W][str(p)] = dict(
            raw=e72.metrics(fl, None), **strat_v(None, fl),
            aux_head=dict(val280_mean_iou=float(iou.mean()), val280_iou_ge_0_5=int((iou >= .5).sum()),
                          val280_mean_prob_in_target=(float(pr[tg].mean()) if tg.any() else None), val280_mean_prob_outside=(float(pr[~tg].mean()) if (~tg).any() else None)),
            weights=w_stats(w, tg))
        wnp[f"val280_w_{p}"] = w.astype(np.float32)
        # 2) 사람 위치 실촬 553 — 72차 저장 넓은 크롭
        t, c, w, pr = read_w(m, hum_c, dev)
        fl = [e72.cls(t_, g_) for t_, g_ in zip(t, hum_gt)]
        rows_h = [dict(arm=W, step=p, id=i, corpus=hum72[i]["corpus"], gt=g_, text=t_, conf=c_) for i, g_, t_, c_ in zip(hum_id, hum_gt, t, c)]
        hum_rows += rows_h
        res["human553"][W][str(p)] = dict(raw=e72.metrics(fl, None), by_corpus=e72.strat(rows_h, fl, lambda x: x["corpus"]), by_digit_n=e72.strat(rows_h, fl, lambda x: len(x["gt"])),
                                          by_clipped=e72.strat(rows_h, fl, lambda x: clipped_h(x["id"])), weights=w_stats(w))
        wnp[f"human_w_{p}"] = w.astype(np.float32)
        # 3) 실경로 — 71차 저장 C 검출 상자의 넓은 크롭(72차 저장)·기존 문턱·반환 규칙 classify_v2
        t, c, w, pr = read_w(m, real_c, dev)
        rr = []
        for x, t_, c_ in zip(real_meta, t, c):
            jj = cps.classify_v2(x["detector_score"], x["detector_fraction"], t_, c_, dict(source=x["source"], value=x["gt"]))
            rr.append(dict(id=x["id"], corpus=x["corpus"], positive=x["positive"], gt=x["gt"], source=x["source"], detector_score=x["detector_score"],
                           detector_fraction=x["detector_fraction"], pred_box_display=x["pred_box_display"], text=t_, conf=c_, stage=jj["stage"], outcome=jj["outcome"],
                           raw_correct=bool(jj["raw_correct"]), **e72.cls(t_, x["gt"])))
        with open(out / f"rows_real73_W_{p}.jsonl", "w", encoding="utf-8") as f:
            for r in rr:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        res["real_path"][W][str(p)] = dict(e72.agg_real(rr), raw_exact=raw_exact_of(rr))
        for k, i in enumerate(prefixed):
            if i in real_pos:
                wnp[f"real_w_{p}_{k}"] = w[real_pos.index(i)].astype(np.float32)
        # 4) 보호 음성 288 — 72차 저장 넓은 크롭·69차 보호 캐시의 점수·면적
        neg_rows = {}
        for kind in KINDS:
            t, c, w, pr = read_w(m, neg_c[kind], dev)
            neg_rows[kind] = []
            for j, (mt, t_, c_) in enumerate(zip(neg_meta[kind], t, c)):
                jj = cps.classify_v2(mt["score"], mt["fraction"], t_, c_, dict(source="synthetic_negative", value=None))
                neg_rows[kind].append(dict(seed=mt["seed"], score=mt["score"], fraction=mt["fraction"], text=t_, conf=round(float(c_), 6), stage=jj["stage"], outcome=jj["outcome"]))
                neg_out.setdefault(kind, [dict(seed=q["seed"], score=q["score"], fraction=q["fraction"]) for q in neg_meta[kind]])[j][f"W_{p}"] = dict(text=t_, conf=round(float(c_), 6), stage=jj["stage"], outcome=jj["outcome"])
        res["negatives"][W][str(p)] = e72.agg_neg(neg_rows)
        ag = res["real_path"][W][str(p)]
        print(f"  W {p}: val280 {res['synthetic_val280'][W][str(p)]['raw']['exact']}/{len(va_idx)} (타깃 질량 배율 {res['synthetic_val280'][W][str(p)]['weights']['gain_mean']:.2f}) · human {res['human553'][W][str(p)]['raw']['exact']}/{hz_n}"
              f" · real {ag['real']['correct']}/{ag['real']['wrong']} · neg {res['negatives'][W][str(p)]['total_confirmed']}"
              f" · w 열 최대 {res['human553'][W][str(p)]['weights']['mean_col_max_weight']:.3f} 엔트로피 비 {res['human553'][W][str(p)]['weights']['mean_col_entropy_ratio']:.3f}", flush=True)
    write_json(out / "neg_rows73.json", dict(neg_in={k: [dict(seed=q["seed"], score=q["score"], fraction=q["fraction"]) for q in neg_meta[k]] for k in KINDS}, neg_out=neg_out))
    with open(out / "human_rows73.jsonl", "w", encoding="utf-8") as f:
        for r in hum_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "curve_rows73.jsonl", "w", encoding="utf-8") as f:
        for r in curve_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.savez_compressed(out / "weights73.npz", **wnp)
    # ── 사전 고정 4장 로그(사진 ID 는 prereg73 봉인)·짝 전이(20K W 대 72차 B20K)·판정 ──
    real_by = {p: {r["id"]: r for r in jsonl(out / f"rows_real73_W_{p}.jsonl")} for p in PT}
    pfx = {}
    for k, (i, v) in enumerate(prefixed.items()):
        if i not in hum_id:
            continue
        assert hum72[i]["gt"] == v, (i, hum72[i]["gt"], v)
        rec = dict(gt=v, human_wide={"B72_20000": dict(text=hum72[i]["text"], conf=hum72[i]["conf"], status=status(hum72[i]["text"], v))}, c_crop={})
        for p in PT:
            x = next(r for r in hum_rows if r["step"] == p and r["id"] == i)
            rec["human_wide"][f"W_{p}"] = dict(text=x["text"], conf=x["conf"], status=status(x["text"], v), weights=w_stats(wnp[f"human_w_{p}"][hum_id.index(i)][None]))
        if i in real72 and i in real_pos:
            rb_ = real72[i]
            rec["c_crop"]["B72_20000"] = dict(text=rb_["text"], conf=rb_["conf"], stage=rb_["stage"], outcome=rb_["outcome"], status=status(rb_["text"], v),
                                              detector_score=rb_["detector_score"], detector_fraction=rb_["detector_fraction"])
            for p in PT:
                x = real_by[p][i]
                rec["c_crop"][f"W_{p}"] = dict(text=x["text"], conf=x["conf"], stage=x["stage"], outcome=x["outcome"], status=status(x["text"], v), weights=w_stats(wnp[f"real_w_{p}_{k}"][None]))
        pfx[i] = rec
    res["prefixed_cases"] = pfx
    hw, vw, rw = [x for x in hum_rows if x["step"] == 20000], [x for x in curve_rows if x["step"] == 20000], list(real_by[20000].values())
    jr = lambda r: cps.classify_v2(r["detector_score"], r["detector_fraction"], r["text"], r["conf"], dict(source=r["source"], value=r["gt"]))
    sub = lambda rows_, f_: [r for r in rows_ if f_(r)]
    isd, isdc = (lambda r: r["corpus"] == "datumo"), (lambda r: r["corpus"] == "dc238" and r["positive"])
    paired = dict(
        human_exact=e72.trans(hb_, hw, lambda r: r["id"], lambda r: r["text"] == r["gt"]),
        val280_exact=e72.trans(vb, vw, lambda r: r["k"], lambda r: r["text"] == r["value"]),
        datumo_correct=e72.trans(sub(real72_rows[:rz_n], isd), sub(rw, isd), lambda r: r["id"], lambda r: jr(r)["outcome"] == "correct"),
        datumo_wrong=e72.trans(sub(real72_rows[:rz_n], isd), sub(rw, isd), lambda r: r["id"], lambda r: jr(r)["outcome"] == "wrong"),
        dc238_positive_correct=e72.trans(sub(real72_rows[:rz_n], isdc), sub(rw, isdc), lambda r: r["id"], lambda r: jr(r)["outcome"] == "correct"),
        dc238_positive_wrong=e72.trans(sub(real72_rows[:rz_n], isdc), sub(rw, isdc), lambda r: r["id"], lambda r: jr(r)["outcome"] == "wrong"),
        negatives={k: dict(n=neg_n, new_confirmed=sum(1 for bx, wx in zip(neg72[k][:neg_n], neg_out[k][:neg_n]) if bx["B_20000"]["stage"] != "confirmed" and wx["W_20000"]["stage"] == "confirmed"),
                           recovered_confirmed=sum(1 for bx, wx in zip(neg72[k][:neg_n], neg_out[k][:neg_n]) if bx["B_20000"]["stage"] == "confirmed" and wx["W_20000"]["stage"] != "confirmed")) for k in KINDS})
    paired["negatives"]["total"] = dict(new_confirmed=sum(v["new_confirmed"] for k, v in paired["negatives"].items() if k in KINDS),
                                        recovered_confirmed=sum(v["recovered_confirmed"] for k, v in paired["negatives"].items() if k in KINDS))
    res["paired_vs_72B"] = paired
    res["candidate"] = judge(res)
    c71 = J(E71 / "curve71.json")
    s71 = c71["real_path"]["b0"]["20000"]["summary"]
    res["reference_narrow_71"] = dict(note="71차 좁은 밴드 크롭 리더 b0 20K — 참고선일 뿐이다(입력 크기·학습 축이 다른 리더).", val280_exact=c71["curves"]["b0"]["20000"]["val280"]["exact"],
                                      human553_exact=c71["curves"]["b0"]["20000"]["human553"]["exact"], real_correct=s71["real"]["correct"], real_wrong=s71["real"]["wrong"])
    res["hash_bindings"] = dict(
        script_sha256=sha_file(Path(__file__)), eval_wide_glyph_72=sha_file(HERE / "eval_wide_glyph_72.py"), train73_json=sha_file(D73 / "train73.json"), prereg73_json=sha_file(D73 / "prereg73.json"),
        **{f"RDR_W_{p}": sha_file(D73 / "ckpt" / f"RDR_W_{p}.pt") for p in PT}, **{f"rows_real73_W_{p}": sha_file(out / f"rows_real73_W_{p}.jsonl") for p in PT},
        curve_rows73=sha_file(out / "curve_rows73.jsonl"), human_rows73=sha_file(out / "human_rows73.jsonl"), neg_rows73=sha_file(out / "neg_rows73.json"), weights73_npz=sha_file(out / "weights73.npz"),
        reader72_json=sha_file(E72 / "reader72.json"), **{k: sha_file(p_) for k, p_ in reuse.items()}, train72_json=sha_file(D72 / "train72.json"),
        curve71_json=sha_file(E71 / "curve71.json"), rows_oracle=sha_file(ORACLE))
    res["environment"] = dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__)
    res["reproduce"] = ["cd assets_dev/train", "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_wide_weighted_73.py",
                        "C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_73.py _diag/wide_lcd_weighted73_20261128/eval"]
    res["not_claimed"] = ["사람 위치 실촬 553 의 넓은 crop 은 위치를 제공한 진단 평가다 — 자동 검출 성적이 아니다.",
                          "대조 72차 B20K 는 72차 저장 행이다(같은 입력·같은 규칙). 검출기 재추론 0·재렌더 0.",
                          "세로 가중치 분포는 관찰 기록이다 — 상대 화면 문맥·작은 글자의 가중치 차이를 개별 사진의 원인으로 확정하지 않는다.",
                          "단일 시드·같은 개발 코호트(69~72차)라 독립 실촬 일반화 성적이 아니다."]
    res["seconds"] = round(time.perf_counter() - T0, 1)
    res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(out / name, res)
    print("candidate", json.dumps(res["candidate"], ensure_ascii=False), "| sha", h16(out / name), f"{res['seconds']}s", flush=True)


def judge(res):
    """주 판정(20K W 대 72차 B20K) — 카드 문구 그대로, 사후 변경 없음."""
    hB, hW = res["human553"][B]["raw"]["exact"], res["human553"][W]["20000"]["raw"]["exact"]
    rB, rW = res["real_path"][B], res["real_path"][W]["20000"]
    vB, vW = res["synthetic_val280"][B]["raw"]["exact"], res["synthetic_val280"][W]["20000"]["raw"]["exact"]
    nB, nW = res["negatives"][B]["total_confirmed"], res["negatives"][W]["20000"]["total_confirmed"]
    c = dict(c1_human553_raw_exact_increases=bool(hW > hB),
             c2_datumo_confirmed_correct_increases=bool(rW["datumo"]["positive"]["correct"] > rB["datumo"]["positive"]["correct"]),
             c3a_datumo_misconfirm_not_increases=bool(rW["datumo"]["positive"]["wrong"] <= rB["datumo"]["positive"]["wrong"]),
             c3b_dc238_misconfirm_not_increases=bool(rW["dc238"]["positive"]["wrong"] <= rB["dc238"]["positive"]["wrong"]),
             c4a_dc238_positive_correct_not_decreases=bool(rW["dc238"]["positive"]["correct"] >= rB["dc238"]["positive"]["correct"]),
             c4b_val280_exact_not_decreases=bool(vW >= vB),
             c5_negatives_misconfirm_not_increases=bool(nW <= nB))
    c["all_pass"] = bool(all(c.values()))
    return c


if __name__ == "__main__":
    main()
