"""합성 전용 리더의 순수 학습 예산 진단 — 2K 대 5K (2026-11-25, 22차-A/B, 무학습 변경 아님·리더만 학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-24 23:15:39 판정:
"우선순위 reader. … 다음은 합성 전용 reader의 순수 학습 예산 진단, 2K 대비 5K. W_4K 검출기·thresholds·크롭
해상도(96×144)·독자 구조·decode 계약·합성 pool·50% j50 오차풀 및 학습용 crop SHA·batch·LR·시드·순서·초기화 고정.
기존 2K 순서를 연장하기 전 기존 plan의 2K prefix/RNG 계약 재현, 2K 텐서 identical 확인(안 되면 이유를 먼저 handoff).
3K/4K는 합성 곡선 참고, 고정 2K/5K 두 팔로 같은 synthetic 280/277의 GT crop 및 실제 예측 크롭, 학습 slice, 실촬 553
사람 크롭과 실제 예측 크롭을 비교. 오라클은 raw 문자열·자리 누락/삽입/교체·빈출력·확신 구간과 leading zero/중복 문자·
두/세 자리 분리, 실제 예측은 기존 게이트 후 정답/오답/미확정. 이후 동일 두 팔을 개발 실촬 Datumo 2,507 + DC238 238
전량으로 게이트 변경 없이 채점. … 실촬은 평가만, 새로운 실촬이나 GT 크롭을 학습·BN·오차풀에 넣지 않는다. 5K 보여도
10K/해상도/CTC loss/생성기 외관·회전은 함께 바꾸지 않는다."

이 스크립트(22차-A/B): 학습 계약 재현·검증 → 리더 5K 학습(2K 체크포인트 동치 증명 포함) → 합성 평가.
실촬 채점(553 오라클 + Datumo 2,507·DC238 238)은 eval_reader_budget_real.py 가 맡는다.

계약(전부 관문으로 검증):
- 입력: 합성 풀 _diag/scale_pool_20261123 파일 3종의 SHA 가 9차 실행 기록(scale_2k.json)과 같다.
- 2K 원본: RDR_j50_2000.pt·SEL_2000.pt(오차풀 재현용)의 SHA 가 기록과 같다.
- 계획: make_plan(tr, 5000) 의 앞 2,000 배치가 make_plan(tr, 2000) 과 같고(2K prefix 계약), 그 2K 계획의 SHA 가
  기록된 plan_sha256 과 같다.
- 초기화: train_selector 와 같은 RNG 순서(시드 20261123 → 선택자 생성 → 리더 생성)로 만든 rdr_init.
- 오차풀: SEL_2000 의 학습 장면 전체 예측 오차(cs.selector_rows) — 기록된 error_pool 통계(n·iou50·median_iou·
  stroke_full·엣지 중앙값)와 소수점 그대로 같아야 한다.
- 학습: cs.train_reader("j50", 4, rdr_init, pool, plan5k, ckpts, pool_e, out) — 지터 RNG 시드(20261127+4)는 함수 안에서
  새로 만들어 순서대로 소비되므로 앞 2,000 스텝은 원본 2K 실행과 같은 난수열을 본다.
- 동치: 이 실행의 RDR_j50_2000 이 원본 RDR_j50_2000 과 텐서 단위로 같아야 한다. 다르면 이유를 적고 멈춘다(handoff).
- 평가: 게이트·크롭 해상도·decode 계약 불변 — GT 크롭은 dbn.decode(batch=1), 실제 경로는 car.run_b(단일 입력)로
  고정 W_4K 선택자(_diag/w_3seed_20261124/seed_20261123/ckpt/SEL_w_4000.pt)를 쓴다.

사용(assets_dev/train, melotts):
  python -B -u train_reader_budget.py --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 \\
      --three _diag/w_3seed_20261124 --out _diag/reader_budget_20261125
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, set_deterministic

HERE = Path(__file__).resolve().parent
STEPS = 5000
CKPTS = sorted({250, 500, 1000, 1500, 2000, 2500, 3000, 3750, 4000, 5000})
DECIDED = (2000, 5000)                     # 비교 팔 — 3K/4K 는 곡선 참고
CONF_BINS = ((0.0, 0.5), (0.5, 0.85), (0.85, 0.95), (0.95, 1.01))


def sha_file(path):
    return d3.sha_file(path)


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def digit_error(text, gt):
    """오라클 오류 유형 — 자리 누락/삽입/교체(한 자리·여러 자리), 빈출력은 호출자가 나눈다."""
    if not text or text == gt:
        return None
    if len(text) < len(gt):
        return "fewer_digits"
    if len(text) > len(gt):
        return "more_digits"
    diff = sum(1 for a, b in zip(text, gt) if a != b)
    return "one_digit_diff" if diff == 1 else "multi_digit_diff"


def taxonomy(texts, confs, values):
    """raw 문자열 계층 — Codex 지시: 자리 누락/삽입/교체·빈출력·확신 구간·leading zero/중복 문자·두/세 자리 분리."""
    from collections import Counter
    kinds = Counter()
    for t, g in zip(texts, values):
        if not t:
            kinds["empty"] += 1
        elif t == g:
            kinds["exact"] += 1
        else:
            kinds[digit_error(t, g) or "other"] += 1
    bins = {}
    for lo, hi in CONF_BINS:
        s = [(t == g) for t, c, g in zip(texts, confs, values) if lo <= c < hi and t]
        bins[f"conf[{lo},{hi})"] = dict(n=len(s), exact=sum(s))
    wrong_pairs = [(t, g) for t, g in zip(texts, values) if t != g and t]
    dz = [t for t, _ in wrong_pairs]
    return dict(n=len(texts), **dict(kinds), conf_bins=bins,
                leading_zero_wrong=sum(1 for t, g in wrong_pairs if t.startswith("0") and not g.startswith("0")),
                doubled_char_wrong=sum(1 for t in dz if any(a == b for a, b in zip(t, t[1:]))),
                two_vs_three=dict(
                    gt2_pred2=sum(1 for t, g in zip(texts, values) if len(g) == 2 and len(t) == 2),
                    gt2_pred3=sum(1 for t, g in zip(texts, values) if len(g) == 2 and len(t) == 3),
                    gt3_pred2=sum(1 for t, g in zip(texts, values) if len(g) == 3 and len(t) == 2),
                    gt3_pred3=sum(1 for t, g in zip(texts, values) if len(g) == 3 and len(t) == 3)),
                median_conf=(float(np.median(confs)) if confs else None))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="9차 2K 실행(ckpt/RDR_j50_2000.pt·scale_2k.json)")
    ap.add_argument("--three", type=Path, required=True, help="15차 실행(W_4K 선택자)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=STEPS, help="연기 검사용 — 기본 5,000(짧게 하면 동치 검사도 그 길이까지)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    dev = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    steps = args.steps
    ckpts = [c for c in CKPTS if c <= steps]

    # ── 0) 관문 ──
    run = args.run.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    tj = json.loads((args.three.resolve() / "w_3seed.json").read_text(encoding="utf-8"))
    hb = prev["hash_bindings"]
    gate = dict(
        pool_files_ok=all(sha_file(args.pool / n) == hb[k] for n, k in (("pool.json", "pool_json_sha256"),
                                                                        ("pool_inputs.npz", "pool_inputs_sha256"),
                                                                        ("pool_grays.npz", "pool_grays_sha256"))),
        reader_2k_sha_ok=sha_file(run / "ckpt" / "RDR_j50_2000.pt") == prev["reader"]["j50"]["checkpoint_sha256"]["2000"],
        sel_2000_sha_ok=sha_file(run / "ckpt" / "SEL_2000.pt") == prev["selector"]["checkpoint_sha256"]["2000"],
        w4_selector_sha_ok=sha_file(args.three.resolve() / "seed_20261123" / "ckpt" / "SEL_w_4000.pt") == tj["seeds"]["20261123"]["checkpoint_sha256"]["4000"],
        design_constants_ok=(cs.SEED == prev["design"]["seed"] and cs.PLAN_SEED == prev["design"]["plan_seed"]
                             and cs.JITTER_SEED == prev["design"]["jitter_seed"] and cs.LR == prev["design"]["lr"]
                             and cs.BATCH == prev["design"]["batch"] and cs.JIT_SLOTS == 4 and cs.READOUT_N == prev["design"]["readout_n"]),
        compare_scale_2k_sha=sha_file(HERE / "compare_scale_2k.py"))
    gate["passed"] = all(v is True for k, v in gate.items() if k.endswith("_ok"))
    write_json(out / "gate.json", gate)
    print(f"gate {json.dumps(gate)}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 2K 실행 기록·체크포인트·풀 해시가 기록과 다르다 (gate.json 참조)")

    pool = cs.Pool(args.pool.resolve())
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    tr_sub = tr_idx[:cs.READOUT_N]
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    va277 = [i for i in va_idx if pool.rows[i]["seed"] not in exposed]

    # ── 1) 계획 prefix·초기화·오차풀 재현 ──
    plan2k = cs.make_plan(tr_idx, 2000)
    plan = cs.make_plan(tr_idx, steps)
    prefix_ok = all(plan[i] == plan2k[i] for i in range(min(2000, steps)))
    plan2k_sha = hashlib.sha256(json.dumps(plan2k).encode()).hexdigest()
    torch.manual_seed(cs.SEED)
    _sel = CandidateBSelector()
    rdr0 = CandidateBReader()
    rdr_init = cs.clone_state(rdr0)
    sel2k = CandidateBSelector().to(dev).eval()
    sel2k.load_state_dict(torch.load(run / "ckpt" / "SEL_2000.pt", map_location=dev)["state"])
    pool_rows = cs.selector_rows(sel2k, pool, tr_idx)
    pool_e = [r["e"] for r in pool_rows]
    rec = prev["selector"]["error_pool"]
    e = np.abs(np.array(pool_e))
    err_ok = dict(n=len(pool_e) == rec["n"], iou50=sum(r["iou"] >= .5 for r in pool_rows) == rec["iou50"],
                  stroke_full=sum(r["stroke_full"] for r in pool_rows) == rec["stroke_full"],
                  median_iou_eq=abs(float(np.median([r["iou"] for r in pool_rows])) - rec["median_iou"]) < 1e-12,
                  edge_medians_eq=all(abs(a - b) < 1e-12 for a, b in zip(np.median(e, axis=0), rec["edge_abs_median"])))
    repro = dict(prefix_ok=bool(prefix_ok), plan2k_sha_ok=plan2k_sha == prev["design"]["plan_sha256"],
                 plan_sha256_full=hashlib.sha256(json.dumps(plan).encode()).hexdigest(),
                 error_pool_rebuilt=dict(err_ok, **{k: rec[k] for k in ("n", "iou50", "stroke_full")}))
    print(f"repro {json.dumps(repro)}", flush=True)
    res = dict(scope="합성 전용 리더 학습 예산 진단 — 2K 대 5K (고정 W_4K 선택자·계약 불변)", device=dev, gate=gate, repro=repro,
               design=dict(steps=steps, ckpts=ckpts, decided=list(DECIDED), seed=cs.SEED, plan_seed=cs.PLAN_SEED,
                           jitter_seed=cs.JITTER_SEED, lr=cs.LR, batch=cs.BATCH, jit_slots=cs.JIT_SLOTS,
                           selector_eval="W_4K(_diag/w_3seed_20261124 seed_20261123 SEL_w_4000.pt)",
                           reader_training="cs.train_reader('j50',4) — GT 4슬롯+지터 4슬롯, 오차풀=SEL_2000 학습 장면 전체",
                           note="val 280 은 반복 사용한 개발 검증셋"), parity={}, training={}, eval={})
    write_json(out / "reader_budget.json", res)
    if not (prefix_ok and plan2k_sha == prev["design"]["plan_sha256"] and all(err_ok.values())):
        raise SystemExit("2K prefix/RNG 계약·오차풀 재현 실패 — 학습 전 handoff 대상 (reader_budget.json 의 repro 참조)")

    # ── 2) 리더 학습(한 번에 5K) ──
    shas, info = cs.train_reader("j50", cs.JIT_SLOTS, rdr_init, pool, plan, ckpts, pool_e, out)
    res["training"] = dict(info=info, checkpoint_sha256={str(c): v for c, v in shas.items()})
    write_json(out / "reader_budget.json", res)
    print(f"[train] updates {info['updates']} loss {info['ctc_loss_window_means']}", flush=True)

    # ── 3) 동치 증명: 이 실행의 2000 이 원본 2K 와 같은가(연기 검사는 건너뛴다) ──
    if steps >= 2000:
        mine = torch.load(out / "ckpt" / "RDR_j50_2000.pt", map_location=dev)["state"]
        orig = torch.load(run / "ckpt" / "RDR_j50_2000.pt", map_location=dev)["state"]
        ident = d3.same_state(mine, orig)
        res["parity"] = dict(identical_to_original_2k=ident, mine_sha256=sha_file(out / "ckpt" / "RDR_j50_2000.pt"),
                             orig_sha256=sha_file(run / "ckpt" / "RDR_j50_2000.pt"))
        write_json(out / "reader_budget.json", res)
        print(f"[parity] 2K tensor identity {ident}", flush=True)
        if not ident:
            write_json(out / "parity_failed.json", res["parity"])
            raise SystemExit("재학습한 2K 리더가 원본과 텐서 단위로 같지 않다 — 이유를 먼저 handoff 한다 (parity_failed.json)")
    else:
        res["parity"] = dict(identical_to_original_2k="skipped(smoke)")

    # ── 4) 합성 평가 — GT 크롭(dbn.decode batch=1)·실제 경로(고정 W_4K·car.run_b) ──
    sel_w4 = d3.load_sel(args.three.resolve() / "seed_20261123" / "ckpt" / "SEL_w_4000.pt")
    for c in ckpts:
        rdr = CandidateBReader().to(dev).eval()
        rdr.load_state_dict(torch.load(out / "ckpt" / f"RDR_j50_{c}.pt", map_location=dev)["state"])
        entry = {}
        for name, idxs in (("val280", va_idx), ("val277", va277), ("train_slice", tr_sub)):
            vals = pool.values(idxs)
            t, cf = dbn.decode(rdr, pool.crops, idxs, 1, dbn.fe_r)
            entry[f"gt_{name}"] = dict(dbn.text_metrics(t, cf, vals, keep_texts=False), taxonomy=taxonomy(t, cf, vals))
            rows = cs.real_rows(sel_w4, rdr, pool, idxs)
            entry[f"real_{name}"] = dbn.real_path_summary(rows, vals)
            entry[f"real_{name}"]["taxonomy"] = taxonomy([r["text"] for r in rows], [r["confidence"] for r in rows], vals)
        res["eval"][str(c)] = entry
        g, r_ = entry["gt_val280"], entry["real_val280"]
        print(f"[{c}] GT val {g['exact']}/{g['n']} conf {g['confirmed']} wrong_conf {g['wrong_confirmed']} blank {g['blank']} | "
              f"real(W4) val {r_['exact']} conf {r_['confirmed']} wrong_conf {r_['wrong_confirmed']} gate {r_['gate_pass']} | "
              f"train GT {entry['gt_train_slice']['exact']}/{entry['gt_train_slice']['n']}", flush=True)
        write_json(out / "reader_budget.json", res)

    # 팔 비교(2K 대 5K) — 장별 전이·짝
    def flags_at(c):
        rdr = CandidateBReader().to(dev).eval()
        rdr.load_state_dict(torch.load(out / "ckpt" / f"RDR_j50_{c}.pt", map_location=dev)["state"])
        out_ = {}
        for name, idxs in (("val280", va_idx), ("val277", va277)):
            vals = pool.values(idxs)
            t, cf = dbn.decode(rdr, pool.crops, idxs, 1, dbn.fe_r)
            out_[f"gt_{name}"] = {i: dict(text=t[k], conf=float(cf[k]), exact=t[k] == vals[k]) for k, i in enumerate(idxs)}
            rows = cs.real_rows(sel_w4, rdr, pool, idxs)
            out_[f"real_{name}"] = {i: dict(text=rows[k]["text"], conf=rows[k]["confidence"], exact=rows[k]["text"] == vals[k]) for k, i in enumerate(idxs)}
        return out_

    if all(c in ckpts for c in DECIDED):
        f2, f5 = flags_at(2000), flags_at(5000)
        comp = {}
        for name in f2:
            ids = sorted(f2[name])
            comp[name] = dict(
                exact_2k=sum(f2[name][i]["exact"] for i in ids), exact_5k=sum(f5[name][i]["exact"] for i in ids),
                gained=[i for i in ids if f5[name][i]["exact"] and not f2[name][i]["exact"]],
                lost=[i for i in ids if f2[name][i]["exact"] and not f5[name][i]["exact"]],
                changed_text=[i for i in ids if f5[name][i]["text"] != f2[name][i]["text"]])
        res["arms"] = comp
        write_json(out / "reader_budget.json", res)
        print(json.dumps({k: {kk: (len(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()} for k, v in comp.items()}, ensure_ascii=False), flush=True)

    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev,
                              gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                diagnose_bn_stats_sha256=sha_file(HERE / "diagnose_bn_stats.py"),
                                diagnose_w_3seed_sha256=sha_file(HERE / "diagnose_w_3seed.py"),
                                candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                                scale_2k_json_sha256=sha_file(run / "scale_2k.json"),
                                w_3seed_json_sha256=sha_file(args.three.resolve() / "w_3seed.json"),
                                pool_json_sha256=sha_file(args.pool / "pool.json"),
                                orig_rdr2k_sha256=sha_file(run / "ckpt" / "RDR_j50_2000.pt"),
                                sel_2000_sha256=sha_file(run / "ckpt" / "SEL_2000.pt"),
                                w4_selector_sha256=sha_file(args.three.resolve() / "seed_20261123" / "ckpt" / "SEL_w_4000.pt"))
    res["not_claimed"] = ["10K·입력 해상도·CTC loss·생성기 외관/회전 함께 변경(금지)", "배포 후보 채택", "실촬 99% 판정", "실촬 성적(별도 스크립트)"]
    write_json(out / "reader_budget.json", res)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), sha256=sha_file(out / "reader_budget.json"),
                          ckpt_shas={str(c): shas[c][:12] for c in ckpts}, parity=res["parity"]["identical_to_original_2k"]),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
