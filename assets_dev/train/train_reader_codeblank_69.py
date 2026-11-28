"""69차 AC#2 — 봉인한 합성 코드 크롭에 빈 CTC 타깃을 주는 합성 리더 학습 (2026-11-28).

검토자 발급 카드 "코드 크롭을 거절하도록 합성 리더를 학습한다"(2026-11-27 23:42) AC#2.
A = 68차 r12 고정 체크포인트(RDR_r12_5000.pt)·저장 행. B = 68차 와 같은 초기화·5,000 update·optimizer·LR·양성 계획·양성 입력·CTC·구조에서
매 5번째 update 마다 봉인 코드 크롭 한 개(mine_code_neg_69.py의 code_crops69.npz, 결정적 셔플 순환)를 별도 forward 로 추가하고, 그 크롭의
빈 CTC 타깃 loss ×0.05 를 양성 평균 CTC 에 더해 같은 optimizer step 을 밟는다(양성 배치 순서·loss 분모 그대로).
음성 forward 는 train 모드(배치 통계)를 쓰되 BatchNorm 의 running-stat 갱신만 고정하고(momentum 0·num_batches_tracked 복원) 인코더
기울기는 유지한다. 다른 혼합 비율·손실은 바꾸지 않는다.

양성 흐름은 train_reader_ratio_68.main 4단계(같은 plan·지터 RNG·배정·감쇠)를 그대로 옮기고, 배정 함수는 그 자를 import 해 재사용한다.

모드(전부 68차와 같은 A 재현 관문을 돌고, 하나라도 어긋나면 학습 없이 기록만 남기고 비정상 종료):
  all     — 한 프로세스에서 control → smoke → train 순서로(설정·관문은 1회). 각 단계는 자기 폴더(control/·smoke·train/)에 기록을 남긴다.
  control — 평범 경기(음성 기계 없음)와 가중치 0 제어(음성 forward 를 실제로 돌리고 loss 에 0 을 곱함)를 각각 5,000 update.
            고정 prefix(1,000 update = 68차 첫 중간 저장 체크포인트)의 텐서를 68차 RDR_r12_1000.pt 와 텐서 동치 확인하고,
            500·2,000~5,000 도 추가로 대조한다. 손실 창 평균(250) 20 개를 68차 기록과 대조하고 update 별 양성 배치 입력 SHA 를 남긴다.
            통과하면 prereg69.json(학습 전·평가 전 고정 사항)을 쓴다.
  smoke   — 빈 CTC 타깃 fixture·음성 forward 동안 BN buffer 불변·유한 loss·실제 음성 gradient·5 update 스모크(음성 1회).
  train   — 본학습 B(5,000 update + 음성 1,000).

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  train_reader_codeblank_69.py --mode all|control|smoke|train [--out _diag/reader_codeblank69_20261127] [--tag <하위 폴더 접미사>]
"""
import argparse
import hashlib
import json
import math
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_geometry as dsg
import diagnose_w_3seed as d3
import train_reader_lowsided_55 as t55
import train_reader_ratio_68 as t68
import verify_path_contract_32 as vpc
import candidate_paths_smoke as cps
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, set_deterministic

HERE = Path(__file__).resolve().parent
D69 = HERE / "_diag" / "reader_codeblank69_20261127"
D68 = HERE / "_diag" / "reader_ratio68_20261127"
D55 = HERE / "_diag" / "lowsided55_20261126"
NEG_WEIGHT = 0.05                 # 카드 AC#2 — 빈 CTC 타깃 loss 의 가중치
NEG_EVERY = 5                     # 매 5번째 update
NEG_SEED = 2026112869             # 봉인 크롭의 결정적 셔플 순서용(다른 자의 seed 와 겹치지 않는 값)
PREFIX = 1000                     # 가중치 0 제어의 고정 prefix(update 수) = 68차 RDR_r12_1000.pt
STEPS = t55.STEPS                 # 5000
CKPTS = t55.CKPTS                 # 500·1000·2000·3000·4000·5000 (68차 저장 체크포인트와 같은 step)
N_NEG = STEPS // NEG_EVERY        # 1000
T0 = time.perf_counter()


def sha_file(p):
    return d3.sha_file(p)


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


def bn_modules(m):
    return [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]


def bn_buffers(m):
    return [(b.running_mean.clone(), b.running_var.clone(), b.num_batches_tracked.clone()) for b in bn_modules(m)]


def bn_equal(m, snap):
    return all(torch.equal(b.running_mean, s[0]) and torch.equal(b.running_var, s[1]) and torch.equal(b.num_batches_tracked, s[2])
               for b, s in zip(bn_modules(m), snap))


def neg_forward(rdr, crop_t):
    """음성 1 개별 forward — train 모드(배치 통계) 그대로, BatchNorm 은 running-stat 갱신만 고정(momentum 0). 기울기는 유지.
    num_batches_tracked 는 forward 가 1 올리므로 호출자가 backward 뒤에 복원한다(forward 와 backward 사이에 버퍼를 고치면 autograd 가 끊긴다)."""
    bns = bn_modules(rdr)
    moms = [b.momentum for b in bns]
    for b in bns:
        b.momentum = 0.0
    try:
        return vpc.ctc_batch(rdr(crop_t), [""])
    finally:
        for b, m in zip(bns, moms):
            b.momentum = m


def blank_ctc_fixture(dev):
    """빈 CTC 타깃 fixture — 해석해와 대조: blank 우세 로짓 → loss≈0·로짓 기울기 최대 = 1 − p_blank(≈ (C−1)·e⁻⁵⁰), 임의 로짓 → -Σ_t log p_t(blank), 균등 로짓 → T·ln C.
    (내 기준 정정 2회: 초판은 기울기 == 0, 2판은 e^-50 상한을 요구했다. 빈 타깃의 로짓 기울기는 p_c − γ_c 라 blank 클래스에서
    |p_blank − 1| ≈ 10·e^-50 = 1.93e-21 이다 — 측정값은 두 번 모두 이 해석값과 9자리 일치했다. 기구가 아니라 기준이 틀렸다.)"""
    T, C = 18, 11
    out = {}
    lg = torch.full((1, C, T), -50.0, device=dev, requires_grad=True)
    lg.data[:, 10, :] = 0.0
    loss = vpc.ctc_batch(lg, [""])
    loss.backward()
    x_ = (C - 1) * math.exp(-50.0)
    expected_grad = x_ / (1.0 + x_)                                          # blank 클래스: 1 − p_blank = x/(1+x), x = (C−1)·e⁻⁵⁰ (자리올림 없이 계산)
    out["blank_only"] = dict(loss=float(loss), grad_abs_max=float(lg.grad.abs().max()), grad_expected_max=expected_grad,
                             grad_rel_err=abs(float(lg.grad.abs().max()) - expected_grad) / expected_grad)
    g = torch.Generator("cpu").manual_seed(6901)
    lg2 = (torch.randn(1, C, T, generator=g) * 3.0).to(dev)
    expected = -float(torch.log_softmax(lg2, dim=1)[0, 10, :].sum())
    got = float(vpc.ctc_batch(lg2, [""]))
    out["random_logits"] = dict(loss=got, expected=expected, rel_err=abs(got - expected) / max(1e-9, abs(expected)),
                                nonblank_target_differs=bool(float(vpc.ctc_batch(lg2, ["5"])) != got))
    uni = float(vpc.ctc_batch(torch.zeros(1, C, T, device=dev), [""]))
    out["uniform"] = dict(loss=uni, expected=T * math.log(C))
    ok = (out["blank_only"]["loss"] < 1e-6 and out["blank_only"]["grad_rel_err"] < 1e-4
          and out["random_logits"]["rel_err"] < 1e-5 and out["random_logits"]["nonblank_target_differs"]
          and abs(uni - out["uniform"]["expected"]) < 1e-3)
    return out, bool(ok)


def grads_of(m):
    return {n: p.grad.detach().clone() for n, p in m.named_parameters()}


def model_fixture(rdr_init, crop, x_pos, values, dev):
    """초기화 리더에서: (a) 양성만 (b) 양성 + 0×음성 (c) 양성 + 0.05×음성 (d) 음성만 — BN buffer 불변·기울기 도달·가중치 0 의 투명성."""
    def fresh():
        m = CandidateBReader().to(dev)
        m.load_state_dict(rdr_init)
        return m.train()

    crop_t = torch.from_numpy(crop).to(dev).unsqueeze(0).unsqueeze(1)
    m = fresh()
    lp = vpc.ctc_batch(m(x_pos), values)
    lp.backward()
    g_pos, loss_pos = grads_of(m), float(lp)
    m = fresh()
    lp2 = vpc.ctc_batch(m(x_pos), values)
    snap = bn_buffers(m)                       # 양성 forward 뒤·음성 forward 직전의 BN buffer
    ln = neg_forward(m, crop_t)
    run_stat_same_pre = all(torch.equal(b.running_mean, s[0]) and torch.equal(b.running_var, s[1]) for b, s in zip(bn_modules(m), snap))
    nbt_plus_one = all(int(b.num_batches_tracked) == int(s[2]) + 1 for b, s in zip(bn_modules(m), snap))
    (lp2 + 0.0 * ln).backward()
    run_stat_same = all(torch.equal(b.running_mean, s[0]) and torch.equal(b.running_var, s[1]) for b, s in zip(bn_modules(m), snap))
    for b, s in zip(bn_modules(m), snap):
        b.num_batches_tracked.copy_(s[2])
    restored = bn_equal(m, snap)
    g_w0 = grads_of(m)
    m = fresh()
    lw = vpc.ctc_batch(m(x_pos), values) + NEG_WEIGHT * neg_forward(m, crop_t)
    lw.backward()
    g_w = grads_of(m)
    m = fresh()
    ln_only = neg_forward(m, crop_t)
    ln_only.backward()
    g_neg = grads_of(m)
    enc = {n: g for n, g in g_neg.items() if n.startswith("enc")}
    out = dict(
        pos_loss=loss_pos, neg_loss=float(ln), neg_loss_alone=float(ln_only), weighted_loss=float(lw),
        all_finite=bool(all(math.isfinite(v) for v in (loss_pos, float(ln), float(ln_only), float(lw)))),
        nbt_plus_one_during_neg_forward=bool(nbt_plus_one), running_stat_unchanged_before_backward=bool(run_stat_same_pre),
        running_stat_unchanged_by_neg_forward=bool(run_stat_same), buffers_equal_after_restore=bool(restored),
        w0_grads_equal_pos=all(torch.equal(g_pos[k], g_w0[k]) for k in g_pos),
        w_grads_differ_from_pos=any(not torch.equal(g_pos[k], g_w[k]) for k in g_pos),
        neg_encoder_grad_nonzero=any(bool((v != 0).any()) for v in enc.values()),
        neg_grads_finite=all(bool(torch.isfinite(v).all()) for v in g_neg.values()),
        neg_grad_abs_max=float(max(v.abs().max() for v in g_neg.values())),
        n_bn=len(bn_modules(m)),
    )
    ok = (out["all_finite"] and out["nbt_plus_one_during_neg_forward"] and out["running_stat_unchanged_before_backward"]
          and out["running_stat_unchanged_by_neg_forward"] and out["buffers_equal_after_restore"] and out["w0_grads_equal_pos"]
          and out["w_grads_differ_from_pos"] and out["neg_encoder_grad_nonzero"] and out["neg_grads_finite"])
    return out, bool(ok)


def setup(dev, steps):
    """68차 A 재현 관문·배정(55차 규칙 재현 → 12.5% 하위 선택)·장면별 배경·획 보증 — train_reader_ratio_68.main 0~3 단계와 같은 코드·같은 검사.
    68차 기록(배정 집계·층별 봉인·획 대비 최솟값)과 추가 대조한다."""
    pool_dir, run = HERE / "_diag" / "scale_pool_20261123", HERE / "_diag" / "scale_2k_20261123"
    three, r5k_dir = HERE / "_diag" / "w_3seed_20261124", HERE / "_diag" / "reader_budget_20261125"
    tr68 = json.loads((D68 / "train" / "reader_ratio68.json").read_text(encoding="utf-8"))
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    tj = json.loads((three / "w_3seed.json").read_text(encoding="utf-8"))
    rb = json.loads((r5k_dir / "reader_budget.json").read_text(encoding="utf-8"))
    rec55 = json.loads((D55 / "lowsided55.json").read_text(encoding="utf-8"))
    hb = prev["hash_bindings"]
    r5k_path = r5k_dir / "ckpt" / "RDR_j50_5000.pt"
    pool = cs.Pool(pool_dir)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    plan = cs.make_plan(tr_idx, steps)
    plan5k_sha = hashlib.sha256(json.dumps(cs.make_plan(tr_idx, 5000)).encode()).hexdigest()
    torch.manual_seed(cs.SEED)
    _sel = CandidateBSelector()
    rdr_init = cs.clone_state(CandidateBReader())
    sel2k = CandidateBSelector().to(dev).eval()
    sel2k.load_state_dict(torch.load(run / "ckpt" / "SEL_2000.pt", map_location=dev)["state"])
    pool_rows = cs.selector_rows(sel2k, pool, tr_idx)
    pool_e = [r["e"] for r in pool_rows]
    rec = prev["selector"]["error_pool"]
    e = np.abs(np.array(pool_e))
    zg = np.load(pool_dir / "pool_grays.npz")
    gate = dict(
        pool_files_ok=all(sha_file(pool_dir / n) == hb[k] for n, k in (("pool.json", "pool_json_sha256"),
                                                                      ("pool_inputs.npz", "pool_inputs_sha256"),
                                                                      ("pool_grays.npz", "pool_grays_sha256"))),
        reader_2k_sha_ok=sha_file(run / "ckpt" / "RDR_j50_2000.pt") == prev["reader"]["j50"]["checkpoint_sha256"]["2000"],
        sel_2000_sha_ok=sha_file(run / "ckpt" / "SEL_2000.pt") == prev["selector"]["checkpoint_sha256"]["2000"],
        w4_selector_sha_ok=sha_file(three / "seed_20261123" / "ckpt" / "SEL_w_4000.pt") == tj["seeds"]["20261123"]["checkpoint_sha256"]["4000"],
        design_constants_ok=(cs.SEED == prev["design"]["seed"] and cs.PLAN_SEED == prev["design"]["plan_seed"]
                             and cs.JITTER_SEED == prev["design"]["jitter_seed"] and cs.LR == prev["design"]["lr"]
                             and cs.BATCH == prev["design"]["batch"] and cs.JIT_SLOTS == 4 and cs.READOUT_N == prev["design"]["readout_n"]),
        r5k_provenance_ok=sha_file(r5k_path) == rb["training"]["checkpoint_sha256"]["5000"],
        plan5k_repro_ok=plan5k_sha == rb["repro"]["plan_sha256_full"],
        error_pool_ok=dict(n=len(pool_e) == rec["n"], iou50=sum(r["iou"] >= .5 for r in pool_rows) == rec["iou50"],
                           stroke_full=sum(r["stroke_full"] for r in pool_rows) == rec["stroke_full"],
                           median_iou_eq=abs(float(np.median([r["iou"] for r in pool_rows])) - rec["median_iou"]) < 1e-12,
                           edge_medians_eq=all(abs(a - b) < 1e-12 for a, b in zip(np.median(e, axis=0), rec["edge_abs_median"]))),
        train68_record_ok=(tr68["smoke"] is False and tr68["training"]["updates"] == STEPS
                           and all(sha_file(D68 / "train" / "ckpt" / f"RDR_r12_{s}.pt") == tr68["training"]["checkpoint_sha256"][str(s)] for s in CKPTS)),
        environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None),
                         python=platform.python_version(), torch=torch.__version__))
    gate["error_pool_ok"] = all(gate["error_pool_ok"].values())
    rdr5k = CandidateBReader().to(dev).eval()
    rdr5k.load_state_dict(torch.load(r5k_path, map_location=dev)["state"])
    vals = pool.values(va_idx)
    t5, c5 = dbn.decode(rdr5k, pool.crops, va_idx, 1, dbn.fe_r)
    m5 = dbn.text_metrics(t5, c5, vals, keep_texts=False)
    gate["r5k_eval_repro_ok"] = all(m5[k] == rb["eval"]["5000"]["gt_val280"][k] for k in ("n", "exact", "confirmed", "wrong_confirmed", "blank"))
    del rdr5k
    assign55, per55, exposures = t68.build_assign55(cs.make_plan(tr_idx, 5000), pool)
    cnt55 = Counter(d for d, _ in assign55.values())
    strata55 = {f"{k[0]}/d{k[1]}": dict(Counter(d for (st, sl), (d, _i) in assign55.items()
                                                if (st, sl) in {(e[0], e[1]) for e in [x for x in exposures if (x[3], pool.rows[x[2]]["digit_n"]) == k]}))
                for k in sorted(per55)}
    assign, seal = t68.down_select(assign55, pool)
    cnt = Counter(d for d, _ in assign.values())
    gate["assign55_repro_ok"] = bool(len(assign55) == 10000 and dict(cnt55) == rec55["assignment"]["counts"] == tr68["assignment"]["repro55"]["counts"]
                                     and strata55 == rec55["assignment"]["strata"] == tr68["assignment"]["repro55"]["strata"]
                                     and t68.per55_total(per55) == 40000 == tr68["assignment"]["repro55"]["total"])
    gate["down_select_ok"] = bool(all((s, sl) in assign55 and assign55[(s, sl)][0] == d for (s, sl), (d, sc) in assign.items())
                                  and set(assign) <= set(assign55)
                                  and all(v["actual"] == v["target"] for v in seal.values())
                                  and len(assign) == sum(v["target"] for v in seal.values()) == 5002
                                  and seal == tr68["assignment"]["down_select"]["strata"]
                                  and dict(cnt) == tr68["assignment"]["down_select"]["counts"] == {"L": 2501, "R": 2501})
    assert all(pool.rows[i]["split"] == "train" for _d, i in assign.values()), "보호 장면 노출 발견"
    gate["passed"] = bool(all(v is True for k, v in gate.items() if k.endswith("_ok") and not isinstance(v, dict))
                          and all(gate["error_pool_ok"].values() if isinstance(gate["error_pool_ok"], dict) else [gate["error_pool_ok"]])
                          and gate["assign55_repro_ok"] and gate["down_select_ok"])
    ctx = dict(tr68=tr68, pool=pool, plan=plan, pool_e=pool_e, rdr_init=rdr_init, assign=assign, gate=gate, zg=zg,
               exposures=exposures, cnt=cnt, bg=None)
    if not gate["passed"]:
        return ctx, {}, {}, []
    needed = {i for step, idx in enumerate(plan, 1) for slot, i in enumerate(idx) if (step, slot) in assign}
    stroke_scenes = []
    for (step, slot), (d, i) in sorted(assign.items()):
        if slot >= cs.BATCH - cs.JIT_SLOTS or len(stroke_scenes) >= 16:
            continue
        stroke_scenes.append((step, slot, d, i))
    bg_of, sp_cache, gray_bad = {}, {}, []
    for i in sorted(needed | {s[3] for s in stroke_scenes}):
        bg, sp_small, reg = t55.scene_bg(pool, zg, i)
        if bg is None:
            gray_bad.append(i)
            continue
        bg_of[i] = bg
        sp_cache[i] = (sp_small, reg)
    ctx["bg"] = dict(n=len(bg_of), needed=len(needed | {s[3] for s in stroke_scenes}), gray_bad=gray_bad)
    return ctx, bg_of, sp_cache, stroke_scenes


def stroke_check(ctx, bg_of, sp_cache, stroke_scenes):
    fb, fr = t55.field_arrays()
    pool = ctx["pool"]
    rows = []
    for step, slot, d, i in stroke_scenes:
        u8 = t55.to_u8(pool.crops[i])
        att = t55.attenuate(u8, bg_of[i], fb if d[0] == "L" else fr)
        sp_small, reg = sp_cache[i]
        m_first, m_last = t55.digit_masks(sp_small, reg, pool.rows[i]["value"])
        rows.append(dict(step=step, i=i, dir=d[0], value=pool.rows[i]["value"],
                         first=dict(px=int(m_first.sum()), contrast=round(t55.ring_contrast(att, m_first), 2)),
                         last=dict(px=int(m_last.sum()), contrast=round(t55.ring_contrast(att, m_last), 2))))
    bad = [r for r in rows if r["first"]["contrast"] <= 0 or r["last"]["contrast"] <= 0 or r["first"]["px"] < 1 or r["last"]["px"] < 1]
    return rows, dict(n=len(rows), min_first=min((r["first"]["contrast"] for r in rows), default=None),
                      min_last=min((r["last"]["contrast"] for r in rows), default=None), bad=len(bad))


def load_seal(seal_dir):
    """mine_code_neg_69.py 의 봉인(code_seal69.json·code_crops69.npz) — 기록 SHA·배열 내용·인덱스 순서를 대조한다."""
    sj = json.loads((seal_dir / "code_seal69.json").read_text(encoding="utf-8"))
    assert sj["gate"]["passed"] is True, "채굴 관문이 통과하지 않은 봉인이다"
    z = np.load(seal_dir / "code_crops69.npz")
    crops = np.ascontiguousarray(z["crops"]).astype(np.float32)
    shas = [str(s) for s in z["crop_sha"]]
    assert crops.shape[0] == len(shas) == sj["counts"]["distinct"] and [r["crop_sha"] for r in sj["sealed"]] == shas
    assert [int(k) for k in z["k"]] == [r["k"] for r in sj["sealed"]]
    assert all(cs.tensor_sha(c) == s for c, s in zip(crops, shas)), "봉인 크롭 배열과 기록 SHA 가 다르다"
    assert sj["files"]["crops_npz_sha256"] == sha_file(seal_dir / "code_crops69.npz")
    return sj, crops, dict(dir=str(seal_dir), seal_json=sha_file(seal_dir / "code_seal69.json"), crops_npz=sj["files"]["crops_npz_sha256"], n=len(crops))


def neg_order(n, seed=NEG_SEED):
    """봉인 크롭 인덱스의 결정적 셔플 — j 번째 음성(update 5·(j+1))은 order[j % n]."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order


def state_sha(st):
    h = hashlib.sha256()
    for k, v in st.items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cmp_state(mine, ref):
    eq = {k: bool(torch.equal(mine[k].detach().cpu(), ref[k].detach().cpu())) for k in ref}
    md = max(float((mine[k].detach().cpu().double() - ref[k].detach().cpu().double()).abs().max()) for k in ref)
    return dict(n_equal=sum(eq.values()), n_total=len(ref), all_equal=bool(all(eq.values()) and set(eq) == set(mine)),
                max_abs_diff=md, diff_keys=[k for k, v in eq.items() if not v][:8], mine_sha=state_sha(mine), ref_sha=state_sha(ref))


def run_loop(ctx, bg_of, dev, w, order, crops, record_sha=True, at_ckpt=None):
    """68차 양성 루프(train_reader_ratio_68.main 4단계) 그대로 — 같은 plan·지터 RNG·배정·감쇠·CTC·LR.
    w=None: 음성 기계가 없는 평범 경로. 숫자: 매 NEG_EVERY update 마다 음성 1 개(별도 forward, 같은 optimizer step)."""
    pool, pool_e, plan, assign = ctx["pool"], ctx["pool_e"], ctx["plan"], ctx["assign"]
    fb, fr = t55.field_arrays()
    assert np.allclose(fr, fb[::-1]) and abs(fb[0] - t55.LEFT_C) < 1e-12 and abs(fb[-1] - t55.RIGHT_C) < 1e-12
    rdr = CandidateBReader().to(dev)
    rdr.load_state_dict(ctx["rdr_init"])
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    rngA = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    stats, losses, pos_sha, neg_log, ck, replaced = Counter(), [], [], [], {}, []
    t_neg, t_pos, bns = 0.0, 0.0, bn_modules(rdr)
    for step, idx in enumerate(plan, 1):
        batch = []
        for slot, i in enumerate(idx):
            if slot >= cs.BATCH - cs.JIT_SLOTS:
                crop, info = cs.jitter_crop(rng, pool_e, i, pool, pool.rows[i]["crop_tensor_sha256"])
                stats["fallback_gt" if info.get("fallback") else "jitter_kept"] += 1
                cropA, _ = cs.jitter_crop(rngA, pool_e, i, pool, pool.rows[i]["crop_tensor_sha256"])
                assert t55.cs_np_equal(crop, cropA), ("지터 RNG 소비 어긋남", step, slot)
            else:
                crop = cropA = pool.crops[i]
                stats["gt"] += 1
            d = assign.get((step, slot))
            if d is None:
                batch.append(crop)
                stats["untransformed"] += 1
                continue
            u8 = t55.to_u8(crop)
            att = t55.attenuate(u8, bg_of[i], fb if d[0] == "L" else fr)
            if not np.any(att != bg_of[i]) or not t55.stroke_survives(u8, att, bg_of[i]):
                batch.append(crop)
                replaced.append(dict(step=step, slot=slot, i=i, dir=d[0]))
                stats["replaced_untransformed"] += 1
                continue
            batch.append(t55.to_tensor(att))
            stats[f"transformed_{d[0]}"] += 1
        stacked = np.stack(batch)
        if record_sha:
            pos_sha.append(cs.tensor_sha(stacked))
        rdr.train()
        t_s = time.perf_counter()
        loss = vpc.ctc_batch(rdr(torch.from_numpy(stacked).to(dev).unsqueeze(1)), pool.values(idx))
        loss_pos = float(loss)
        if w is not None and step % NEG_EVERY == 0:
            si = order[len(neg_log) % len(order)]
            snap = bn_buffers(rdr)                  # 양성 forward 뒤·음성 forward 직전의 BN buffer
            loss_n = neg_forward(rdr, torch.from_numpy(crops[si]).to(dev).unsqueeze(0).unsqueeze(1))
            loss = loss + w * loss_n
            opt.zero_grad()
            loss.backward()
            # backward 뒤·step 앞: 음성 forward 가 running stat 을 바꾸지 않았는지 단언하고 num_batches_tracked 를 복원한다
            assert all(torch.equal(b.running_mean, s[0]) and torch.equal(b.running_var, s[1]) for b, s in zip(bns, snap)), "음성 forward 가 BN running stat 을 바꿨다"
            for b, s in zip(bns, snap):
                b.num_batches_tracked.copy_(s[2])
            assert math.isfinite(float(loss_n)), "음성 loss 가 유한하지 않다"
            neg_log.append(dict(step=step, seal=si, pos_loss=loss_pos, neg_loss=float(loss_n)))
        else:
            opt.zero_grad()
            loss.backward()
        opt.step()
        if w is not None and step % NEG_EVERY == 0:
            t_neg += time.perf_counter() - t_s
        else:
            t_pos += time.perf_counter() - t_s
        assert math.isfinite(loss_pos), "양성 loss 가 유한하지 않다"
        losses.append(loss_pos)
        if step % 500 == 0:
            print(f"  step {step} loss {np.mean(losses[-500:]):.4f} stats {dict(stats)} neg {len(neg_log)}", flush=True)
        if at_ckpt is not None and step in CKPTS:
            ck[step] = at_ckpt(step, rdr)
    return dict(rdr=rdr, stats=dict(stats), losses=losses, pos_sha=pos_sha, neg_log=neg_log, ck=ck, replaced=replaced,
                neg_step_seconds=t_neg, pos_step_seconds=t_pos)


def sealed_diag(rdr, crops, sj, dev):
    """봉인 크롭(학습 음성)을 읽어 classify_v2(봉인 점수·면적·synthetic_negative)로 판정 — 훈련집합 거절률(진단)."""
    rdr.eval()
    st, confs, rows = Counter(), [], []
    for row, crop in zip(sj["sealed"], crops):
        text, conf = dsg.read_one(rdr, crop)
        v = cps.classify_v2(row["score"], row["fraction"], text, conf, dict(source="synthetic_negative", value=None))
        st[v["stage"]] += 1
        confs.append(conf)
        rows.append(dict(k=row["k"], seed=row["seed"], text=text, conf=round(conf, 5), stage=v["stage"], outcome=v["outcome"]))
    return dict(n=len(crops), stage=dict(st), confirmed=st.get("confirmed", 0), blank=sum(1 for r in rows if not r["text"].strip()),
                mean_conf=round(float(np.mean(confs)), 5), mean_conf_confirmed=round(float(np.mean([r["conf"] for r in rows if r["stage"] == "confirmed"])), 5) if st.get("confirmed") else None), rows


def pre_gate(ctx, bg_of, sp_cache, stroke_scenes, out):
    """setup 뒤 공통: 배경·획 보증을 관문에 더하고 기록한다. 통과 못 하면 비정상 종료."""
    gate = ctx["gate"]
    gate["bg_ok"] = bool(gate["passed"] and not ctx["bg"]["gray_bad"] and ctx["bg"]["n"] == ctx["bg"]["needed"])
    srows, ssum = stroke_check(ctx, bg_of, sp_cache, stroke_scenes) if gate["passed"] else ([], dict(n=0, min_first=None, min_last=None, bad=None))
    t68s = ctx["tr68"]["stroke_check"]
    gate["stroke_ok"] = bool(gate["bg_ok"] and ssum["bad"] == 0 and ssum["n"] == t68s["n"]
                             and ssum["min_first"] == t68s["min_first"] and ssum["min_last"] == t68s["min_last"])
    gate["passed"] = bool(all(v is True for k, v in gate.items() if k.endswith("_ok") and not isinstance(v, dict))
                          and all(gate["error_pool_ok"].values() if isinstance(gate["error_pool_ok"], dict) else [gate["error_pool_ok"]]))
    rec = dict(gate, bg=ctx["bg"], stroke=dict(ssum, rows=srows))
    write_json(out / "gate.json", rec)
    print("gate", json.dumps({k: v for k, v in gate.items() if k not in ("environment", "error_pool_ok")}), "| bg", (ctx["bg"] or {}).get("n"), "/", (ctx["bg"] or {}).get("needed"), flush=True)
    if not gate["passed"]:
        raise SystemExit("A 재현 관문 미통과 — 학습/제어를 시작하지 않는다 (gate.json)")
    return rec


def stage_gate(dev, out, shared, steps):
    """관문·배경·획 보증 — 같은 프로세스에서 이미 통과한 steps 짜리 설정이 있으면 그 기록을 단계 폴더에 다시 쓴다(설정은 1회)."""
    if shared is not None and steps in shared:
        write_json(out / "gate.json", dict(shared[steps][4], reused_setup=True))
        print("gate(shared setup) passed", shared[steps][4]["passed"], flush=True)
        return shared[steps][:4]
    ctx, bg_of, sp_cache, stroke_scenes = setup(dev, steps)
    rec = pre_gate(ctx, bg_of, sp_cache, stroke_scenes, out)
    if shared is not None:
        shared[steps] = (ctx, bg_of, sp_cache, stroke_scenes, rec)
    return ctx, bg_of, sp_cache, stroke_scenes
    return gate


def fixtures(ctx, crops, order, dev, out):
    x_pos = torch.from_numpy(np.stack([ctx["pool"].crops[i] for i in ctx["plan"][0]])).to(dev).unsqueeze(1)
    fx_blank, ok1 = blank_ctc_fixture(dev)
    fx_model, ok2 = model_fixture(ctx["rdr_init"], crops[order[0]], x_pos, ctx["pool"].values(ctx["plan"][0]), dev)
    write_json(out / "fixtures.json", dict(blank_ctc=fx_blank, model=fx_model, passed=bool(ok1 and ok2)))
    print("fixtures", json.dumps(dict(blank_ctc=ok1, model=ok2, model_detail={k: fx_model[k] for k in ("neg_loss", "n_bn", "neg_grad_abs_max")})), flush=True)
    return dict(blank_ctc_ok=bool(ok1), model_fixture_ok=bool(ok2))


def bindings():
    return dict(script_sha256=sha_file(Path(__file__)), train_reader_ratio_68=sha_file(HERE / "train_reader_ratio_68.py"),
                train_reader_lowsided_55=sha_file(HERE / "train_reader_lowsided_55.py"), compare_scale_2k=sha_file(HERE / "compare_scale_2k.py"),
                certify_glyph_masks=sha_file(HERE / "certify_glyph_masks.py"), candidate_paths_smoke=sha_file(HERE / "candidate_paths_smoke.py"),
                verify_path_contract_32=sha_file(HERE / "verify_path_contract_32.py"), mine_code_neg_69=sha_file(HERE / "mine_code_neg_69.py"),
                reader_ratio68_json=sha_file(D68 / "train" / "reader_ratio68.json"), reader68_json=sha_file(D68 / "eval" / "reader68.json"),
                protected_cache68=sha_file(D68 / "eval" / "protected_cache68.json"))


def mode_control(args, dev, shared=None, t_start=None):
    """가중치 0 제어: 음성 forward 1,000 회를 실제로 돌리고 loss 에 0 을 곱한 5,000 update 와 평범 경기(음성 기계 없음). 둘 다 68차 체크포인트와 대조."""
    t0 = t_start or T0
    out = args.out / f"control{args.tag}"
    if (out / "control69.json").exists():
        raise SystemExit(f"{out} 에 control69.json 이 이미 있다 — 덮어쓰지 않는다(tag 로 새 이름).")
    out.mkdir(parents=True, exist_ok=False)
    ctx, bg_of, sp_cache, stroke_scenes = stage_gate(dev, out, shared, STEPS)
    sj, crops, seal_b = load_seal(args.seal)
    order = neg_order(len(crops))
    fx = fixtures(ctx, crops, order, dev, out)
    if not (fx["blank_ctc_ok"] and fx["model_fixture_ok"]):
        raise SystemExit("fixture 미통과 — 제어를 시작하지 않는다 (fixtures.json)")

    def vs68(step, rdr):
        return cmp_state(rdr.state_dict(), torch.load(D68 / "train" / "ckpt" / f"RDR_r12_{step}.pt", map_location=dev)["state"])

    t1 = time.perf_counter()
    plain = run_loop(ctx, bg_of, dev, None, order, crops, at_ckpt=vs68)
    t2 = time.perf_counter()
    print("plain done", round(t2 - t1, 1), "s | ckpt identity", {s: plain["ck"][s]["all_equal"] for s in CKPTS}, flush=True)
    w0 = run_loop(ctx, bg_of, dev, 0.0, order, crops, at_ckpt=vs68)
    t3 = time.perf_counter()
    tr68, ev68 = ctx["tr68"], json.loads((D68 / "eval" / "reader68.json").read_text(encoding="utf-8"))
    wm68, exp68 = tr68["training"]["loss_window_means"], tr68["training"]["exposures"]
    r12 = ev68["negatives"]["r12"]
    res = dict(
        scope="69차 가중치 0 제어 — 음성 forward 를 실제로 돌리고(1,000회) loss 에 0 을 곱한 5,000 update(w0) 와 평범 경기(음성 기계 없음, plain)",
        smoke=False, device=dev, seal=seal_b, n_sealed=len(crops), neg_steps=len(w0["neg_log"]), fixtures=fx,
        checkpoints={str(s): dict(plain_vs_68=plain["ck"][s]["all_equal"], w0_vs_68=w0["ck"][s]["all_equal"],
                                  w0_vs_plain=(w0["ck"][s]["mine_sha"] == plain["ck"][s]["mine_sha"]),
                                  w0_max_abs_diff_vs_68=w0["ck"][s]["max_abs_diff"], plain_max_abs_diff_vs_68=plain["ck"][s]["max_abs_diff"],
                                  w0_sha=w0["ck"][s]["mine_sha"], r12_68_sha=w0["ck"][s]["ref_sha"],
                                  w0_diff_keys=w0["ck"][s]["diff_keys"]) for s in CKPTS},
        prefix=dict(step=PREFIX, w0_all_equal=w0["ck"][PREFIX]["all_equal"], plain_all_equal=plain["ck"][PREFIX]["all_equal"],
                    n_tensors=w0["ck"][PREFIX]["n_total"], diff_keys=w0["ck"][PREFIX]["diff_keys"]),
        pos_sha=dict(n=len(w0["pos_sha"]), w0_eq_plain=(w0["pos_sha"] == plain["pos_sha"])),
        window_means=dict(w0_eq_68=(cs.window_means(w0["losses"]) == wm68), plain_eq_68=(cs.window_means(plain["losses"]) == wm68),
                          w0=cs.window_means(w0["losses"]), r12_68=wm68),
        exposures=dict(w0_eq_68=(w0["stats"] == exp68), plain_eq_68=(plain["stats"] == exp68), w0=w0["stats"], r12_68=exp68,
                       replaced_w0=len(w0["replaced"]), replaced_plain=len(plain["replaced"])),
        neg_log=dict(n=len(w0["neg_log"]), first=w0["neg_log"][0], last=w0["neg_log"][-1],
                     neg_loss_min=min(q["neg_loss"] for q in w0["neg_log"]), neg_loss_max=max(q["neg_loss"] for q in w0["neg_log"])),
        seconds=dict(plain=round(t2 - t1, 1), w0=round(t3 - t2, 1), total_including_setup=round(time.perf_counter() - t0, 1)),
        hash_bindings=bindings(), environment=ctx["gate"]["environment"],
    )
    gate2 = dict(
        fixtures_ok=bool(fx["blank_ctc_ok"] and fx["model_fixture_ok"]),
        prefix_w0_tensor_identity_vs_68=res["prefix"]["w0_all_equal"],
        w0_eq_plain_all_ckpts=all(v["w0_vs_plain"] for v in res["checkpoints"].values()),
        pos_sha_equal=res["pos_sha"]["w0_eq_plain"],
        exposures_eq_68=bool(res["exposures"]["w0_eq_68"] and res["exposures"]["plain_eq_68"]),
        n_neg_ok=(len(w0["neg_log"]) == N_NEG),
        window_means_w0_eq_68=res["window_means"]["w0_eq_68"],
    )
    gate2["reported_only"] = dict(plain_prefix_tensor_identity_vs_68=res["prefix"]["plain_all_equal"],
                                  w0_all_ckpt_identity_vs_68=all(v["w0_vs_68"] for v in res["checkpoints"].values()),
                                  plain_all_ckpt_identity_vs_68=all(v["plain_vs_68"] for v in res["checkpoints"].values()))
    required = ("fixtures_ok", "prefix_w0_tensor_identity_vs_68", "w0_eq_plain_all_ckpts", "pos_sha_equal", "exposures_eq_68", "n_neg_ok")
    gate2["required"] = list(required)
    gate2["passed"] = bool(all(gate2[k] is True for k in required))
    res["gate"] = gate2
    write_json(out / "pos_sha_control.json", dict(pos_sha=w0["pos_sha"], n=len(w0["pos_sha"])))
    write_json(out / "control69.json", res)
    print(json.dumps(dict(mode="control", gate2={k: v for k, v in gate2.items() if k != "reported_only"}, reported=gate2["reported_only"],
                          ckpt={s: (plain["ck"][s]["all_equal"], w0["ck"][s]["all_equal"]) for s in CKPTS},
                          wm=res["window_means"]["w0_eq_68"], seconds=res["seconds"], sha=sha_file(out / "control69.json")[:16]), ensure_ascii=False), flush=True)
    if not gate2["passed"]:
        raise SystemExit("가중치 0 제어 관문 미통과 — prereg 를 쓰지 않고 학습하지 않는다 (control69.json)")
    # ── 학습 전·평가 전 고정 사항 봉인(prereg) ──
    dt, dp, va = ev68["by_corpus"]["datumo"]["positive"]["r12"], ev68["by_corpus"]["dc238"]["positive"]["r12"], ev68["val280"]["r12"]
    prereg = dict(
        scope="69차 학습 전·평가 전 고정 사항 — 가중치 0 제어 통과 뒤 봉인",
        seal=seal_b, seal_counts=sj["counts"], seal_rule=sj["rule"],
        constants=dict(steps=STEPS, neg_every=NEG_EVERY, n_neg=N_NEG, neg_weight=NEG_WEIGHT, neg_seed=NEG_SEED, prefix=PREFIX, lr=cs.LR,
                       batch=cs.BATCH, seed=cs.SEED, jit_slots=cs.JIT_SLOTS, ckpts=list(CKPTS)),
        neg_sequence=[dict(neg_j=j, step=NEG_EVERY * (j + 1), seal=order[j % len(order)]) for j in range(N_NEG)],
        control=dict(dir=out.name, passed=True, prefix=w0["ck"][PREFIX]["all_equal"], all_ckpt={s: w0["ck"][s]["all_equal"] for s in CKPTS},
                     final_state_sha_68=w0["ck"][STEPS]["ref_sha"],
                     control69_json_sha256=sha_file(out / "control69.json"), pos_sha_file_sha256=sha_file(out / "pos_sha_control.json"),
                     gate=gate2),
        a_arm=dict(path=str(D68 / "train" / "ckpt" / "RDR_r12_5000.pt"), sha256=sha_file(D68 / "train" / "ckpt" / "RDR_r12_5000.pt"),
                   rows=dict(real=str(D68 / "eval" / "rows_real68.jsonl"), val=str(D68 / "eval" / "val_rows68.json"), neg=str(D68 / "eval" / "neg_rows68.json"))),
        evaluation=dict(
            rule="AC#3 주 판정(68차 A=r12 대비, 전부 참이어야 통과 — 목표 미달 시 조건을 완화하지 않는다): "
                 "c1 보호 code 오확정 감소(음성 code 확정 B<A) · c2 전체 보호 음성 오확정 비증가(음성 확정 합 B≤A) · "
                 "c3 Datumo 정답 비열화(B≥A) · c4 Datumo 오확정 비증가(B≤A) · c5 DC238 양성 정답 비열화(B≥A) · "
                 "c6 DC238 양성 오확정 비증가(B≤A) · c7 보호 합성 val280 정답 비열화(B≥A)",
            baselines_68_r12=dict(datumo_correct=dt["correct"], datumo_wrong=dt["wrong"], dc238_positive_correct=dp["correct"],
                                  dc238_positive_wrong=dp["wrong"], val280_correct=va["correct"],
                                  neg_code_confirmed=r12["code"]["confirmed"], neg_total_confirmed=sum(v["confirmed"] for v in r12.values())),
            reference_arms="r5k(0%)·ls55(25%)는 운영·이력 비교선으로 따로 적는다(판정에 쓰지 않는다)",
            data="실촬 2,745: 68차 저장 행 rows_real68.jsonl + 67차 복원 경로(65차 C 행 reader_input_sha256 대조, 검출기 재추론 0) · "
                 "val280: 68차 캐시(protected_cache68.json)의 상자로 크롭을 복원해 캐시 crop_sha 대조 · "
                 "음성 288: 68차 캐시에 상자가 없어 C 검출기를 1회 재실행한 뒤 캐시 점수·면적·crop_sha 대조",
            exclusion="실촬 크롭 SHA 불일치는 제외·보고, 보호 재현 불일치는 보고(유효 n 명시)",
            panels="자동 선정 최대 6장(해시 순서) — GLM 은 열지 않는다",
        ),
        hash_bindings=bindings(), environment=ctx["gate"]["environment"], created=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    write_json(args.out / "prereg69.json", prereg)
    print("prereg", args.out / "prereg69.json", sha_file(args.out / "prereg69.json")[:16], flush=True)


def mode_smoke(args, dev, shared=None, t_start=None):
    """5 update 스모크(음성 1회) — 평범 경기 대 양성 입력 SHA·4 update 뒤 동치·5 update 뒤 차이·BN running stat 동치·가중치 0 동치."""
    t0 = t_start or T0
    out = args.out / f"smoke{args.tag}"
    if (out / "smoke69.json").exists():
        raise SystemExit(f"{out} 에 smoke69.json 이 이미 있다 — 덮어쓰지 않는다(tag 로 새 이름).")
    out.mkdir(parents=True, exist_ok=False)
    c5, b5, s5, st5 = stage_gate(dev, out, shared, STEPS if (shared is not None and STEPS in shared) else 5)
    ctx = dict(c5, plan=c5["plan"][:5])
    plan_note = "5000 계획의 앞 5 update" if len(c5["plan"]) >= STEPS else "make_plan(tr_idx, 5)"
    bg_of = b5
    sj, crops, seal_b = load_seal(args.seal)
    order = neg_order(len(crops))
    fx = fixtures(ctx, crops, order, dev, out)
    plain, w05, w0 = run_loop(ctx, bg_of, dev, None, order, crops), run_loop(ctx, bg_of, dev, NEG_WEIGHT, order, crops), run_loop(ctx, bg_of, dev, 0.0, order, crops)
    ctx4 = dict(ctx, plan=ctx["plan"][:4])
    plain4, w054 = run_loop(ctx4, bg_of, dev, None, order, crops), run_loop(ctx4, bg_of, dev, NEG_WEIGHT, order, crops)
    st = lambda r: r["rdr"].state_dict()
    buf = lambda r: [t for b in bn_modules(r["rdr"]) for t in (b.running_mean, b.running_var, b.num_batches_tracked)]
    same = lambda a, b: bool(set(a) == set(b) and all(torch.equal(a[k].detach().cpu(), b[k].detach().cpu()) for k in a))
    nl = w05["neg_log"]
    checks = dict(
        one_neg_at_step5=bool(len(nl) == 1 and nl[0]["step"] == 5 and nl[0]["seal"] == order[0]),
        pos_sha_equal=bool(plain["pos_sha"] == w05["pos_sha"] == w0["pos_sha"] and plain4["pos_sha"] == plain["pos_sha"][:4] == w054["pos_sha"]),
        params_equal_after_4=same(st(w054), st(plain4)),
        params_differ_after_5=not same(st(w05), st(plain)),
        w0_params_equal_after_5=same(st(w0), st(plain)),
        bn_running_stats_equal_after_5=bool(all(torch.equal(a.detach().cpu(), b.detach().cpu()) for a, b in zip(buf(w05), buf(plain)))),
        w0_bn_equal_after_5=bool(all(torch.equal(a.detach().cpu(), b.detach().cpu()) for a, b in zip(buf(w0), buf(plain)))),
        losses_finite=bool(all(math.isfinite(v) for v in w05["losses"]) and all(math.isfinite(q["neg_loss"]) for q in nl)),
        neg_loss_positive=bool(nl and nl[0]["neg_loss"] > 0),
        fixtures_ok=bool(fx["blank_ctc_ok"] and fx["model_fixture_ok"]),
    )
    checks["passed"] = bool(all(checks.values()))
    w05_enc = {k: float((st(w05)[k].double() - st(plain)[k].double()).abs().max()) for k in st(w05) if k.startswith("enc")}
    res = dict(scope="69차 5 update 스모크 — 음성 1회(빈 CTC ×0.05)·가중치 0 동치·BN buffer", smoke=True, device=dev, seal=seal_b, fixtures=fx, plan=plan_note,
               neg_log=nl, checks=checks, max_abs_param_diff_after_5=float(max((st(w05)[k].double() - st(plain)[k].double()).abs().max() for k in st(w05))),
               enc_max_abs_diff_after_5=max(w05_enc.values()), losses=dict(plain=plain["losses"], w05=w05["losses"]),
               hash_bindings=bindings(), seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "smoke69.json", res)
    print(json.dumps(dict(mode="smoke", checks=checks, max_abs_param_diff_after_5=res["max_abs_param_diff_after_5"],
                          neg_log=nl, seconds=res["seconds"], sha=sha_file(out / "smoke69.json")[:16]), ensure_ascii=False), flush=True)
    if not checks["passed"]:
        raise SystemExit("스모크 미통과 (smoke69.json)")


def mode_train(args, dev, shared=None, t_start=None):
    """본학습 B — 68차 와 같은 양성 흐름 5,000 update + 매 5 update 봉인 코드 크롭 1 개(빈 CTC ×0.05, 같은 optimizer step)."""
    t0 = t_start or T0
    out = args.out / f"train{args.tag}"
    if out.exists():
        raise SystemExit(f"{out} 이(가) 이미 있다 — 덮어쓰지 않는다(tag 로 새 이름).")
    (out / "ckpt").mkdir(parents=True, exist_ok=False)
    pre = json.loads((args.out / "prereg69.json").read_text(encoding="utf-8"))
    assert pre["control"]["passed"] is True, "가중치 0 제어가 통과하지 않았다 — 학습할 수 없다"
    ctx, bg_of, sp_cache, stroke_scenes = stage_gate(dev, out, shared, STEPS)
    sj, crops, seal_b = load_seal(args.seal)
    assert all(seal_b[k] == pre["seal"][k] for k in ("seal_json", "crops_npz", "n")), "봉인이 prereg 와 다르다"
    assert pre["constants"] == dict(steps=STEPS, neg_every=NEG_EVERY, n_neg=N_NEG, neg_weight=NEG_WEIGHT, neg_seed=NEG_SEED, prefix=PREFIX, lr=cs.LR,
                                    batch=cs.BATCH, seed=cs.SEED, jit_slots=cs.JIT_SLOTS, ckpts=list(CKPTS)), "상수가 prereg 와 다르다"
    order = neg_order(len(crops))
    assert [q["seal"] for q in pre["neg_sequence"]] == [order[j % len(order)] for j in range(N_NEG)], "음성 순서가 prereg 와 다르다"
    fx = fixtures(ctx, crops, order, dev, out)
    if not (fx["blank_ctc_ok"] and fx["model_fixture_ok"]):
        raise SystemExit("fixture 미통과 — 학습을 시작하지 않는다 (fixtures.json)")
    shas = {}

    def save(step, rdr):
        shas[step] = cs.save_ckpt(out / "ckpt" / f"RDR_cb69_{step}.pt", rdr, dict(arm="reader_cb69", step=step, neg_weight=NEG_WEIGHT, neg_every=NEG_EVERY))
        return dict(sha256=shas[step])

    t1 = time.perf_counter()
    res = run_loop(ctx, bg_of, dev, NEG_WEIGHT, order, crops, at_ckpt=save)
    secs = time.perf_counter() - t1
    pos_ctrl = json.loads((args.out / pre["control"]["dir"] / "pos_sha_control.json").read_text(encoding="utf-8"))["pos_sha"]
    tr68 = ctx["tr68"]
    neg_seq = res["neg_log"]
    rdrA = CandidateBReader().to(dev).eval()
    rdrA.load_state_dict(torch.load(D68 / "train" / "ckpt" / "RDR_r12_5000.pt", map_location=dev)["state"])
    diagA, rowsA = sealed_diag(rdrA, crops, sj, dev)
    diagB, rowsB = sealed_diag(res["rdr"], crops, sj, dev)
    write_json(out / "sealed_rows69.json", dict(A=rowsA, B=rowsB))
    nl_ = [q["neg_loss"] for q in neg_seq]
    n_pos_steps = STEPS - len(neg_seq)
    rec = dict(
        scope="69차 B — 68차 r12 과 같은 양성 흐름(초기화·5,000 update·optimizer·LR·양성 계획·양성 입력·CTC·구조) + 매 5 update 봉인 코드 크롭 1 개의 빈 CTC 타깃 loss ×0.05(같은 optimizer step)",
        smoke=False, device=dev, seal=seal_b, prereg_sha256=sha_file(args.out / "prereg69.json"), fixtures=fx,
        rule=dict(bn="음성 forward 는 train 모드(배치 통계)·BatchNorm running-stat 갱신만 고정(momentum 0)·backward 뒤 opt.step 앞에 num_batches_tracked 복원·running stat 불변 단언",
                  loss="loss = 양성 평균 CTC(배치 8, 분모 그대로) + 0.05 × 음성 빈 CTC(표본 1) — backward 1 회·optimizer step 1 회",
                  order="random.Random(NEG_SEED) 셔플 · j 번째 음성(update 5·(j+1))은 order[j % n]"),
        training=dict(updates=len(res["losses"]), exposures=res["stats"], exposures_eq_68=(res["stats"] == tr68["training"]["exposures"]), replaced=len(res["replaced"]),
                      checkpoint_sha256={str(k): v for k, v in shas.items()}, loss_window_means=cs.window_means(res["losses"]),
                      loss_window_means_68=tr68["training"]["loss_window_means"], final_state_sha=state_sha(res["rdr"].state_dict()),
                      final_state_sha_68_r12=pre["control"].get("final_state_sha_68")),
        positives=dict(pos_sha_n=len(res["pos_sha"]), pos_sha_eq_control=(res["pos_sha"] == pos_ctrl),
                       n_mismatch=sum(a != b for a, b in zip(res["pos_sha"], pos_ctrl))),
        negatives=dict(n=len(neg_seq), distinct_crops_used=len({q["seal"] for q in neg_seq}), order=[q["seal"] for q in neg_seq],
                       loss=dict(first=nl_[0], last=nl_[-1], min=min(nl_), max=max(nl_), mean=round(float(np.mean(nl_)), 6),
                                 window_means_100=cs.window_means(nl_, 100), all_finite=bool(all(math.isfinite(v) for v in nl_)))),
        compute=dict(positive_sample_forwards=STEPS * cs.BATCH, negative_sample_forwards=len(neg_seq), neg_over_pos=round(len(neg_seq) / (STEPS * cs.BATCH), 4),
                     per_neg_step_extra_batch_share=round(1 / cs.BATCH, 4),
                     neg_step_seconds=round(res["neg_step_seconds"], 2), pos_step_seconds=round(res["pos_step_seconds"], 2),
                     pos_step_mean_ms=round(1000 * res["pos_step_seconds"] / max(1, n_pos_steps), 3), neg_step_mean_ms=round(1000 * res["neg_step_seconds"] / max(1, len(neg_seq)), 3),
                     overhead_upper_bound_s=round(res["neg_step_seconds"] - res["pos_step_seconds"] / max(1, n_pos_steps) * len(neg_seq), 2),
                     note="같은 네트워크·같은 입력 크기(96×144)라 FLOPs 비는 표본 순전파 수 비와 같다 — 양성 40,000 대 음성 1,000(+2.5%), 음성 step 1,000 개에서는 배치 8 에 1 이 더해진다(+12.5%)"),
        sealed_diag=dict(A_r12=diagA, B_cb69=diagB, note="봉인 크롭(학습 음성)을 각 리더로 읽은 결과 — 훈련집합 거절률(진단), 봉인·선별에 쓰지 않았다"),
        gate=None, reproduce=dict(train="cd assets_dev/train; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u train_reader_codeblank_69.py --mode train --out <새 폴더>(prereg·control 를 먼저 같은 폴더에 만들어야 한다)"),
        seconds=round(secs, 1), hash_bindings=bindings(), environment=ctx["gate"]["environment"],
    )
    gate_t = dict(fixtures_ok=bool(fx["blank_ctc_ok"] and fx["model_fixture_ok"]), pos_sha_eq_control=rec["positives"]["pos_sha_eq_control"],
                  exposures_eq_68=rec["training"]["exposures_eq_68"], n_neg_ok=(len(neg_seq) == N_NEG), neg_loss_finite=rec["negatives"]["loss"]["all_finite"],
                  replaced_eq_68=(len(res["replaced"]) == tr68["replacement"]["n"]))
    gate_t["passed"] = bool(all(gate_t.values()))
    rec["gate"] = gate_t
    rec["seconds_including_setup"] = round(time.perf_counter() - t0, 1)
    write_json(out / "pos_sha_train.json", dict(pos_sha=res["pos_sha"], n=len(res["pos_sha"])))
    write_json(out / "neg_log_train.json", dict(neg_log=neg_seq))
    write_json(out / "train69.json", rec)
    print(json.dumps(dict(mode="train", gate=gate_t, updates=rec["training"]["updates"], neg=rec["negatives"]["n"], neg_loss=rec["negatives"]["loss"],
                          wm=rec["training"]["loss_window_means"], wm68=rec["training"]["loss_window_means_68"],
                          sealed=dict(A=diagA["confirmed"], B=diagB["confirmed"], n=diagA["n"], blankB=diagB["blank"]),
                          compute=rec["compute"], ckpt={k: v[:12] for k, v in shas.items()}, seconds=rec["seconds"],
                          sha=sha_file(out / "train69.json")[:16]), ensure_ascii=False), flush=True)
    if not gate_t["passed"]:
        raise SystemExit("학습 뒤 관문 미통과 (train69.json)")


def mode_all(args, dev):
    """한 프로세스에서 제어 → 스모크 → 본학습(설정·관문은 1회). 각 단계는 자기 폴더에 자기 기록을 남기고, 하나라도 통과 못 하면 거기서 멈춘다."""
    shared = {}
    mode_control(args, dev, shared=shared, t_start=T0)
    mode_smoke(args, dev, shared=shared, t_start=time.perf_counter())
    mode_train(args, dev, shared=shared, t_start=time.perf_counter())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("all", "control", "smoke", "train"), required=True)
    ap.add_argument("--out", type=Path, default=D69)
    ap.add_argument("--seal", type=Path, default=None, help="기본 <out>/seal")
    ap.add_argument("--tag", default="", help="하위 폴더 접미사(재실행은 새 이름 — 기존 산출을 덮어쓰지 않는다)")
    args = ap.parse_args()
    args.out = args.out.resolve()
    args.seal = (args.seal or args.out / "seal")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dsg.DEVICE = dev
    set_deterministic()
    {"all": mode_all, "control": mode_control, "smoke": mode_smoke, "train": mode_train}[args.mode](args, dev)


if __name__ == "__main__":
    main()
