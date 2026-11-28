"""70차 — 추론과 같은 정규화로 코드 거절을 학습한다 (2026-11-28).

검토자 발급 카드 "추론과 같은 정규화로 코드 거절을 학습한다"(2026-11-28 11:00). 69차 가 기각된 원인(음성 학습은 배치 통계, 실제 추론은 저장된
누적 통계)만 바로잡아 같은 합성 코드 크롭의 빈 CTC 감독이 실제 추론에서 작동하는지 한 팔로 다시 비교한다.
- AC#1 69차 봉인(_diag/reader_codeblank69_20261127/seal: 457 크롭)·해시·순서·학습/보호 분리만 재검증 — 신규 렌더·채굴 없음.
  봉인 장면은 기기 몸체와 LCD 가 있고 혈당값 대신 비혈당 코드가 표시되는 합성 장면이다(기기 없는 배경까지 검증하는 실험이 아니다).
- AC#2 양성 40,000 노출·5,000 update·초기화·시드·순서·대비 노출·CTC·음성 1,000 슬롯·빈 타깃·가중치 0.05 모두 69차 동일. 양성은 train 모드.
  **음성 forward 동안 BatchNorm 모듈만 eval 모드로 설정해 저장된 running_mean/variance 로 정규화하고 affine·인코더 기울기를 허용한다.**
  (momentum=0 train 모드·inference_mode·no_grad·버퍼 사후 복원으로 대체하지 않는다.) 모드는 즉시 복원하고 양성 순서를 보존한다.
- 스모크: 음성 BN 입출력 = 저장 통계 기준 및 전체 eval 기준 · 음성 호출 전후 BN 3종 버퍼 비트동치 · 기울기 유한·0 아님 ·
  가중치 0 제어 prefix 의 68차 텐서 동치 · 양성 SHA 및 69차 음성 계획 동치. 관문 실패 시 재량 변경 없이 handoff.

양성 루프·관문은 69차 자(train_reader_codeblank_69)의 함수를 그대로 부르고(설정·배정·배경·획 보증), 루프 안의 음성 step 만 70차 구현이다.
정본: assets_dev/train/_diag/reader_codebn70_20261128

모드: all(control → smoke → train, 설정 1회) | control | smoke | train
사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  train_reader_codebn_70.py --mode all [--out _diag/reader_codebn70_20261128] [--tag <하위 폴더 접미사>]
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
import train_reader_codeblank_69 as t69
import train_reader_lowsided_55 as t55
import verify_path_contract_32 as vpc
import candidate_paths_smoke as cps
from candidate_paths_smoke import CandidateBReader, set_deterministic

HERE = Path(__file__).resolve().parent
D69, D68 = t69.D69, t69.D68
D70 = HERE / "_diag" / "reader_codebn70_20261128"
STEPS, CKPTS, PREFIX, NEG_EVERY, NEG_WEIGHT, NEG_SEED, N_NEG = t69.STEPS, t69.CKPTS, t69.PREFIX, t69.NEG_EVERY, t69.NEG_WEIGHT, t69.NEG_SEED, t69.N_NEG
ARM, PREV, A68 = "cb70", "cb69", "r12"
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def sha_file(p):
    return d3.sha_file(p)


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


def bindings():
    b = dict(script_sha256=sha_file(Path(__file__)), train_reader_codeblank_69=sha_file(HERE / "train_reader_codeblank_69.py"),
             train_reader_ratio_68=sha_file(HERE / "train_reader_ratio_68.py"), train_reader_lowsided_55=sha_file(HERE / "train_reader_lowsided_55.py"),
             compare_scale_2k=sha_file(HERE / "compare_scale_2k.py"), certify_glyph_masks=sha_file(HERE / "certify_glyph_masks.py"),
             candidate_paths_smoke=sha_file(HERE / "candidate_paths_smoke.py"), verify_path_contract_32=sha_file(HERE / "verify_path_contract_32.py"),
             mine_code_neg_69=sha_file(HERE / "mine_code_neg_69.py"), reader_ratio68_json=sha_file(D68 / "train" / "reader_ratio68.json"),
             reader68_json=sha_file(D68 / "eval" / "reader68.json"), code_seal69_json=sha_file(D69 / "seal" / "code_seal69.json"),
             code_crops69_npz=sha_file(D69 / "seal" / "code_crops69.npz"), prereg69_json=sha_file(D69 / "prereg69.json"),
             train69_json=sha_file(D69 / "train" / "train69.json"), control69_pos_sha=sha_file(D69 / "control" / "pos_sha_control.json"),
             train69_neg_log=sha_file(D69 / "train" / "neg_log_train.json"))
    return b


# ── 70차 음성 step ─────────────────────────────────────────────────────────
def neg_forward_bn_eval(rdr, crop_t):
    """음성 1 개별 forward — BatchNorm 모듈만 eval 모드로 바꿔 저장된 running_mean/variance 로 정규화한다(카드 AC#2).
    나머지 모듈·모델 전체는 train 모드 그대로, 기울기는 그대로 흐른다(no_grad·inference_mode 아님). eval 모드 BN 은 버퍼를 건드리지
    않는다 — 버퍼 사후 복원 없음. 모드는 바로 복원한다."""
    bns = t69.bn_modules(rdr)
    for b in bns:
        b.eval()
    try:
        return vpc.ctc_batch(rdr(crop_t), [""])
    finally:
        for b in bns:
            b.train()


def grads_of(m):
    return {n: p.grad.detach().clone() for n, p in m.named_parameters()}


def bn_eval_fixture(rdr_init, crop, x_pos, values, dev):
    """AC#2 스모크 fixture — ① 각 BN 입출력이 저장 통계식 (x−μ)/√(σ²+ε)·γ+β 와 같은가 ② 음성 forward 출력이 모델 전체 eval 출력과 비트 동치인가
    ③ 음성 호출 전후·backward 뒤 BN 3종 버퍼 비트동치 ④ 기울기 유한·0 아님·가중치 0 투명·모드 복원."""
    crop_t = torch.from_numpy(crop).to(dev).unsqueeze(0).unsqueeze(1)

    def fresh():
        m = CandidateBReader().to(dev)
        m.load_state_dict(rdr_init)
        return m.train()

    # ①·② 저장 통계 기준·전체 eval 기준 (양성 forward 뒤 — 학습 루프의 음성 직전 조건)
    m = fresh()
    with torch.no_grad():
        vpc.ctc_batch(m(x_pos), values)
    bns = t69.bn_modules(m)
    io, hooks = {}, []

    def mk(i):
        def hook(mod, inp, out):
            io[i] = (inp[0].detach().clone(), out.detach().clone())
        return hook
    for i, b in enumerate(bns):
        hooks.append(b.register_forward_hook(mk(i)))
    cap = {}
    hooks.append(m.register_forward_hook(lambda mod, inp, out: cap.__setitem__("y", out.detach().clone())))   # 모델 출력(로짓) — neg_forward 는 손실을 돌려준다
    with torch.no_grad():
        neg_forward_bn_eval(m, crop_t)
    for h in hooks:
        h.remove()
    y_neg = cap["y"]
    ref_bad, ref_max = [], 0.0
    for i, b in enumerate(bns):
        x, y = io[i]
        rm, rv, w, bias = b.running_mean.detach(), b.running_var.detach(), b.weight.detach(), b.bias.detach()
        y_ref = (x - rm[None, :, None, None]) / torch.sqrt(rv[None, :, None, None] + b.eps) * w[None, :, None, None] + bias[None, :, None, None]
        dmax = float((y - y_ref).abs().max())
        ref_max = max(ref_max, dmax)
        if not torch.allclose(y, y_ref, rtol=1e-5, atol=1e-6):
            ref_bad.append(dict(layer=i, max_abs_diff=dmax))
    modes_restored = bool(m.training and all(b.training for b in bns))
    with torch.no_grad():
        m.eval()
        y_full = m(crop_t).detach()
        m.train()
    full_eval_equal = bool(torch.equal(y_full, y_neg))
    # ③·④ 학습 루프와 같은 순서: 양성 forward → (버퍼 스냅샷) → 음성 forward(BN eval) → 합쳐서 backward
    m = fresh()
    lp = vpc.ctc_batch(m(x_pos), values)
    snap = t69.bn_buffers(m)
    ln = neg_forward_bn_eval(m, crop_t)
    buf_after_fwd = t69.bn_equal(m, snap)
    loss_pos, loss_neg = float(lp), float(ln)
    (lp + NEG_WEIGHT * ln).backward()
    buf_after_bwd = t69.bn_equal(m, snap)
    g_w = grads_of(m)
    m = fresh()
    lp0 = vpc.ctc_batch(m(x_pos), values)
    lp0.backward()
    g_pos = grads_of(m)
    m = fresh()
    ln0 = neg_forward_bn_eval(m, crop_t)
    ln0.backward()
    g_neg = grads_of(m)
    m = fresh()
    lp2 = vpc.ctc_batch(m(x_pos), values)
    ln2 = neg_forward_bn_eval(m, crop_t)
    (lp2 + 0.0 * ln2).backward()
    g_w0 = grads_of(m)
    enc = {n: g for n, g in g_neg.items() if n.startswith("enc")}
    out = dict(
        n_bn=len(bns), bn_ref_max_abs_diff=ref_max, bn_ref_bad=ref_bad, full_eval_output_equal=full_eval_equal, modes_restored=modes_restored,
        pos_loss=loss_pos, neg_loss=loss_neg, all_finite=bool(math.isfinite(loss_pos) and math.isfinite(loss_neg)),
        buffers_equal_after_neg_forward=bool(buf_after_fwd), buffers_equal_after_backward=bool(buf_after_bwd),
        w0_grads_equal_pos=all(torch.equal(g_pos[k], g_w0[k]) for k in g_pos),
        w_grads_differ_from_pos=any(not torch.equal(g_pos[k], g_w[k]) for k in g_pos),
        neg_encoder_grad_nonzero=any(bool((v != 0).any()) for v in enc.values()),
        neg_grads_finite=all(bool(torch.isfinite(v).all()) for v in g_neg.values()),
        neg_grad_abs_max=float(max(v.abs().max() for v in g_neg.values())),
        bn_grad_abs_max=float(max(v.abs().max() for k, v in g_neg.items() if ".1.weight" in k or ".1.bias" in k)),
    )
    ok = (not ref_bad and full_eval_equal and modes_restored and out["all_finite"] and out["buffers_equal_after_neg_forward"]
          and out["buffers_equal_after_backward"] and out["w0_grads_equal_pos"] and out["w_grads_differ_from_pos"]
          and out["neg_encoder_grad_nonzero"] and out["neg_grads_finite"] and out["bn_grad_abs_max"] > 0)
    return out, bool(ok)


def load_seal70():
    """69차 봉인 재검증(AC#1) — 69차 자의 검사(관문 통과·배열 내용 SHA·인덱스 순서)에 더해 prereg69·train69 가 묶은 해시와 같은지 본다. 신규 렌더·채굴 없음."""
    sj, crops, seal_b = t69.load_seal(D69 / "seal")
    pre69, tr69 = J(D69 / "prereg69.json"), J(D69 / "train" / "train69.json")
    assert seal_b["seal_json"] == pre69["seal"]["seal_json"] == tr69["seal"]["seal_json"], "봉인 JSON 해시가 69차 기록과 다르다"
    assert seal_b["crops_npz"] == pre69["seal"]["crops_npz"] == tr69["seal"]["crops_npz"], "봉인 크롭 해시가 69차 기록과 다르다"
    assert sj["counts"]["distinct"] == 457 and all(v == 0 for v in sj["collisions"].values()) and sj["rule"]["protected_excluded"]
    return sj, crops, dict(seal_b, reused_from="reader_codeblank69_20261127/seal (재검증만, 신규 렌더·채굴 없음)")


def neg_plan(order, n):
    """69차 음성 계획 동치(AC#2) — prereg69.neg_sequence·train69 neg_log_train.json 과 슬롯 수·step·봉인 인덱스가 같은가."""
    pre69, nl69 = J(D69 / "prereg69.json"), J(D69 / "train" / "neg_log_train.json")["neg_log"]
    seq = [dict(neg_j=j, step=NEG_EVERY * (j + 1), seal=order[j % n]) for j in range(N_NEG)]
    ok = bool([q["seal"] for q in pre69["neg_sequence"]] == [q["seal"] for q in seq] and [q["step"] for q in pre69["neg_sequence"]] == [q["step"] for q in seq]
              and len(nl69) == N_NEG and [q["seal"] for q in nl69] == [q["seal"] for q in seq] and [q["step"] for q in nl69] == [q["step"] for q in seq]
              and pre69["constants"] == dict(steps=STEPS, neg_every=NEG_EVERY, n_neg=N_NEG, neg_weight=NEG_WEIGHT, neg_seed=NEG_SEED, prefix=PREFIX, lr=cs.LR,
                                              batch=cs.BATCH, seed=cs.SEED, jit_slots=cs.JIT_SLOTS, ckpts=list(CKPTS)))
    return seq, ok


def run_loop(ctx, bg_of, dev, w, order, crops, record_sha=True, at_ckpt=None):
    """양성 루프는 69차(train_reader_codeblank_69.run_loop)와 같은 코드·같은 순서다 — 음성 step 만 neg_forward_bn_eval 로 바뀐다.
    w=None: 음성 기계 없는 평범 경기. 숫자: 매 NEG_EVERY update 마다 음성 1 개(별도 forward, 같은 optimizer step)."""
    pool, pool_e, plan, assign = ctx["pool"], ctx["pool_e"], ctx["plan"], ctx["assign"]
    fb, fr = t55.field_arrays()
    assert np.allclose(fr, fb[::-1]) and abs(fb[0] - t55.LEFT_C) < 1e-12 and abs(fb[-1] - t55.RIGHT_C) < 1e-12
    rdr = CandidateBReader().to(dev)
    rdr.load_state_dict(ctx["rdr_init"])
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    rngA = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    stats, losses, pos_sha, neg_log, ck, replaced = Counter(), [], [], [], {}, []
    t_neg, t_pos = 0.0, 0.0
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
            snap = t69.bn_buffers(rdr)                  # 양성 forward 뒤·음성 forward 직전의 BN buffer
            loss_n = neg_forward_bn_eval(rdr, torch.from_numpy(crops[si]).to(dev).unsqueeze(0).unsqueeze(1))
            loss = loss + w * loss_n
            opt.zero_grad()
            loss.backward()
            assert t69.bn_equal(rdr, snap), "음성(BN eval) forward 가 BN 3종 버퍼를 바꿨다"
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


def fixtures(ctx, crops, order, dev, out):
    x_pos = torch.from_numpy(np.stack([ctx["pool"].crops[i] for i in ctx["plan"][0]])).to(dev).unsqueeze(1)
    fx_blank, ok1 = t69.blank_ctc_fixture(dev)
    fx_model, ok2 = bn_eval_fixture(ctx["rdr_init"], crops[order[0]], x_pos, ctx["pool"].values(ctx["plan"][0]), dev)
    write_json(out / "fixtures.json", dict(blank_ctc=fx_blank, model_bn_eval=fx_model, passed=bool(ok1 and ok2)))
    print("fixtures", json.dumps(dict(blank_ctc=ok1, model_bn_eval=ok2, detail={k: fx_model[k] for k in ("bn_ref_max_abs_diff", "full_eval_output_equal",
                                                                                                           "buffers_equal_after_backward", "neg_grad_abs_max", "bn_grad_abs_max")})), flush=True)
    return dict(blank_ctc_ok=bool(ok1), model_fixture_ok=bool(ok2))


def vs68(step, rdr):
    return t69.cmp_state(rdr.state_dict(), torch.load(D68 / "train" / "ckpt" / f"RDR_r12_{step}.pt", map_location=rdr.enc[0][0].weight.device)["state"])


def mode_control(args, dev, shared=None, t_start=None):
    """가중치 0 제어 — 음성 forward(BN eval)를 실제로 1,000회 돌리고 loss 에 0 을 곱한 5,000 update(w0) 와 평범 경기(plain). 68차 체크포인트·69차 양성 SHA·69차 음성 계획과 대조."""
    t0 = t_start or T0
    out = args.out / f"control{args.tag}"
    if (out / "control70.json").exists():
        raise SystemExit(f"{out} 에 control70.json 이 이미 있다 — 덮어쓰지 않는다(tag 로 새 이름).")
    out.mkdir(parents=True, exist_ok=False)
    ctx, bg_of, sp_cache, stroke_scenes = t69.stage_gate(dev, out, shared, STEPS)
    sj, crops, seal_b = load_seal70()
    order = t69.neg_order(len(crops))
    seq, plan_ok = neg_plan(order, len(crops))
    fx = fixtures(ctx, crops, order, dev, out)
    if not (fx["blank_ctc_ok"] and fx["model_fixture_ok"]):
        raise SystemExit("fixture 미통과 — 제어를 시작하지 않는다 (fixtures.json)")
    t1 = time.perf_counter()
    plain = run_loop(ctx, bg_of, dev, None, order, crops, at_ckpt=vs68)
    t2 = time.perf_counter()
    print("plain done", round(t2 - t1, 1), "s | ckpt identity", {s: plain["ck"][s]["all_equal"] for s in CKPTS}, flush=True)
    w0 = run_loop(ctx, bg_of, dev, 0.0, order, crops, at_ckpt=vs68)
    t3 = time.perf_counter()
    tr68, ev69 = ctx["tr68"], J(D69 / "eval" / "reader69.json")
    ps69 = J(D69 / "control" / "pos_sha_control.json")["pos_sha"]
    wm68, exp68 = tr68["training"]["loss_window_means"], tr68["training"]["exposures"]
    res = dict(
        scope="70차 가중치 0 제어 — 음성 forward(BN eval) 1,000회를 실제로 돌리고 loss 에 0 을 곱한 5,000 update(w0) 와 평범 경기(plain)",
        smoke=False, device=dev, seal=seal_b, n_sealed=len(crops), neg_steps=len(w0["neg_log"]), fixtures=fx,
        checkpoints={str(s): dict(plain_vs_68=plain["ck"][s]["all_equal"], w0_vs_68=w0["ck"][s]["all_equal"],
                                  w0_vs_plain=(w0["ck"][s]["mine_sha"] == plain["ck"][s]["mine_sha"]),
                                  w0_max_abs_diff_vs_68=w0["ck"][s]["max_abs_diff"], plain_max_abs_diff_vs_68=plain["ck"][s]["max_abs_diff"],
                                  w0_sha=w0["ck"][s]["mine_sha"], r12_68_sha=w0["ck"][s]["ref_sha"], w0_diff_keys=w0["ck"][s]["diff_keys"]) for s in CKPTS},
        prefix=dict(step=PREFIX, w0_all_equal=w0["ck"][PREFIX]["all_equal"], plain_all_equal=plain["ck"][PREFIX]["all_equal"],
                    n_tensors=w0["ck"][PREFIX]["n_total"], diff_keys=w0["ck"][PREFIX]["diff_keys"]),
        pos_sha=dict(n=len(w0["pos_sha"]), w0_eq_plain=(w0["pos_sha"] == plain["pos_sha"]), plain_eq_69_control=(plain["pos_sha"] == ps69),
                     w0_eq_69_control=(w0["pos_sha"] == ps69), n_mismatch_vs_69=sum(a != b for a, b in zip(w0["pos_sha"], ps69))),
        neg_plan=dict(neg_sequence_equal_69=plan_ok, head=seq[:3], tail=seq[-2:]),
        window_means=dict(w0_eq_68=(cs.window_means(w0["losses"]) == wm68), plain_eq_68=(cs.window_means(plain["losses"]) == wm68)),
        exposures=dict(w0_eq_68=(w0["stats"] == exp68), plain_eq_68=(plain["stats"] == exp68), w0=w0["stats"], r12_68=exp68, replaced_w0=len(w0["replaced"])),
        neg_log=dict(n=len(w0["neg_log"]), first=w0["neg_log"][0], last=w0["neg_log"][-1]),
        seconds=dict(plain=round(t2 - t1, 1), w0=round(t3 - t2, 1), total_including_setup=round(time.perf_counter() - t0, 1)),
        hash_bindings=bindings(), environment=ctx["gate"]["environment"],
    )
    gate2 = dict(
        fixtures_ok=bool(fx["blank_ctc_ok"] and fx["model_fixture_ok"]),
        prefix_w0_tensor_identity_vs_68=res["prefix"]["w0_all_equal"],
        w0_eq_plain_all_ckpts=all(v["w0_vs_plain"] for v in res["checkpoints"].values()),
        pos_sha_equal_plain=res["pos_sha"]["w0_eq_plain"],
        pos_sha_equal_69_control=bool(res["pos_sha"]["plain_eq_69_control"] and res["pos_sha"]["w0_eq_69_control"]),
        neg_plan_equal_69=plan_ok,
        exposures_eq_68=bool(res["exposures"]["w0_eq_68"] and res["exposures"]["plain_eq_68"]),
        n_neg_ok=(len(w0["neg_log"]) == N_NEG),
    )
    gate2["reported_only"] = dict(plain_prefix_tensor_identity_vs_68=res["prefix"]["plain_all_equal"],
                                  w0_all_ckpt_identity_vs_68=all(v["w0_vs_68"] for v in res["checkpoints"].values()),
                                  plain_all_ckpt_identity_vs_68=all(v["plain_vs_68"] for v in res["checkpoints"].values()),
                                  window_means_w0_eq_68=res["window_means"]["w0_eq_68"])
    required = ("fixtures_ok", "prefix_w0_tensor_identity_vs_68", "w0_eq_plain_all_ckpts", "pos_sha_equal_plain", "pos_sha_equal_69_control", "neg_plan_equal_69", "exposures_eq_68", "n_neg_ok")
    gate2["required"] = list(required)
    gate2["passed"] = bool(all(gate2[k] is True for k in required))
    res["gate"] = gate2
    write_json(out / "pos_sha_control70.json", dict(pos_sha=w0["pos_sha"], n=len(w0["pos_sha"])))
    write_json(out / "control70.json", res)
    print(json.dumps(dict(mode="control", gate2={k: v for k, v in gate2.items() if k != "reported_only"}, reported=gate2["reported_only"],
                          ckpt={s: (plain["ck"][s]["all_equal"], w0["ck"][s]["all_equal"]) for s in CKPTS}, seconds=res["seconds"],
                          sha=sha_file(out / "control70.json")[:16]), ensure_ascii=False), flush=True)
    if not gate2["passed"]:
        raise SystemExit("가중치 0 제어 관문 미통과 — prereg 를 쓰지 않고 학습하지 않는다 (control70.json)")
    dt, dp, va, ng = (ev69["by_corpus"]["datumo"]["positive"][A68], ev69["by_corpus"]["dc238"]["positive"][A68], ev69["val280"][A68], ev69["negatives"][A68])
    dtp, dpp, vap, ngp = (ev69["by_corpus"]["datumo"]["positive"][PREV], ev69["by_corpus"]["dc238"]["positive"][PREV], ev69["val280"][PREV], ev69["negatives"][PREV])
    prereg = dict(
        scope="70차 학습 전·평가 전 고정 사항 — 가중치 0 제어 통과 뒤 봉인",
        seal=seal_b, seal_counts=sj["counts"],
        constants=dict(steps=STEPS, neg_every=NEG_EVERY, n_neg=N_NEG, neg_weight=NEG_WEIGHT, neg_seed=NEG_SEED, prefix=PREFIX, lr=cs.LR, batch=cs.BATCH,
                       seed=cs.SEED, jit_slots=cs.JIT_SLOTS, ckpts=list(CKPTS), neg_bn="eval(저장 running_mean/var 정규화)·affine·인코더 기울기 허용·모드 즉시 복원"),
        neg_sequence=seq,
        control=dict(dir=out.name, passed=True, prefix=w0["ck"][PREFIX]["all_equal"], all_ckpt={s: w0["ck"][s]["all_equal"] for s in CKPTS},
                     final_state_sha_68=w0["ck"][STEPS]["ref_sha"], control70_json_sha256=sha_file(out / "control70.json"),
                     pos_sha_file_sha256=sha_file(out / "pos_sha_control70.json"), gate=gate2),
        arms=dict(A_r12=dict(path=str(D68 / "train" / "ckpt" / "RDR_r12_5000.pt"), sha256=sha_file(D68 / "train" / "ckpt" / "RDR_r12_5000.pt")),
                  prev_cb69=dict(path=str(D69 / "train" / "ckpt" / "RDR_cb69_5000.pt"), sha256=sha_file(D69 / "train" / "ckpt" / "RDR_cb69_5000.pt"))),
        evaluation=dict(
            rule="AC#3: 판정 조건은 69차의 68차 대비 7조건 그대로(전부 참이어야 통과 — 목표 미달 시 조건을 완화하지 않는다): "
                 "c1 보호 code 오확정 감소(음성 code 확정 B<A) · c2 전체 보호 음성 오확정 비증가(음성 확정 합 B≤A) · c3 Datumo 정답 비열화(B≥A) · "
                 "c4 Datumo 오확정 비증가(B≤A) · c5 DC238 양성 정답 비열화(B≥A) · c6 DC238 양성 오확정 비증가(B≤A) · c7 보호 합성 val280 정답 비열화(B≥A). "
                 "A=68차 r12. 오확정이 한 건 줄어도 빈 판독 증가나 코드 판독 감소가 없으면 빈 CTC 거절 일반화 근거로 쓰지 않는다.",
            baselines_68_r12=dict(datumo_correct=dt["correct"], datumo_wrong=dt["wrong"], dc238_positive_correct=dp["correct"], dc238_positive_wrong=dp["wrong"],
                                  val280_correct=va["correct"], neg_code_confirmed=ng["code"]["confirmed"], neg_total_confirmed=sum(v["confirmed"] for v in ng.values())),
            prev_69_cb69=dict(datumo_correct=dtp["correct"], datumo_wrong=dtp["wrong"], dc238_positive_correct=dpp["correct"], dc238_positive_wrong=dpp["wrong"],
                              val280_correct=vap["correct"], neg_code_confirmed=ngp["code"]["confirmed"], neg_total_confirmed=sum(v["confirmed"] for v in ngp.values())),
            data="실촬 2,745: 69차 저장 행 rows_real69.jsonl + 복원 경로(65차 C 행 reader_input_sha256 대조) · val280·음성 288: 69차 보호 캐시"
                 "(protected_cache69.json 상자·crop_sha, protected_crops69.npz 크롭) 재사용 — 검출기 재추론 0",
            protected_code96="관문 통과 분모·빈 판독·비어 있지 않은 코드 정독·확신도 하락·값 관문 거절을 각각 기록 — 음성 학습 457장의 BN eval/train 진단과 구분",
            panels="자동 선정 최대 6장(해시 순서) — GLM 은 열지 않는다",
        ),
        hash_bindings=bindings(), environment=ctx["gate"]["environment"], created=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    write_json(args.out / "prereg70.json", prereg)
    print("prereg", args.out / "prereg70.json", sha_file(args.out / "prereg70.json")[:16], flush=True)


def mode_smoke(args, dev, shared=None, t_start=None):
    """5 update 스모크(음성 1회) — 평범 경기 대 양성 입력 SHA·4 update 뒤 동치·5 update 뒤 차이·가중치 0 동치·BN 버퍼 동치."""
    t0 = t_start or T0
    out = args.out / f"smoke{args.tag}"
    if (out / "smoke70.json").exists():
        raise SystemExit(f"{out} 에 smoke70.json 이 이미 있다 — 덮어쓰지 않는다(tag 로 새 이름).")
    out.mkdir(parents=True, exist_ok=False)
    c5, b5, s5, st5 = t69.stage_gate(dev, out, shared, STEPS if (shared is not None and STEPS in shared) else 5)
    ctx = dict(c5, plan=c5["plan"][:5])
    bg_of = b5
    sj, crops, seal_b = load_seal70()
    order = t69.neg_order(len(crops))
    seq, plan_ok = neg_plan(order, len(crops))
    fx = fixtures(ctx, crops, order, dev, out)
    plain, w05, w0 = run_loop(ctx, bg_of, dev, None, order, crops), run_loop(ctx, bg_of, dev, NEG_WEIGHT, order, crops), run_loop(ctx, bg_of, dev, 0.0, order, crops)
    ctx4 = dict(ctx, plan=ctx["plan"][:4])
    plain4, w054 = run_loop(ctx4, bg_of, dev, None, order, crops), run_loop(ctx4, bg_of, dev, NEG_WEIGHT, order, crops)
    st = lambda r: r["rdr"].state_dict()
    buf = lambda r: [t for b in t69.bn_modules(r["rdr"]) for t in (b.running_mean, b.running_var, b.num_batches_tracked)]
    same = lambda a, b: bool(set(a) == set(b) and all(torch.equal(a[k].detach().cpu(), b[k].detach().cpu()) for k in a))
    nl = w05["neg_log"]
    checks = dict(
        one_neg_at_step5=bool(len(nl) == 1 and nl[0]["step"] == 5 and nl[0]["seal"] == order[0]),
        pos_sha_equal=bool(plain["pos_sha"] == w05["pos_sha"] == w0["pos_sha"] and plain4["pos_sha"] == plain["pos_sha"][:4] == w054["pos_sha"]),
        params_equal_after_4=same(st(w054), st(plain4)),
        params_differ_after_5=not same(st(w05), st(plain)),
        w0_params_equal_after_5=same(st(w0), st(plain)),
        bn_buffers_equal_after_5=bool(all(torch.equal(a.detach().cpu(), b.detach().cpu()) for a, b in zip(buf(w05), buf(plain)))),
        w0_bn_equal_after_5=bool(all(torch.equal(a.detach().cpu(), b.detach().cpu()) for a, b in zip(buf(w0), buf(plain)))),
        losses_finite=bool(all(math.isfinite(v) for v in w05["losses"]) and all(math.isfinite(q["neg_loss"]) for q in nl)),
        neg_loss_positive=bool(nl and nl[0]["neg_loss"] > 0),
        neg_plan_equal_69=plan_ok,
        fixtures_ok=bool(fx["blank_ctc_ok"] and fx["model_fixture_ok"]),
    )
    checks["passed"] = bool(all(checks.values()))
    w05_enc = {k: float((st(w05)[k].double() - st(plain)[k].double()).abs().max()) for k in st(w05) if k.startswith("enc")}
    res = dict(scope="70차 5 update 스모크 — 음성 1회(BN eval 빈 CTC ×0.05)·가중치 0 동치·BN 버퍼", smoke=True, device=dev, seal=seal_b, fixtures=fx,
               neg_log=nl, checks=checks, max_abs_param_diff_after_5=float(max((st(w05)[k].double() - st(plain)[k].double()).abs().max() for k in st(w05))),
               enc_max_abs_diff_after_5=max(w05_enc.values()), losses=dict(plain=plain["losses"], w05=w05["losses"]),
               hash_bindings=bindings(), seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "smoke70.json", res)
    print(json.dumps(dict(mode="smoke", checks=checks, max_abs_param_diff_after_5=res["max_abs_param_diff_after_5"], neg_log=nl,
                          seconds=res["seconds"], sha=sha_file(out / "smoke70.json")[:16]), ensure_ascii=False), flush=True)
    if not checks["passed"]:
        raise SystemExit("스모크 미통과 (smoke70.json)")


def mode_train(args, dev, shared=None, t_start=None):
    """본학습 B(cb70) — 68차 r12 와 같은 양성 흐름 5,000 update + 매 5 update 봉인 코드 크롭 1 개(BN eval 빈 CTC ×0.05, 같은 optimizer step)."""
    t0 = t_start or T0
    out = args.out / f"train{args.tag}"
    if out.exists():
        raise SystemExit(f"{out} 이(가) 이미 있다 — 덮어쓰지 않는다(tag 로 새 이름).")
    (out / "ckpt").mkdir(parents=True, exist_ok=False)
    pre = J(args.out / "prereg70.json")
    assert pre["control"]["passed"] is True, "가중치 0 제어가 통과하지 않았다 — 학습할 수 없다"
    ctx, bg_of, sp_cache, stroke_scenes = t69.stage_gate(dev, out, shared, STEPS)
    sj, crops, seal_b = load_seal70()
    assert all(seal_b[k] == pre["seal"][k] for k in ("seal_json", "crops_npz", "n")), "봉인이 prereg 와 다르다"
    assert pre["constants"] == dict(steps=STEPS, neg_every=NEG_EVERY, n_neg=N_NEG, neg_weight=NEG_WEIGHT, neg_seed=NEG_SEED, prefix=PREFIX, lr=cs.LR, batch=cs.BATCH,
                                    seed=cs.SEED, jit_slots=cs.JIT_SLOTS, ckpts=list(CKPTS), neg_bn=pre["constants"]["neg_bn"]), "상수가 prereg 와 다르다"
    order = t69.neg_order(len(crops))
    seq, plan_ok = neg_plan(order, len(crops))
    assert plan_ok and [q["seal"] for q in pre["neg_sequence"]] == [q["seal"] for q in seq], "음성 순서가 prereg·69차 계획과 다르다"
    fx = fixtures(ctx, crops, order, dev, out)
    if not (fx["blank_ctc_ok"] and fx["model_fixture_ok"]):
        raise SystemExit("fixture 미통과 — 학습을 시작하지 않는다 (fixtures.json)")
    shas = {}

    def save(step, rdr):
        shas[step] = cs.save_ckpt(out / "ckpt" / f"RDR_cb70_{step}.pt", rdr, dict(arm="reader_cb70", step=step, neg_weight=NEG_WEIGHT, neg_every=NEG_EVERY, neg_bn="eval"))
        return dict(sha256=shas[step])

    t1 = time.perf_counter()
    res = run_loop(ctx, bg_of, dev, NEG_WEIGHT, order, crops, at_ckpt=save)
    secs = time.perf_counter() - t1
    pos_ctrl = J(args.out / pre["control"]["dir"] / "pos_sha_control70.json")["pos_sha"]
    tr68 = ctx["tr68"]
    neg_seq = res["neg_log"]
    readers = {}
    for key, path in ((A68, D68 / "train" / "ckpt" / "RDR_r12_5000.pt"), (PREV, D69 / "train" / "ckpt" / "RDR_cb69_5000.pt")):
        m = CandidateBReader().to(dev).eval()
        m.load_state_dict(torch.load(path, map_location=dev)["state"])
        readers[key] = m
    readers[ARM] = res["rdr"]
    diag, rows = {}, {}
    for key, m in readers.items():
        d_, r_ = t69.sealed_diag(m, crops, sj, dev)
        diag[key], rows[key] = d_, r_
    write_json(out / "sealed_rows70.json", rows)
    nl_ = [q["neg_loss"] for q in neg_seq]
    n_pos_steps = STEPS - len(neg_seq)
    rec = dict(
        scope="70차 B(cb70) — 68차 r12 과 같은 양성 흐름 + 매 5 update 봉인 코드 크롭 1 개의 빈 CTC 타깃 loss ×0.05(같은 optimizer step)·음성 forward 동안 BN eval",
        smoke=False, device=dev, seal=seal_b, prereg_sha256=sha_file(args.out / "prereg70.json"), fixtures=fx,
        rule=dict(bn="음성 forward 동안 BatchNorm 모듈만 eval 모드(저장 running_mean/variance 정규화)·affine·인코더 기울기 허용·버퍼 불변(단언)·모드 즉시 복원 — momentum=0 train 모드·inference_mode·no_grad·사후 복원 아님",
                  loss="loss = 양성 평균 CTC(배치 8, 분모 그대로) + 0.05 × 음성 빈 CTC(표본 1) — backward 1 회·optimizer step 1 회",
                  order="random.Random(NEG_SEED) 셔플 · j 번째 음성(update 5·(j+1))은 order[j % n] — 69차 음성 계획과 동치"),
        training=dict(updates=len(res["losses"]), exposures=res["stats"], exposures_eq_68=(res["stats"] == tr68["training"]["exposures"]), replaced=len(res["replaced"]),
                      checkpoint_sha256={str(k): v for k, v in shas.items()}, loss_window_means=cs.window_means(res["losses"]),
                      loss_window_means_68=tr68["training"]["loss_window_means"], final_state_sha=t69.state_sha(res["rdr"].state_dict()),
                      final_state_sha_68_r12=pre["control"].get("final_state_sha_68")),
        positives=dict(pos_sha_n=len(res["pos_sha"]), pos_sha_eq_control=(res["pos_sha"] == pos_ctrl), n_mismatch=sum(a != b for a, b in zip(res["pos_sha"], pos_ctrl))),
        negatives=dict(n=len(neg_seq), distinct_crops_used=len({q["seal"] for q in neg_seq}), order=[q["seal"] for q in neg_seq],
                       loss=dict(first=nl_[0], last=nl_[-1], min=min(nl_), max=max(nl_), mean=round(float(np.mean(nl_)), 6),
                                 window_means_100=cs.window_means(nl_, 100), all_finite=bool(all(math.isfinite(v) for v in nl_)))),
        compute=dict(positive_sample_forwards=STEPS * cs.BATCH, negative_sample_forwards=len(neg_seq), neg_over_pos=round(len(neg_seq) / (STEPS * cs.BATCH), 4),
                     per_neg_step_extra_batch_share=round(1 / cs.BATCH, 4), neg_step_seconds=round(res["neg_step_seconds"], 2), pos_step_seconds=round(res["pos_step_seconds"], 2),
                     pos_step_mean_ms=round(1000 * res["pos_step_seconds"] / max(1, n_pos_steps), 3), neg_step_mean_ms=round(1000 * res["neg_step_seconds"] / max(1, len(neg_seq)), 3),
                     overhead_upper_bound_s=round(res["neg_step_seconds"] - res["pos_step_seconds"] / max(1, n_pos_steps) * len(neg_seq), 2),
                     note="같은 네트워크·같은 입력 크기(96×144)라 FLOPs 비는 표본 순전파 수 비와 같다 — 양성 40,000 대 음성 1,000(+2.5%), 음성 step 1,000 개에서는 배치 8 에 1 이 더해진다(+12.5%)"),
        sealed_diag=dict(A_r12=diag[A68], prev_cb69=diag[PREV], B_cb70=diag[ARM], note="봉인 코드 크롭 457개를 각 리더로 읽은 결과(추론 조건) — 훈련집합 진단, 선별에 쓰지 않았다"),
        gate=None, seconds=round(secs, 1), hash_bindings=bindings(), environment=ctx["gate"]["environment"],
    )
    gate_t = dict(fixtures_ok=bool(fx["blank_ctc_ok"] and fx["model_fixture_ok"]), pos_sha_eq_control=rec["positives"]["pos_sha_eq_control"],
                  exposures_eq_68=rec["training"]["exposures_eq_68"], n_neg_ok=(len(neg_seq) == N_NEG), neg_loss_finite=rec["negatives"]["loss"]["all_finite"],
                  replaced_eq_68=(len(res["replaced"]) == tr68["replacement"]["n"]), neg_plan_equal_69=plan_ok)
    gate_t["passed"] = bool(all(gate_t.values()))
    rec["gate"] = gate_t
    rec["seconds_including_setup"] = round(time.perf_counter() - t0, 1)
    write_json(out / "pos_sha_train70.json", dict(pos_sha=res["pos_sha"], n=len(res["pos_sha"])))
    write_json(out / "neg_log_train70.json", dict(neg_log=neg_seq))
    write_json(out / "train70.json", rec)
    print(json.dumps(dict(mode="train", gate=gate_t, updates=rec["training"]["updates"], neg=rec["negatives"]["n"], neg_loss=rec["negatives"]["loss"],
                          wm=rec["training"]["loss_window_means"], sealed={k: (v["confirmed"], v["blank"], v["reads_code_label3"] if "reads_code_label3" in v else None) for k, v in diag.items()},
                          compute=rec["compute"], ckpt={k: v[:12] for k, v in shas.items()}, seconds=rec["seconds"], sha=sha_file(out / "train70.json")[:16]), ensure_ascii=False), flush=True)
    if not gate_t["passed"]:
        raise SystemExit("학습 뒤 관문 미통과 (train70.json)")


def mode_all(args, dev):
    """한 프로세스에서 제어 → 스모크 → 본학습(설정·관문은 1회). 각 단계는 자기 폴더에 기록을 남기고, 하나라도 통과 못 하면 거기서 멈춘다."""
    shared = {}
    mode_control(args, dev, shared=shared, t_start=T0)
    mode_smoke(args, dev, shared=shared, t_start=time.perf_counter())
    mode_train(args, dev, shared=shared, t_start=time.perf_counter())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("all", "control", "smoke", "train"), required=True)
    ap.add_argument("--out", type=Path, default=D70)
    ap.add_argument("--tag", default="", help="하위 폴더 접미사(재실행은 새 이름 — 기존 산출을 덮어쓰지 않는다)")
    args = ap.parse_args()
    args.out = args.out.resolve()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dsg.DEVICE = dev
    set_deterministic()
    {"all": mode_all, "control": mode_control, "smoke": mode_smoke, "train": mode_train}[args.mode](args, dev)


if __name__ == "__main__":
    main()
