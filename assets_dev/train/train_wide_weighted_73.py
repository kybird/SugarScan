"""73차 학습 — 넓은 LCD 리더의 세로 집계를 혈당 획 위치 가중치로 바꾼 한 팔(가중 팔 W) 학습 (AC#1·AC#2, 2026-11-28).
카드 "넓은 LCD 판독에서 혈당 획 위치로 특징을 모은다".

대조는 72차 B20K 저장 행(획 보조 가중치 0.10, CTC 앞 세로 균등 평균). 72차 입력 NPZ·마스크·split·학습 plan·초기화·시드·배치 8·20K update·
optimizer·LR·CTC·보조 손실 가중치 0.10 을 고정하고 새 팔은 원래 초기화에서 학습한다(72차 체크포인트에 추가 업데이트하지 않는다).

가중 팔(WeightedReader): 세로 높이 H(=20)의 특징 f(B,256,H,W) 에 대해 보조 획 logit 을 detach 해 float32 로 각 x열의 높이 방향 softmax 를 구하고
  w = 0.25/H + 0.75×softmax(logit.detach(), 높이),  세로 sum(w×f).  CTC 는 f 로 정상 역전파하고 보조 헤드는 기존 획 BCE 로만 학습한다.
  0.25/0.75 는 조정하지 않는다. 마스크 이진화·픽셀/열 제거는 없다. 학습·평가 같은 forward.
  72차 B 의 forward_aux 와 같은 구조다 — 특징 f 를 한 번 계산해 CTC 와 보조 헤드가 같이 쓴다(BN running 통계는 매 step 한 번 갱신 — fixtures 에서
  72차 B 와 같은지 확인). 세로 집계만 바꾸고 나머지는 고정한다. 추론 forward 는 forward_weighted[0] 그대로다(학습·평가 같은 forward).

균등 집계 제어: 72차 B 와 같은 모델·forward 로 5K update(72차 ckpt 는 5K·10K·20K — 기존 비교 가능한 prefix 는 5K) 를 돌려 72차 RDR_B_5000.pt
  와 텐서 동치를 본다. 판정 규칙은 학습 전에 prereg73.json 에 묶는다(아래 main 의 CONTROL_RULE).
해시 봉인: 가중 팔의 20K 입력·CTC target 누적 해시 = 72차 B 기록, 5K 누적 = 제어 5K 기록, 헤드 타깃(마스크) 누적 해시도 제어와 같음.

스모크(학습 전): CPU 자가검사(--cpu) 뒤 GPU — 초기 텐서 = 72차 초기화 · 모드별 logits detach · 가중치 열 합 1 · 균일 logit 에서 평균과 수치 동치 ·
합성 fixture(위·아래 주변 신호보다 대상 획에 높은 가중치) · tensor shape · 유한 gradient · 추론 forward = 학습 forward(eval 모드) ·
BN 갱신 횟수 = 72차 B · VRAM · 건조 실행(제어·가중 팔의 입력·타깃·마스크 해시 같음).

사용(assets_dev/train, melotts): python -B -u train_wide_weighted_73.py [--smoke] [--cpu] [--out <폴더>]
출력 _diag/wide_lcd_weighted73_20261128/ — prereg73.json·train_control.json·ckpt_control/RDR_B_5000.pt·train_W.json·ckpt/RDR_W_{5000,10000,20000}.pt·train73.json
"""
import argparse
import hashlib
import json
import platform
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_wide_glyph_72 as t72
from train_wide_glyph_72 import D72, aux_loss, clone_state, sha_bytes, sha_file, state_sha, window_means, write_json
import compare_ab_real_path as car
import compare_scale_2k as cs
import verify_path_contract_32 as vpc
import wide_lcd_pool_72 as wp
from candidate_paths_smoke import CandidateBSelector, set_deterministic

HERE = Path(__file__).resolve().parent
D73 = HERE / "_diag" / "wide_lcd_weighted73_20261128"
UNIFORM, SHARP = 0.25, 0.75                      # 카드 고정값 — 조정하지 않는다
AUX_W = 0.10                                     # 72차 B 와 같다
STEPS, CTRL_STEPS, CKPTS = 20000, 5000, [5000, 10000, 20000]
IDENT_TOL = 1e-4                                 # 제어 재실행이 서로 다를 때(비결정) 72차 대비 최대 절대 차이 허용선
PREFIXED = {"glucose_batch2/2503": "204", "glucose_batch1/1050": "119", "glucose_batch1/1066": "158", "glucose_batch1/1064": "114"}
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def pool_weights(logit, uniform=UNIFORM, sharp=SHARP):
    """세로 집계 가중치 (B,1,H,W) — logit 을 detach 해 float32 로 각 x열의 높이 방향 softmax. 열 합 = uniform + sharp = 1."""
    return uniform / logit.shape[2] + sharp * torch.softmax(logit.detach().float(), dim=2)


class WeightedReader(t72.WideReader):
    """72차 WideReader 와 같은 층·가중치 이름·생성 순서(같은 시드 → 같은 초기 텐서). 세로 집계만 다르다.
    72차 B 의 forward_aux 와 같은 구조다 — 특징 f 를 한 번 계산하고 CTC 와 보조 헤드가 같은 f 를 쓴다(BN running 통계는 매 step 한 번 갱신)."""

    def forward_weighted(self, x):
        f = self.features(x)                                  # (B,256,H,W) — CTC 는 여기로 역전파
        logit = self.aux(f)                                   # (B,1,H,W)
        w = pool_weights(logit)
        return self.seq((w * f).sum(dim=2, keepdim=True)).squeeze(2), logit.squeeze(1), w.squeeze(1)

    def forward(self, x):                                     # 추론 경로 — eval 모드에서 forward_weighted[0] 과 비트 동치(fixtures)
        return self.forward_weighted(x)[0]


def make_weighted(dev):
    """72차 초기화와 같은 RNG 소비 순서 — 시드 → 선택자 생성(소비) → 리더 생성."""
    torch.manual_seed(cs.SEED)
    _sel = CandidateBSelector()
    rdr = WeightedReader().to(dev)
    return rdr, state_sha(rdr)


def tensor_cmp(a_path, b_path, dev):
    """두 체크포인트의 state 를 텐서마다 비교 — 비트 동치 여부·최대 절대 차이·최대 상대 차이."""
    sa, sb = torch.load(a_path, map_location=dev)["state"], torch.load(b_path, map_location=dev)["state"]
    assert list(sa) == list(sb), "state 키 순서가 다르다"
    rows = {}
    for k in sa:
        d = (sa[k].double() - sb[k].double()).abs()
        rows[k] = dict(equal=bool(torch.equal(sa[k], sb[k])), max_abs=float(d.max()), scale=float(sa[k].double().abs().max()))
    return dict(n=len(sa), n_equal=sum(r["equal"] for r in rows.values()), max_abs=max(r["max_abs"] for r in rows.values()),
                max_rel=max(r["max_abs"] / max(r["scale"], 1e-12) for r in rows.values()),
                by_group={g: dict(n_equal=sum(r["equal"] for k, r in rows.items() if k.startswith(g)), n=sum(1 for k in rows if k.startswith(g)),
                                  max_abs=max(r["max_abs"] for k, r in rows.items() if k.startswith(g))) for g in ("enc", "proj", "seq", "aux")},
                rows=rows)


def fixtures(dev, S):
    """학습 전 스모크 — 카드 AC#2 항목. 전부 참이어야 학습한다."""
    x = torch.from_numpy(np.stack([S["crops"][S["pos"][i]] for i in S["plan"][0]])).to(dev).unsqueeze(1)
    t = torch.from_numpy(np.stack([S["heads"][S["pos"][i]] for i in S["plan"][0]])).to(dev).float()
    values = S["pool"].values(S["plan"][0])
    tr72 = J(D72 / "train72.json")
    m, init_sha = make_weighted(dev)
    torch.manual_seed(cs.SEED)
    _s = CandidateBSelector()
    ref = t72.WideReader().to(dev)
    fx = dict(init_sha=init_sha, init_sha_72B=tr72["arms"]["B"]["init_sha256"], n_params=sum(p.numel() for p in m.parameters()),
              init_eq_72B=bool(init_sha == tr72["arms"]["B"]["init_sha256"]),
              state_equal_WideReader=bool(all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), ref.state_dict().values()))))
    named = [n for n, p in m.named_parameters()]
    params = list(m.parameters())
    idx = dict(zip(named, range(len(named))))
    aux_i = [idx[n] for n in named if n.startswith("aux")]
    enc_i = [idx[n] for n in named if n.startswith(("enc", "proj"))]
    seq_i = [idx[n] for n in named if n.startswith("seq")]
    # ── 학습 모드 ──
    m.train()
    f = m.features(x)
    logit = m.aux(f)
    w = pool_weights(logit)
    pooled = (w * f).sum(dim=2, keepdim=True)
    seq = m.seq(pooled).squeeze(2)
    fx.update(feature_hw=[int(v) for v in f.shape[2:]],
              shapes=dict(x=list(x.shape), f=list(f.shape), logit=list(logit.shape), w=list(w.shape), pooled=list(pooled.shape), seq=list(seq.shape)))
    H = int(f.shape[2])
    fx["w_column_sum_max_err"] = float((w.sum(dim=2) - 1.0).abs().max())
    fx["w_min_max"] = [float(w.min()), float(w.max())]
    fx["weights_require_grad"] = bool(w.requires_grad)
    with torch.no_grad():
        f0 = m.features(x)
        mean0 = f0.mean(dim=2, keepdim=True)
        wu = pool_weights(torch.zeros_like(f0[:, :1]))                 # 균일 logit → softmax = 1/H → w = 1/H (float32, 카드 식 그대로)
        scale = float(mean0.abs().max())
        d32 = float(((wu * f0).sum(dim=2, keepdim=True) - mean0).abs().max())
        f64 = f0.double()                                              # 식 자체(0.25/H + 0.75/H = 1/H) 의 동치는 float64 로 — softmax 도 float64
        w64 = UNIFORM / f64.shape[2] + SHARP * torch.softmax(torch.zeros_like(f64[:, :1]), dim=2)
        d64 = float(((w64 * f64).sum(dim=2, keepdim=True) - f64.mean(dim=2, keepdim=True)).abs().max())
    fx.update(uniform_equals_mean_max_abs_f32=d32, uniform_equals_mean_scale=scale, uniform_equals_mean_rel_f32=d32 / max(scale, 1e-12),
              uniform_equals_mean_rel_f64=d64 / max(scale, 1e-12))
    # 합성 fixture — 위(2~5)·대상(8~12)·아래(15~18) 행에 같은 신호, 대상 행만 logit +2
    above, target, below = list(range(2, 6)), list(range(8, 13)), list(range(15, 19))
    lg0 = torch.zeros(1, 1, H, 8, device=dev)
    lg0[0, 0, target, :] = 2.0
    w0 = pool_weights(lg0)[0, 0, :, 0]                       # 첫 열의 높이 방향 가중치 (H,)
    base = 1.0 / H
    fx.update(fixture_w_mean=dict(above=float(w0[above].mean()), target=float(w0[target].mean()), below=float(w0[below].mean()), uniform=base),
              fixture_target_gt_surround=bool(w0[target].min() > w0[above].max() and w0[target].min() > w0[below].max()
                                              and w0[target].min() > base and w0[above].max() < base and w0[below].max() < base))
    g = torch.Generator(device="cpu").manual_seed(0)
    lgr = (torch.randn(4, 1, H, 32, generator=g) * 3).to(dev)
    fx["argmax_row_equals_logit"] = bool(torch.equal(pool_weights(lgr).argmax(dim=2), lgr.argmax(dim=2)))
    ctc = vpc.ctc_batch(seq, values)
    al = aux_loss(logit.squeeze(1), t)
    g_ctc = torch.autograd.grad(ctc, params, retain_graph=True, allow_unused=True)
    g_al = torch.autograd.grad(al, params, retain_graph=True, allow_unused=True)
    g_sum = torch.autograd.grad(ctc + AUX_W * al, params, retain_graph=True, allow_unused=True)
    g_f = torch.autograd.grad(ctc, f, retain_graph=True, allow_unused=True)[0]
    g_logit = torch.autograd.grad(ctc, logit, retain_graph=True, allow_unused=True)[0]
    fx.update(train=dict(
        ctc_no_grad_to_aux=bool(all(g_ctc[k] is None for k in aux_i)),
        ctc_no_grad_to_logit=bool(g_logit is None),
        ctc_grad_to_f_nonzero_finite=bool(g_f is not None and float(g_f.abs().max()) > 0 and bool(torch.isfinite(g_f).all())),
        ctc_grad_enc_finite=bool(all(g_ctc[k] is None or bool(torch.isfinite(g_ctc[k]).all()) for k in enc_i)),
        aux_only_grad_aux_nonzero=bool(all(g_al[k] is not None and float(g_al[k].abs().max()) > 0 for k in aux_i)),
        aux_only_grad_enc_nonzero=bool(all(g_al[k] is not None and float(g_al[k].abs().max()) > 0 for k in enc_i)),
        aux_only_grad_seq_none=bool(all(g_al[k] is None for k in seq_i)),
        sum_grads_finite=bool(all(gg is None or bool(torch.isfinite(gg).all()) for gg in g_sum)),
        sum_grad_seq_nonzero=bool(all(g_sum[k] is not None and float(g_sum[k].abs().max()) > 0 for k in seq_i))))
    # ── 평가 모드: 같은 확인 ──
    m.eval()
    fe = m.features(x)
    logite = m.aux(fe)
    we = pool_weights(logite)
    seqe = m.seq((we * fe).sum(dim=2, keepdim=True)).squeeze(2)
    ctce = vpc.ctc_batch(seqe, values)
    g_ctc_e = torch.autograd.grad(ctce, params, retain_graph=True, allow_unused=True)
    g_logit_e = torch.autograd.grad(ctce, logite, retain_graph=True, allow_unused=True)[0]
    with torch.no_grad():
        a_, b_ = m(x), m.forward_weighted(x)[0]
    fx["eval"] = dict(ctc_no_grad_to_aux=bool(all(g_ctc_e[k] is None for k in aux_i)), ctc_no_grad_to_logit=bool(g_logit_e is None),
                      w_column_sum_max_err=float(we.sum(dim=2).sub(1.0).abs().max()), forward_bit_equal_forward_weighted=bool(torch.equal(a_, b_)))
    # ── 한 update: 유한성·VRAM·BN 갱신 횟수(72차 B 와 같은지) ──
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    m2, _ = make_weighted(dev)
    m2.train()
    opt = torch.optim.Adam(m2.parameters(), lr=cs.LR)
    seq2, lg2, _ = m2.forward_weighted(x)
    loss = vpc.ctc_batch(seq2, values) + AUX_W * aux_loss(lg2, t)
    opt.zero_grad()
    loss.backward()
    fx["grads_finite_after_backward"] = bool(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in m2.parameters()))
    opt.step()
    fx["vram_peak_alloc_bytes_one_update"] = int(torch.cuda.max_memory_allocated()) if dev == "cuda" else None
    fx["one_update_finite"] = bool(torch.isfinite(loss).item())
    nb_w = [int(v) for k, v in m2.state_dict().items() if k.endswith("num_batches_tracked")]
    m3, _ = t72.make_reader(dev)
    m3.train()
    opt3 = torch.optim.Adam(m3.parameters(), lr=cs.LR)
    seq3, lg3 = m3.forward_aux(x)
    loss3 = vpc.ctc_batch(seq3, values) + AUX_W * aux_loss(lg3, t)
    opt3.zero_grad()
    loss3.backward()
    opt3.step()
    nb_b = [int(v) for k, v in m3.state_dict().items() if k.endswith("num_batches_tracked")]
    fx["bn_updates_per_step"] = dict(weighted=sorted(set(nb_w)), uniform_72B=sorted(set(nb_b)), equal=bool(nb_w == nb_b))
    checks = dict(
        init_eq_72B=fx["init_eq_72B"], state_equal_WideReader=fx["state_equal_WideReader"], feature_hw=fx["feature_hw"] == list(wp.HEAD),
        shapes=fx["shapes"]["seq"] == [x.shape[0], 11, wp.HEAD[1]] and fx["shapes"]["logit"] == [x.shape[0], 1, wp.HEAD[0], wp.HEAD[1]]
        and fx["shapes"]["w"] == [x.shape[0], 1, wp.HEAD[0], wp.HEAD[1]] and fx["shapes"]["pooled"] == [x.shape[0], 256, 1, wp.HEAD[1]]
        and fx["shapes"]["f"] == [x.shape[0], 256, wp.HEAD[0], wp.HEAD[1]],
        weights_detached=fx["weights_require_grad"] is False, w_column_sum_one=fx["w_column_sum_max_err"] < 1e-6,
        uniform_equals_mean=fx["uniform_equals_mean_rel_f32"] < 1e-6 and fx["uniform_equals_mean_rel_f64"] < 1e-12, fixture_target_gt_surround=fx["fixture_target_gt_surround"],
        argmax_row_equals_logit=fx["argmax_row_equals_logit"], **{"train_" + k: v for k, v in fx["train"].items()},
        **{"eval_" + k: v for k, v in fx["eval"].items() if k != "w_column_sum_max_err"}, eval_w_column_sum_one=fx["eval"]["w_column_sum_max_err"] < 1e-6,
        grads_finite=fx["grads_finite_after_backward"], one_update_finite=fx["one_update_finite"], bn_updates_equal_72B=fx["bn_updates_per_step"]["equal"])
    fx["checks"] = checks
    return fx, bool(all(checks.values()))


def run_arm(agg, dev, S, ck_dir, steps, ckpts):
    """agg='uniform': 72차 B 와 같은 모델·forward(WideReader.forward_aux). agg='weighted': WeightedReader.forward_weighted.
    배치 구성·지터 RNG·optimizer·손실은 train_wide_glyph_72.run_arm 의 B 팔과 같다. step 마다 입력·CTC target·헤드 타깃(마스크) 을 해시에
    누적하고 1,000 step 마다 누적 스냅숏을 남긴다(제어 5K 접두와 가중 팔 5K 접두를 견준다)."""
    if agg == "uniform":
        rdr, init_sha = t72.make_reader(dev)
        arm = "B"
    else:
        rdr, init_sha = make_weighted(dev)
        arm = "W"
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    pool, pool_e = S["pool"], S["pool_e"]
    crops, heads, pos, wrows = S["crops"], S["heads"], S["pos"], S["wrows"]
    sx, sy, so = S["stroke_xs"], S["stroke_ys"], S["stroke_off"]
    h_in, h_tg, h_mk = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    losses, auxs, shas, stats, cum = [], [], {}, Counter(), {}
    updates, t_start = 0, time.perf_counter()
    for step, idx in enumerate(S["plan"][:steps], 1):
        batch, tgt = [], []
        for slot, i in enumerate(idx):
            if slot >= cs.BATCH - cs.JIT_SLOTS:
                a, b = so[i], so[i + 1]
                crop, head, info = t72.jitter_wide(rng, pool_e, i, pool.gray(i), sx[a:b], sy[a:b], pool.rows[i]["gt_box_orig"], wrows[i]["crop_sha256"])
                if crop is None:
                    crop, head = crops[pos[i]], heads[pos[i]]
                    stats["fallback_gt"] += 1
                else:
                    stats["jitter_kept"] += 1
                    stats["jitter_identical_to_gt"] += int(bool(info.get("identical")))
                for k, v in info["rejected"].items():
                    stats["rejected_" + k] += v
            else:
                crop, head = crops[pos[i]], heads[pos[i]]
                stats["gt"] += 1
            batch.append(crop)
            tgt.append(head)
        xb, tb = np.stack(batch), np.stack(tgt)
        h_in.update(xb.tobytes())
        h_tg.update(("|".join(pool.values(idx))).encode())
        h_mk.update(tb.tobytes())
        x = torch.from_numpy(xb).to(dev).unsqueeze(1)
        t = torch.from_numpy(tb).to(dev)
        rdr.train()
        if agg == "uniform":
            seq, lg = rdr.forward_aux(x)
        else:
            seq, lg, _ = rdr.forward_weighted(x)
        ctc = vpc.ctc_batch(seq, pool.values(idx))
        al = aux_loss(lg, t)
        loss = ctc + AUX_W * al
        auxs.append(float(al))
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        losses.append(float(ctc))
        if step % 1000 == 0:
            cum[str(step)] = dict(input=h_in.copy().hexdigest(), target=h_tg.copy().hexdigest(), mask=h_mk.copy().hexdigest())
        if step in ckpts:
            rdr.eval()
            path = ck_dir / f"RDR_{arm}_{step}.pt"
            torch.save(dict(state=clone_state(rdr), step=step, updates=updates, arm=arm, agg=agg, aux_w=AUX_W,
                            uniform=(UNIFORM if agg == "weighted" else None), sharp=(SHARP if agg == "weighted" else None),
                            input_hw=[wp.H_IN, wp.W_IN], seed=cs.SEED), path)
            rdr.train()
            shas[step] = dict(sha256=sha_file(path), seconds_since_start=round(time.perf_counter() - t_start, 1),
                              ctc_loss_window_mean_1000=round(float(np.mean(losses[-1000:])), 6),
                              aux_loss_window_mean_1000=round(float(np.mean(auxs[-1000:])), 6))
    return dict(agg=agg, arm=arm, aux_weight=AUX_W, updates=updates, init_sha256=init_sha, seconds=round(time.perf_counter() - t_start, 1),
                input_sha256=h_in.hexdigest(), target_sha256=h_tg.hexdigest(), mask_sha256=h_mk.hexdigest(), cumulative=cum,
                checkpoints={str(k): v for k, v in shas.items()}, ctc_loss_window_means_1000=window_means(losses),
                aux_loss_window_means_1000=window_means(auxs), exposures=dict(stats),
                exposures_total=sum(stats[k] for k in ("gt", "jitter_kept", "fallback_gt")))


CONTROL_RULE = ("균등 제어 5K(72차 B 와 같은 모델·forward) 를 72차 RDR_B_5000.pt 와 텐서마다 비교한다. ① 전부 비트 동치 → identical. "
                "② 아니면 제어를 한 번 더 돌린다 — 두 제어가 서로 비트 동치인데 72차와 다르면 rerun_consistent_but_differs_from_72B(멈춤·handoff), "
                "두 제어가 서로 다르면(GPU 비결정) 둘 다 72차 대비 최대 절대 차이 ≤ 1e-4 일 때 gpu_nondeterministic_small_diff(학습 진행, 동치는 거짓으로 기록), "
                "아니면 gpu_nondeterministic_large_diff(멈춤·handoff).")
JUDGE = ("20K 가중 팔 W 대 72차 B20K — ① 사람 위치 실촬 553 raw exact 증가 ② Datumo 실경로 정답 확정 증가 ③ Datumo·DC238 오확정 비증가 "
         "④ DC238 양성 정답·보호 합성 exact 비열화 ⑤ 보호 음성 최종 오확정 비증가. 모두 참이어야 한다(사후 변경 없음). 71차 좁은 리더는 참고선.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="스모크·건조 실행(제어·가중 팔) — 정본 아님")
    ap.add_argument("--cpu", action="store_true", help="CPU 자가검사(스모크에서만, 건조 20 update)")
    ap.add_argument("--out", type=Path, default=D73)
    args = ap.parse_args()
    out = args.out.resolve()
    dev = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    cs.DEVICE = vpc.DEVICE = car.DEVICE = dev
    set_deterministic()
    sub = out / ("smoke" if args.smoke else "")
    name = "smoke73.json" if args.smoke else "train73.json"
    if (sub / name).exists():
        raise SystemExit("이미 있다 — 덮어쓰지 않는다 (새 --out 폴더를 줄 것)")
    tr72, pre72 = J(D72 / "train72.json"), J(D72 / "prereg72.json")
    sdev = "cuda" if torch.cuda.is_available() else dev      # 설정(지터 오차 풀)은 기록과 같은 기기(GPU) 에서 — 관문이 1e-12 오차로 견준다. CPU 자가검사는 모델만 CPU
    cs.DEVICE = vpc.DEVICE = car.DEVICE = sdev
    S = t72.setup(sdev)
    cs.DEVICE = vpc.DEVICE = car.DEVICE = dev
    z_sha = sha_file(D72 / "pool" / "wide_inputs.npz")
    S["gate"].update(
        npz_sha_eq_72=bool(z_sha == tr72["hash_bindings"]["wide_inputs_npz"] == pre72["input_set"]["wide_inputs_npz"]),
        pool_json_sha_eq_72=bool(sha_file(D72 / "pool" / "wide_pool.json") == tr72["hash_bindings"]["wide_pool_json"]),
        plan_sha_eq_72=bool(S["plan_sha"] == pre72["plan"]["sha20k"]),
        ckpt72B_sha_ok=bool(all(sha_file(D72 / "ckpt" / f"RDR_B_{p}.pt") == tr72["arms"]["B"]["checkpoints"][str(p)]["sha256"] for p in CKPTS)),
        train72_gate_passed=bool(tr72["gate"]["passed"] is True and tr72["smoke"] is False))
    S["gate"]["passed"] = bool(all(v is True for v in S["gate"].values()))
    print("setup gate", json.dumps(S["gate"]), flush=True)
    if args.smoke:
        sub.mkdir(parents=True, exist_ok=True)
        write_json(sub / "gate.json", S["gate"])
        if not S["gate"]["passed"]:
            raise SystemExit("설정 관문 미통과 — 스모크도 멈춘다")
    elif not S["gate"]["passed"]:
        write_json(out / "gate_failed.json", S["gate"])
        raise SystemExit("설정 관문 미통과 — 학습을 시작하지 않는다 (gate_failed.json)")
    fx, ok = fixtures(dev, S)
    write_json(sub / "fixtures.json", fx)
    print("fixtures", json.dumps(dict(ok=ok, checks=fx["checks"], **{k: v for k, v in fx.items() if isinstance(v, float)}), ensure_ascii=False), flush=True)
    if not ok:
        raise SystemExit("스모크 미통과 — 학습하지 않는다 (fixtures.json)")
    if args.smoke:
        dry_steps = 20 if args.cpu else 200
        (sub / "ckpt_control").mkdir()
        (sub / "ckpt_w").mkdir()
        du = run_arm("uniform", dev, S, sub / "ckpt_control", dry_steps, [dry_steps])
        dw = run_arm("weighted", dev, S, sub / "ckpt_w", dry_steps, [dry_steps])
        same = dict(init=du["init_sha256"] == dw["init_sha256"], inputs=du["input_sha256"] == dw["input_sha256"],
                    targets=du["target_sha256"] == dw["target_sha256"], masks=du["mask_sha256"] == dw["mask_sha256"],
                    exposures=du["exposures"] == dw["exposures"])
        write_json(sub / name, dict(fixtures_passed=ok, dry_steps=dry_steps, device=dev, dry=dict(uniform=du, weighted=dw), arms_identical_inputs=same,
                                    passed=bool(ok and all(same.values())), hash_bindings=dict(script_sha256=sha_file(Path(__file__)), train_wide_glyph_72=sha_file(HERE / "train_wide_glyph_72.py")),
                                    seconds=round(time.perf_counter() - T0, 1)))
        print(f"dry {dry_steps} updates({dev}) — 제어·가중 팔 입력·타깃·마스크·초기화 해시 같음", same,
              f"| ctc 제어 {du['ctc_loss_window_means_1000']} 가중 {dw['ctc_loss_window_means_1000']}", flush=True)
        raise SystemExit(0 if ok and all(same.values()) else 3)
    # 학습 전 봉인
    heads_sha = hashlib.sha256(np.ascontiguousarray(np.load(D72 / "pool" / "wide_inputs.npz")["heads"]).tobytes()).hexdigest()
    ref72 = D72 / "ckpt" / "RDR_B_5000.pt"
    prereg = dict(
        scope="73차 학습 전 봉인 — 세로 집계를 획 위치 가중치로 바꾼 가중 팔 W 한 팔 20,000 update + 균등 제어 5K(72차 B 와 텐서 동치 확인)",
        constants=dict(steps=STEPS, ckpts=CKPTS, control_steps=CTRL_STEPS, batch=cs.BATCH, jit_slots=cs.JIT_SLOTS, lr=cs.LR, seed=cs.SEED,
                       plan_seed=cs.PLAN_SEED, jitter_seed=cs.JITTER_SEED, input_hw=[wp.H_IN, wp.W_IN], head_hw=list(wp.HEAD), aux_weight=AUX_W, chars=11,
                       optimizer="Adam(lr 상수) — 20K 까지 연속(같은 인스턴스)", uniform=UNIFORM, sharp=SHARP,
                       weights="w = 0.25/H + 0.75×softmax(logit.detach().float(), 높이), 세로 sum(w×f) — 0.25/0.75 조정 금지, 마스크 이진화·픽셀/열 제거 없음",
                       structure="72차 B forward_aux 와 같은 구조 — 특징 f 를 한 번 계산해 CTC 와 보조 헤드가 같이 쓴다(BN running 통계 매 step 한 번 갱신)"),
        control=dict(reference=str(ref72), reference_sha256=sha_file(ref72), steps=CTRL_STEPS, ident_tol=IDENT_TOL, rule=CONTROL_RULE),
        plan=dict(sha20k=S["plan_sha"], n_train=len(S["tr_idx"]), n_val=len(S["va_idx"]), same_as_72=S["gate"]["plan_sha_eq_72"]),
        input_set=dict(wide_pool_json=sha_file(D72 / "pool" / "wide_pool.json"), wide_inputs_npz=z_sha, heads_member_sha256=heads_sha),
        reference_72B=dict(init_sha256=tr72["arms"]["B"]["init_sha256"], input_sha256=tr72["arms"]["B"]["input_sha256"],
                           target_sha256=tr72["arms"]["B"]["target_sha256"], exposures=tr72["arms"]["B"]["exposures"],
                           checkpoints={str(p): tr72["arms"]["B"]["checkpoints"][str(p)]["sha256"] for p in CKPTS}),
        prefixed_cases=PREFIXED, judge=JUDGE, gate=S["gate"], fixtures=fx,
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), train_wide_glyph_72=sha_file(HERE / "train_wide_glyph_72.py"),
                           wide_lcd_pool_72=sha_file(HERE / "wide_lcd_pool_72.py"), compare_scale_2k=sha_file(HERE / "compare_scale_2k.py"),
                           candidate_paths_smoke=sha_file(HERE / "candidate_paths_smoke.py"), verify_path_contract_32=sha_file(HERE / "verify_path_contract_32.py")),
        environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__),
        created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(out / "prereg73.json", prereg)
    print("prereg", out / "prereg73.json", sha_file(out / "prereg73.json")[:16], flush=True)
    # 균등 집계 제어 5K → 72차 RDR_B_5000 텐서 비교
    (out / "ckpt_control").mkdir(parents=True, exist_ok=True)
    ctrl = run_arm("uniform", dev, S, out / "ckpt_control", CTRL_STEPS, [CTRL_STEPS])
    write_json(out / "train_control.json", ctrl)
    cmp1 = tensor_cmp(out / "ckpt_control" / "RDR_B_5000.pt", ref72, dev)
    print(f"control 5K vs 72차 RDR_B_5000: 동치 {cmp1['n_equal']}/{cmp1['n']} · 최대 절대 차이 {cmp1['max_abs']:.3e} · {ctrl['seconds']}s", flush=True)
    ctrl2, cmp2, cmp_self = None, None, None
    if cmp1["n_equal"] == cmp1["n"]:
        status = "identical"
    else:
        (out / "ckpt_control2").mkdir()
        ctrl2 = run_arm("uniform", dev, S, out / "ckpt_control2", CTRL_STEPS, [CTRL_STEPS])
        write_json(out / "train_control2.json", ctrl2)
        cmp_self = tensor_cmp(out / "ckpt_control" / "RDR_B_5000.pt", out / "ckpt_control2" / "RDR_B_5000.pt", dev)
        cmp2 = tensor_cmp(out / "ckpt_control2" / "RDR_B_5000.pt", ref72, dev)
        if cmp_self["n_equal"] == cmp_self["n"]:
            status = "rerun_consistent_but_differs_from_72B"
        elif max(cmp1["max_abs"], cmp2["max_abs"]) <= IDENT_TOL:
            status = "gpu_nondeterministic_small_diff"
        else:
            status = "gpu_nondeterministic_large_diff"
        print(f"control 2 vs 72차: 동치 {cmp2['n_equal']}/{cmp2['n']} · 최대 절대 차이 {cmp2['max_abs']:.3e} | 제어 1 대 2: 동치 {cmp_self['n_equal']}/{cmp_self['n']} · {cmp_self['max_abs']:.3e}", flush=True)
    control = dict(status=status, cmp_control1_vs_72B=cmp1, cmp_control2_vs_72B=cmp2, cmp_control1_vs_control2=cmp_self)
    if status not in ("identical", "gpu_nondeterministic_small_diff"):
        gate = dict(setup=S["gate"]["passed"], fixtures_ok=ok, control_status=status, ckpts_saved=False, passed=False)
        write_json(out / name, dict(scope="73차 학습 — 균등 제어 단계에서 멈춤", device=dev, smoke=False, gate=gate, control=control,
                                    prereg_sha256=sha_file(out / "prereg73.json"), fixtures=fx, seconds=round(time.perf_counter() - T0, 1), created=time.strftime("%Y-%m-%d %H:%M:%S")))
        print("control status", status, "— 가중 팔을 학습하지 않고 멈춘다", flush=True)
        raise SystemExit(3)
    # 가중 팔 20K
    (out / "ckpt").mkdir(exist_ok=True)
    w = run_arm("weighted", dev, S, out / "ckpt", STEPS, CKPTS)
    write_json(out / "train_W.json", w)
    print(f"arm W: {w['updates']} updates {w['seconds']}s | ctc {w['ctc_loss_window_means_1000'][0]} → {w['ctc_loss_window_means_1000'][-1]} | aux {w['aux_loss_window_means_1000'][0]} → {w['aux_loss_window_means_1000'][-1]}", flush=True)
    b72 = tr72["arms"]["B"]
    seal = dict(inputs_eq_72B=bool(w["input_sha256"] == b72["input_sha256"]), targets_eq_72B=bool(w["target_sha256"] == b72["target_sha256"]),
                prefix5k_input_eq_control=bool(w["cumulative"]["5000"]["input"] == ctrl["input_sha256"]),
                prefix5k_target_eq_control=bool(w["cumulative"]["5000"]["target"] == ctrl["target_sha256"]),
                mask5k_eq_control=bool(w["cumulative"]["5000"]["mask"] == ctrl["mask_sha256"]),
                init_eq_72B=bool(w["init_sha256"] == ctrl["init_sha256"] == b72["init_sha256"]), exposures_eq_72B=bool(w["exposures"] == b72["exposures"]),
                ckpts_saved=bool(all(str(c) in w["checkpoints"] and (out / "ckpt" / f"RDR_W_{c}.pt").is_file() for c in CKPTS)))
    gate = dict(setup=S["gate"]["passed"], fixtures_ok=ok, control_status=status, control_tensor_identity=bool(status == "identical"), **seal)
    gate["passed"] = bool(all(v is True for k, v in gate.items() if k != "control_tensor_identity"))
    res = dict(scope="73차 학습 — 세로 집계를 획 위치 가중치(0.25/H + 0.75×softmax)로 바꾼 가중 팔 W 20,000 update, 대조 72차 B20K 저장 행", device=dev, smoke=False,
               gate=gate, control=control, arm_W=w, prereg_sha256=sha_file(out / "prereg73.json"), fixtures=fx, seconds=round(time.perf_counter() - T0, 1),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), train_wide_glyph_72=sha_file(HERE / "train_wide_glyph_72.py"),
                                  wide_pool_json=sha_file(D72 / "pool" / "wide_pool.json"), wide_inputs_npz=z_sha, train72_json=sha_file(D72 / "train72.json"),
                                  RDR_B_5000_72=sha_file(ref72)),
               created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(out / name, res)
    print("gate", json.dumps(gate), "| seconds", res["seconds"], flush=True)
    raise SystemExit(0 if gate["passed"] else 3)


if __name__ == "__main__":
    main()

