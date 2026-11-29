"""79차 학습 — 넓은 LCD 리더가 세로 위치를 유지하도록: 겹치는 세로 구획 풀링 G 20K (카드 AC#1·AC#2, 2026-11-29).
카드 "넓은 LCD 리더가 세로 위치를 유지하도록 학습한다".

72차 B 와 같은 것: enc/proj/seq/aux·입력 256×160·보조 가중치 0.10·모든 손실·seed·초기 텐서·합성 train/val·지터·뽑기 순서·옵티마이저·20K 예산.
train_wide_glyph_72 의 setup(풀·계획·오차 풀)과 run_arm 과정을 그대로 쓰고, 리더 생성만 RegionReader(wide_regions79)로 바꾼다.
순서: ① 학습 전 스모크(fixtures) — 수식·순서·dim·forward 일치·구획 밖 반응·동일 초기 텐서·동일 파라미터 수 ② prereg79.json 봉인
③ 72차 B 원본 평균 제어 5K → 72차 RDR_B_5000.pt 와 텐서 동치(전부 비트 동치여야 한다) ④ G 20K 학습(5/10/20K 고정 저장) 딱 1회.
사용(assets_dev/train, melotts): python -B -u train_wide_regions79.py [--smoke]
출력 _diag/wide_vertical_regions79_20261129/ — smoke79/·prereg79.json·train_ctrl.json·ckpt_ctrl/·ckpt/RDR_G_{step}.pt·train79.json
관문 미달은 원인을 기록하고 종료 코드 3(학습·평가 확대 없이 handoff).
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compare_ab_real_path as car
import compare_scale_2k as cs
import train_wide_glyph_72 as t72
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBSelector, set_deterministic
from train_wide_glyph_72 import aux_loss, clone_state, jitter_wide, state_sha, window_means
from wide_regions79 import FEAT_H, GROUP, REGIONS, MeanReader, RegionReader, region_pool

sys.stdout.reconfigure(encoding="utf-8")
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D79 = HERE / "_diag" / "wide_vertical_regions79_20261129"
STEPS, CKPTS, CTRL_STEPS = 20000, [5000, 10000, 20000], 5000
AUX_W = 0.10
INIT72 = "c58b0b28f3e20586103fa0506768a0110752f9d2c84da8c168cd6a87c92d2e86"
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha_file = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()
write_json = lambda p, v: Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
JUDGE = ("20K G 대 72차 B20K(같은 사진·같은 크롭 SHA·저장 비교행) — ① 사람 넓은 입력 553 raw exact +28건 이상 AND exact McNemar p<0.05 "
         "② 동일 고정 C 검출기 Datumo 실경로 확정 정답 증가 ③ 확정 오답 비증가 ④ DC238 양성 확정 정답 비감소 ⑤ 보호 합성 280 정답 비감소 "
         "⑥ 보호 음성·함정 각각 오확정 비증가. 모두 참이어야 한다(사후 변경 없음). 5/10K 는 곡선만. 개발 코호트의 후보 조건이다.")


def make_region_reader(dev):
    """72차 make_reader 와 같은 RNG 소비 순서 — 시드 → 선택자 생성(소비) → 리더 생성. 반환: 리더, 읽기 부분 초기 텐서 sha."""
    torch.manual_seed(cs.SEED)
    _sel = CandidateBSelector()
    rdr = RegionReader().to(dev)
    return rdr, state_sha(rdr)


def make_mean_reader(dev):
    """제어 경로(전체 높이 평균) 리더 — 같은 RNG 소비 순서로 MeanReader 를 만든다(초기 텐서는 G 와 같다)."""
    torch.manual_seed(cs.SEED)
    _sel = CandidateBSelector()
    rdr = MeanReader().to(dev)
    return rdr, state_sha(rdr)


def run_arm(kind, dev, S, ck_dir, steps, ckpts):
    """한 팔 학습 — 72차 run_arm 과 줄 단위로 같은 과정(매 step 배치 입력·CTC target 해시 누적, gt 노출 카운트 포함).
    kind='mean'(72차 B 원본 경로, WideReader) 또는 'G'(RegionReader). 리더 생성만 가른다."""
    rdr, init_sha = (t72.make_reader(dev) if kind == "mean" else make_region_reader(dev))
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    pool, pool_e = S["pool"], S["pool_e"]
    crops, heads, pos, wrows = S["crops"], S["heads"], S["pos"], S["wrows"]
    sx, sy, so = S["stroke_xs"], S["stroke_ys"], S["stroke_off"]
    h_in, h_tg = hashlib.sha256(), hashlib.sha256()
    losses, auxs, shas, stats = [], [], {}, Counter()
    updates, t_start = 0, time.perf_counter()
    for step, idx in enumerate(S["plan"][:steps], 1):
        batch, tgt = [], []
        for slot, i in enumerate(idx):
            if slot >= cs.BATCH - cs.JIT_SLOTS:
                a, b = so[i], so[i + 1]
                crop, head, info = jitter_wide(rng, pool_e, i, pool.gray(i), sx[a:b], sy[a:b], pool.rows[i]["gt_box_orig"], wrows[i]["crop_sha256"])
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
        xb = np.stack(batch)
        h_in.update(xb.tobytes())
        h_tg.update(("|".join(pool.values(idx))).encode())
        x = torch.from_numpy(xb).to(dev).unsqueeze(1)
        t = torch.from_numpy(np.stack(tgt)).to(dev)
        rdr.train()
        seq, lg = rdr.forward_aux(x)
        ctc = vpc.ctc_batch(seq, pool.values(idx))
        al = aux_loss(lg, t)
        loss = ctc + AUX_W * al
        auxs.append(float(al))
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        losses.append(float(ctc))
        if step in ckpts:
            rdr.eval()
            path = ck_dir / f"RDR_{kind}_{step}.pt"
            torch.save(dict(state=clone_state(rdr), step=step, updates=updates, arm=kind, aux_w=AUX_W, input_hw=[160, 256], seed=cs.SEED), path)
            rdr.train()
            shas[step] = dict(sha256=sha_file(path), seconds_since_start=round(time.perf_counter() - t_start, 1),
                              ctc_loss_window_mean_1000=round(float(np.mean(losses[-1000:])), 6),
                              aux_loss_window_mean_1000=round(float(np.mean(auxs[-1000:])), 6))
        if step % 5000 == 0:
            print(f"  {kind} {step}/{steps} ctc1000 {np.mean(losses[-1000:]):.4f} {round(time.perf_counter() - t_start, 1)}s", flush=True)
    return dict(arm=kind, aux_weight=AUX_W, updates=updates, init_sha256=init_sha, seconds=round(time.perf_counter() - t_start, 1),
                input_sha256=h_in.hexdigest(), target_sha256=h_tg.hexdigest(), checkpoints={str(k): v for k, v in shas.items()},
                ctc_loss_window_means_1000=window_means(losses), aux_loss_window_means_1000=window_means(auxs),
                exposures=dict(stats), exposures_total=sum(stats[k] for k in ("gt", "jitter_kept", "fallback_gt")))


def tensor_cmp(a_path, b_path, atol=0.0):
    """두 체크포인트의 state 를 텐서마다 비교 — 비트 동치(allclose atol 0) 수·최대 절대 차이."""
    a, b = torch.load(a_path, map_location="cpu")["state"], torch.load(b_path, map_location="cpu")["state"]
    assert list(a) == list(b), "state 키가 다르다"
    n_eq = sum(int(torch.equal(a[k], b[k])) for k in a)
    return dict(n=len(a), n_equal=n_eq, max_abs=float(max((a[k].float() - b[k].float()).abs().max().item() for k in a)))


def fixtures(dev, S):
    """학습 전 스모크(AC#2) — 합성 입력으로 수식·순서·dim·forward 일치·구획 밖 반응·동일 초기 텐서·동일 파라미터 수·1 update 유한."""
    set_deterministic()
    g, g_sha = make_region_reader(dev)
    m, m_sha = t72.make_reader(dev)
    mr, _ = make_mean_reader(dev)
    mr.eval()
    rs = np.random.RandomState(79)
    x = torch.from_numpy(rs.rand(2, 1, 160, 256).astype(np.float32)).to(dev)
    f = torch.from_numpy(rs.randn(2, 256, FEAT_H, 32).astype(np.float32)).to(dev)
    out = dict(init_sha256=g_sha)
    # ① 동일 초기 텐서·동일 파라미터 수
    out["init_eq_72B"] = bool(g_sha == m_sha == INIT72)
    out["state_equal_WideReader"] = bool(list(g.state_dict()) == list(m.state_dict()) and all(torch.equal(g.state_dict()[k], v) for k, v in m.state_dict().items()))
    out["n_params"] = int(sum(p.numel() for p in g.parameters()))
    out["n_params_eq"] = bool(out["n_params"] == sum(p.numel() for p in m.parameters()))
    # ② 수식·순서·dim (region_pool vs numpy 참조)
    fp = region_pool(f)
    fn = f.cpu().numpy()
    ref = np.zeros((2, 256, 1, 32), np.float32)
    for gi, (a, b) in enumerate(REGIONS):
        ref[:, gi * GROUP:(gi + 1) * GROUP, 0] = fn[:, gi * GROUP:(gi + 1) * GROUP, a:b].mean(axis=2)     # (2,64,구획높이,32) → 세로 축 평균
    out["pool_shape"] = list(fp.shape)
    out["pool_eq_numpy"] = bool(tuple(fp.shape) == (2, 256, 1, 32) and np.abs(fp.cpu().numpy() - ref).max() < 1e-6)
    out["pool_uniform_eq_mean"] = bool(torch.allclose(region_pool(f[:, :, :1].expand(-1, -1, FEAT_H, -1).contiguous()), f[:, :, :1], atol=1e-6))
    # ③ forward 일치 — forward == forward_aux[0], 실제 이미지 배치
    with torch.no_grad():
        g.eval()
        of, (oseq, olg) = g.forward(x), g.forward_aux(x)
        m.eval()
        om, (mseq, mlg) = m.forward(x), m.forward_aux(x)
    out["forward_eq_forward_aux"] = bool(torch.equal(of, oseq))
    out["wide_eq_wide_aux"] = bool(torch.equal(om, mseq))
    out["meanreader_eq_wide"] = bool(torch.equal(mr.forward(x), om))
    out["aux_equal_wide"] = bool(torch.equal(olg, mlg))
    out["out_shape"] = list(of.shape)
    # ④ 세로 위치: 세로 방향으로 균일한 feature 에서는 G 도 평균과 같다; 균일하지 않으면 다르다(위치가 남는다)
    fc = torch.from_numpy(rs.rand(2, 256, 1, 32).astype(np.float32)).to(dev).expand(-1, -1, FEAT_H, -1).contiguous()
    with torch.no_grad():
        g.features = lambda xx: fc
        mr.features = lambda xx: fc
        u_g, u_m = g.forward(x), mr.forward(x)                # 세로 균일 feature — G 의 구획 평균은 전체 평균과 같다
        g.features = lambda xx: f
        mr.features = lambda xx: f
        fn_g, fn_m = g.forward(x), mr.forward(x)              # 세로로 다른 feature — 위치가 남아야 다르다
    out["uniform_height_eq_mean"] = bool(torch.allclose(u_g, u_m, atol=1e-5))
    out["nonuniform_differs_from_mean"] = bool(not torch.allclose(fn_g, fn_m, atol=1e-3))
    # ⑤ 각 구획 밖에서도 글로벌 64채널이 입력에 반응한다 — feature 의 한 세로 행만 켠 입력으로 logits 변화를 본다
    react = {}
    with torch.no_grad():
        g.features = lambda xx: torch.zeros_like(f)
        base = g.forward(x)
        for r in range(FEAT_H):
            one = torch.zeros_like(f)
            one[:, :, r] = 1.0
            g.features = lambda xx, one=one: one
            react[r] = bool(not torch.allclose(g.forward(x), base, atol=1e-6))
        g.features = lambda xx: f
    out["rows_react_0_to_19"] = [react[r] for r in range(FEAT_H)]
    out["all_rows_react"] = bool(all(react.values()))
    #  실제 인코더를 통과한 입력 기울기 — 세로 20행 모두에 logits 기울기가 있다
    g2, _ = make_region_reader(dev)
    g2.eval()
    xg = x.clone().requires_grad_(True)
    logits = g2.forward(xg)
    logits.sum().backward()
    grad_rows = xg.grad.abs().sum(dim=(0, 1, 3))            # 입력 세로 160 행
    out["input_grad_rows_nonzero"] = int((grad_rows > 0).sum().item())
    out["input_grad_all_rows_nonzero"] = bool((grad_rows > 0).all().item())
    # ⑥ 1 update 유한 + VRAM
    g3, _ = make_region_reader(dev)
    g3.train()
    xt = torch.from_numpy(np.stack([S["crops"][S["pos"][i]] for i in S["plan"][0]])).to(dev).unsqueeze(1)
    tt = torch.from_numpy(np.stack([S["heads"][S["pos"][i]] for i in S["plan"][0]]).astype(np.float32)).to(dev)
    seq, lg = g3.forward_aux(xt)
    loss = vpc.ctc_batch(seq, S["pool"].values(S["plan"][0])) + AUX_W * aux_loss(lg, tt)
    loss.backward()
    out["one_update_finite"] = bool(all(torch.isfinite(p.grad).all().item() for p in g3.parameters() if p.grad is not None) and torch.isfinite(loss).item())
    out["vram_peak_alloc_bytes_one_update"] = int(torch.cuda.max_memory_allocated()) if dev == "cuda" else 0
    ok = bool(out["init_eq_72B"] and out["state_equal_WideReader"] and out["n_params_eq"] and out["pool_eq_numpy"] and out["pool_uniform_eq_mean"]
              and out["forward_eq_forward_aux"] and out["wide_eq_wide_aux"] and out["meanreader_eq_wide"] and out["aux_equal_wide"]
              and out["uniform_height_eq_mean"] and out["nonuniform_differs_from_mean"] and out["all_rows_react"] and out["input_grad_all_rows_nonzero"] and out["one_update_finite"])
    return out, ok, g_sha


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cs.DEVICE = vpc.DEVICE = car.DEVICE = dev
    S = t72.setup(dev)
    print("setup gate", json.dumps(S["gate"], ensure_ascii=False), flush=True)
    if not S["gate"]["passed"]:
        write_json(D79 / "gate_failed.json", S["gate"])
        raise SystemExit("설정 관문 미통과 — 학습을 시작하지 않는다")
    fx, ok, g_sha = fixtures(dev, S)
    print("fixtures", json.dumps({k: v for k, v in fx.items() if k != "rows_react_0_to_19"}, ensure_ascii=False), flush=True)
    if args.smoke:
        out = D79 / "smoke79"
        out.mkdir(parents=True, exist_ok=True)
        (out / "ckpt").mkdir(exist_ok=True)
        dry = run_arm("G", dev, S, out / "ckpt", 200, [200])
        d72 = J(D72 / "smoke" / "smoke72.json")["dry"]["B"]
        eq_in, eq_tg = bool(dry["input_sha256"] == d72["input_sha256"]), bool(dry["target_sha256"] == d72["target_sha256"])
        write_json(out / "smoke79.json", dict(scope="79차 학습 스모크 — fixtures + 200 update 건조(G)", ok=bool(ok and dry["updates"] == 200 and eq_in and eq_tg), fixtures=fx, dry_G=dry,
                                              dry72B=d72, input_sha_eq_72smoke=eq_in, target_sha_eq_72smoke=eq_tg,
                                              ctc_first=dry["ctc_loss_window_means_1000"][0], ctc_last=dry["ctc_loss_window_means_1000"][-1], seconds=round(time.perf_counter() - T0, 1)))
        print("smoke done", json.dumps(dict(ok=ok, input_sha_eq_72smoke=eq_in, target_sha_eq_72smoke=eq_tg,
                                           ctc=dry["ctc_loss_window_means_1000"], input_grad_rows_nonzero=fx["input_grad_rows_nonzero"])), flush=True)
        raise SystemExit(0 if ok and eq_in and eq_tg else 3)
    if (D79 / "prereg79.json").exists():
        raise SystemExit("prereg79.json 이 이미 있다 — 덮어쓰지 않는다.")
    D79.mkdir(parents=True, exist_ok=True)
    tr72 = J(D72 / "train72.json")
    ref_path = D72 / "ckpt" / "RDR_B_5000.pt"
    hb = dict(script_sha256=sha_file(Path(__file__)), wide_regions79=sha_file(HERE / "wide_regions79.py"), train_wide_glyph_72=sha_file(HERE / "train_wide_glyph_72.py"),
              train72_json=sha_file(D72 / "train72.json"), wide_inputs_npz_72=sha_file(D72 / "pool" / "wide_inputs.npz"), wide_pool_json_72=sha_file(D72 / "pool" / "wide_pool.json"),
              RDR_B_5000_72=sha_file(ref_path), RDR_B_20000_72=sha_file(D72 / "ckpt" / "RDR_B_20000.pt"), sel_2000=sha_file(HERE / "_diag" / "scale_2k_20261123" / "ckpt" / "SEL_2000.pt"))
    write_json(D79 / "prereg79.json", dict(
        scope="79차 학습 전 봉인 — 넓은 LCD 리더 세로 구획 풀링 G 20K(72차 B 원본 평균 제어 5K 동치 뒤), 고정 주 비교 = 72차 B20K 저장 행",
        constants=dict(steps=STEPS, ckpts=CKPTS, control_steps=CTRL_STEPS, batch=cs.BATCH, jit_slots=cs.JIT_SLOTS, lr=cs.LR, seed=cs.SEED, plan_seed=cs.PLAN_SEED, jitter_seed=cs.JITTER_SEED,
                       input_hw=[160, 256], head_hw=[20, 32], ctc_T=32, aux_weight=AUX_W, chars=11, optimizer="Adam(lr 상수) — 20K 까지 연속(같은 인스턴스)",
                       pool="G: 채널 64씩 4그룹 — [0:20]·[0:12]·[4:16]·[8:20] height mean(keepdim) → concat → [B,256,1,32] → 같은 seq. 0-based end-exclusive. aux 는 평균 전 전체 feature"),
        control=dict(reference=str(ref_path), reference_sha256=sha_file(ref_path), steps=CTRL_STEPS, rule="72차 B 원본 평균 경로 5K 를 72차 RDR_B_5000.pt 와 텐서마다 비교 — 전부 비트 동치여야 G 를 학습한다"),
        plan=dict(sha20k=S["plan_sha"], n_train=len(S["tr_idx"]), n_val=len(S["va_idx"])),
        reference_72B=dict(init_sha256=tr72["arms"]["B"]["init_sha256"], input_sha256=tr72["arms"]["B"]["input_sha256"], target_sha256=tr72["arms"]["B"]["target_sha256"],
                           exposures=tr72["arms"]["B"]["exposures"], checkpoints={k: v["sha256"] for k, v in tr72["arms"]["B"]["checkpoints"].items()}),
        judge=JUDGE, gate=S["gate"], fixtures=fx, hash_bindings=hb,
        environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
        created=time.strftime("%Y-%m-%d %H:%M:%S")))
    print("prereg79 sealed", sha_file(D79 / "prereg79.json")[:16], flush=True)
    # ── 제어 5K(72차 B 원본 평균) → 텐서 동치 ──
    (D79 / "ckpt_ctrl").mkdir(exist_ok=True)
    ctrl = run_arm("mean", dev, S, D79 / "ckpt_ctrl", CTRL_STEPS, [CTRL_STEPS])
    write_json(D79 / "train_ctrl.json", ctrl)
    cmp1 = tensor_cmp(D79 / "ckpt_ctrl" / "RDR_mean_5000.pt", ref_path)
    print(f"control 5K vs 72차 RDR_B_5000: 동치 {cmp1['n_equal']}/{cmp1['n']} · 최대 절대 차이 {cmp1['max_abs']:.3e} · {ctrl['seconds']}s", flush=True)
    if cmp1["n_equal"] != cmp1["n"] or cmp1["max_abs"] != 0.0:
        write_json(D79 / "train79.json", dict(scope="79차 학습 — 제어 5K 동치 단계에서 멈춤", device=dev, smoke=False,
                                              gate=dict(setup=True, fixtures_ok=ok, control_status="differs", passed=False), control=cmp1, prereg_sha256=sha_file(D79 / "prereg79.json"),
                                              seconds=round(time.perf_counter() - T0, 1), created=time.strftime("%Y-%m-%d %H:%M:%S")))
        print("control differs — G 를 학습하지 않고 멈춤", flush=True)
        raise SystemExit(3)
    # ── G 20K ──
    (D79 / "ckpt").mkdir(exist_ok=True)
    armG = run_arm("G", dev, S, D79 / "ckpt", STEPS, CKPTS)
    write_json(D79 / "train_G.json", armG)
    b72 = tr72["arms"]["B"]
    gate = dict(setup=True, fixtures_ok=bool(ok), control_status="identical", control_tensor_identity=True,
                init_eq_72B=bool(armG["init_sha256"] == b72["init_sha256"]), input_eq_72B=bool(armG["input_sha256"] == b72["input_sha256"]),
                target_eq_72B=bool(armG["target_sha256"] == b72["target_sha256"]), exposures_eq_72B=bool(armG["exposures"] == b72["exposures"]),
                ckpts_saved=bool(all(str(c) in armG["checkpoints"] and (D79 / "ckpt" / f"RDR_G_{c}.pt").is_file() for c in CKPTS)))
    gate["passed"] = bool(all(v is True for k, v in gate.items() if k != "control_status"))     # control_status 는 문자열 — 집계에서 뺀다
    res = dict(scope="79차 학습 — 세로 구획 풀링 G 20K, 대조 72차 B20K 저장 행", device=dev, smoke=False, gate=gate, control=cmp1, arm_G=armG,
               prereg_sha256=sha_file(D79 / "prereg79.json"), fixtures=fx,
               hash_bindings=dict(**hb, RDR_G_5000=sha_file(D79 / "ckpt" / "RDR_G_5000.pt"), RDR_G_10000=sha_file(D79 / "ckpt" / "RDR_G_10000.pt"), RDR_G_20000=sha_file(D79 / "ckpt" / "RDR_G_20000.pt")),
               seconds=round(time.perf_counter() - T0, 1), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(D79 / "train79.json", res)
    print("gate", json.dumps(gate), "| seconds", res["seconds"], flush=True)
    raise SystemExit(0 if gate["passed"] else 3)


if __name__ == "__main__":
    main()
