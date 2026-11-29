"""80차 학습 — 새 시드 하나로 균등 평균 B 와 세로 구획 G 를 각각 10K 까지 같은 예산으로 합성 전용 학습한다 (카드 AC#1, 2026-11-29).
카드 "세로 구획 리더의 낮은 오확정이 새 시드에서도 재현되는지 확인한다".

시드(카드 지정, 두 팔 동일): 초기화 20261130 · 학습 계획 20261201 · 지터 20261204(+JIT_SLOTS 4). 나머지는 79차 그대로 —
입력 256×160·합성 분리·샘플 수·배치 8(뒤 4슬롯 지터)·Adam lr 2e-3 상수·보조 획 가중치 0.10·CTC 설정. 10,000 update 한 점만 저장·평가.
B = 72차 WideReader(전체 높이 평균), G = 79차 RegionReader(채널 64씩 4구획 [0:20]·[0:12]·[4:16]·[8:20] 평균). 두 팔은 리더 클래스만 다르다.
순서: ① 설정 관문(72차 setup 관문 재현 + 새 계획 관문) ② 학습 전 스모크(fixtures — 두 팔 초기 텐서 전체 동치·계획 알고리즘 동치·수식)와
두 팔 200 update 건조 실행(초기 텐서·배치 SHA·타깃 해시 일치) ③ 학습 전 봉인 prereg80.json ④ B 10K → G 10K 각 1회
⑤ 전 학습 추적 관문(두 팔의 초기 텐서·배치 SHA(전체·1,000step 창)·타깃 해시·노출·update 수·체크포인트 sha) → train80.json.
스모크와 정본은 같은 조립 함수(assemble)로 기록을 쓴다. 관문 실패는 원인을 기록하고 종료 코드 3(학습·평가 확대 없이 handoff).
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u train_wide_regions80.py [--smoke]
출력 _diag/wide_regions_replication80_20261129/ — smoke80/(스모크) · prereg80.json·train_B.json·train_G.json·ckpt/RDR_{B,G}_10000.pt·train80.json(정본)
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
sys.stdout.reconfigure(encoding="utf-8")
import compare_ab_real_path as car
import compare_scale_2k as cs
import train_wide_glyph_72 as t72
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBSelector, set_deterministic
from train_wide_glyph_72 import WideReader, aux_loss, clone_state, jitter_wide, state_sha, window_means
from wide_regions79 import FEAT_H, GROUP, REGIONS, RegionReader, region_pool

D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D79 = HERE / "_diag" / "wide_vertical_regions79_20261129"
D80 = HERE / "_diag" / "wide_regions_replication80_20261129"
STEPS, DRY, CKPT = 10000, 200, 10000
INIT_SEED, PLAN_SEED, JITTER_SEED = 20261130, 20261201, 20261204
AUX_W = 0.10
ARMS = ("B", "G")
READER = {"B": WideReader, "G": RegionReader}
POOL_OF = {"B": "full_height_mean (72차 WideReader.forward)", "G": "4 vertical regions (79차 RegionReader: 채널 64씩 [0:20]·[0:12]·[4:16]·[8:20] height mean)"}
INIT72 = "c58b0b28f3e20586103fa0506768a0110752f9d2c84da8c168cd6a87c92d2e86"
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha_file = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
write_json = lambda p, v: Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
JUDGE_MAIN = ("80차 주 판정(새 시드 짝 G10K 대 B10K — 같은 사진·같은 크롭 SHA·같은 평가 자·분모·라벨·확정문턱): "
              "① 사람 넓은 입력 553 raw exact +28건 이상 AND exact McNemar p<0.05 ② Datumo 실경로 확정 정답 증가 ③ Datumo 실경로 확정 오답 비증가 "
              "④ DC238 양성 확정 정답 비감소 ⑤ DC238 양성 확정 오답 비증가 ⑥ 보호 합성 280 정답 비감소 ⑦ 보호 음성 오확정 비증가 ⑧ 함정 오확정 비증가. 모두 참이어야 한다(사후 변경 없음).")
JUDGE_OPS = ("80차 추가 운영 관문(주 판정과 별도 표기): G10K Datumo 실경로 확정 정답 ≥ 27 AND 확정 오답 ≤ 14 — 72차 고정 B20K 저장 행(27정답·29오답) 대비, "
             "14 는 기존 오답을 절반 이하로 줄이는 사전 기준이다. 79차 G10K 의 같은 숫자는 재현 기준으로 강제하지 않는다(과거 시드 참고선).")


def plan_sha(plan):
    return hashlib.sha256(json.dumps(plan).encode()).hexdigest()


def make_plan_local(train_idx, steps, seed):
    """cs.make_plan 과 같은 알고리즘 — 시드를 인자로 받는다(모듈 상수 PLAN_SEED 는 건드리지 않는다). 옛 시드로 72차 계획 sha 를 재현해 동치를 증명한다."""
    rng = random.Random(seed)
    plan = []
    while len(plan) < steps:
        p = list(train_idx)
        rng.shuffle(p)
        for s in range(0, len(p) - len(p) % cs.BATCH, cs.BATCH):
            plan.append(p[s:s + cs.BATCH])
            if len(plan) >= steps:
                break
    return plan


def full_state_sha(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_reader80(kind, dev):
    """72차 make_reader 와 같은 RNG 소비 순서 — 시드 → 선택자 생성(소비) → 리더 생성. 시드만 80차 INIT_SEED."""
    torch.manual_seed(INIT_SEED)
    _sel = CandidateBSelector()
    rdr = READER[kind]().to(dev)
    return rdr, state_sha(rdr)


def setup80(dev):
    """72차 setup(입력 집합 관문·오차 풀·71차 계획 sha 재현)을 그대로 돌리고, 계획만 80차(10K·새 시드)로 바꿔 끼운다."""
    S = t72.setup(dev)
    if not S["gate"]["passed"]:
        return S, dict(setup72_ok=False, passed=False)
    plan72 = make_plan_local(S["tr_idx"], t72.STEPS, cs.PLAN_SEED)
    plan = make_plan_local(S["tr_idx"], STEPS, PLAN_SEED)
    plan2 = make_plan_local(S["tr_idx"], STEPS, PLAN_SEED)
    wrows = S["wrows"]
    gate = dict(setup72_ok=True, setup72=dict(S["gate"]),
                plan_algorithm_eq_72=bool(plan_sha(plan72) == S["plan_sha"]),
                plan10k_deterministic=bool(plan_sha(plan) == plan_sha(plan2)),
                plan10k_n_steps=bool(len(plan) == STEPS and all(len(b) == cs.BATCH for b in plan)),
                plan10k_train_scenes_only=bool(all(wrows[i]["split"] == "train" for b in plan for i in b)),
                plan10k_no_protected=bool(not any(wrows[i]["split"] == "val" for b in plan for i in b)))
    gate["passed"] = bool(gate["plan_algorithm_eq_72"] and gate["plan10k_deterministic"] and gate["plan10k_n_steps"]
                          and gate["plan10k_train_scenes_only"] and gate["plan10k_no_protected"])
    S["plan72_sha"], S["plan"], S["plan_sha10k"] = S["plan_sha"], plan, plan_sha(plan)
    return S, gate


def fixtures80(dev, S):
    """학습 전 스모크 — 새 시드에서 두 팔 초기 텐서(전체 state) 동치·파라미터 수·세로 구획 수식·forward 일치·두 팔 1 update 유한."""
    set_deterministic()
    b, b_sha = make_reader80("B", dev)
    g, g_sha = make_reader80("G", dev)
    out = dict(init_read_sha=dict(B=b_sha, G=g_sha), init_full_sha=dict(B=full_state_sha(b), G=full_state_sha(g)),
               n_params=dict(B=int(sum(p.numel() for p in b.parameters())), G=int(sum(p.numel() for p in g.parameters()))))
    out["init_state_equal"] = bool(list(g.state_dict()) == list(b.state_dict()) and all(torch.equal(g.state_dict()[k], v) for k, v in b.state_dict().items()))
    out["n_params_eq"] = bool(out["n_params"]["B"] == out["n_params"]["G"])
    out["init_differs_from_72B"] = bool(b_sha != INIT72 and g_sha != INIT72)
    rs = np.random.RandomState(80)
    x = torch.from_numpy(rs.rand(2, 1, 160, 256).astype(np.float32)).to(dev)
    f = torch.from_numpy(rs.randn(2, 256, FEAT_H, 32).astype(np.float32)).to(dev)
    fp = region_pool(f)
    fn = f.cpu().numpy()
    ref = np.zeros((2, 256, 1, 32), np.float32)
    for gi, (a_, b_) in enumerate(REGIONS):
        ref[:, gi * GROUP:(gi + 1) * GROUP, 0] = fn[:, gi * GROUP:(gi + 1) * GROUP, a_:b_].mean(axis=2)
    out["pool_shape"] = list(fp.shape)
    out["pool_eq_numpy"] = bool(tuple(fp.shape) == (2, 256, 1, 32) and np.abs(fp.cpu().numpy() - ref).max() < 1e-6)
    with torch.no_grad():
        b.eval()
        g.eval()
        og, (ogseq, oglg) = g.forward(x), g.forward_aux(x)
        ob, (obseq, oblg) = b.forward(x), b.forward_aux(x)
    out["forward_eq_forward_aux"] = bool(torch.equal(og, ogseq) and torch.equal(ob, obseq))
    out["aux_equal"] = bool(torch.equal(oglg, oblg))
    fc = torch.from_numpy(rs.rand(2, 256, 1, 32).astype(np.float32)).to(dev).expand(-1, -1, FEAT_H, -1).contiguous()
    with torch.no_grad():
        g.features = lambda xx: fc
        b.features = lambda xx: fc
        out["uniform_height_G_eq_B"] = bool(torch.allclose(g.forward(x), b.forward(x), atol=1e-5))
        g.features = lambda xx: f
        b.features = lambda xx: f
        out["nonuniform_G_differs_from_B"] = bool(not torch.allclose(g.forward(x), b.forward(x), atol=1e-3))
    one = {}
    xt = torch.from_numpy(np.stack([S["crops"][S["pos"][i]] for i in S["plan"][0]])).to(dev).unsqueeze(1)
    tt = torch.from_numpy(np.stack([S["heads"][S["pos"][i]] for i in S["plan"][0]]).astype(np.float32)).to(dev)
    for kind in ARMS:
        m, _ = make_reader80(kind, dev)
        m.train()
        seq, lg = m.forward_aux(xt)
        loss = vpc.ctc_batch(seq, S["pool"].values(S["plan"][0])) + AUX_W * aux_loss(lg, tt)
        loss.backward()
        one[kind] = bool(all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None) and torch.isfinite(loss).item())
    out["one_update_finite"] = one
    out["vram_peak_alloc_bytes_one_update"] = int(torch.cuda.max_memory_allocated()) if dev == "cuda" else 0
    ok = bool(out["init_state_equal"] and out["n_params_eq"] and out["init_differs_from_72B"] and out["pool_eq_numpy"] and out["forward_eq_forward_aux"]
              and out["aux_equal"] and out["uniform_height_G_eq_B"] and out["nonuniform_G_differs_from_B"] and all(one.values()))
    return out, ok


def run_arm80(kind, dev, S, ck_dir, steps, ckpts):
    """한 팔 학습 — 79차 run_arm 과 줄 단위로 같은 과정(매 step 배치 입력·CTC target 해시 누적). 다른 것은 시드 세 개와 리더 클래스뿐.
    1,000step 창 해시를 함께 남겨 두 팔이 어디서 갈리는지 볼 수 있게 한다."""
    rdr, init_sha = make_reader80(kind, dev)
    init_full = full_state_sha(rdr)
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(JITTER_SEED + cs.JIT_SLOTS)
    pool, pool_e = S["pool"], S["pool_e"]
    crops, heads, pos, wrows = S["crops"], S["heads"], S["pos"], S["wrows"]
    sx, sy, so = S["stroke_xs"], S["stroke_ys"], S["stroke_off"]
    h_in, h_tg, w_in, w_tg = hashlib.sha256(), hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    losses, auxs, shas, stats, win_in, win_tg = [], [], {}, Counter(), [], []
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
        tg = "|".join(pool.values(idx)).encode()
        h_in.update(xb.tobytes())
        h_tg.update(tg)
        w_in.update(xb.tobytes())
        w_tg.update(tg)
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
        if step % 1000 == 0:
            win_in.append(w_in.hexdigest())
            win_tg.append(w_tg.hexdigest())
            w_in, w_tg = hashlib.sha256(), hashlib.sha256()
        if step in ckpts:
            rdr.eval()
            path = ck_dir / f"RDR_{kind}_{step}.pt"
            torch.save(dict(state=clone_state(rdr), step=step, updates=updates, arm=kind, aux_w=AUX_W, input_hw=[160, 256],
                            seeds=dict(init=INIT_SEED, plan=PLAN_SEED, jitter=JITTER_SEED), pool=POOL_OF[kind]), path)
            rdr.train()
            shas[step] = dict(sha256=sha_file(path), seconds_since_start=round(time.perf_counter() - t_start, 1),
                              ctc_loss_window_mean_1000=round(float(np.mean(losses[-1000:])), 6),
                              aux_loss_window_mean_1000=round(float(np.mean(auxs[-1000:])), 6))
        if step % 2000 == 0:
            print(f"  {kind} {step}/{steps} ctc1000 {np.mean(losses[-1000:]):.4f} {round(time.perf_counter() - t_start, 1)}s", flush=True)
    return dict(arm=kind, pool=POOL_OF[kind], seeds=dict(init=INIT_SEED, plan=PLAN_SEED, jitter=JITTER_SEED, jit_slots=cs.JIT_SLOTS), aux_weight=AUX_W,
                updates=updates, init_sha256=init_sha, init_full_sha256=init_full, seconds=round(time.perf_counter() - t_start, 1),
                input_sha256=h_in.hexdigest(), target_sha256=h_tg.hexdigest(), input_sha256_per_1000=win_in, target_sha256_per_1000=win_tg,
                checkpoints={str(k): v for k, v in shas.items()},
                ctc_loss_window_means_1000=window_means(losses), aux_loss_window_means_1000=window_means(auxs),
                exposures=dict(stats), exposures_total=sum(stats[k] for k in ("gt", "jitter_kept", "fallback_gt")))


def assemble(smoke, dev, S, setup_gate, fx, fx_ok, arms, steps, extra_gate=None, prereg_sha=None):
    """스모크·정본 공용 기록 조립 — 두 팔 동치 관문(초기 텐서·배치 SHA·타깃 해시·노출·update 수)과 체크포인트를 한 곳에서 계산한다."""
    a, b = arms["B"], arms["G"]
    same = dict(init_full=a["init_full_sha256"] == b["init_full_sha256"], input=a["input_sha256"] == b["input_sha256"], target=a["target_sha256"] == b["target_sha256"],
                input_per_1000=a["input_sha256_per_1000"] == b["input_sha256_per_1000"], target_per_1000=a["target_sha256_per_1000"] == b["target_sha256_per_1000"],
                exposures=a["exposures"] == b["exposures"], updates=a["updates"] == b["updates"] == steps)
    ck_dir = D80 / "smoke80" / "ckpt" if smoke else D80 / "ckpt"
    ck_steps = [DRY] if smoke else [CKPT]
    gate = dict(setup=bool(setup_gate["passed"]), fixtures_ok=bool(fx_ok), arms_same=same, ckpts_saved=bool(all(
        str(c) in arms[k]["checkpoints"] and (ck_dir / f"RDR_{k}_{c}.pt").is_file() and arms[k]["checkpoints"][str(c)]["sha256"] == sha_file(ck_dir / f"RDR_{k}_{c}.pt")
        for k in ARMS for c in ck_steps)))
    if extra_gate:
        gate.update(extra_gate)
    gate["failed"] = [k for k, v in gate.items() if k not in ("failed", "arms_same") and v is not True] + [f"arms_same.{k}" for k, v in same.items() if v is not True]
    gate["passed"] = bool(not gate["failed"])
    return dict(scope=("80차 학습 스모크 — 새 시드 두 팔 200 update 건조 실행" if smoke else "80차 학습 — 새 시드 하나로 균등 평균 B·세로 구획 G 를 각각 10K 합성 전용 학습"),
                device=dev, smoke=smoke, gate=gate, setup_gate=setup_gate, fixtures=fx, arms=arms, prereg_sha256=prereg_sha,
                seconds=round(time.perf_counter() - T0, 1), created=time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cs.DEVICE = vpc.DEVICE = car.DEVICE = dev
    out, name = (D80 / "smoke80", "smoke80.json") if args.smoke else (D80, "train80.json")
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다")
    out.mkdir(parents=True, exist_ok=True)
    S, gate = setup80(dev)
    write_json(out / ("setup_gate80.json" if not args.smoke else "gate.json"), gate)
    print("setup gate", json.dumps({k: v for k, v in gate.items() if k != "setup72"}, ensure_ascii=False), flush=True)
    if not gate["passed"]:
        raise SystemExit("설정 관문 미통과 — 학습을 시작하지 않는다")
    fx, ok = fixtures80(dev, S)
    write_json(out / "fixtures.json", fx)
    print("fixtures", json.dumps({k: v for k, v in fx.items() if not isinstance(v, dict)}, ensure_ascii=False), flush=True)
    if not ok:
        raise SystemExit("스모크 미통과 — 학습하지 않는다")
    if args.smoke:
        (out / "ckpt").mkdir(exist_ok=True)
        dry = {k: run_arm80(k, dev, S, out / "ckpt", DRY, [DRY]) for k in ARMS}
        res = assemble(True, dev, S, gate, fx, ok, dry, DRY)
        write_json(out / name, res)
        print("smoke done", json.dumps(dict(passed=res["gate"]["passed"], failed=res["gate"]["failed"],
                                           ctc={k: dry[k]["ctc_loss_window_means_1000"] for k in ARMS}, exposures={k: dry[k]["exposures"] for k in ARMS}), ensure_ascii=False), flush=True)
        raise SystemExit(0 if res["gate"]["passed"] else 3)
    smoke_path = D80 / "smoke80" / "smoke80.json"
    if not smoke_path.is_file() or J(smoke_path)["gate"]["passed"] is not True:
        raise SystemExit("통과한 스모크 기록(smoke80/smoke80.json)이 없다 — 봉인하지 않는다")
    if (D80 / "prereg80.json").exists():
        raise SystemExit("prereg80.json 이 이미 있다 — 덮어쓰지 않는다")
    smoke = J(smoke_path)
    r72, r79 = J(D72 / "eval" / "reader72.json"), J(D79 / "eval" / "reader79.json")
    ref72 = r72["real_path"]["B"]["20000"]["datumo"]["positive"]
    assert (ref72["correct"], ref72["wrong"]) == (27, 29), "72차 B20K 저장 행이 카드의 27정답·29오답 과 다르다"
    hb = dict(script_sha256=sha_file(Path(__file__)), train_wide_glyph_72=sha_file(HERE / "train_wide_glyph_72.py"), wide_regions79=sha_file(HERE / "wide_regions79.py"),
              compare_scale_2k=sha_file(HERE / "compare_scale_2k.py"), candidate_paths_smoke=sha_file(HERE / "candidate_paths_smoke.py"),
              verify_path_contract_32=sha_file(HERE / "verify_path_contract_32.py"), certify_glyph_masks=sha_file(HERE / "certify_glyph_masks.py"),
              sel_2000=sha_file(HERE / "_diag" / "scale_2k_20261123" / "ckpt" / "SEL_2000.pt"), wide_inputs_npz_72=sha_file(D72 / "pool" / "wide_inputs.npz"),
              wide_pool_json_72=sha_file(D72 / "pool" / "wide_pool.json"), reader72_json=sha_file(D72 / "eval" / "reader72.json"),
              reader79_json=sha_file(D79 / "eval" / "reader79.json"), smoke80_json=sha_file(smoke_path))
    write_json(D80 / "prereg80.json", dict(
        scope="80차 학습 전 봉인 — 새 시드 하나(초기화 20261130·계획 20261201·지터 20261204)로 균등 평균 B 와 세로 구획 G 를 각각 10K 합성 전용 학습, 10K 한 점 짝 비교",
        constants=dict(steps=STEPS, ckpts=[CKPT], batch=cs.BATCH, jit_slots=cs.JIT_SLOTS, lr=cs.LR, aux_weight=AUX_W, input_hw=[160, 256], head_hw=[20, 32], ctc_T=32, chars=11,
                       optimizer="Adam(lr 상수) — 10K 까지 연속(같은 인스턴스)",
                       seeds=dict(init=INIT_SEED, plan=PLAN_SEED, jitter=JITTER_SEED, jitter_rng="random.Random(jitter_seed + jit_slots)"), pool=POOL_OF,
                       arm_class=dict(B="train_wide_glyph_72.WideReader", G="wide_regions79.RegionReader")),
        plan=dict(sha10k=S["plan_sha10k"], steps=STEPS, algorithm="cs.make_plan 과 같음(옛 시드로 72차 계획 sha 재현 — setup_gate80.plan_algorithm_eq_72)", n_train=len(S["tr_idx"]), n_val=len(S["va_idx"])),
        input_set=dict(wide_pool_json=hb["wide_pool_json_72"], wide_inputs_npz=hb["wide_inputs_npz_72"], rule=S["wpool"]["rule"], synthetic_split="72차 와 같은 train/val 분리"),
        judge=dict(main=JUDGE_MAIN, operational=JUDGE_OPS),
        reference_stored=dict(
            note="과거 시드 참고선 — 재추론하지 않는다. 79차 G10K 의 숫자는 재현 가설일 뿐 판정 기준이 아니다",
            b72_20k_datumo=dict(correct=ref72["correct"], wrong=ref72["wrong"]),
            b72_10k=dict(human553_exact=r72["human553"]["B"]["10000"]["raw"]["exact"], val280_exact=r72["synthetic_val280"]["B"]["10000"]["raw"]["exact"],
                         datumo=dict(correct=r72["real_path"]["B"]["10000"]["datumo"]["positive"]["correct"], wrong=r72["real_path"]["B"]["10000"]["datumo"]["positive"]["wrong"]),
                         dc238_positive=dict(correct=r72["real_path"]["B"]["10000"]["dc238"]["positive"]["correct"], wrong=r72["real_path"]["B"]["10000"]["dc238"]["positive"]["wrong"]),
                         negatives_confirmed=r72["negatives"]["B"]["10000"]["total_confirmed"]),
            g79_10k=dict(human553_exact=r79["human553"]["G_10000"]["raw"]["exact"], val280_exact=r79["synthetic_val280"]["G_10000"]["raw"]["exact"],
                         datumo=dict(correct=r79["real_path"]["G_10000"]["datumo"]["positive"]["correct"], wrong=r79["real_path"]["G_10000"]["datumo"]["positive"]["wrong"]),
                         dc238_positive=dict(correct=r79["real_path"]["G_10000"]["dc238"]["positive"]["correct"], wrong=r79["real_path"]["G_10000"]["dc238"]["positive"]["wrong"]),
                         negatives_confirmed=r79["negatives"]["G_10000"]["total_confirmed"])),
        setup_gate=gate, fixtures=fx,
        smoke=dict(file=str(smoke_path.relative_to(HERE)), passed=smoke["gate"]["passed"], arms={k: dict(init_full_sha256=smoke["arms"][k]["init_full_sha256"], input_sha256=smoke["arms"][k]["input_sha256"],
                     target_sha256=smoke["arms"][k]["target_sha256"], exposures=smoke["arms"][k]["exposures"]) for k in ARMS}),
        hash_bindings=hb, environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
        created=time.strftime("%Y-%m-%d %H:%M:%S")))
    print("prereg80 sealed", sha_file(D80 / "prereg80.json")[:16], flush=True)
    (D80 / "ckpt").mkdir(exist_ok=True)
    arms = {}
    for k in ARMS:
        arms[k] = run_arm80(k, dev, S, D80 / "ckpt", STEPS, [CKPT])
        write_json(D80 / f"train_{k}.json", arms[k])
        print(f"arm {k}: {arms[k]['updates']} updates {arms[k]['seconds']}s | ctc {arms[k]['ctc_loss_window_means_1000'][0]} → {arms[k]['ctc_loss_window_means_1000'][-1]}"
              f" | aux {arms[k]['aux_loss_window_means_1000'][0]} → {arms[k]['aux_loss_window_means_1000'][-1]}", flush=True)
    pre = J(D80 / "prereg80.json")
    extra = dict(smoke_passed=bool(smoke["gate"]["passed"] is True), plan_sha_eq_prereg=bool(S["plan_sha10k"] == pre["plan"]["sha10k"]),
                 input_set_eq_prereg=bool(sha_file(D72 / "pool" / "wide_inputs.npz") == pre["hash_bindings"]["wide_inputs_npz_72"]
                                          and sha_file(D72 / "pool" / "wide_pool.json") == pre["hash_bindings"]["wide_pool_json_72"]),
                 script_unchanged_since_seal=bool(sha_file(Path(__file__)) == pre["hash_bindings"]["script_sha256"]))
    res = assemble(False, dev, S, gate, fx, ok, arms, STEPS, extra_gate=extra, prereg_sha=sha_file(D80 / "prereg80.json"))
    write_json(D80 / name, res)
    print("gate", json.dumps({k: v for k, v in res["gate"].items() if k != "failed"}), "| failed", res["gate"]["failed"], "| seconds", res["seconds"], flush=True)
    raise SystemExit(0 if res["gate"]["passed"] else 3)


if __name__ == "__main__":
    main()
