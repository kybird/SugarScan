"""62차 — LCD 내부 미세 명암 진폭 축 후보 B 학습 (2026-11-27).

Codex 2026-11-27 10:52 RESUMED(원문은 카드): "A=25차 REF×고정 r5k, A 저장 행 재사용. B=동일 train split·장면 순서·초기화·4,000 update·배치·손실·
해상도·판독기·게이트. … 416에서 LCD 전체의 픽셀별 평균 0 독립 Gaussian(σ=2.0)을 기존 장면별 25%에 한 번 고정 적용한다."
변형 프레임은 lcd_noise_62.py 의 정본(noise_frames.npz, 계약 통과)이다. 여기서는 25차 train_rank_ab.train_arm('B') 와 같은 루프로
학습하되 입력 프레임만 선택 장면(396장)을 변형 프레임으로 바꾼다. 모델은 25차 와 같은 SelectorWide — 구조·손실·하이퍼는 그대로.

관문(전부 단언):
- 변형: noise62.json 관문 통과·정본(연기 아님)·프레임 파일 해시·선택 장면이 train split.
- 25차 기록: REF B 체크포인트 해시·초기화 해시·배치 계획(d3.make_plan_seeded == cs.make_plan)·풀 파일 3종 해시·코드 4종 해시.
- 동치 대조(행동 증명): 같은 코드로 원본 프레임(변형 없음) 250 update 를 돌린 텐서가 25차 B 의 SEL_rank_B_250.pt 와 텐서 단위로 같아야 한다.
  다르면 B 를 학습하지 않고 멈춘다.
- 입력: 선택 장면 396장만 원본과 다르고 나머지(1,189장)는 비트 동일.

사용(assets_dev/train, melotts python -B -u):
  lcd_train_62.py --noise _diag/noise62_20261127 --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123 --pool _diag/scale_pool_20261123 --out <폴더> [--smoke]
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_context_ab as dctx
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import train_rank_ab as tra
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, make_target, set_deterministic

HERE = Path(__file__).resolve().parent
SEED, CKPTS, DECIDED, W_AUX = tra.SEED, tra.CKPTS, tra.DECIDED, tra.W_AUX
CONTROL_STEPS = 250                                     # 25차 B 체크포인트 250 이 있는 가장 짧은 지점
DEVICE = cs.DEVICE


def build_model():
    """25차 train_arm 과 같은 순서로 모듈을 만든다(.manual_seed 는 호출자가 직전에)."""
    base, _rdr = CandidateBSelector().to(DEVICE), CandidateBReader().to(DEVICE)
    return dw.SelectorWide(base, (4, 4), (4, 4)).to(DEVICE)


def tensor_state_sha(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def same_state(state_new, state_ref):
    return set(state_new) == set(state_ref) and all(torch.equal(state_new[k].cpu(), state_ref[k].cpu()) for k in state_ref)


def train_arm(name, frames, pool, plan, ck_dir, steps):
    """train_rank_ab.train_arm('B') 와 같은 루프(초기화·optimizer·손실·저장 규약) — 입력 프레임 배열만 인자."""
    torch.manual_seed(SEED)
    sel = build_model()
    init_sha = dctx.params_sha(sel)
    opt = torch.optim.Adam(sel.parameters(), lr=cs.LR)
    ckpts = [c for c in CKPTS if c <= steps]
    shas, tshas, updates = {}, {}, 0
    log = dict(gate=[], size=[], aux=[])
    for step, idx in enumerate(plan, 1):
        sel.train()
        obj, sz = sel(cs.frame_x(frames, idx))
        G = obj.shape[-1]
        items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]
        target = torch.stack([make_target(b, G) for b in items]).to(DEVICE)
        loss_gate = F.binary_cross_entropy_with_logits(obj.squeeze(1), target)
        loss_size = car.size_loss_at_gt_cell(sz, items, G)
        aux, _kept = tra.aux_loss_batch(obj, items, G)
        opt.zero_grad()
        (loss_gate + loss_size + W_AUX * aux).backward()
        opt.step()
        updates += 1
        log["gate"].append(float(loss_gate))
        log["size"].append(float(loss_size))
        log["aux"].append(float(aux))
        if step in ckpts:
            shas[step] = cs.save_ckpt(ck_dir / f"SEL_noise{name}_{step}.pt", sel, dict(arm=f"noise_{name}", aux_weight=W_AUX, step=step, updates=updates))
            tshas[step] = tensor_state_sha(sel)
    return shas, tshas, dict(updates=updates, init_params_sha256=init_sha, aux_weight=W_AUX, n_params=sum(p.numel() for p in sel.parameters()),
                             loss_window_means={k: dctx.window_means(v) for k, v in log.items() if v})


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def sha_file(path):
    return d3.sha_file(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--noise", type=Path, required=True, help="lcd_noise_62.py 의 정본 폴더(noise62.json·noise_frames.npz·prereg62.json)")
    ap.add_argument("--rank", type=Path, required=True, help="25차 실행 폴더(rank_ab.json·ckpt/SEL_rank_B_*.pt)")
    ap.add_argument("--run", type=Path, required=True, help="9차 2K 실행(scale_2k.json 의 풀 해시)")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="연기 검사 — 관문·제어·250 update 짜리 B 까지만, smoke 표시")
    args = ap.parse_args()
    for a in ("noise", "rank", "run", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("control", "ckpt"):
        (out / sub).mkdir()
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()
    steps = CONTROL_STEPS if args.smoke else DECIDED

    # ── 0) 관문: 변형·25차 기록·초기화·계획·픽셀 ──
    nz = json.loads((args.noise / "noise62.json").read_text(encoding="utf-8"))
    pre = json.loads((args.noise / "prereg62.json").read_text(encoding="utf-8"))
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    hb25 = rank["hash_bindings"]
    gate = dict(
        noise_nonsmoke_ok=bool(not nz["smoke"] and not pre["smoke"]),
        noise_gate_ok=bool(nz["gate"]["passed"]),
        noise_frames_sha_ok=sha_file(args.noise / "noise_frames.npz") == nz["hash_bindings"]["noise_frames_npz_sha256"] == nz["files"]["noise_frames_sha256"],
        noise_prereg_sha_ok=sha_file(args.noise / "prereg62.json") == nz["hash_bindings"]["prereg62_sha256"],
        noise_script_sha_ok=sha_file(HERE / "lcd_noise_62.py") == nz["hash_bindings"]["script_sha256"],
        rank25_json_sha256=sha_file(args.rank / "rank_ab.json"),
        ref_b_sha_ok=all(sha_file(args.rank / "ckpt" / f"SEL_rank_B_{b}.pt") == rank["arms"]["B"]["checkpoint_sha256"][str(b)]
                         for b in ((250,) if args.smoke else CKPTS)),
        ref_init_sha256=rank["arms"]["B"]["training"]["init_params_sha256"],
        pool_files_ok=(sha_file(args.pool / "pool.json") == prev["hash_bindings"]["pool_json_sha256"]
                       and sha_file(args.pool / "pool_inputs.npz") == prev["hash_bindings"]["pool_inputs_sha256"]
                       and sha_file(args.pool / "pool_grays.npz") == prev["hash_bindings"]["pool_grays_sha256"]),
        code_same_as_25th=dict(train_rank_ab=sha_file(HERE / "train_rank_ab.py") == hb25["script_sha256"],
                               diagnose_w_3seed=sha_file(HERE / "diagnose_w_3seed.py") == hb25["diagnose_w_3seed_sha256"],
                               compare_scale_2k=sha_file(HERE / "compare_scale_2k.py") == hb25["compare_scale_2k_sha256"],
                               diagnose_selector_wide_ab=sha_file(HERE / "diagnose_selector_wide_ab.py") == hb25["diagnose_selector_wide_ab_sha256"]))
    pool = cs.Pool(args.pool)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    plan_full = d3.make_plan_seeded(tr_idx, DECIDED, SEED)
    assert plan_full == cs.make_plan(tr_idx, DECIDED), "배치 계획이 cs.make_plan 과 다르다"
    plan_hash = hashlib.sha256(json.dumps(plan_full).encode()).hexdigest()
    plan = plan_full[:steps]
    z = np.load(args.noise / "noise_frames.npz")
    n_idx, n_frames = [int(v) for v in z["idx"]], np.ascontiguousarray(z["frames"])
    tr_set = set(tr_idx)
    sel_seal = [s["i"] for s in pre["selection"]["selected"]]
    gate.update(
        n_train=len(tr_idx), plan_sha256=plan_hash, plan_steps=len(plan), plan_first_batch=plan[0],
        noise_selected_ok=(sorted(n_idx) == sorted(sel_seal) and len(n_idx) == pre["selection"]["n_selected"] == int(np.floor(0.25 * len(tr_idx)))
                           and all(i in tr_set for i in n_idx) and n_frames.shape == (len(n_idx), 416, 416) and n_frames.dtype == np.uint8),
        n_noise=len(n_idx), noise_exposure_items=int(sum(1 for b in plan for i in b if i in set(n_idx))))
    frames_b = pool.frames_u8.copy()
    frames_b[n_idx] = n_frames
    other = np.array([i for i in tr_idx if i not in set(n_idx)])
    gate["input_identity"] = dict(n_changed=int(sum(not np.array_equal(frames_b[i], pool.frames_u8[i]) for i in n_idx)),
                                  n_unchanged_train=int(sum(np.array_equal(frames_b[i], pool.frames_u8[i]) for i in other)),
                                  n_train=len(tr_idx), n_val_untouched=int(sum(np.array_equal(frames_b[r["i"]], pool.frames_u8[r["i"]]) for r in pool.rows if r["split"] == "val")))
    torch.manual_seed(SEED)
    sel0 = build_model()
    gate["init_params_sha256"] = dctx.params_sha(sel0)
    gate["init_sha_ok"] = gate["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"]
    del sel0
    ii = gate["input_identity"]
    gate["input_identity_ok"] = bool(ii["n_changed"] == len(n_idx) and ii["n_unchanged_train"] == len(other) and ii["n_val_untouched"] == 280)
    gate["passed"] = bool(gate["noise_nonsmoke_ok"] and gate["noise_gate_ok"] and gate["noise_frames_sha_ok"] and gate["noise_prereg_sha_ok"] and gate["noise_script_sha_ok"]
                          and gate["ref_b_sha_ok"] and gate["pool_files_ok"] and gate["init_sha_ok"] and gate["noise_selected_ok"] and gate["input_identity_ok"])
    write_json(out / "gate.json", gate)
    print("gate", json.dumps(dict(passed=gate["passed"], noise_ok=gate["noise_gate_ok"], frames_ok=gate["noise_frames_sha_ok"], init_ok=gate["init_sha_ok"], pool_ok=gate["pool_files_ok"],
                                 ref_ok=gate["ref_b_sha_ok"], selected_ok=gate["noise_selected_ok"], input=gate["input_identity"], code=gate["code_same_as_25th"],
                                 n_noise=gate["n_noise"], exposure=gate["noise_exposure_items"]), ensure_ascii=False), flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — gate.json 참조. 추측하지 않고 멈춘다.")

    # ── 1) 동치 대조(행동 증명): 원본 프레임 250 update 가 25차 B 250 과 텐서 단위로 같은가 ──
    ref250 = torch.load(args.rank / "ckpt" / "SEL_rank_B_250.pt", map_location="cpu")["state"]
    _shas_c, _tshas_c, info_c = train_arm("C0", pool.frames_u8, pool, plan[:CONTROL_STEPS], out / "control", CONTROL_STEPS)
    st = torch.load(out / "control" / "SEL_noiseC0_250.pt", map_location="cpu")["state"]
    gate["parity_control"] = dict(name="C0(변형 없음, 같은 코드)", tensors_identical_to_25th_B_250=bool(same_state(st, ref250)), init_params_sha256=info_c["init_params_sha256"])
    gate["passed"] = gate["passed"] and gate["parity_control"]["tensors_identical_to_25th_B_250"]
    write_json(out / "gate.json", gate)
    print(f"control C0: tensors == 25th B 250 → {gate['parity_control']['tensors_identical_to_25th_B_250']}", flush=True)
    if not gate["parity_control"]["tensors_identical_to_25th_B_250"]:
        write_json(out / "parity_failed.json", dict(gate=gate))
        raise SystemExit("제어 C0(변형 없음)가 25차 B 250 과 텐서 단위로 같지 않다 — B 를 학습하지 않고 handoff (parity_failed.json)")

    # ── 2) B 학습 — 선택 25% 장면만 변형 프레임, 같은 배치·4,000 update ──
    shas_b, tshas_b, info_b = train_arm("B", frames_b, pool, plan, out / "ckpt", steps)
    res = dict(scope="62차 LCD 내부 미세 명암 진폭 축 후보 B 학습 — 25차 B 레시피(구조·초기화·배치·순서·4,000 update·aux 0.01) + train 장면 25% 의 416 입력에 σ=2.0 잡음",
               smoke=bool(args.smoke), device=DEVICE, gate=gate, steps=steps,
               design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, ckpts=[c for c in CKPTS if c <= steps], aux_weight=W_AUX, model="SelectorWide(enc·obj·size·ctx dilation(4,4)) — 25차 와 같다",
                           noise=nz["transform"], n_noise_scenes=len(n_idx), noise_exposure_items=gate["noise_exposure_items"]),
               arms=dict(B=dict(training=info_b, checkpoint_sha256={str(k): v for k, v in shas_b.items()}, checkpoint_tensor_sha256={str(k): v for k, v in tshas_b.items()})),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), noise62_json_sha256=sha_file(args.noise / "noise62.json"), noise_frames_npz_sha256=sha_file(args.noise / "noise_frames.npz"),
                                  noise_py_sha256=sha_file(HERE / "lcd_noise_62.py"), rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"),
                                  pool_json_sha256=sha_file(args.pool / "pool.json"), pool_inputs_sha256=sha_file(args.pool / "pool_inputs.npz")),
               environment=dict(python=platform.python_version(), torch=torch.__version__, gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None)),
               seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "train62.json", res)
    print(json.dumps(dict(smoke=res["smoke"], updates=info_b["updates"], gate_loss=info_b["loss_window_means"]["gate"], size_loss=info_b["loss_window_means"]["size"],
                          aux_loss=info_b["loss_window_means"]["aux"], b_sha=shas_b.get(steps, "")[:12], seconds=res["seconds"]), ensure_ascii=False), flush=True)
    print("out", out / "train62.json", sha_file(out / "train62.json")[:16], flush=True)


if __name__ == "__main__":
    main()
