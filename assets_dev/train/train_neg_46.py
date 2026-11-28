"""46차 — 혈당 없는 합성 장면 음성 신호를 넣은 검출기 학습 (2026-11-26). 4K 단일 새 팔, REF = 24차 rank B 4K 재사용.

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 10:35 RESUMED(원문):
"4K 단일 새 팔. REF는 25차 B×r5k를 재사용. 기존 rank B의 양성 배치 순서·초기화·aux=.01·4K·optimizer·시드·양성 BN 업데이트를 고정.
각 4번째 스텝에 음성 1장의 raw score map 최댓값 logit을 softplus로 누르는 항을 가중치 0.01로 더한다. 음성 순전파만 BN running
mean/var·카운터를 고정(eval 통계지만 autograd는 유지), 음성에 size loss 없음. 음성 인덱스 결정적 순환, 음성으로 인한 양성
텐서/배치/BN 경로 변경이 없는지 확인. w=0 스모크의 짧은 저장 체크포인트 텐서 동치와 음성 loss 경사 유무를 확인한 뒤 실행한다.
명목 비중이나 가중치는 실험점 1개이고 현재 정답으로 취급하지 않는다."

모드:
  smoke — w_neg=0.0, --steps(기본 1,000). 음성을 매 4스텝 순전파하되 가중치 0 으로 학습하고 250/500/1000 체크포인트를
          24차 rank B(_diag/rank_ab_20261125/ckpt/SEL_rank_B_{s}.pt)와 텐서·파일 SHA 로 대조(팔 이름도 B 로 저장해 파일까지 같아야 한다).
          이어서 음성 항의 경사 유무·음성 순전파가 BN 버퍼를 바꾸지 않는지를 초깃값 선택자로 잰다.
  full  — w_neg=0.01, 4,000스텝, 팔 이름 Z46N.

관문(학습 전): A 재사용 기록 대조(43차 관문 스냅샷)·원본 캐시 3종 = 9차 기록·음성 기록(neg46.json passed, npz SHA, seed 가 풀과 겹치지
않음, 프레임 u8 SHA 전 행 동치)·배치 계획 = 기록. 학습 뒤 초기 파라미터 SHA = 24차 B.

사용(assets_dev/train, melotts python -B -u):
  train_neg_46.py --mode smoke --orig _diag/scale_pool_20261123 --neg _diag/neg46_20261126 --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123
      --contract _diag/confuse_39_contract_20261125 --train39 _diag/confuse_39_train_20261125 --gate43 _diag/zoom_43_20261126 --out <새 폴더> [--steps 1000]
  train_neg_46.py --mode full  (같은 인자) --out <새 폴더>
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import train_rank_ab as tra
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, make_target, set_deterministic
from zoom_a_gate_43 import local_closure

HERE = Path(__file__).resolve().parent
SEED, W_AUX = tra.SEED, tra.W_AUX
EVERY, W_NEG = 4, 0.01
PK = {"pool.json": "pool_json_sha256", "pool_inputs.npz": "pool_inputs_sha256", "pool_grays.npz": "pool_grays_sha256"}
CODE6 = (("train_rank_ab", "24th"), ("diagnose_w_3seed", "24th"), ("compare_scale_2k", "24th"), ("diagnose_selector_wide_ab", "24th"),
         ("candidate_paths_smoke", "9th"), ("compare_ab_real_path", "9th"))


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def tensor_state_sha(path):
    st = torch.load(path, map_location="cpu")["state"]
    h = hashlib.sha256()
    for k in sorted(st):
        h.update(k.encode())
        h.update(np.ascontiguousarray(st[k].numpy()).tobytes())
    return h.hexdigest()


def train_neg_arm(name, w_neg, pool, plan, neg_u8, out_dir, steps):
    """train_rank_ab.train_arm 의 양성 루프 그대로 + 매 EVERY 스텝 음성 1장(BN 은 eval 통계·autograd 유지, size loss 없음)."""
    torch.manual_seed(SEED)
    base, _rdr = CandidateBSelector().to(d3.DEVICE), CandidateBReader().to(d3.DEVICE)
    sel = dw.SelectorWide(base, (4, 4), (4, 4)).to(d3.DEVICE)
    init_sha = dw.dctx.params_sha(sel)
    opt = torch.optim.Adam(sel.parameters(), lr=cs.LR)
    n_neg = len(neg_u8)
    shas, updates = {}, 0
    gate_l, size_l, aux_l, neg_l, neg_idx = [], [], [], [], []
    for step, idx in enumerate(plan, 1):
        sel.train()
        obj, sz = sel(cs.frame_x(pool.frames_u8, idx))
        G = obj.shape[-1]
        items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]
        target = torch.stack([make_target(b, G) for b in items]).to(d3.DEVICE)
        loss_gate = F.binary_cross_entropy_with_logits(obj.squeeze(1), target)
        loss_size = car.size_loss_at_gt_cell(sz, items, G)
        aux, _kept = tra.aux_loss_batch(obj, items, G)
        loss = loss_gate + loss_size + W_AUX * aux
        if step % EVERY == 0:
            k = (step // EVERY - 1) % n_neg                    # 결정적 순환
            sel.eval()                                        # BN running mean/var·카운터 고정(autograd 는 유지)
            nobj, _nsz = sel(cs.frame_x(neg_u8, [k]))
            sel.train()
            nl = F.softplus(nobj[:, 0].amax(dim=(1, 2))).mean()   # raw score map 최댓값 logit 을 softplus 로
            loss = loss + w_neg * nl
            neg_l.append(float(nl))
            neg_idx.append(k)
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        gate_l.append(float(loss_gate))
        size_l.append(float(loss_size))
        aux_l.append(float(aux))
        if step in tra.CKPTS:
            shas[step] = cs.save_ckpt(out_dir / f"SEL_rank_{name}_{step}.pt", sel, dict(arm=f"rank_{name}", aux_weight=W_AUX, step=step, updates=updates))
    use = np.bincount(np.asarray(neg_idx, np.int64), minlength=n_neg) if neg_idx else np.zeros(n_neg, np.int64)
    return shas, dict(updates=updates, init_params_sha256=init_sha, aux_weight=W_AUX, neg_weight=w_neg, neg_every=EVERY, n_neg=n_neg,
                      gate_loss_window_means=dw.dctx.window_means(gate_l), size_loss_window_means=dw.dctx.window_means(size_l),
                      aux_loss_window_means=dw.dctx.window_means(aux_l), neg_loss_window_means=dw.dctx.window_means(neg_l),
                      neg_used=len(neg_idx), neg_use_min=int(use.min()), neg_use_max=int(use.max()), neg_unused=int((use == 0).sum()),
                      neg_first8=neg_idx[:8])


def neg_grad_check(neg_u8):
    """초깃값 선택자에서 음성 1장: 음성 항의 경사가 파라미터에 있는가, 음성 순전파가 BN 버퍼(running stats·counter)를 바꾸는가."""
    torch.manual_seed(SEED)
    base, _rdr = CandidateBSelector().to(d3.DEVICE), CandidateBReader().to(d3.DEVICE)
    sel = dw.SelectorWide(base, (4, 4), (4, 4)).to(d3.DEVICE)
    sel.eval()
    before = {k: v.detach().clone() for k, v in sel.state_dict().items()}
    obj, _sz = sel(cs.frame_x(neg_u8, [0]))
    nl = F.softplus(obj[:, 0].amax(dim=(1, 2))).mean()
    sel.zero_grad()
    nl.backward()
    g = {n: float(p.grad.norm()) for n, p in sel.named_parameters() if p.grad is not None}
    after = sel.state_dict()
    buffers = [n for n, p in sel.named_modules() if isinstance(p, torch.nn.BatchNorm2d)]
    return dict(neg_loss=float(nl), max_logit=float(obj[:, 0].max()), n_param_tensors=len(g), n_with_nonzero_grad=sum(1 for v in g.values() if v > 0),
                total_grad_norm=float(np.sqrt(sum(v * v for v in g.values()))),
                top=[(n, round(v, 6)) for n, v in sorted(g.items(), key=lambda kv: -kv[1])[:10]],
                state_changed_by_negative_forward=[k for k in before if not torch.equal(before[k], after[k])],
                bn_modules=len(buffers))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--orig", type=Path, required=True)
    ap.add_argument("--neg", type=Path, required=True, help="neg_scenes_46.py 출력 폴더")
    ap.add_argument("--rank", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--train39", type=Path, required=True)
    ap.add_argument("--gate43", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1000, help="smoke 전용")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    dev = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    steps = tra.DECIDED if args.mode == "full" else args.steps
    name = "Z46N" if args.mode == "full" else "B"
    w_neg = W_NEG if args.mode == "full" else 0.0
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    con = json.loads((args.contract / "train39.json").read_text(encoding="utf-8"))
    t39 = json.loads((args.train39 / "train39.json").read_text(encoding="utf-8"))
    g43 = json.loads((args.gate43 / "gate_a_reuse.json").read_text(encoding="utf-8"))
    neg = json.loads((args.neg / "neg46.json").read_text(encoding="utf-8"))
    res = dict(scope="46차 음성 신호 팔 학습 — rank B 양성 루프 고정 + 매 4스텝 음성 1장 softplus(max logit)", mode=args.mode, device=dev,
               design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, steps=steps, aux_weight=W_AUX, neg_weight=w_neg, neg_every=EVERY, decided=tra.DECIDED,
                           ckpts=[c for c in tra.CKPTS if c <= steps]), arms={})
    now = lambda n: sha_file(HERE / f"{n}.py")
    rec24 = {k[: -len("_sha256")]: v for k, v in rank["hash_bindings"].items() if k.endswith("_sha256")}
    rec24["train_rank_ab"] = rank["hash_bindings"]["script_sha256"]
    rec9 = {k[: -len("_sha256")]: v for k, v in prev["hash_bindings"].items() if k.endswith("_sha256")}
    closure = {m: dict(snapshot=g43["code"][m]["sha256"], now=sha_file(HERE / f"{m}.py")) for m in local_closure("train_rank_ab")}
    code6 = {m: (rec24[m] if r == "24th" else rec9[m]) == now(m) for m, r in CODE6}
    a_ck = args.rank / "ckpt" / "SEL_rank_B_4000.pt"
    pool3 = {k: sha_file(args.orig / f) == prev["hash_bindings"][k] for k, f in PK.items()}
    a_reuse = dict(pool3=pool3, code6=code6, a_ckpt_sha_ok=sha_file(a_ck) == rank["arms"]["B"]["checkpoint_sha256"]["4000"],
                   closure_changed_since_gate=[m for m, v in closure.items() if v["snapshot"] != v["now"]],
                   contract_passed=bool(con["contract"]["passed"] and all(v["tensor_identical"] and v["file_sha_match"] for v in con["contract"]["checkpoints"].values())))
    a_reuse["ok"] = bool(all(pool3.values()) and all(code6.values()) and a_reuse["a_ckpt_sha_ok"] and not a_reuse["closure_changed_since_gate"] and a_reuse["contract_passed"])
    z = np.load(args.neg / "neg46.npz")
    frames = z["frames_u8"]
    pool = cs.Pool(args.orig.resolve())
    neg_seeds = {int(r["seed"]) for r in neg["rows"]}
    neg_g = dict(record_passed=bool(neg["passed"] and neg["n"]), n_frames=int(len(frames)), n_record=int(neg["n"]), shape=list(frames.shape), dtype=str(frames.dtype),
                 shape_ok=bool(frames.ndim == 4 and frames.shape[1:] == (416, 416) and frames.dtype == np.uint8 and len(frames) <= 384),
                 npz_sha_ok=sha_file(args.neg / "neg46.npz") == neg["hash_bindings"]["neg46_npz"],
                 seeds_disjoint_from_pool=not (neg_seeds & {int(r["seed"]) for r in pool.rows}),
                 frame_sha_ok=sum(hashlib.sha256(frames[int(r["i"])].tobytes()).hexdigest() == r["frame_u8_sha256"] for r in neg["rows"]) == len(neg["rows"]),
                 fail_reasons=neg["fail_scenes"], candidates=neg["composition"]["candidates"])
    neg_g["ok"] = bool(neg_g["record_passed"] and neg_g["shape_ok"] and neg_g["npz_sha_ok"] and neg_g["seeds_disjoint_from_pool"] and neg_g["frame_sha_ok"])
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    plan = d3.make_plan_seeded(tr_idx, steps, SEED)
    plan_g = dict(n_train=len(tr_idx), seeded_equals_make_plan=bool(plan == cs.make_plan(tr_idx, steps)), first_batch=plan[0],
                  first_batch_equals_train39=bool(plan[0] == t39["init_identical"]["plan_first_batch"]))
    gate = dict(a_reuse=a_reuse, negatives=neg_g, plan=plan_g)
    gate["passed"] = bool(a_reuse["ok"] and neg_g["ok"] and plan_g["seeded_equals_make_plan"] and plan_g["first_batch_equals_train39"])
    res["gate"] = gate
    write_json(out / "train46.json", res)
    print(f"gate a_reuse={a_reuse['ok']} negatives={neg_g['ok']} plan={plan_g} passed={gate['passed']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 학습하지 않는다 (train46.json)")
    shas, info = train_neg_arm(name, w_neg, pool, plan, frames, out / "ckpt", steps)
    res["arms"][name] = dict(training=info, checkpoint_sha256={str(c): v for c, v in shas.items()},
                             checkpoint_tensor_sha256={str(c): tensor_state_sha(out / "ckpt" / f"SEL_rank_{name}_{c}.pt") for c in shas})
    res["init_identical"] = dict(vs_24th_B=info["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"], train_scene_count=len(tr_idx), plan_first_batch=plan[0])
    if args.mode == "smoke":
        cmp = {str(c): dict(tensor_identical=d3.same_state(torch.load(out / "ckpt" / f"SEL_rank_B_{c}.pt", map_location=dev)["state"],
                                                           torch.load(args.rank / "ckpt" / f"SEL_rank_B_{c}.pt", map_location=dev)["state"]),
                            file_sha_match=shas[c] == sha_file(args.rank / "ckpt" / f"SEL_rank_B_{c}.pt"),
                            tensor_sha_new=tensor_state_sha(out / "ckpt" / f"SEL_rank_B_{c}.pt"), tensor_sha_24=tensor_state_sha(args.rank / "ckpt" / f"SEL_rank_B_{c}.pt")) for c in shas}
        res["w0_smoke"] = dict(checkpoints=cmp, neg_weight=w_neg, neg_forwarded=info["neg_used"])
        res["w0_smoke"]["passed"] = bool(cmp and all(v["tensor_identical"] and v["file_sha_match"] for v in cmp.values()) and res["init_identical"]["vs_24th_B"] and info["neg_used"] == steps // EVERY)
        res["neg_grad_check"] = neg_grad_check(frames)
        ng = res["neg_grad_check"]
        ng["passed"] = bool(ng["n_with_nonzero_grad"] > 0 and not ng["state_changed_by_negative_forward"])
        write_json(out / "train46.json", res)
        print(json.dumps(dict(w0_smoke=cmp, w0_passed=res["w0_smoke"]["passed"], grad_check=ng, seconds=round(time.perf_counter() - t0, 1)), ensure_ascii=False), flush=True)
        if not (res["w0_smoke"]["passed"] and ng["passed"]):
            raise SystemExit("w=0 스모크 동치 또는 음성 경사 검사 미통과 — 전량 학습 전 handoff (train46.json)")
        return
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), train_rank_ab_sha256=now("train_rank_ab"), diagnose_w_3seed_sha256=now("diagnose_w_3seed"),
                                compare_scale_2k_sha256=now("compare_scale_2k"), zoom_a_gate_43_sha256=now("zoom_a_gate_43"), synth_panel_sha256=neg["hash_bindings"]["synth_panel_sha256"],
                                neg_scenes_46_sha256=neg["hash_bindings"]["script_sha256"], neg46_json_sha256=sha_file(args.neg / "neg46.json"),
                                neg46_npz_sha256=sha_file(args.neg / "neg46.npz"),
                                orig={k: sha_file(args.orig / k) for k in PK}, rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"))
    res["not_claimed"] = ["앱 변경", "채택", "실촬 학습", "게이트·리더 변경", "다른 음성 비중·가중치·시드", "REF 재학습"]
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "train46.json", res)
    print(json.dumps(dict(init=res["init_identical"], seconds=res["seconds"], shas={c: v[:12] for c, v in res["arms"][name]["checkpoint_sha256"].items() if c in ("1000", "4000")},
                          gate=info["gate_loss_window_means"][:4], neg=info["neg_loss_window_means"], neg_used=info["neg_used"], neg_use=[info["neg_use_min"], info["neg_use_max"]],
                          neg_unused=info["neg_unused"], sha256=sha_file(out / "train46.json")), ensure_ascii=False), flush=True)
    if not res["init_identical"]["vs_24th_B"]:
        raise SystemExit("초기 파라미터가 24차 B 와 다르다 — 비교 전 handoff")


if __name__ == "__main__":
    main()
