"""63차 — 오프 짝 음성 감독 후보 B 학습 (2026-11-27).

Codex 2026-11-27 11:43 RESUMED(원문은 카드): "A=25차 REF 고정 저장, B=같은 train plan 4,000×8 중 정확히 10% 노출만 해당 슬롯의 동일 장면 오프 짝으로
바꾼다. 적용 슬롯은 적격 짝에서 결과를 보기 전에 결정적 해시로 봉인한다. 라벨은 해당 슬롯 혈당 object 전부 0, 크기와 배경순위 양성 항은
마스크한다. 양성 제외량 10%를 기록한다. … 모든 다른 슬롯·리더·변환·비율·학습 예산·문턱 고정, 보호 및 실촬 학습 노출 0. 기존 코드를
재사용하고 양성 경로 비트 동일·음성 두 항의 마스크·합성 label를 fixture로 확인. 조건 통과하면 한 번 학습하고 최종 인계."

슬롯·오프 프레임은 offpair_63.py 의 정본(prereg63.json·off_frames.npz·pairs63.json)이다. 학습 루프는 25차 train_rank_ab.train_arm('B') 와
같다(모델 SelectorWide·초기화·optimizer·게이트 BCE·크기 MSE·aux 0.01·4,000 update·저장 규약). 다른 것은 선택 슬롯의 입력 프레임과
그 슬롯의 항목(positive=False, box=None)뿐이다. 크기 손실(size_loss_at_gt_cell)은 원래부터 positive=False·box=None 항목을 건너뛴다.
aux(aux_loss_batch)는 box 없는 항목에서 gt_cell(None) 로 죽으므로 양성 항목만 넘긴다(= 마스크).

관문(전부 단언):
- 짝·봉인: pairs63.json·off_frames.npz·prereg63.json 해시, 봉인이 학습 전(training_done_before_seal=False)·정본(연기 아님),
  정확히 10% 가능(enough_for_exact_share), 선택 슬롯 (step,pos,i) 가 plan[step-1][pos]==i 이고 적격 짝.
- 25차 기록: REF B 체크포인트 해시·초기화 해시·배치 계획(d3.make_plan_seeded == cs.make_plan)·풀 파일 3종 해시·코드 4종 해시.
- fixture F1~F3 (정방향 1회, 학습 전 모델):
  F1 양성 경로 비트 동일 — 오프 슬롯 없는 배치의 입력 텐서·target·크기 손실·aux 손실이 25차 함수 결과와 torch.equal.
  F2 음성 두 항 마스크 — 오프 항목이 섞인 배치의 크기·aux 손실이 양성 항목만으로 계산한 값과 torch.equal.
  F3 합성 label — 오프 항목 target 전부 0, 양성 항목 target 은 25차 make_target 과 같다.
- F4 제어 동치: 선택 슬롯 0개로 250 update → 25차 B 250 체크포인트와 텐서 단위 동치. 다르면 B 를 학습하지 않고 멈춘다.

사용(assets_dev/train, melotts python -B -u):
  offpair_train_63.py --pairs _diag/offpair63_20261127 --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123 --pool _diag/scale_pool_20261123 --out <폴더> [--smoke]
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
import diagnose_selector_context_ab as dctx
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import train_rank_ab as tra
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, make_target, set_deterministic

HERE = Path(__file__).resolve().parent
SEED, CKPTS, DECIDED, W_AUX = tra.SEED, tra.CKPTS, tra.DECIDED, tra.W_AUX
CONTROL_STEPS = 250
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


def batch_input(pool, off_u8, by_idx, idx, flags):
    """배치 입력 (8,1,416,416) float32/255 — cs.frame_x 와 같은 산술. 오프 슬롯은 그 장면의 오프 프레임."""
    if not any(flags):
        return cs.frame_x(pool.frames_u8, idx)
    u8 = np.stack([off_u8[by_idx[i]] if f else pool.frames_u8[i] for i, f in zip(idx, flags)])
    return torch.from_numpy(u8).to(DEVICE).float().div(255).unsqueeze(1)


def batch_items(pool, idx, flags):
    """항목 — 양성은 25차 와 같은 dict, 오프 슬롯은 positive=False·box=None."""
    return [dict(positive=False, box=None, off=True) if f else dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i, f in zip(idx, flags)]


def losses(obj, sz, items, G):
    """25차 손실 — 게이트 BCE(오프 항목은 target 0 이 들어간다)·크기 MSE(positive=False 는 함수가 건너뜀)·aux(양성 항목만 넘긴다 = 마스크)."""
    pos = [k for k, b in enumerate(items) if b["positive"]]
    return (F.binary_cross_entropy_with_logits(obj.squeeze(1), torch.stack([make_target(b, G) for b in items]).to(DEVICE)),
            car.size_loss_at_gt_cell(sz, items, G),
            tra.aux_loss_batch(obj, items, G)[0] if len(pos) == len(items) else tra.aux_loss_batch(obj[pos], [items[k] for k in pos], G)[0])


def fixtures(pool, off_u8, by_idx, plan, off_at):
    """F1~F3 — 학습 전 모델로 정방향 2회. 전부 torch.equal (비트 동일)."""
    torch.manual_seed(SEED)
    sel = build_model().eval()
    out = {}
    with torch.no_grad():
        # F1 — 오프 슬롯이 없는 첫 배치: 입력·target·크기·aux 가 25차 함수 결과와 같다
        idx = plan[0]
        x_mine = batch_input(pool, off_u8, by_idx, idx, [False] * len(idx))
        items = batch_items(pool, idx, [False] * len(idx))
        x25 = cs.frame_x(pool.frames_u8, idx)
        items25 = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]
        obj25, sz25 = sel(x25)
        G = obj25.shape[-1]
        g25 = F.binary_cross_entropy_with_logits(obj25.squeeze(1), torch.stack([make_target(b, G) for b in items25]).to(DEVICE))
        g1, s1, a1 = losses(obj25, sz25, items, G)
        out["F1"] = dict(input_equal=bool(torch.equal(x_mine, x25)), target_equal=bool(torch.equal(torch.stack([make_target(b, G) for b in items]), torch.stack([make_target(b, G) for b in items25]))),
                         gate_equal=bool(torch.equal(g1, g25)), size_equal=bool(torch.equal(s1, car.size_loss_at_gt_cell(sz25, items25, G))),
                         aux_equal=bool(torch.equal(a1, tra.aux_loss_batch(obj25, items25, G)[0])))
        # F2/F3 — 오프 항목이 섞인 배치: 봉인의 첫 오프 슬롯이 든 배치. 봉인에 오프 슬롯이 없으면(연기) 적격 장면 하나를 인위 오프 슬롯으로
        k2 = next(((s, p) for s, b in enumerate(plan) for p, i in enumerate(b) if (s + 1, p) in off_at), None)
        if k2 is None:
            k2 = next(((s, p) for s, b in enumerate(plan) for p, i in enumerate(b) if i in by_idx), (0, 0))
        s_, p_ = k2
        idx2 = plan[s_]
        flags2 = [(s_ + 1, p) in off_at for p in range(len(idx2))]
        flags2[p_] = True
        items2 = batch_items(pool, idx2, flags2)
        obj2, sz2 = sel(batch_input(pool, off_u8, by_idx, idx2, flags2))
        g2, s2, a2 = losses(obj2, sz2, items2, G)
        pos = [j for j, b in enumerate(items2) if b["positive"]]
        s_pos, a_pos = car.size_loss_at_gt_cell(sz2[pos], [items2[j] for j in pos], G), tra.aux_loss_batch(obj2[pos], [items2[j] for j in pos], G)[0]
        tgt = torch.stack([make_target(b, G) for b in items2]).to(DEVICE)
        out["F2"] = dict(step=s_ + 1, pos=p_, n_off=int(sum(flags2)), size_equal=bool(torch.equal(s2, s_pos)), aux_equal=bool(torch.equal(a2, a_pos)))
        out["F3"] = dict(off_target_all_zero=bool(all(bool((tgt[j] == 0).all()) for j, b in enumerate(items2) if not b["positive"])),
                         pos_target_equal_25th=bool(all(torch.equal(tgt[j], make_target(b, G).to(DEVICE)) for j, b in enumerate(items2) if b["positive"])), n_pos=len(pos))
    ok = all(v for fx in out.values() for k, v in fx.items() if isinstance(v, bool))
    return dict(passed=ok, **out)


def train_arm(name, pool, plan, off_u8, by_idx, off_at, ck_dir, steps):
    """train_rank_ab.train_arm('B') 와 같은 루프 — 선택 슬롯(off_at: {(step,pos)})만 오프 프레임·음성 항목."""
    torch.manual_seed(SEED)
    sel = build_model()
    init_sha = dctx.params_sha(sel)
    opt = torch.optim.Adam(sel.parameters(), lr=cs.LR)
    ckpts = [c for c in CKPTS if c <= steps]
    shas, tshas, updates, n_off = {}, {}, 0, 0
    log = dict(gate=[], size=[], aux=[])
    for step, idx in enumerate(plan, 1):
        sel.train()
        flags = [(step, p) in off_at for p in range(len(idx))]
        x = batch_input(pool, off_u8, by_idx, idx, flags)
        obj, sz = sel(x)
        G = obj.shape[-1]
        items = batch_items(pool, idx, flags)
        loss_gate, loss_size, aux = losses(obj, sz, items, G)
        opt.zero_grad()
        (loss_gate + loss_size + W_AUX * aux).backward()
        opt.step()
        updates += 1
        n_off += sum(flags)
        log["gate"].append(float(loss_gate))
        log["size"].append(float(loss_size))
        log["aux"].append(float(aux))
        if step in ckpts:
            shas[step] = cs.save_ckpt(ck_dir / f"SEL_off{name}_{step}.pt", sel, dict(arm=f"off_{name}", aux_weight=W_AUX, step=step, updates=updates, off_slots=len(off_at)))
            tshas[step] = tensor_state_sha(sel)
    return shas, tshas, dict(updates=updates, init_params_sha256=init_sha, aux_weight=W_AUX, n_params=sum(p.numel() for p in sel.parameters()),
                             n_off_slots_in_run=sum(1 for k in off_at if k[0] <= steps), n_off_items_in_run=n_off, total_items_in_run=updates * cs.BATCH,
                             loss_window_means={k: dctx.window_means(v) for k, v in log.items() if v})


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def sha_file(path):
    return d3.sha_file(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", type=Path, required=True, help="offpair_63.py 의 정본 폴더(pairs63.json·off_frames.npz·prereg63.json)")
    ap.add_argument("--rank", type=Path, required=True, help="25차 실행 폴더(rank_ab.json·ckpt/SEL_rank_B_*.pt)")
    ap.add_argument("--run", type=Path, required=True, help="9차 2K 실행(scale_2k.json 의 풀 해시)")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="연기 검사 — 관문·fixture·제어·250 update 짜리 B 까지만(정본 짝·봉인 그대로), smoke 표시")
    args = ap.parse_args()
    for a in ("pairs", "rank", "run", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("control", "ckpt"):
        (out / sub).mkdir()
    import diagnose_bn_stats as dbn
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()
    steps = CONTROL_STEPS if args.smoke else DECIDED

    # ── 0) 관문: 짝·봉인·25차 기록·초기화·계획·슬롯 ──
    pairs = json.loads((args.pairs / "pairs63.json").read_text(encoding="utf-8"))
    pre = json.loads((args.pairs / "prereg63.json").read_text(encoding="utf-8"))
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    hb25 = rank["hash_bindings"]
    S = pairs["summary"]
    z = np.load(args.pairs / "off_frames.npz")
    off_idx = [int(v) for v in z["idx"]]
    off_u8 = np.ascontiguousarray(z["frames"])
    by_idx = {i: k for k, i in enumerate(off_idx)}
    ok_i = {r["i"] for r in pairs["rows"] if r["ok"]}
    from offpair_63 import eligible
    ok_rows = [r for r in pairs["rows"] if r["ok"]]
    gate = dict(
        pairs_nonsmoke_ok=bool(not pairs["smoke"]),
        # 적격 행은 검사 조건을 전부 만족하고, 행마다 ok 가 현행 규칙의 재판정과 같아야 한다(제외 행의 LCD 밖 구조 차이 합계는 0 이 아니다)
        pairs_checks_ok=bool(S["a_restore_all"] and S["meta_same_all"] and S["lb_same_params_all"] and S["n_eligible"] == len(ok_rows) == len(off_idx)
                             and all(r["checks"]["strokes_px"]["b"] == 0 for r in pairs["rows"])
                             and all(r["checks"]["outside_struct_px"] == 0 and abs(r["checks"]["seam_shift_median"]) <= 8 for r in ok_rows)
                             and all(r["ok"] == eligible(r["checks"])[0] for r in pairs["rows"])),
        frames_sha_ok=sha_file(args.pairs / "off_frames.npz") == pairs["files"]["off_frames_sha256"] == pre["inputs"]["off_frames_sha256"],
        seal_before_training_ok=bool(pre["training_done_before_seal"] is False),
        seal_nonsmoke_ok=bool(not pre["smoke"]),
        seal_exact_share_ok=bool(pre["slots"]["enough_for_exact_share"] and pre["slots"]["n_selected"] == pre["slots"]["n_target"] == int(np.floor(0.10 * pre["slots"]["n_total"]))),
        rank25_json_sha256=sha_file(args.rank / "rank_ab.json"),
        ref_b_sha_ok=all(sha_file(args.rank / "ckpt" / f"SEL_rank_B_{b}.pt") == rank["arms"]["B"]["checkpoint_sha256"][str(b)] for b in ((250,) if args.smoke else CKPTS)),
        ref_init_sha256=rank["arms"]["B"]["training"]["init_params_sha256"],
        pool_files_ok=(sha_file(args.pool / "pool.json") == prev["hash_bindings"]["pool_json_sha256"]
                       and sha_file(args.pool / "pool_inputs.npz") == prev["hash_bindings"]["pool_inputs_sha256"]
                       and sha_file(args.pool / "pool_grays.npz") == prev["hash_bindings"]["pool_grays_sha256"]),
        code_same_as_25th=dict(train_rank_ab=sha_file(HERE / "train_rank_ab.py") == hb25["script_sha256"],
                               diagnose_w_3seed=sha_file(HERE / "diagnose_w_3seed.py") == hb25["diagnose_w_3seed_sha256"],
                               compare_scale_2k=sha_file(HERE / "compare_scale_2k.py") == hb25["compare_scale_2k_sha256"],
                               diagnose_selector_wide_ab=sha_file(HERE / "diagnose_selector_wide_ab.py") == hb25["diagnose_selector_wide_ab_sha256"]),
        offpair_py_sha256=sha_file(HERE / "offpair_63.py"), prereg63_sha256=sha_file(args.pairs / "prereg63.json"), pairs63_sha256=sha_file(args.pairs / "pairs63.json"))
    pool = cs.Pool(args.pool)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    plan_full = d3.make_plan_seeded(tr_idx, DECIDED, SEED)
    assert plan_full == cs.make_plan(tr_idx, DECIDED), "배치 계획이 cs.make_plan 과 다르다"
    plan_hash = hashlib.sha256(json.dumps(plan_full).encode()).hexdigest()
    plan = plan_full[:steps]
    sel_ = pre["slots"]["selected"]
    off_at = {(s["step"], s["pos"]): s["i"] for s in sel_}
    # 봉인 재현: 적격 슬롯 전부에서 같은 해시 순서로 다시 고르면 봉인과 같은가
    from offpair_63 import select_slots
    slots_elig = [(s, p, int(i)) for s, b in enumerate(plan_full, 1) for p, i in enumerate(b) if int(i) in ok_i]
    again, _n = select_slots(slots_elig, 4000 * len(plan_full[0]))
    sealed = [(s["step"], s["pos"], s["i"]) for s in sel_]
    gate.update(n_train=len(tr_idx), plan_sha256=plan_hash, plan_hash_ok=plan_hash == pre["inputs"].get("plan_sha256"),
                plan_steps=len(plan), n_off_slots=len(off_at), n_off_slots_in_run=sum(1 for k in off_at if k[0] <= steps),
                slots_valid=all(plan_full[s["step"] - 1][s["pos"]] == s["i"] and s["i"] in ok_i and s["i"] in by_idx for s in sel_),
                slots_reproduce_seal=(again == sealed), n_eligible_pairs=len(ok_i), n_total_slots=pre["slots"]["n_total"])
    gate["slots_ok"] = bool(gate["slots_valid"] and gate["slots_reproduce_seal"] and len(off_at) == len(sel_) == pre["slots"]["n_selected"] and len(sealed) == pre["slots"]["n_selected"])
    torch.manual_seed(SEED)
    sel0 = build_model()
    gate["init_params_sha256"] = dctx.params_sha(sel0)
    gate["init_sha_ok"] = gate["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"]
    del sel0
    skip = {"seal_nonsmoke_ok", "seal_exact_share_ok"} if args.smoke else set()      # 연기 검사(정본 짝·봉인 그대로)는 이 두 '정본' 조건만 건너뛴다
    flags = {k: v for k, v in gate.items() if k.endswith("_ok") and k not in skip and k != "slots_ok"} | {"slots_ok": gate["slots_ok"]}
    gate["passed"] = bool(all(flags.values()) and all(gate["code_same_as_25th"].values()) and gate["plan_hash_ok"])
    write_json(out / "gate.json", gate)
    print("gate", json.dumps(dict(passed=gate["passed"], failed=[k for k, v in flags.items() if not v] + ([] if gate["plan_hash_ok"] else ["plan_hash"]) + ([] if all(gate["code_same_as_25th"].values()) else ["code"]),
                                 n_off_slots=gate["n_off_slots"], in_run=gate["n_off_slots_in_run"], n_eligible_pairs=gate["n_eligible_pairs"], exact=pre["slots"]["n_selected"]), ensure_ascii=False), flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — gate.json 참조. 추측하지 않고 멈춘다.")

    # ── 1) fixture F1~F3 (학습 전 모델) ──
    fx = fixtures(pool, off_u8, by_idx, plan, off_at)
    gate["fixtures"] = fx
    gate["passed"] = gate["passed"] and fx["passed"]
    write_json(out / "gate.json", gate)
    print("fixtures", json.dumps(fx, ensure_ascii=False), flush=True)
    if not fx["passed"]:
        raise SystemExit("fixture 미통과 — B 를 학습하지 않고 handoff (gate.json)")

    # ── 2) 제어 동치(행동 증명): 오프 슬롯 0개 250 update 가 25차 B 250 과 텐서 단위로 같은가 ──
    ref250 = torch.load(args.rank / "ckpt" / "SEL_rank_B_250.pt", map_location="cpu")["state"]
    _shas_c, _tshas_c, info_c = train_arm("C0", pool, plan[:CONTROL_STEPS], off_u8, by_idx, set(), out / "control", CONTROL_STEPS)
    st = torch.load(out / "control" / "SEL_offC0_250.pt", map_location="cpu")["state"]
    gate["parity_control"] = dict(name="C0(오프 슬롯 0개, 같은 코드)", tensors_identical_to_25th_B_250=bool(same_state(st, ref250)), init_params_sha256=info_c["init_params_sha256"])
    gate["passed"] = gate["passed"] and gate["parity_control"]["tensors_identical_to_25th_B_250"]
    write_json(out / "gate.json", gate)
    print(f"control C0: tensors == 25th B 250 → {gate['parity_control']['tensors_identical_to_25th_B_250']}", flush=True)
    if not gate["parity_control"]["tensors_identical_to_25th_B_250"]:
        write_json(out / "parity_failed.json", dict(gate=gate))
        raise SystemExit("제어 C0(오프 슬롯 0개)가 25차 B 250 과 텐서 단위로 같지 않다 — B 를 학습하지 않고 handoff (parity_failed.json)")

    # ── 3) B 학습 — 봉인 슬롯만 오프 짝, 같은 배치·4,000 update ──
    shas_b, tshas_b, info_b = train_arm("B", pool, plan, off_u8, by_idx, off_at, out / "ckpt", steps)
    res = dict(scope="63차 오프 짝 음성 감독 후보 B 학습 — 25차 B 레시피(구조·초기화·배치·손실·4,000 update·aux 0.01) + train plan 노출 10% 슬롯을 동일 장면의 오프 짝으로 교체(object 0, 크기·aux 마스크)",
               smoke=bool(args.smoke), device=DEVICE, gate=gate, steps=steps,
               design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, ckpts=[c for c in CKPTS if c <= steps], aux_weight=W_AUX, model="SelectorWide(enc·obj·size·ctx dilation(4,4)) — 25차 와 같다",
                           training=pre["training"], slots={k: v for k, v in pre["slots"].items() if k != "selected"}, pairs=dict(n_eligible_pairs=len(ok_i), exclusion_reasons=S["exclusion_reasons"])),
               arms=dict(B=dict(training=info_b, checkpoint_sha256={str(k): v for k, v in shas_b.items()}, checkpoint_tensor_sha256={str(k): v for k, v in tshas_b.items()})),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), offpair_py_sha256=sha_file(HERE / "offpair_63.py"), pairs63_sha256=sha_file(args.pairs / "pairs63.json"),
                                  off_frames_npz_sha256=sha_file(args.pairs / "off_frames.npz"), prereg63_sha256=sha_file(args.pairs / "prereg63.json"),
                                  rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"), pool_json_sha256=sha_file(args.pool / "pool.json"), pool_inputs_sha256=sha_file(args.pool / "pool_inputs.npz")),
               environment=dict(python=platform.python_version(), torch=torch.__version__, gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None)),
               seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "train63.json", res)
    print(json.dumps(dict(smoke=res["smoke"], updates=info_b["updates"], off_slots_in_run=info_b["n_off_slots_in_run"], off_items=info_b["n_off_items_in_run"],
                          total_items=info_b["total_items_in_run"], gate_loss=info_b["loss_window_means"]["gate"], size_loss=info_b["loss_window_means"]["size"],
                          b_sha=shas_b.get(steps, "")[:12], seconds=res["seconds"]), ensure_ascii=False), flush=True)
    print("out", out / "train63.json", sha_file(out / "train63.json")[:16], flush=True)


if __name__ == "__main__":
    main()
