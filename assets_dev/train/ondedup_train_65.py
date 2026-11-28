"""65차 — 64차 A64 의 추가 양성 슬롯 3,200개를 '같은 배치 안에 같은 장면이 없도록' 재배치한 C 팔 학습 (2026-11-27).

검토자 발급 카드 "같은 배치의 합성 장면 중복 노출 효과를 평가한다"(2026-11-27 20:24, 원문은 카드): "64차의 A64 추가 양성 3,200개를 동일한 배치
크기와 동일한 추가 슬롯 위치에 재배치하는 C 팔 하나를 평가한다. C의 추가 프레임/GT 라벨은 A64와 정확히 같은 장면 ID 멀티셋을 사용한다. 매 step
원래 8개를 순서와 바이트까지 보존하고, 추가 슬롯끼리와 해당 step 원래 8슬롯 사이에 같은 장면 ID가 없도록 결정적 배정(고정 시드 및 안정 순서)한다.
새 장면 추가, 장면별 노출 횟수 변경, 재렌더 없음. … 봉인에서 기본 슬롯·추가 좌표·장면별 빈도·배치 크기 분포·배치 내 중복·전체 35,200 노출을 A64와
대조한다. 제약 해가 없으면 조건 완화 없이 근거로 handoff한다. 학습 전 기존 A64 스모크 제어 및 C 1 update 스모크, 입력 해시·세팅 봉인. 동일 4,000
update·초기화·시드·LR·optimizer·손실·리더·전처리·게이트. … 정본은 assets_dev/train/_diag/on_dedup65_20261127."

학습 루프·모델·손실·입력 관문은 offpair_train_64 의 것을 그대로 쓰고, 이 스크립트의 루프가 64차 A64 를 재현하는지를 250 update 제어(저장된 A64 250
체크포인트와 텐서 동치)로 먼저 확인한다. 배정은 ondedup_assign_65.solve 다.

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  ondedup_train_65.py --mode seal  --pairs _diag/offpair63_20261127 --add64 _diag/offpair_add64_20261127 --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123 --pool _diag/scale_pool_20261123 --out <폴더> [--smoke]
  ondedup_train_65.py --mode train (같은 인자) --out <폴더>/train --seal <폴더>/prereg65.json [--smoke]
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_selector_context_ab as dctx
import offpair_train_64 as t64
import verify_path_contract_32 as vpc
from candidate_paths_smoke import make_target, set_deterministic
from offpair_train_64 import CKPTS, DECIDED, DEVICE, SEED, W_AUX, build_model, extras_by_step, input_gate, losses, same_state, sha_file, tensor_state_sha, to_tensor, write_json
from ondedup_assign_65 import SEED65, checks, solve

HERE = Path(__file__).resolve().parent
CONTROL_STEPS = 250
C = "C"                                                    # 이 카드에서 새로 학습하는 팔의 이름
sys.setrecursionlimit(100000)
CANON = lambda d: json.dumps({str(k): [int(x) for x in v] for k, v in sorted(d.items())}, sort_keys=True).encode()


def assign(plan_full, sealed):
    """A64 의 추가 슬롯(봉인)을 같은 배치 크기·같은 장면 멀티셋으로 재배치한다. 해가 없으면 (None, 근거)."""
    ex_a = extras_by_step(sealed)
    demand = {s: len(v) for s, v in ex_a.items()}
    supply = [i for v in ex_a.values() for _p, i in v]
    st = {}
    ex_c = solve(plan_full, demand, supply, seed=SEED65, stats=st)
    if ex_c is None:
        return None, dict(feasible=False, **st), ex_a
    return ex_c, dict(feasible=True, **st), ex_a


def cpu_checks(pool, plan, ex_c, ex_a):
    """전 step — 장면 ID 로: C 배치 안 중복 0, 추가 슬롯은 train 장면·box 있음, A64 는 추가 슬롯마다 그 step 기본 슬롯의 중복."""
    c_bad = a_dup = c_in_base = c_rep = n_extra = 0
    for step, base in enumerate(plan, 1):
        ids_b = [int(i) for i in base]
        ec = [int(i) for i in ex_c.get(step, [])]
        ea = [int(i) for _p, i in ex_a.get(step, [])]
        n_extra += len(ec)
        c_bad += int(len(set(ids_b) | set(ec)) != len(ids_b) + len(ec))
        c_in_base += sum(1 for i in ec if i in ids_b)
        c_rep += int(len(ec) != len(set(ec)))
        a_dup += sum(1 for i in ea if i in ids_b) + (len(ea) - len(set(ea)))
    ok_box = all(pool.rows[i]["split"] == "train" and pool.rows[i]["gt_box_letterbox"] and pool.frames_u8[i].shape == (416, 416) and pool.frames_u8[i].dtype == np.uint8
                 for v in ex_c.values() for i in v)
    return dict(n_steps=len(plan), c_steps_with_in_batch_duplicate=c_bad, c_extras_inside_base=c_in_base, c_extras_repeated_in_step=c_rep,
                a64_in_batch_duplicates=a_dup, n_extras=n_extra, c_extras_are_train_scenes_with_box_and_u8_416=bool(ok_box),
                c_total_exposures=int(sum(len(b) for b in plan)) + n_extra, base_exposures=int(sum(len(b) for b in plan)))


def gpu_fixture(pool, plan, ex_c, ex_a):
    """가장 큰 배치 step — A64·C 텐서의 앞 8슬롯이 torch.equal, C 추가 항목은 모두 양성·target 같음, C 1 update 스모크(메모리·손실)."""
    step = max(ex_c, key=lambda s: (len(ex_c[s]), -s))
    base = [int(i) for i in plan[step - 1]]
    ec, ea = [int(i) for i in ex_c[step]], [int(i) for _p, i in ex_a[step]]
    out = dict(step=step, n_extra=len(ec), batch_size=len(base) + len(ec), c_extra_scenes=ec, a64_extra_scenes=ea)
    with torch.no_grad():
        torch.manual_seed(SEED)
        sel = build_model().eval()
        xc, xa = to_tensor(np.stack([pool.frames_u8[i] for i in base + ec])), to_tensor(np.stack([pool.frames_u8[i] for i in base + ea]))
        items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in base + ec]
        obj, sz = sel(xc)
        G = obj.shape[-1]
        tgt = torch.stack([make_target(b, G) for b in items]).to(DEVICE)
        out.update(base8_tensor_equal=bool(torch.equal(xc[:len(base)], xa[:len(base)])), n_extra_rows_differing_from_a64=int(sum(not torch.equal(xc[len(base) + k], xa[len(base) + k]) for k in range(len(ec)))),
                   c_items_all_positive_with_box=bool(all(b["positive"] and b["box"] for b in items)), c_targets_all_set=bool(all(float(t.max()) == 1.0 for t in tgt)),
                   c_targets_equal_make_target=bool(all(torch.equal(tgt[k], make_target(items[k], G).to(DEVICE)) for k in range(len(items)))))
        g, s_, a = losses(obj, sz, items, G)
        out["c_loss_before_training"] = dict(gate=float(g), size=float(s_), aux=float(a))
    smoke = {}
    for name, ex, ids in (("A64", ex_a, base + ea), ("C", ex_c, base + ec)):
        torch.manual_seed(SEED)
        m = build_model()
        opt = torch.optim.Adam(m.parameters(), lr=cs.LR)
        it = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in ids]
        x = to_tensor(np.stack([pool.frames_u8[i] for i in ids]))
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        m.train()
        obj, sz = m(x)
        g, s_, a = losses(obj, sz, it, obj.shape[-1])
        opt.zero_grad()
        (g + s_ + W_AUX * a).backward()
        opt.step()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        smoke[name] = dict(batch_size=int(x.shape[0]), loss=dict(gate=float(g), size=float(s_), aux=float(a)), seconds=round(time.perf_counter() - t0, 4),
                          peak_alloc_bytes=(int(torch.cuda.max_memory_allocated()) if DEVICE == "cuda" else None),
                          peak_reserved_bytes=(int(torch.cuda.max_memory_reserved()) if DEVICE == "cuda" else None))
    out["smoke_one_update"] = smoke
    return out


def run_arm(name, pool, plan, ex, ck_dir, steps):
    """64차 학습 루프와 같다(초기화·optimizer·손실·저장 규약). 한 step 배치 = 원래 8슬롯 + ex[step](모두 양성 ON)."""
    torch.manual_seed(SEED)
    sel = build_model()
    init_sha = dctx.params_sha(sel)
    opt = torch.optim.Adam(sel.parameters(), lr=cs.LR)
    ckpts = [c for c in CKPTS if c <= steps]
    shas, tshas, updates, n_base, n_extra = {}, {}, 0, 0, 0
    log = dict(gate=[], size=[], aux=[])
    for step, base in enumerate(plan, 1):
        sel.train()
        ids = [int(i) for i in base] + [int(i) for i in ex.get(step, [])]
        x = to_tensor(np.stack([pool.frames_u8[i] for i in ids]))
        obj, sz = sel(x)
        G = obj.shape[-1]
        items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in ids]
        loss_gate, loss_size, aux = losses(obj, sz, items, G)
        opt.zero_grad()
        (loss_gate + loss_size + W_AUX * aux).backward()
        opt.step()
        updates += 1
        n_base += len(base)
        n_extra += len(ids) - len(base)
        log["gate"].append(float(loss_gate))
        log["size"].append(float(loss_size))
        log["aux"].append(float(aux))
        if step in ckpts:
            shas[step] = cs.save_ckpt(ck_dir / f"SEL_{name}_{step}.pt", sel, dict(arm=name, aux_weight=W_AUX, step=step, updates=updates, extra_slots_in_run=n_extra))
            tshas[step] = tensor_state_sha(sel)
    return shas, tshas, dict(updates=updates, init_params_sha256=init_sha, aux_weight=W_AUX, n_params=sum(p.numel() for p in sel.parameters()),
                             base_items_in_run=n_base, n_extra_on_items_in_run=n_extra, n_extra_off_items_in_run=0, total_items_in_run=n_base + n_extra,
                             loss_window_means={k: dctx.window_means(v) for k, v in log.items() if v})

def common_inputs(args):
    """64차 학습 자의 입력 관문(63차 짝·봉인·25차 기록) + 64차 봉인·학습 기록·A64 체크포인트 해시."""
    ctx = input_gate(args, 4000)
    g = ctx["gate"]
    pre64 = json.loads((args.add64 / "prereg64.json").read_text(encoding="utf-8"))
    tr64 = json.loads((args.add64 / "train" / "train64.json").read_text(encoding="utf-8"))
    ck = lambda arm, s: args.add64 / "train" / "ckpt" / f"SEL_add{arm}_{s}.pt"
    g65 = dict(
        train64_gate_ok=bool(tr64["gate"]["passed"] and tr64["seal"]["checks"]["passed"] and not tr64["smoke"]),
        prereg64_sha_ok=bool(sha_file(args.add64 / "prereg64.json") == tr64["seal"]["sha256"] == tr64["hash_bindings"]["prereg64_sha256"]),
        seal64_inputs_same_as_now=bool(all(tr64["hash_bindings"].get(k) == v for k, v in pre64["inputs"].items())),
        a64_ckpt_sha_ok={str(s): bool(sha_file(ck("A64", s)) == tr64["arms"]["A64"]["checkpoint_sha256"][str(s)]) for s in (250, 4000)},
        a64_sealed_slots_ok=bool(pre64["slots"]["n_selected"] == len(ctx["sealed"]) == 3200
                                 and pre64["slots"]["selected_sha256"] == hashlib.sha256(json.dumps(ctx["sealed"]).encode()).hexdigest()),
        a64_init_ok=bool(tr64["arms"]["A64"]["training"]["init_params_sha256"] == g["ref_init_sha256"] and tr64["arms"]["A64"]["training"]["total_items_in_run"] == 35200),
        hashes=dict(g["hashes"], plan_sha256=g["plan_sha256"], prereg64_sha256=sha_file(args.add64 / "prereg64.json"), train64_json_sha256=sha_file(args.add64 / "train" / "train64.json"),
                    a64_250_sha256=sha_file(ck("A64", 250)), a64_4000_sha256=sha_file(ck("A64", 4000)), script_sha256=sha_file(Path(__file__)),
                    assign_py_sha256=sha_file(HERE / "ondedup_assign_65.py"), train64_py_sha256=sha_file(HERE / "offpair_train_64.py")))
    return ctx, g65


def seal(args, steps):
    """학습 전 봉인 prereg65.json — 입력 관문·배정(해 없으면 중단)·전 step 대조·GPU fixture·초기화·A64 250 제어·세팅·판정 조건."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "prereg65.json").exists():
        raise SystemExit("봉인이 이미 있다 — 덮어쓰지 않는다. 다시 묶으려면 다른 폴더.")
    (out / "control").mkdir()
    t0 = time.perf_counter()
    ctx, g65 = common_inputs(args)
    gate = dict(round64={k: v for k, v in ctx["gate"].items() if k != "hashes"}, round65={k: v for k, v in g65.items() if k != "hashes"})
    write_json(out / "gate.json", gate)
    ok65 = bool(g65["train64_gate_ok"] and g65["prereg64_sha_ok"] and g65["seal64_inputs_same_as_now"] and g65["a64_sealed_slots_ok"] and g65["a64_init_ok"] and all(g65["a64_ckpt_sha_ok"].values()))
    print("gate", json.dumps(dict(round64=ctx["gate"]["passed"], round65=ok65, a64_ckpt=g65["a64_ckpt_sha_ok"])), flush=True)
    if not (ctx["gate"]["passed"] and ok65):
        raise SystemExit("gate failed - see gate.json (no training)")
    pool, plan_full, sealed = ctx["pool"], ctx["plan_full"], ctx["sealed"]
    ex_c, st, ex_a = assign(plan_full, sealed)
    if ex_c is None:                                       # 제약 해가 없다 — 조건을 완화하지 않고 멈춘다(handoff 근거)
        write_json(out / "infeasible.json", dict(stats=st, n_units=sum(len(v) for v in ex_a.values()), n_steps_with_demand=len(ex_a), gate=gate))
        raise SystemExit("NO FEASIBLE ASSIGNMENT - see infeasible.json (handoff with this evidence, no relaxation)")
    chk = checks(plan_full, ex_c, ex_a, len(plan_full))
    cpu = cpu_checks(pool, plan_full, ex_c, ex_a)
    assign_sha = hashlib.sha256(CANON(ex_c)).hexdigest()
    print("assign", json.dumps(dict(stats=st, sha256=assign_sha[:16], c_dup_steps=cpu["c_steps_with_in_batch_duplicate"], a64_dup=cpu["a64_in_batch_duplicates"],
                                    c_extras=cpu["n_extras"], hist=chk["per_scene_exposure_hist"]), ensure_ascii=False), flush=True)
    assign_ok = bool(chk["steps_with_extras_equal"] and chk["batch_size_per_step_equal"] and chk["extra_multiset_equal"] and chk["per_scene_exposure_hist_equal"]
                     and chk["c_in_batch_duplicates"] == 0 and chk["a64_in_batch_duplicates"] == 3200 and chk["c_extras_inside_base"] == 0 and chk["c_extras_repeated_in_step"] == 0
                     and chk["base_in_batch_duplicates"] == 0 and chk["n_extras"] == 3200 and chk["c_total_exposures"] == chk["a64_total_exposures"] == 35200
                     and cpu["c_steps_with_in_batch_duplicate"] == 0 and cpu["c_extras_inside_base"] == 0 and cpu["c_extras_repeated_in_step"] == 0 and cpu["a64_in_batch_duplicates"] == 3200
                     and cpu["n_extras"] == 3200 and cpu["c_total_exposures"] == 35200 and cpu["c_extras_are_train_scenes_with_box_and_u8_416"])
    fx = gpu_fixture(pool, plan_full, ex_c, ex_a)
    print("fixture", json.dumps(fx, ensure_ascii=False), flush=True)
    fx_ok = bool(fx["base8_tensor_equal"] and fx["c_items_all_positive_with_box"] and fx["c_targets_all_set"] and fx["c_targets_equal_make_target"]
                 and fx["n_extra_rows_differing_from_a64"] == fx["n_extra"])
    torch.manual_seed(SEED)
    init_sha = dctx.params_sha(build_model())
    init_ok = bool(init_sha == ctx["gate"]["ref_init_sha256"])
    # 제어: 이 스크립트의 루프로 A64 의 추가 슬롯을 250 update 돌리면 64차 A64 250 체크포인트와 텐서가 같아야 한다
    _s, _t, info_c = run_arm("ctrlA64", pool, plan_full[:CONTROL_STEPS], {s: [i for _p, i in v] for s, v in ex_a.items() if s <= CONTROL_STEPS}, out / "control", CONTROL_STEPS)
    control = dict(name="ctrlA64: this loop + A64 extra slots, 250 update", steps=CONTROL_STEPS,
                   tensors_identical_to_64th_A64_250=bool(same_state(torch.load(out / "control" / "SEL_ctrlA64_250.pt", map_location="cpu")["state"],
                                                                     torch.load(args.add64 / "train" / "ckpt" / "SEL_addA64_250.pt", map_location="cpu")["state"])),
                   init_params_sha256=info_c["init_params_sha256"], checkpoint_sha256=_s, checkpoint_tensor_sha256=_t)
    prereg = dict(
        round="65차", sealed_at=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.smoke), n_train_steps=steps, training_done_before_seal=False,
        source="검토자 발급 카드 '같은 배치의 합성 장면 중복 노출 효과를 평가한다'(2026-11-27 20:24) — 원문은 카드",
        inputs=g65["hashes"], gate=gate,
        assignment=dict(rule=f"A64 추가 슬롯의 장면 ID 멀티셋을 같은 step 별 개수(배치 크기)로, 배치 안(추가끼리·기본 8슬롯과) 같은 장면이 없게 결정적으로 배정 — "
                             f"ondedup_assign_65.solve(시드 {SEED65}: 정렬 뒤 고정 시드 셔플, 유닛마다 결정적 출발 step, 필요하면 교체 사슬). 추가 슬롯 위치 = 기본 8 뒤.",
                        seed=SEED65, stats=st, sha256=assign_sha, a64_slots_sha256=hashlib.sha256(CANON({s: [i for _p, i in v] for s, v in ex_a.items()})).hexdigest(),
                        checks=chk, cpu=cpu, first_steps={str(s): ex_c[s] for s in sorted(ex_c)[:5]}),
        fixture=fx, init=dict(C=init_sha, equal_25th=init_ok, ref=ctx["gate"]["ref_init_sha256"]), control=control,
        settings=dict(seed=SEED, lr=cs.LR, optimizer="Adam", model="SelectorWide — 25차 와 같다", loss="게이트 BCE + 크기 MSE(size_loss_at_gt_cell) + 0.01 x aux(aux_loss_batch)",
                      updates=steps, ckpts=[c for c in CKPTS if c <= steps], base_exposures=cpu["base_exposures"], extra_slots=cpu["n_extras"], exposures=cpu["c_total_exposures"],
                      training_loop="ondedup_train_65.run_arm (offpair_train_64.train_arm 과 같은 연산 — 제어 ctrlA64 로 확인)"),
        comparators=dict(A64="주 비교 — 같은 35,200 노출·같은 장면 멀티셋, 추가 슬롯이 그 step 기본 슬롯의 중복(3,200)", REF="운영 비교선(25차 B 4,000, 43차 저장 행, 32,000 노출)",
                         B64="참조(같은 예산, 추가 슬롯 OFF, 64차 저장 행)"),
        eval_criteria=dict(
            source="카드: C의 Datumo 정확 확정과 위치 관문이 모두 A64보다 증가하고 Datumo 오확정이 늘지 않는지를 판정하고, DC238·val280·보호 음성 회귀 및 REF 도달 여부를 별도로 적는다.",
            e1="주 비교 값 정답: C Datumo 정답 확정 > A64", e2="주 비교 위치: 사람 밴드 553장 top1 IoU>=.50 게이트 통과 C > A64", e3="주 비교 오답 증가 없음: C Datumo 오답 확정 <= A64",
            rule="e1~e3 전부 참이어야 판정 통과, 하나라도 거짓이면 미충족 — 조건을 스스로 완화하지 않는다.",
            reported_separately="DC238 양성 정답·오답, val280 정답·오답·관문 거절, 보호 음성 종별 관문 통과·음성 확정의 A64 대비 회귀 여부와 REF 도달 여부(C>=REF), B64 참조. "
                                "C 차이는 동일 장면 노출의 배치 내 배치 방식에 대한 증거이며, REF 미회복만으로 배치 크기나 LR을 원인으로 확정하지 않는다. aux 로그는 softplus 손실 평균이며 gradient를 직접 측정한 수치가 아니다.",
            evaluation="63/64차 와 같은 평가 자(lcd_eval_62 score_val·score_neg·score_real)·코호트·좌표·실경로·r5k. C 만 순전파 장면당 1회, A64·B64·REF 는 저장 행 재사용(재추론 0)."))
    prereg["passed"] = bool(assign_ok and fx_ok and init_ok and control["tensors_identical_to_64th_A64_250"])
    write_json(out / "prereg65.json", prereg)
    print(json.dumps(dict(seal="prereg65.json", passed=prereg["passed"], sha256=sha_file(out / "prereg65.json"), smoke=prereg["smoke"], n_train_steps=steps,
                          assign_ok=assign_ok, fixture_ok=fx_ok, init_ok=init_ok, control=control["tensors_identical_to_64th_A64_250"], seconds=round(time.perf_counter() - t0, 1)),
                     ensure_ascii=False), flush=True)
    if not prereg["passed"]:
        raise SystemExit("seal failed - no training (prereg65.json)")


def train(args, steps):
    """봉인 대조 뒤 C 팔을 학습한다(train65.json 이 이미 있으면 덮어쓰지 않는다)."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train65.json").exists():
        raise SystemExit("train65.json 이 이미 있다 — 완료된 학습을 덮어쓰지 않는다.")
    (out / "ckpt").mkdir(exist_ok=True)
    t0 = time.perf_counter()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    sl = json.loads(args.seal.read_text(encoding="utf-8"))
    ctx, g65 = common_inputs(args)
    ex_c, _st, _ex_a = assign(ctx["plan_full"], ctx["sealed"])
    now = g65["hashes"]
    chk = dict(
        seal_passed=bool(sl.get("passed") is True),
        seal_smoke_matches=bool(sl.get("smoke") == bool(args.smoke)),
        seal_steps_match=bool(sl.get("n_train_steps") == steps),
        seal_inputs_same=bool(set(sl["inputs"]) == set(now) and all(sl["inputs"][k] == v for k, v in now.items())),
        seal_assignment_same=bool(ex_c is not None and hashlib.sha256(CANON(ex_c)).hexdigest() == sl["assignment"]["sha256"]))
    chk["passed"] = bool(all(chk.values()))
    write_json(out / "gate.json", dict(round64={k: v for k, v in ctx["gate"].items() if k != "hashes"}, round65={k: v for k, v in g65.items() if k != "hashes"},
                                       seal_checks=chk, started_at=started_at, seal_file=str(args.seal), seal_sha256=sha_file(args.seal)))
    print("seal_checks", json.dumps(chk), flush=True)
    if not chk["passed"]:
        raise SystemExit("seal mismatch - no training (gate.json)")
    plan = ctx["plan_full"][:steps]
    exc = {s: v for s, v in ex_c.items() if s <= steps}
    shas, tshas, info = run_arm(C, ctx["pool"], plan, exc, out / "ckpt", steps)
    ckpts = [c for c in CKPTS if c <= steps]
    ident = {}
    for c in ckpts:                                        # 기록(관문 아님): C 가 A64·B64·REF 와 다른가
        st_ = lambda p: torch.load(p, map_location="cpu")["state"]
        ident[str(c)] = dict(C_vs_A64=same_state(st_(out / "ckpt" / f"SEL_C_{c}.pt"), st_(args.add64 / "train" / "ckpt" / f"SEL_addA64_{c}.pt")),
                             C_vs_B64=same_state(st_(out / "ckpt" / f"SEL_C_{c}.pt"), st_(args.add64 / "train" / "ckpt" / f"SEL_addB64_{c}.pt")),
                             C_vs_REF=same_state(st_(out / "ckpt" / f"SEL_C_{c}.pt"), st_(args.rank / "ckpt" / f"SEL_rank_B_{c}.pt")))
    res = dict(scope="65차 64차 A64 의 추가 양성 슬롯을 배치 내 중복 없이 재배치한 C 팔 학습 — 25차 B 레시피(구조·초기화·optimizer·손실·4,000 update·aux 0.01)",
               device=DEVICE, smoke=bool(args.smoke), started_at=started_at, steps=steps,
               seal=dict(file=str(args.seal), sha256=sha_file(args.seal), sealed_at=sl["sealed_at"], smoke=sl["smoke"], checks=chk),
               gate=dict(round64={k: v for k, v in ctx["gate"].items() if k != "hashes"}, round65={k: v for k, v in g65.items() if k != "hashes"}),
               assignment=dict(sha256=sl["assignment"]["sha256"], seed=SEED65, n_extra_slots_in_run=sum(len(v) for v in exc.values())),
               arms={C: dict(arm=C, training=info, checkpoint_sha256={str(k): v for k, v in shas.items()}, checkpoint_tensor_sha256={str(k): v for k, v in tshas.items()})},
               tensor_identity=ident, hash_bindings=dict(now, prereg65_sha256=sha_file(args.seal)),
               environment=dict(python=platform.python_version(), torch=torch.__version__, gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None)),
               seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "train65.json", res)
    print(json.dumps(dict(out="train65.json", smoke=res["smoke"], seconds=res["seconds"], updates=info["updates"], items=info["total_items_in_run"],
                          extra=info["n_extra_on_items_in_run"], c_sha=shas[steps][:16], c_tensor=tshas[steps][:16], tensor_identity=ident), ensure_ascii=False), flush=True)
    print("out", out / "train65.json", sha_file(out / "train65.json")[:16], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("seal", "train"), required=True)
    ap.add_argument("--pairs", type=Path, required=True, help="63차 정본 폴더")
    ap.add_argument("--add64", type=Path, required=True, help="64차 정본 폴더(prereg64.json·train/)")
    ap.add_argument("--rank", type=Path, required=True, help="25차 실행 폴더(rank_ab.json·ckpt/SEL_rank_B_*.pt)")
    ap.add_argument("--run", type=Path, required=True, help="9차 2K 실행(scale_2k.json 의 풀 해시)")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="seal: 봉인을 쓰는 폴더 / train: 학습 폴더")
    ap.add_argument("--seal", type=Path, help="train: 학습 전 봉인 prereg65.json")
    ap.add_argument("--smoke", action="store_true", help="연기 — 봉인·배정·제어는 정본 그대로, 학습만 250 update")
    args = ap.parse_args()
    for a in ("pairs", "add64", "rank", "run", "pool", "out", "seal"):
        if getattr(args, a) is not None:
            setattr(args, a, getattr(args, a).resolve())
    import diagnose_bn_stats as dbn
    import diagnose_w_3seed as d3
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = DEVICE
    set_deterministic()
    (seal if args.mode == "seal" else train)(args, CONTROL_STEPS if args.smoke else DECIDED)


if __name__ == "__main__":
    main()
