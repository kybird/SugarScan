"""64차 — 원래 양성 32,000개를 보존한 상태에서 추가 슬롯의 ON/OFF 만 교체하는 두 팔 학습 (2026-11-27).

Codex 2026-11-27 19:23 RESUMED(원문은 카드): "64차 단일 축, 원래 양성 32,000개 보존 상태에서 추가 슬롯의 ON/OFF만 교체하라. 정본은
_diag/offpair_add64_20261127. 두 팔은 25차의 원래 4,000 update × 8개 양성 프레임/라벨/순서를 전부 보존한다. 63차 봉인 3,200 슬롯을 재사용한다.
각 step에서 봉인이 가리키는 원래 슬롯의 프레임을 슬롯 오름차순으로 배치 뒤에 추가한다. A64는 그 슬롯의 원본 ON 픽셀과 양성 라벨·box,
B64는 인증된 같은 장면의 완전 OFF 픽셀과 all-zero objectness·box=None(크기/aux 마스킹)을 쓴다. 각 팔 35,200 노출·4,000 update.
같은 step의 두 팔 배치 크기/슬롯 순서, 초기 텐서 해시·시드·LR·optimizer·loss 구현·리더·threshold 동일. 기존 봉인/프레임을 재사용하고
재렌더 금지. 양 팔을 실제 학습한다. 25차 REF 저장 행은 운영 비교선이며 64차의 같은 예산 제어는 A64다. 63차 B 저장 행은 역사 비교선이다.
학습 전 봉인에 원래 8슬롯 비트 동치, 기존 3,200 슬롯 재현, A/B 차이가 추가 슬롯에만 있음, OFF target 및 크기/aux 마스킹 fixture, 메모리 및
한 update 스모크, 팔별 해시를 붙인다. 실행은 바로 시작해 최종 handoff 1회만 올리고, 스모크나 GPU가 막히면 배치/손실 설계를 임의로
바꾸지 말고 그때만 질문한다. 중단 후 기존 완료 팔/평가를 재사용한다."

두 팔의 한 step 배치 = [25차 원래 8슬롯(프레임·양성 라벨·box·순서 그대로)] + [그 step 의 봉인 슬롯(pos 오름차순)의 프레임].
  A64 의 추가 슬롯: 그 장면의 원본 ON 프레임(pool.frames_u8) + 양성 라벨·box (같은 장면을 한 번 더 노출)
  B64 의 추가 슬롯: 63차 에서 인증된 같은 장면의 완전 OFF 프레임(off_frames.npz) + objectness 전부 0(making target 음성 경로),
                   box=None → 크기 손실(size_loss_at_gt_cell) 과 배경순위 aux(aux_loss_batch) 에서 빠진다(마스크).
손실은 25차 train_rank_ab.train_arm('B') 와 같다(게이트 BCE·크기 MSE·aux 0.01). 모델 SelectorWide, 초기화·시드·LR·optimizer 동일.

순서: --mode seal (학습 전 봉인 prereg64.json: 입력 관문·슬롯 재현·전 step 배치 대조·GPU fixture·메모리·1 update 스모크·팔별 초기화 해시·
제어 C0) → --mode train (두 팔 4,000 update; 팔별 기록이 있으면 재사용).

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  offpair_train_64.py --mode seal  --pairs _diag/offpair63_20261127 --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123 --pool _diag/scale_pool_20261123 --out <폴더> [--smoke]
  offpair_train_64.py --mode train --pairs _diag/offpair63_20261127 --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123 --pool _diag/scale_pool_20261123 --out <폴더> --seal <폴더>/prereg64.json [--smoke]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter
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
from offpair_63 import eligible, select_slots

HERE = Path(__file__).resolve().parent
SEED, CKPTS, DECIDED, W_AUX = tra.SEED, tra.CKPTS, tra.DECIDED, tra.W_AUX
CONTROL_STEPS = 250
DEVICE = cs.DEVICE
ARMS = ("A64", "B64")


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


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def sha_file(path):
    return d3.sha_file(path)


def extras_by_step(sealed):
    """봉인 슬롯 (step, pos, i) 목록 → {step: [(pos, i), …]} (pos 오름차순)."""
    ex = {}
    for s, p, i in sealed:
        ex.setdefault(int(s), []).append((int(p), int(i)))
    for s in ex:
        ex[s].sort()
    return ex


def batch_numpy(pool, off_u8, by_idx, base, extras, arm):
    """한 step 의 배치 프레임(u8, (n,416,416)) — 원래 8슬롯 + 추가 슬롯(봉인 슬롯 pos 오름차순)."""
    fr = [pool.frames_u8[i] for i in base]
    for _pos, i in extras:
        fr.append(pool.frames_u8[i] if arm == "A64" else off_u8[by_idx[i]])
    return np.stack(fr)


def batch_items(pool, base, extras, arm):
    """한 step 의 항목 — 원래 8슬롯은 25차 와 같은 양성 dict, 추가 슬롯은 A64 양성(같은 box)·B64 음성(box=None)."""
    items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in base]
    for _pos, i in extras:
        items.append(dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) if arm == "A64" else dict(positive=False, box=None, off=True))
    return items


def to_tensor(u8):
    """cs.frame_x 와 같은 산술 — u8 → float32/255, (n,1,416,416)."""
    return torch.from_numpy(np.ascontiguousarray(u8)).to(DEVICE).float().div(255).unsqueeze(1)


def losses(obj, sz, items, G):
    """25차 손실 — 게이트 BCE(오프 항목은 target 0)·크기 MSE(positive=False 는 함수가 건너뜀)·aux(양성 항목만 넘긴다 = 마스크)."""
    pos = [k for k, b in enumerate(items) if b["positive"]]
    return (F.binary_cross_entropy_with_logits(obj.squeeze(1), torch.stack([make_target(b, G) for b in items]).to(DEVICE)),
            car.size_loss_at_gt_cell(sz, items, G),
            tra.aux_loss_batch(obj, items, G)[0] if len(pos) == len(items) else tra.aux_loss_batch(obj[pos], [items[k] for k in pos], G)[0])


def cpu_checks(pool, off_u8, by_idx, plan, ex):
    """전 step 배치 대조(CPU, 모델 없음). 원래 8슬롯 비트 동치·A/B 차이가 추가 슬롯에만·추가 슬롯의 프레임 출처·노출 수."""
    c = Counter()
    n_base_eq = n_ab_base_eq = n_extra_a_eq = n_extra_b_eq = n_extra_diff = n_box_eq = 0
    sizes = []
    for step, base in enumerate(plan, 1):
        extras = ex.get(step, [])
        A = batch_numpy(pool, off_u8, by_idx, base, extras, "A64")
        B = batch_numpy(pool, off_u8, by_idx, base, extras, "B64")
        ref = pool.frames_u8[list(base)]
        n_base_eq += int(np.array_equal(A[:len(base)], ref) and np.array_equal(B[:len(base)], ref))
        n_ab_base_eq += int(np.array_equal(A[:len(base)], B[:len(base)]))
        for k, (_pos, i) in enumerate(extras):
            a, b = A[len(base) + k], B[len(base) + k]
            n_extra_a_eq += int(np.array_equal(a, pool.frames_u8[i]))
            n_extra_b_eq += int(np.array_equal(b, off_u8[by_idx[i]]))
            n_extra_diff += int(not np.array_equal(a, b))
        for arm in ARMS:
            items = batch_items(pool, base, extras, arm)
            n_box_eq += int(all(items[k]["box"] == pool.rows[base[k]]["gt_box_letterbox"] for k in range(len(base))))
        c[len(extras)] += 1
        sizes.append(len(base) + len(extras))
    n_steps = len(plan)
    return dict(n_steps=n_steps, base8_bit_identical=bool(n_base_eq == n_steps), base_boxes_equal_25th=bool(n_box_eq == 2 * n_steps),
                ab_identical_on_base8=bool(n_ab_base_eq == n_steps), extra_A_equals_original_ON=bool(n_extra_a_eq == sum(c[k] * k for k in c)),
                extra_B_equals_certified_OFF=bool(n_extra_b_eq == sum(c[k] * k for k in c)), extra_A_ne_B=n_extra_diff,
                extras_per_step_hist=dict(sorted(c.items())), exposures_per_arm=int(sum(sizes)), base_exposures=int(sum(len(b) for b in plan)),
                batch_size_min_median_max=[int(min(sizes)), int(sorted(sizes)[len(sizes) // 2]), int(max(sizes))],
                n_extra_slots=int(sum(c[k] * k for k in c)))


def gpu_fixtures(pool, off_u8, by_idx, plan, ex):
    """학습 전 모델로 — (F1) 추가 슬롯이 있는 step 에서 두 팔 텐서의 앞 8슬롯이 torch.equal, (F2) B64 의 추가 target 전부 0·크기/aux 마스크,
    (F3) 25차 함수(입력·target·크기·aux)와의 비트 동치를 추가 슬롯이 없는 step 에서, 메모리 최대치, 1 update 스모크(두 팔 각각, 버리는 모델)."""
    if not any(ex.get(s) for s in range(1, len(plan) + 1)):
        raise SystemExit("범위 안에 추가 슬롯이 있는 step 이 없다 — fixture 를 만들 수 없다(설계를 바꾸지 않고 멈춘다).")
    step_x = next(s for s in range(1, len(plan) + 1) if ex.get(s))           # 추가 슬롯이 있는 첫 step
    step_max = max((s for s in ex), key=lambda s: (len(ex[s]), -s))           # 추가 슬롯이 가장 많은 step
    out = dict(step_with_extras=step_x, step_max_extras=step_max, n_extras_max=len(ex[step_max]))
    with torch.no_grad():
        torch.manual_seed(SEED)
        sel = build_model().eval()
        base, extras = plan[step_x - 1], ex[step_x]
        xa = to_tensor(batch_numpy(pool, off_u8, by_idx, base, extras, "A64"))
        xb = to_tensor(batch_numpy(pool, off_u8, by_idx, base, extras, "B64"))
        items_a, items_b = batch_items(pool, base, extras, "A64"), batch_items(pool, base, extras, "B64")
        obja, sza = sel(xa)
        G = obja.shape[-1]
        objb, szb = sel(xb)
        ga, sa, aa = losses(obja, sza, items_a, G)
        gb, sb, ab = losses(objb, szb, items_b, G)
        pos = [k for k, b in enumerate(items_b) if b["positive"]]
        tgt_b = torch.stack([make_target(b, G) for b in items_b]).to(DEVICE)
        tgt_a = torch.stack([make_target(b, G) for b in items_a]).to(DEVICE)
        out["F1_base8_tensor_equal"] = bool(torch.equal(xa[:len(base)], xb[:len(base)]))
        out["F2"] = dict(n_off=len(items_b) - len(pos),
                         off_target_all_zero=bool(all(bool((tgt_b[k] == 0).all()) for k, b in enumerate(items_b) if not b["positive"])),
                         size_equal=bool(torch.equal(sb, car.size_loss_at_gt_cell(szb[pos], [items_b[k] for k in pos], G))),
                         aux_equal=bool(torch.equal(ab, tra.aux_loss_batch(objb[pos], [items_b[k] for k in pos], G)[0])),
                         base8_target_equal=bool(torch.equal(tgt_a[:len(base)], tgt_b[:len(base)])),
                         a64_extra_target_equals_25th=bool(all(
                             torch.equal(tgt_a[len(base) + q], make_target(dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]), G).to(DEVICE))
                             and float(tgt_a[len(base) + q].max()) == 1.0 for q, (_p, i) in enumerate(extras))))
        out["loss_on_step_with_extras"] = dict(A64=dict(gate=float(ga), size=float(sa), aux=float(aa)), B64=dict(gate=float(gb), size=float(sb), aux=float(ab)))
        # F3 — 추가 슬롯이 없는 step: 두 팔의 입력 텐서·항목·세 손실이 25차 함수(cs.frame_x·25차 항목·세 손실 직접 호출) 결과와 비트 동일
        s0 = next((s for s in range(1, len(plan) + 1) if not ex.get(s)), None)
        if s0 is None:
            out["F3_25th_bit_identical"] = None
        else:
            b0 = plan[s0 - 1]
            x25 = cs.frame_x(pool.frames_u8, b0)
            it25 = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in b0]
            o25, z25 = sel(x25)
            direct = (F.binary_cross_entropy_with_logits(o25.squeeze(1), torch.stack([make_target(b, G) for b in it25]).to(DEVICE)),
                      car.size_loss_at_gt_cell(z25, it25, G), tra.aux_loss_batch(o25, it25, G)[0])
            it_a, it_b = batch_items(pool, b0, [], "A64"), batch_items(pool, b0, [], "B64")
            mine_a, mine_b = losses(o25, z25, it_a, G), losses(o25, z25, it_b, G)
            out["F3_25th_bit_identical"] = dict(step=s0, n_items=len(b0),
                                                input_equal_A64=bool(torch.equal(to_tensor(batch_numpy(pool, off_u8, by_idx, b0, [], "A64")), x25)),
                                                input_equal_B64=bool(torch.equal(to_tensor(batch_numpy(pool, off_u8, by_idx, b0, [], "B64")), x25)),
                                                items_equal_25th=bool(it_a == it25 and it_b == it25),
                                                loss_equal_A64=bool(all(torch.equal(m, d) for m, d in zip(mine_a, direct))),
                                                loss_equal_B64=bool(all(torch.equal(m, d) for m, d in zip(mine_b, direct))))
    # 메모리·1 update 스모크 — 가장 큰 배치, 두 팔 각각 모델을 새로 만들어 한 번만 update (버린다)
    smoke = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        m = build_model()
        opt = torch.optim.Adam(m.parameters(), lr=cs.LR)
        base, extras = plan[step_max - 1], ex[step_max]
        items = batch_items(pool, base, extras, arm)
        x = to_tensor(batch_numpy(pool, off_u8, by_idx, base, extras, arm))
        if DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        m.train()
        obj, sz = m(x)
        g, s_, a = losses(obj, sz, items, obj.shape[-1])
        opt.zero_grad()
        (g + s_ + W_AUX * a).backward()
        opt.step()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        with torch.no_grad():
            after = float(sum(p.detach().abs().sum() for p in m.parameters()))
        smoke[arm] = dict(batch_size=int(x.shape[0]), loss=dict(gate=float(g), size=float(s_), aux=float(a)), seconds=round(dt, 4),
                          peak_alloc_bytes=(int(torch.cuda.max_memory_allocated()) if DEVICE == "cuda" else None),
                          peak_reserved_bytes=(int(torch.cuda.max_memory_reserved()) if DEVICE == "cuda" else None), params_abs_sum_after=after)
    out["smoke_one_update"] = smoke
    f3 = out["F3_25th_bit_identical"]
    out["passed"] = bool(out["F1_base8_tensor_equal"] and all(v for v in out["F2"].values() if isinstance(v, bool))
                         and (f3 is None or all(v for v in f3.values() if isinstance(v, bool))))
    return out


def cpu_passed(c):
    """전 step 배치 대조의 판정 — 원래 8슬롯 비트·box 동치, A/B 가 앞 8슬롯에서 같고 추가 슬롯마다 다르다, 노출 수."""
    return bool(c["base8_bit_identical"] and c["base_boxes_equal_25th"] and c["ab_identical_on_base8"] and c["extra_A_equals_original_ON"]
                and c["extra_B_equals_certified_OFF"] and c["extra_A_ne_B"] == c["n_extra_slots"]
                and c["exposures_per_arm"] == c["base_exposures"] + c["n_extra_slots"])


def failed_flags(gate):
    """관문 값에서 거짓인 조건 이름 전부(출력용)."""
    bad = [k for k, v in gate.items() if k.endswith("_ok") and v is False]
    bad += [f"code:{k}" for k, v in gate["code_same_as_25th"].items() if not v]
    bad += [f"63rd:{k}" for k, v in gate["same_files_as_63rd"].items() if not v]
    return bad


def inputs_hash(args):
    """봉인과 학습이 공통으로 묶는 입력 해시 — 재사용하는 63차·25차 파일과 이 스크립트."""
    return dict(pairs63_sha256=sha_file(args.pairs / "pairs63.json"), off_frames_sha256=sha_file(args.pairs / "off_frames.npz"),
                prereg63_sha256=sha_file(args.pairs / "prereg63.json"), train63_json_sha256=sha_file(args.pairs / "train" / "train63.json"),
                rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"), pool_json_sha256=sha_file(args.pool / "pool.json"),
                pool_inputs_sha256=sha_file(args.pool / "pool_inputs.npz"), pool_grays_sha256=sha_file(args.pool / "pool_grays.npz"),
                offpair_py_sha256=sha_file(HERE / "offpair_63.py"), script_sha256=sha_file(Path(__file__)))


def input_gate(args, steps):
    """63차 정본(짝·봉인·오프 프레임·63차 학습 기록)과 25차 기록을 읽어 관문 값을 만든다 — 읽기·해시만, 학습 없음."""
    pairs = json.loads((args.pairs / "pairs63.json").read_text(encoding="utf-8"))
    pre = json.loads((args.pairs / "prereg63.json").read_text(encoding="utf-8"))
    tr63 = json.loads((args.pairs / "train" / "train63.json").read_text(encoding="utf-8"))
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    hb25, hb63, S = rank["hash_bindings"], tr63["hash_bindings"], pairs["summary"]
    H = inputs_hash(args)
    z = np.load(args.pairs / "off_frames.npz")
    off_idx = [int(v) for v in z["idx"]]
    off_u8 = np.ascontiguousarray(z["frames"])
    by_idx = {i: k for k, i in enumerate(off_idx)}
    ok_i = {r["i"] for r in pairs["rows"] if r["ok"]}
    ck = CKPTS if steps >= DECIDED else (CONTROL_STEPS,)
    gate = dict(
        pairs_nonsmoke_ok=bool(not pairs["smoke"]),
        # 적격 행은 검사 조건을 전부 만족하고, 행마다 ok 가 현행 규칙의 재판정과 같아야 한다(63차 학습 자와 같은 식)
        pairs_checks_ok=bool(S["a_restore_all"] and S["meta_same_all"] and S["lb_same_params_all"] and S["n_eligible"] == len(ok_i) == len(off_idx)
                             and all(r["checks"]["strokes_px"]["b"] == 0 for r in pairs["rows"])
                             and all(r["checks"]["outside_struct_px"] == 0 and abs(r["checks"]["seam_shift_median"]) <= 8 for r in pairs["rows"] if r["ok"])
                             and all(r["ok"] == eligible(r["checks"])[0] for r in pairs["rows"])),
        frames_sha_ok=bool(H["off_frames_sha256"] == pairs["files"]["off_frames_sha256"] == pre["inputs"]["off_frames_sha256"] == hb63["off_frames_npz_sha256"]),
        seal63_before_training_ok=bool(pre["training_done_before_seal"] is False),
        seal63_nonsmoke_ok=bool(not pre["smoke"]),
        seal63_exact_share_ok=bool(pre["slots"]["enough_for_exact_share"] and pre["slots"]["n_selected"] == pre["slots"]["n_target"] == int(np.floor(0.10 * pre["slots"]["n_total"]))),
        ref_b_sha_ok=all(sha_file(args.rank / "ckpt" / f"SEL_rank_B_{b}.pt") == rank["arms"]["B"]["checkpoint_sha256"][str(b)] for b in ck),
        off_b63_sha_ok=all(sha_file(args.pairs / "train" / "ckpt" / f"SEL_offB_{b}.pt") == tr63["arms"]["B"]["checkpoint_sha256"][str(b)] for b in ck),
        pool_files_ok=bool(H["pool_json_sha256"] == prev["hash_bindings"]["pool_json_sha256"] == hb63["pool_json_sha256"]
                           and H["pool_inputs_sha256"] == prev["hash_bindings"]["pool_inputs_sha256"] == hb63["pool_inputs_sha256"]
                           and sha_file(args.pool / "pool_grays.npz") == prev["hash_bindings"]["pool_grays_sha256"]),
        code_same_as_25th=dict(train_rank_ab=sha_file(HERE / "train_rank_ab.py") == hb25["script_sha256"],
                               diagnose_w_3seed=sha_file(HERE / "diagnose_w_3seed.py") == hb25["diagnose_w_3seed_sha256"],
                               compare_scale_2k=sha_file(HERE / "compare_scale_2k.py") == hb25["compare_scale_2k_sha256"],
                               diagnose_selector_wide_ab=sha_file(HERE / "diagnose_selector_wide_ab.py") == hb25["diagnose_selector_wide_ab_sha256"]),
        # 63차 학습이 쓴 파일과 같은가(봉인·짝·오프 프레임·생성기·plan) — 63차 B 저장 행이 역사 비교선으로 유효하려면 같아야 한다
        same_files_as_63rd=dict(offpair_py=bool(H["offpair_py_sha256"] == hb63["offpair_py_sha256"]),
                                pairs63=bool(H["pairs63_sha256"] == hb63["pairs63_sha256"] == pre["inputs"]["pairs63_sha256"]),
                                prereg63=bool(H["prereg63_sha256"] == hb63["prereg63_sha256"]),
                                rank_ab_json=bool(H["rank_ab_json_sha256"] == hb63["rank_ab_json_sha256"] == pre["inputs"]["rank_ab_json_sha256"]),
                                train63_full_run=bool(not tr63["smoke"] and tr63["steps"] == DECIDED and tr63["gate"]["passed"]
                                                      and tr63["gate"]["n_off_slots"] == pre["slots"]["n_selected"])),
        ref_init_sha256=rank["arms"]["B"]["training"]["init_params_sha256"], hashes=H)
    pool = cs.Pool(args.pool)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    plan_full = d3.make_plan_seeded(tr_idx, DECIDED, SEED)
    assert plan_full == cs.make_plan(tr_idx, DECIDED), "배치 계획이 cs.make_plan 과 다르다"
    gate["plan_sha256"] = hashlib.sha256(json.dumps(plan_full).encode()).hexdigest()
    gate["plan_hash_ok"] = bool(gate["plan_sha256"] == pre["inputs"]["plan_sha256"] == tr63["gate"]["plan_sha256"])
    sealed = [(int(s["step"]), int(s["pos"]), int(s["i"])) for s in pre["slots"]["selected"]]
    slots_elig = [(s, p, int(i)) for s, b in enumerate(plan_full, 1) for p, i in enumerate(b) if int(i) in ok_i]
    again, _n = select_slots(slots_elig, 4000 * len(plan_full[0]))
    gate.update(n_train=len(tr_idx), n_eligible_pairs=len(ok_i), n_eligible_slots=len(slots_elig), n_total_slots=4000 * len(plan_full[0]),
                n_off_slots=len(sealed),
                slots_valid=all(plan_full[s - 1][p] == i and i in ok_i and i in by_idx for s, p, i in sealed),
                slots_reproduce_seal=bool(again == sealed))
    gate["slots_ok"] = bool(gate["slots_valid"] and gate["slots_reproduce_seal"]
                            and len(sealed) == pre["slots"]["n_selected"] == int(np.floor(0.10 * gate["n_total_slots"])))
    torch.manual_seed(SEED)
    gate["init_params_sha256"] = dctx.params_sha(build_model())
    gate["init_sha_ok"] = bool(gate["init_params_sha256"] == gate["ref_init_sha256"])
    gate["passed"] = bool(all(v for k, v in gate.items() if k.endswith("_ok") and k != "slots_ok") and gate["slots_ok"]
                          and all(gate["code_same_as_25th"].values()) and all(gate["same_files_as_63rd"].values()) and gate["plan_hash_ok"])
    return dict(pairs=pairs, pre=pre, tr63=tr63, rank=rank, pool=pool, off_u8=off_u8, by_idx=by_idx, ok_i=ok_i, plan_full=plan_full, sealed=sealed, gate=gate)


def seal(args, steps):
    """학습 전 봉인 prereg64.json — 관문·슬롯 재현·전 step 배치 대조·GPU fixture·메모리·1 update 스모크·팔별 초기화 해시·제어 C0."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "prereg64.json").exists():
        raise SystemExit("봉인이 이미 있다 — 덮어쓰지 않는다. 다시 묶으려면 다른 폴더.")
    (out / "control").mkdir()
    t0 = time.perf_counter()
    ctx = input_gate(args, steps)
    gate = ctx["gate"]
    write_json(out / "gate.json", gate)
    print("gate", json.dumps(dict(passed=gate["passed"], failed=failed_flags(gate), n_train=gate["n_train"], n_eligible_pairs=gate["n_eligible_pairs"],
                                 n_eligible_slots=gate["n_eligible_slots"], n_off_slots=gate["n_off_slots"], slots_reproduce=gate["slots_reproduce_seal"]), ensure_ascii=False), flush=True)
    if not gate["passed"]:
        raise SystemExit("gate failed - see gate.json (no training)")
    pool, off_u8, by_idx, plan_full, sealed = (ctx[k] for k in ("pool", "off_u8", "by_idx", "plan_full", "sealed"))
    plan = plan_full[:steps]
    ex_full = extras_by_step(sealed)
    ex = {s: v for s, v in ex_full.items() if s <= steps}
    cpu = cpu_checks(pool, off_u8, by_idx, plan, ex)
    cpu["passed"] = cpu_passed(cpu)
    print("cpu_checks", json.dumps(cpu, ensure_ascii=False), flush=True)
    fx = gpu_fixtures(pool, off_u8, by_idx, plan, ex)
    print("fixtures", json.dumps(fx, ensure_ascii=False), flush=True)
    init = {}
    for arm in ARMS:
        torch.manual_seed(SEED)
        m = build_model()
        init[arm] = dctx.params_sha(m)
        del m
    init["equal_between_arms"] = bool(init["A64"] == init["B64"])
    init["equal_25th"] = bool(init["A64"] == gate["ref_init_sha256"] == gate["init_params_sha256"])
    ref250 = torch.load(args.rank / "ckpt" / "SEL_rank_B_250.pt", map_location="cpu")["state"]
    _sc, _tc, info_c = train_arm("C0", "A64", pool, plan[:CONTROL_STEPS], off_u8, by_idx, {}, out / "control", CONTROL_STEPS)
    control = dict(name="C0(extra slots 0, same code path)", steps=CONTROL_STEPS, tensors_identical_to_25th_B_250=False,
                   init_params_sha256=info_c["init_params_sha256"], checkpoint_sha256=_sc, checkpoint_tensor_sha256=_tc)
    control["tensors_identical_to_25th_B_250"] = same_state(torch.load(out / "control" / "SEL_addC0_250.pt", map_location="cpu")["state"], ref250)
    n_sl = sum(len(v) for v in ex.values())
    pre63 = ctx["pre"]
    prereg = dict(
        round="64차", sealed_at=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.smoke), n_steps=steps,
        training_done_before_seal=False,
        source="Codex 2026-11-27 19:23 RESUMED(원문은 카드) — 원래 양성 32,000개 보존 상태에서 추가 슬롯의 ON/OFF 만 교체. 정본 _diag/offpair_add64_20261127",
        inputs=dict(gate["hashes"], plan_sha256=gate["plan_sha256"]),
        input_gate={k: v for k, v in gate.items() if k != "hashes"},
        design=dict(
            rule="두 팔의 한 step 배치 = 25차 원래 8슬롯(프레임·양성 라벨·box·순서 그대로) + 그 step 의 63차 봉인 슬롯(pos 오름차순)의 프레임",
            A64="추가 슬롯 = 그 장면의 원본 ON 프레임(pool.frames_u8) + 양성 라벨·box (같은 장면을 한 번 더 노출)",
            B64="추가 슬롯 = 인증된 같은 장면의 완전 OFF 프레임(off_frames.npz) + objectness 전부 0(make_target 음성 경로), box=None → 크기·aux 에서 빠진다(마스크)",
            common=dict(seed=SEED, base_batch=cs.BATCH, lr=cs.LR, optimizer="Adam", model="SelectorWide — 25차 와 같다",
                        loss="gate BCE + size MSE(size_loss_at_gt_cell) + 0.01 x aux(aux_loss_batch)", updates=steps, ckpts=[c for c in CKPTS if c <= steps],
                        base_exposures=cpu["base_exposures"], extra_slots_in_run=n_sl, exposures_per_arm=cpu["exposures_per_arm"]),
            same_between_arms="같은 step 의 배치 크기·슬롯 순서·앞 8슬롯, 초기 텐서 해시·시드·LR·optimizer·loss 구현·리더·문턱 — 다른 것은 추가 슬롯의 프레임과 항목뿐",
            reuse="63차 봉인(prereg63.json)·오프 프레임(off_frames.npz)·25차 배치 계획 재사용, 재렌더 없음",
            comparators=dict(REF="25차 B 4,000(_diag/rank_ab_20261125) — 운영 비교선, 43차 저장 행", A64="같은 예산 제어(원래 노출 + 추가 슬롯 양성 ON)",
                             B63="63차 B(_diag/offpair63_20261127/train, 노출 10% 교체) — 역사 비교선")),
        slots=dict(rule="63차 봉인 그대로: sha256('63|slot|<step>|<pos>') 오름차순, 앞 floor(10% x 32,000)", n_selected=len(sealed), n_in_run=n_sl,
                   steps_with_extras=len(ex), extras_per_step_hist=cpu["extras_per_step_hist"], selected_sha256=hashlib.sha256(json.dumps(sealed).encode()).hexdigest(),
                   first5=sealed[:5]),
        cpu_checks=cpu, fixtures=fx, init=init, control=control,
        eval_criteria=dict(
            source="Codex 2026-11-27 19:23 RESUMED: 후보 조건은 63차 기존 c1~c5 전부 통과에 추가로 B64가 A64 대비 Datumo exact와 위치 관문 모두 개선, Datumo 오답·보호 음성 오확정 증가 없음. 조건 통과 여부와 별개로 양 팔 차이 및 REF 대비 차이를 각각 보고.",
            **{k: pre63["eval_criteria"][k] for k in ("c1", "c2", "c3", "c4", "c5")},
            c_note="c1~c5 의 B 는 B64, REF 는 25차 B 4,000 저장 행(63차 봉인 문장을 그대로 옮긴다)",
            d1="같은 예산 대비 값 정답: Datumo 정답 확정 B64 > A64",
            d2="같은 예산 대비 위치: 사람 밴드 553장 top1 IoU>=.50 게이트 통과 수 B64 > A64",
            d3="같은 예산 대비 오답 증가 없음: Datumo 오답 확정 B64 <= A64",
            d4="같은 예산 대비 보호 음성 오확정 증가 없음: 보호 음성 288(no_meter·off_lcd·code) 음성 확정 수 B64 <= A64",
            rule="c1~c5·d1~d4 전부 참이면 채택 후보, 하나라도 거짓이면 미충분 — 조건을 스스로 완화하지 않는다. 참 거짓과 별개로 B64−A64·A64−REF·B64−REF 차이를 지표마다 저장 행으로 보고한다.",
            evaluation="63차 와 같은 평가 자(lcd_eval_62 score_val/score_neg/score_real)·코호트·좌표·실경로, 팔별 캐시. REF 저장 행은 43차 저장 행을 재사용한다."))
    prereg["passed"] = bool(cpu["passed"] and fx["passed"] and init["equal_between_arms"] and init["equal_25th"] and control["tensors_identical_to_25th_B_250"])
    write_json(out / "prereg64.json", prereg)
    print(json.dumps(dict(seal="prereg64.json", passed=prereg["passed"], sha256=sha_file(out / "prereg64.json"), smoke=prereg["smoke"], n_steps=steps,
                          n_extra_slots=n_sl, exposures=cpu["exposures_per_arm"], cpu=cpu["passed"], fixtures=fx["passed"], init=init, control=control["tensors_identical_to_25th_B_250"],
                          seconds=round(time.perf_counter() - t0, 1)), ensure_ascii=False), flush=True)
    if not prereg["passed"]:
        raise SystemExit("seal failed - no training (prereg64.json)")

def train_arm(name, arm, pool, plan, off_u8, by_idx, ex, ck_dir, steps):
    """train_rank_ab.train_arm('B') 와 같은 루프(초기화·optimizer·손실·저장 규약). 한 step 배치 = 원래 8슬롯 + 추가 슬롯(ex[step], pos 오름차순).
    name=C0·ex={} 면 25차 경로 그대로(제어)."""
    torch.manual_seed(SEED)
    sel = build_model()
    init_sha = dctx.params_sha(sel)
    opt = torch.optim.Adam(sel.parameters(), lr=cs.LR)
    ckpts = [c for c in CKPTS if c <= steps]
    shas, tshas, updates, n_base, n_extra, n_off = {}, {}, 0, 0, 0, 0
    log = dict(gate=[], size=[], aux=[])
    for step, base in enumerate(plan, 1):
        sel.train()
        extras = ex.get(step, [])
        x = to_tensor(batch_numpy(pool, off_u8, by_idx, base, extras, arm))
        obj, sz = sel(x)
        G = obj.shape[-1]
        items = batch_items(pool, base, extras, arm)
        loss_gate, loss_size, aux = losses(obj, sz, items, G)
        opt.zero_grad()
        (loss_gate + loss_size + W_AUX * aux).backward()
        opt.step()
        updates += 1
        n_base += len(base)
        n_extra += len(extras)
        n_off += sum(1 for it in items if not it["positive"])
        log["gate"].append(float(loss_gate))
        log["size"].append(float(loss_size))
        log["aux"].append(float(aux))
        if step in ckpts:
            shas[step] = cs.save_ckpt(ck_dir / f"SEL_add{name}_{step}.pt", sel, dict(arm=f"add_{name}", slot_arm=arm, aux_weight=W_AUX, step=step, updates=updates,
                                                                                     extra_slots_in_run=n_extra, off_items_in_run=n_off))
            tshas[step] = tensor_state_sha(sel)
    return shas, tshas, dict(updates=updates, init_params_sha256=init_sha, aux_weight=W_AUX, n_params=sum(p.numel() for p in sel.parameters()),
                             steps_with_extras_in_run=sum(1 for s in ex if s <= steps), n_extra_slots_in_run=n_extra, n_extra_off_items_in_run=n_off,
                             n_extra_on_items_in_run=n_extra - n_off, base_items_in_run=n_base, total_items_in_run=n_base + n_extra,
                             loss_window_means={k: dctx.window_means(v) for k, v in log.items() if v})


def train(args, steps):
    """봉인 대조 뒤 두 팔 학습 — 팔 기록(arm_<팔>.json)이 있고 체크포인트 해시가 같으면 그 팔은 다시 학습하지 않는다."""
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train64.json").exists():
        raise SystemExit("train64.json 이 이미 있다 — 완료된 학습을 덮어쓰지 않는다(평가로 간다).")
    (out / "ckpt").mkdir(exist_ok=True)
    t0 = time.perf_counter()
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    sl = json.loads(args.seal.read_text(encoding="utf-8"))
    ctx = input_gate(args, steps)
    gate = ctx["gate"]
    now = dict(gate["hashes"], plan_sha256=gate["plan_sha256"])
    chk = dict(
        seal_passed=bool(sl.get("passed") is True),
        seal_smoke_matches=bool(sl.get("smoke") == bool(args.smoke)),
        seal_steps_match=bool(sl.get("n_steps") == steps),
        seal_inputs_same=bool(set(sl["inputs"]) == set(now) and all(sl["inputs"][k] == v for k, v in now.items())),
        seal_slots_same=bool(sl["slots"]["selected_sha256"] == hashlib.sha256(json.dumps(ctx["sealed"]).encode()).hexdigest()),
        gate_passed=bool(gate["passed"]))
    chk["passed"] = bool(all(chk.values()))
    write_json(out / "gate.json", dict(gate={k: v for k, v in gate.items() if k != "hashes"}, seal_checks=chk, started_at=started_at,
                                       seal_file=str(args.seal), seal_sha256=sha_file(args.seal)))
    print("seal_checks", json.dumps(chk, ensure_ascii=False), flush=True)
    if not chk["passed"]:
        raise SystemExit("seal mismatch - no training (gate.json)")
    pool, off_u8, by_idx, plan_full, sealed = (ctx[k] for k in ("pool", "off_u8", "by_idx", "plan_full", "sealed"))
    plan = plan_full[:steps]
    ex = {s: v for s, v in extras_by_step(sealed).items() if s <= steps}
    ckpts = [c for c in CKPTS if c <= steps]
    arms = {}
    for name in ARMS:
        rec_p = out / f"arm_{name}.json"
        rec = json.loads(rec_p.read_text(encoding="utf-8")) if rec_p.exists() else None
        files = [out / "ckpt" / f"SEL_add{name}_{c}.pt" for c in ckpts]
        if rec is not None and all(p.exists() and sha_file(p) == rec["checkpoint_sha256"].get(str(c)) for p, c in zip(files, ckpts)):
            rec["reused"] = True
            print(f"arm {name}: reused (arm_{name}.json + ckpt hashes match)", flush=True)
        else:
            ta = time.perf_counter()
            shas, tshas, info = train_arm(name, name, pool, plan, off_u8, by_idx, ex, out / "ckpt", steps)
            rec = dict(arm=name, slot_rule=("extra slot = original ON frame + positive label/box" if name == "A64" else "extra slot = certified OFF frame + all-zero objectness, box=None"),
                       training=info, checkpoint_sha256={str(k): v for k, v in shas.items()}, checkpoint_tensor_sha256={str(k): v for k, v in tshas.items()},
                       reused=False, seconds=round(time.perf_counter() - ta, 1))
            write_json(rec_p, rec)
            print(f"arm {name}: trained updates={info['updates']} items={info['total_items_in_run']} off={info['n_extra_off_items_in_run']} sha={shas[steps][:12]} {rec['seconds']}s", flush=True)
        arms[name] = rec

    def st(p):
        return torch.load(p, map_location="cpu")["state"]
    ident = {}
    for c in ckpts:      # 기록(관문 아님): 두 팔이 서로 다르고, 각각 REF·63차 B 와도 다른가
        a, b = st(out / "ckpt" / f"SEL_addA64_{c}.pt"), st(out / "ckpt" / f"SEL_addB64_{c}.pt")
        r, o = st(args.rank / "ckpt" / f"SEL_rank_B_{c}.pt"), st(args.pairs / "train" / "ckpt" / f"SEL_offB_{c}.pt")
        ident[str(c)] = dict(A64_vs_B64=same_state(a, b), A64_vs_REF=same_state(a, r), B64_vs_REF=same_state(b, r), A64_vs_B63=same_state(a, o), B64_vs_B63=same_state(b, o))
    res = dict(
        scope="64차 원래 양성 32,000개 보존 + 추가 슬롯 ON/OFF 교체 두 팔 학습 — 25차 B 레시피(구조·초기화·optimizer·손실·4,000 update·aux 0.01), "
              "배치 = 원래 8 양성 + 63차 봉인 슬롯(A64 양성 ON / B64 음성 OFF)",
        smoke=bool(args.smoke), device=DEVICE, started_at=started_at, steps=steps,
        seal=dict(file=str(args.seal), sha256=sha_file(args.seal), sealed_at=sl["sealed_at"], smoke=sl["smoke"], checks=chk),
        gate={k: v for k, v in gate.items() if k != "hashes"},
        design=dict(sl["design"], steps_with_extras=len(ex), extra_slots_in_run=sum(len(v) for v in ex.values())),
        arms=arms, tensor_identity=ident,
        hash_bindings=dict(now, prereg64_sha256=sha_file(args.seal)),
        environment=dict(python=platform.python_version(), torch=torch.__version__, gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None)),
        seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "train64.json", res)
    print(json.dumps(dict(out="train64.json", smoke=res["smoke"], seconds=res["seconds"],
                          arms={n: dict(sha=arms[n]["checkpoint_sha256"][str(steps)][:12], tensor=arms[n]["checkpoint_tensor_sha256"][str(steps)][:12],
                                        items=arms[n]["training"]["total_items_in_run"], off=arms[n]["training"]["n_extra_off_items_in_run"], reused=arms[n]["reused"]) for n in ARMS},
                          tensor_identity=ident), ensure_ascii=False), flush=True)
    print("out", out / "train64.json", sha_file(out / "train64.json")[:16], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("seal", "train"), required=True)
    ap.add_argument("--pairs", type=Path, required=True, help="63차 정본 폴더(pairs63.json·off_frames.npz·prereg63.json·train/train63.json)")
    ap.add_argument("--rank", type=Path, required=True, help="25차 실행 폴더(rank_ab.json·ckpt/SEL_rank_B_*.pt)")
    ap.add_argument("--run", type=Path, required=True, help="9차 2K 실행(scale_2k.json 의 풀 해시)")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="seal: 봉인을 쓰는 폴더 / train: 학습 폴더")
    ap.add_argument("--seal", type=Path, help="train: 학습 전 봉인 prereg64.json")
    ap.add_argument("--smoke", action="store_true", help="연기 — 봉인·짝은 정본 그대로, 250 update 와 그 범위의 배치 대조만, smoke 표시")
    args = ap.parse_args()
    for a in ("pairs", "rank", "run", "pool", "out", "seal"):
        if getattr(args, a) is not None:
            setattr(args, a, getattr(args, a).resolve())
    import diagnose_bn_stats as dbn
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = DEVICE
    set_deterministic()
    (seal if args.mode == "seal" else train)(args, CONTROL_STEPS if args.smoke else DECIDED)


if __name__ == "__main__":
    main()
