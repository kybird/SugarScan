"""68차 — 55차 레시피에서 좌우 국소 대비 증강 노출을 25%→12.5%로 줄인 합성 리더 학습 (2026-11-27).

검토자 발급 카드 "국소 대비 증강 비율을 줄여 합성 리더를 학습한다"(2026-11-27 22:40): 55차와 같은 레시피(계획 5,000×8·장면·크롭·GT·지터·
순서·초기화·CTC·LR·배치·정규화)에서 좌우 국소 대비 증강 노출 비율만 25%(좌 5,000+우 5,000)→12.5%로 내린다. 55차 기존의 변형 슬롯에서
좌 2,500·우 2,500개를 결정적으로 하위 선택(층(GT/지터×2/3자리)·방향별로 해시 순 절반, 반올림 봉인), 강도·함수(f=0.60~1.00·미러)·장면·
획 가시성 보증·학습 예산 고정, 나머지 슬롯은 원래 픽셀 바이트. 학습 전 같은 자의 25% 모드 배정 동치(55차 기록 집계와 일치)·12.5% 배정·
획 보증·1 update 스모크를 확인하고, 실패하면 비율·강도를 바꾸지 않고 handoff. 보호 split 노출 0.

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  train_reader_ratio_68.py --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 --three _diag/w_3seed_20261124 --r5k _diag/reader_budget_20261125 --out <새 폴더> [--smoke]
"""
import argparse
import hashlib
import json
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import certify_glyph_masks as cgm
import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_w_3seed as d3
import train_reader_lowsided_55 as t55
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, crop_pixel_range, set_deterministic

HERE = Path(__file__).resolve().parent
STEPS = t55.STEPS
CKPTS = t55.CKPTS
HASH_PFX = "68"                                             # 55차는 "55:"
ROUND = "half-up"                                           # 층별 절반 반올림 규칙(봉인): int(n/2 + 0.5)


def half_up(n):
    return int(n / 2 + 0.5)


def sha_file(p):
    return d3.sha_file(p)


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


def build_assign55(plan, pool):
    """55차 규칙 그대로 — (GT/지터 × 2/3자리) 층 안 sha256('55:step:slot:i') 순, 앞 12.5% 좌·다음 12.5% 우."""
    exposures = []
    for step_i, idx in enumerate(plan, 1):
        for slot, i in enumerate(idx):
            exposures.append((step_i, slot, i, "jitter" if slot >= cs.BATCH - cs.JIT_SLOTS else "gt"))
    strata = defaultdict(list)
    for ex in exposures:
        strata[(ex[3], pool.rows[ex[2]]["digit_n"])].append(ex)
    assign = {}
    per = {}
    for key, group in sorted(strata.items()):
        group.sort(key=lambda ex: hashlib.sha256(f"55:{ex[0]}:{ex[1]}:{ex[2]}".encode()).hexdigest())
        n_side = int(len(group) * t55.SHARE + 0.5)
        for ex in group[:n_side]:
            assign[(ex[0], ex[1])] = ("L", ex[2])
        for ex in group[n_side:2 * n_side]:
            assign[(ex[0], ex[1])] = ("R", ex[2])
        per[key] = dict(n=len(group), n_side=n_side, L=n_side, R=n_side)
    return assign, per, exposures


def down_select(assign55, pool):
    """68차 하위 선택 — 55차 배정을 (층 × 방향)별로 sha256('68:step:slot:i') 순 절반(half-up). 방향·강도·함수는 55차 그대로."""
    strata = defaultdict(list)
    for (step, slot), (d, i) in assign55.items():
        strata[(("jitter" if slot >= cs.BATCH - cs.JIT_SLOTS else "gt"), pool.rows[i]["digit_n"], d)].append((step, slot, i))
    assign = {}
    seal = {}
    for key, group in sorted(strata.items()):
        group.sort(key=lambda e: hashlib.sha256(f"{HASH_PFX}:{e[0]}:{e[1]}:{e[2]}".encode()).hexdigest())
        n55 = len(group)
        target = half_up(n55)
        for e in group[:target]:
            assign[(e[0], e[1])] = (key[2], e[2])
        seal[f"{key[0]}/d{key[1]}/{key[2]}"] = dict(n55=n55, target=target, actual=len(group[:target]), rounding=ROUND)
    return assign, seal


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("pool", "run", "three", "r5k", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="관문·배정 동치·하위 선택·획 보증·1 update 만(정본 아님)")
    args = ap.parse_args()
    for a in ("pool", "run", "three", "r5k", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    (out / "ckpt").mkdir(parents=True, exist_ok=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    steps = 1 if args.smoke else STEPS
    ckpts = [c for c in CKPTS if c <= steps] if not args.smoke else []

    # ── 0) 55차와 같은 A 재현 관문(코드 재사용) + 55차 기록 대조 ──
    run, three, r5k_dir = args.run, args.three, args.r5k
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    tj = json.loads((three / "w_3seed.json").read_text(encoding="utf-8"))
    rb = json.loads((r5k_dir / "reader_budget.json").read_text(encoding="utf-8"))
    rec55 = json.loads((HERE / "_diag" / "lowsided55_20261126" / "lowsided55.json").read_text(encoding="utf-8"))
    hb = prev["hash_bindings"]
    r5k_path = r5k_dir / "ckpt" / "RDR_j50_5000.pt"
    pool = cs.Pool(args.pool)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    plan = cs.make_plan(tr_idx, steps)
    plan5k = cs.make_plan(tr_idx, 5000)
    plan5k_sha = hashlib.sha256(json.dumps(plan5k).encode()).hexdigest()
    torch.manual_seed(cs.SEED)
    _sel = CandidateBSelector()
    rdr_init = cs.clone_state(CandidateBReader())
    sel2k = CandidateBSelector().to(dev).eval()
    sel2k.load_state_dict(torch.load(run / "ckpt" / "SEL_2000.pt", map_location=dev)["state"])
    pool_rows = cs.selector_rows(sel2k, pool, tr_idx)
    pool_e = [r["e"] for r in pool_rows]
    rec = prev["selector"]["error_pool"]
    e = np.abs(np.array(pool_e))
    zg = np.load(args.pool / "pool_grays.npz")
    gate = dict(
        pool_files_ok=all(sha_file(args.pool / n) == hb[k] for n, k in (("pool.json", "pool_json_sha256"),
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
        environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None),
                         python=platform.python_version(), torch=torch.__version__))
    gate["error_pool_ok"] = all(gate["error_pool_ok"].values())
    rdr5k = CandidateBReader().to(dev).eval()
    rdr5k.load_state_dict(torch.load(r5k_path, map_location=dev)["state"])
    vals = pool.values(va_idx)
    t5, c5 = dbn.decode(rdr5k, pool.crops, va_idx, 1, dbn.fe_r)
    m5 = dbn.text_metrics(t5, c5, vals, keep_texts=False)
    ref = rb["eval"]["5000"]["gt_val280"]
    gate["r5k_eval_repro_ok"] = all(m5[k] == ref[k] for k in ("n", "exact", "confirmed", "wrong_confirmed", "blank"))
    # ── 1) 배정 — 55차 규칙 재현(기록 집계와 동치) → 12.5% 하위 선택 ──
    assign55, per55, exposures = build_assign55(plan5k, pool)
    cnt55 = Counter(d for d, _ in assign55.values())
    strata55 = {f"{k[0]}/d{k[1]}": dict(Counter(d for (st, sl), (d, _i) in assign55.items()
                                                if (st, sl) in {(e[0], e[1]) for e in [x for x in exposures if (x[3], pool.rows[x[2]]["digit_n"]) == k]}))
                for k in sorted(per55)}
    assign, seal = down_select(assign55, pool)
    cnt = Counter(d for d, _ in assign.values())
    gate["assign55_repro_ok"] = bool(len(assign55) == 10000 and dict(cnt55) == rec55["assignment"]["counts"]
                                     and strata55 == rec55["assignment"]["strata"] and per55_total(per55) == 40000)
    gate["down_select_ok"] = bool(all((s, sl) in assign55 and assign55[(s, sl)][0] == d for (s, sl), (d, sc) in assign.items())
                                  and set(assign) <= set(assign55)
                                  and all(v["actual"] == v["target"] for v in seal.values())
                                  and len(assign) == sum(v["target"] for v in seal.values()) == 5002)
    assert all(pool.rows[i]["split"] == "train" for _d, i in assign.values()), "보호 장면 노출 발견"
    print("assign55 repro", dict(cnt55), "| 68", dict(cnt), "| seal", json.dumps(seal, ensure_ascii=False), flush=True)
    # ── 2) 장면별 배경 추정(68 배정에 등장하는 train 장면) ──
    needed = {i for _d, i in assign.values()}
    bg_of, sp_cache, gray_bad = {}, {}, []
    for i in sorted(needed):
        bg, sp_small, reg = t55.scene_bg(pool, zg, i)
        if bg is None:
            gray_bad.append(i)
            continue
        bg_of[i] = bg
        sp_cache[i] = (sp_small, reg)
    print(f"bg estimated {len(bg_of)}/{len(needed)} | gray mismatch {len(gray_bad)}", flush=True)
    if gray_bad:
        write_json(out / "bg_failed.json", dict(gray_bad=gray_bad))
        raise SystemExit(f"재렌더 회색 불일치 {len(gray_bad)}건 — 학습 중단 (bg_failed.json)")
    # ── 3) 획 보증(68 배정의 GT 노출 16표본) ──
    stroke_check = []
    for (step, slot), (d, i) in sorted(assign.items()):
        if slot >= cs.BATCH - cs.JIT_SLOTS or len(stroke_check) >= 16:
            continue
        u8 = t55.to_u8(pool.crops[i])
        att = t55.attenuate(u8, bg_of[i], t55.field_arrays()[0] if d == "L" else t55.field_arrays()[1])
        sp_small, reg = sp_cache[i]
        m_first, m_last = t55.digit_masks(sp_small, reg, pool.rows[i]["value"])
        stroke_check.append(dict(step=step, i=i, dir=d, value=pool.rows[i]["value"],
                                 first=dict(px=int(m_first.sum()), contrast=round(t55.ring_contrast(att, m_first), 2)),
                                 last=dict(px=int(m_last.sum()), contrast=round(t55.ring_contrast(att, m_last), 2))))
    bad_strokes = [r for r in stroke_check if r["first"]["contrast"] <= 0 or r["last"]["contrast"] <= 0 or r["first"]["px"] < 1 or r["last"]["px"] < 1]
    if bad_strokes:
        write_json(out / "stroke_check_failed.json", bad_strokes)
        raise SystemExit("감쇠 뒤 첫/끝 획이 사라진 노출이 있다 (stroke_check_failed.json)")
    print("stroke check ok | min", min(r["first"]["contrast"] for r in stroke_check), min(r["last"]["contrast"] for r in stroke_check), flush=True)
    gate["passed"] = bool(all(v is True for k, v in gate.items() if k.endswith("_ok") and not isinstance(v, dict))
                          and all(gate["error_pool_ok"].values() if isinstance(gate["error_pool_ok"], dict) else [gate["error_pool_ok"]])
                          and gate["assign55_repro_ok"] and gate["down_select_ok"])
    write_json(out / "gate.json", {k: v for k, v in gate.items()})
    print("gate", json.dumps({k: v for k, v in gate.items() if k not in ("environment", "error_pool_ok")}, ensure_ascii=False), flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 학습을 시작하지 않는다 (gate.json)")
    # ── 4) 학습(55차 루프 그대로, 배정만 12.5%) ──
    fb, fr = t55.field_arrays()
    assert np.allclose(fr, fb[::-1]) and abs(fb[0] - t55.LEFT_C) < 1e-12 and abs(fb[-1] - t55.RIGHT_C) < 1e-12
    rdr = CandidateBReader().to(dev)
    rdr.load_state_dict(rdr_init)
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    rngA = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    stats, shas, losses, updates, replaced = Counter(), {}, [], 0, []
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
        rdr.train()
        seq = rdr(torch.from_numpy(np.stack(batch)).to(dev).unsqueeze(1))
        loss = vpc.ctc_batch(seq, pool.values(idx))
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        losses.append(float(loss))
        if step in ckpts:
            shas[step] = cs.save_ckpt(out / "ckpt" / f"RDR_r12_{step}.pt", rdr,
                                      dict(arm="reader_r12", step=step, updates=updates, jitter_slots=cs.JIT_SLOTS))
        if step % 500 == 0:
            print(f"  step {step} loss {np.mean(losses[-500:]):.4f} stats {dict(stats)}", flush=True)
    res = dict(scope="68차 — 55차 레시피에서 좌우 국소 대비 증강 노출만 25%→12.5%(층·방향별 해시 절반 하위 선택, half-up). 강도·함수·장면·획 보증·예산 고정.",
               smoke=args.smoke, device=dev, gate=gate,
               assignment=dict(
                   rule55="55차 규칙 그대로 재현: (GT/지터 × 2/3자리) 층 안 sha256('55:step:slot:i') 순, 앞 12.5% 좌·다음 12.5% 우",
                   rule68=f"55차 배정을 (층 × 방향)별로 sha256('{HASH_PFX}:step:slot:i') 순 절반({ROUND}) 하위 선택 — 방향·강도·함수 55차 그대로, 나머지 슬롯은 원래 픽셀 바이트",
                   repro55=dict(counts=dict(cnt55), strata=strata55, total=per55_total(per55)),
                   seal55_record=dict(counts=rec55["assignment"]["counts"], strata=rec55["assignment"]["strata"]),
                   down_select=dict(counts=dict(cnt), strata=seal, total=len(assign), nominal="좌 2,500·우 2,500(층별 반올림이라 2,501+2,501)"),
                   protected_split_exposures=0),
               replacement=dict(rule=t55.__doc__.split("대체 규칙:")[1].split("\n")[0].strip() if False else "감쇠 뒤 숫자가 사라진 노출은 원본 크롭으로 대체(라벨 유지)", n=len(replaced), rows=replaced[:50]),
               stroke_check=dict(n=len(stroke_check), min_first=min(r["first"]["contrast"] for r in stroke_check), min_last=min(r["last"]["contrast"] for r in stroke_check)),
               training=dict(updates=updates, exposures=dict(stats), checkpoint_sha256={str(c): v for c, v in shas.items()},
                             loss_window_means=cs.window_means(losses)),
               r5k=dict(path=str(r5k_path), sha256=sha_file(r5k_path), provenance="22차 reader_budget_20261125 기록과 동일(관문)"),
               base55=dict(path=str(HERE / "_diag" / "lowsided55_20261126" / "ckpt" / "RDR_ls55_5000.pt"), sha256=sha_file(HERE / "_diag" / "lowsided55_20261126" / "ckpt" / "RDR_ls55_5000.pt"),
                           note="55차 25% 팔 — 68차는 이를 체크포인트로 쓰지 않고 같은 초기화·계획의 별도 학습이다"),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), t55_py_sha256=sha_file(HERE / "train_reader_lowsided_55.py"),
                                  compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"), certify_glyph_masks_sha256=sha_file(HERE / "certify_glyph_masks.py"),
                                  r5k_run_json_sha256=sha_file(r5k_dir / "reader_budget.json"), scale_2k_json_sha256=sha_file(run / "scale_2k.json"),
                                  lowsided55_json_sha256=sha_file(HERE / "_diag" / "lowsided55_20261126" / "lowsided55.json")),
               environment=gate["environment"], seconds=None)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    t55.write_json(out / "reader_ratio68.json", res)
    print(json.dumps(dict(smoke=args.smoke, seconds=res["seconds"], updates=updates, exposures=dict(stats), replaced=len(replaced),
                          ckpt={str(c): v[:12] for c, v in shas.items()}), ensure_ascii=False), flush=True)
    print("out", out / "reader_ratio68.json", sha_file(out / "reader_ratio68.json")[:16], flush=True)


def per55_total(per55):
    return sum(v["n"] for v in per55.values())


if __name__ == "__main__":
    main()
