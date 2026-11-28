"""55차 — 22차 r5k 와 같은 예산의 합성 리더 학습에 54차 좌우 국소 대비 불균일 축만 추가 (2026-11-26).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 21:34 RESUMED(원문):
"55차 단일 축 승인. 22차 r5k와 같은 예산으로 합성 리더 학습에 54차 좌우 국소 대비 불균일만 추가한다. A는 22차 5K 고정 대조를
재사용해도 되나 baseline recipe·plan/prefix·입력 해시·checkpoint 출처·환경 재현 관문에 통과해야 한다. A 재현에 실패하거나 동일
계약을 보일 수 없으면 본 학습 중단 후 실제 불일치만 handoff. B는 같은 초기화·5,000 update·배치·장면/값·GT/지터 비율·LR·CTC
구조·입력 해상도와 정규화. 학습용 crop 노출 중 25%를 기하/인증/라벨 그대로 54차 필드로 변환한다. 결정적 hash로 전체 계획 기준
좌/우 각 12.5%를 배정하고, GT/지터와 2/3자리 안에서도 양 방향 균형이 맞도록 strata를 나눈다. 필드를 적용할 때 54차와 같은
f=0.60~1.00 및 미러를 사용한다. 학습 크롭에 쓸 배경 추정은 가능한 기존 획 마스크에서 54차 규칙 그대로, 불가능하면 소스·계약을
제시하고 승인 전 다른 추정으로 바꾸지 않는다. A/B의 같은 계획/입력 키, 보호 split 노출 0, 변환 비활성 행 픽셀 동일, 좌우 동일
필드, 좌우 끝 획이 픽셀과 대비로 남음을 스모크에서 확인한다. 흐려져 혈당 숫자가 실제로 사라진 훈련 입력에는 그 레이블을 먹이지
않는다. 인증 기존 값을 고정하고 입력 유지/대체 규칙 및 실제 적용 분모를 기록한다."

구현 요지:
  0. A 재현 관문 — 풀 파일 3종 SHA(9차 기록)·RDR_j50_2000/SEL_2000/W_4K SHA·설계 상수·plan5k 재현 SHA(22차 기록)·오차풀
     재현(소수점까지)·r5k 체크포인트 출처(22차 기록 SHA)·환경. 하나라도 어긋나면 학습 없이 불일치만 기록하고 종료.
     추가로 r5k 로 val280 GT 크롭 평가를 돌려 22차 기록값과 같은지 확인(재사용 근거).
  1. 장면별 배경 추정 — train 장면 전체를 STROKE_IDS·device 장면으로 재렌더(회색 SHA 대조)해 GT 크롭(144×96)의 비획 픽셀
     중앙값 = bg. 54차 규칙 그대로(인증 획 마스크 기반). 한 장면의 모든 노출(GT·지터)에 같은 bg 를 쓴다 — 54차 규칙의
     "장면별 고정 추정·양쪽 동일 재사용"을 학습에 그대로 옮긴 것(계약 제시).
  2. 배정 — 전체 계획(5,000×8 노출)을 (GT/지터 × 2/3자리) 층 안에서 sha256("55:{step}:{slot}:{i}") 순으로 정렬해
     각 층의 앞 12.5% → 왼쪽, 다음 12.5% → 오른쪽(정확한 몫). 나머지 75% 는 변환 없음.
  3. B 학습 — cs.train_reader 와 같은 루프(같은 초기화·plan·지터 RNG 소비 순서·LR·배치)에서 변환 지정 노출만 크롭을
     out = bg + (u8 − bg)·f 로 바꿔 넣는다(f=0.60→1.00·미러, 54차 감쇠장). 라벨은 그대로.
     실종 규칙: f ≥ 0.60 > 0 이므로 u8 ≠ bg 인 픽셀(=획)은 out ≠ bg 로 남는다(rint(0.6·d) ≥ 1) — 숫자가 통째로 사라지는
     경우는 수학적으로 불가능, 스모크에서 획 링 대비 > 0 로 확인. 대체 규칙: 만약 어떤 노출에서 획 픽셀이 사라지면 그 노출은
     변환 없는 원본 크롭으로 대체(라벨은 유지)하고 분모에 기록 — 54차 48장에서도 0건이었다.
  4. 스모크(--smoke) — 관문·배정 비율(층별 정확히 12.5/12.5/75)·보호 노출 0·변환 없는 노출 픽셀 동일(A 경로와 비트
     동치)·좌우 필드 미러 동치·변환 노출의 첫/끝 획 링 대비 > 0·지터 RNG 소비 동일성(A 경로와 재추출 비트 동치).
사용(assets_dev/train, melotts python -B -u):
  train_reader_lowsided_55.py --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 --three _diag/w_3seed_20261124
      --r5k _diag/reader_budget_20261125 --out <새 폴더> [--smoke]
평가는 eval_reader_lowsided_55.py 가 맡는다.
"""
import argparse
import hashlib
import json
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import certify_glyph_masks as cgm
import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, crop_pixel_range, set_deterministic

HERE = Path(__file__).resolve().parent
STEPS = 5000
CKPTS = sorted({500, 1000, 2000, 3000, 4000, 5000})
LEFT_C, RIGHT_C = 0.60, 1.00
CROP_W, CROP_H = 144, 96
SHARE = 0.125          # 좌·우 각 12.5%


def sha_file(p):
    return d3.sha_file(p)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def write_json(path, value):
    def _default(o):
        return f"<{type(o).__name__}>"
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2, default=_default), encoding="utf-8")


def field_arrays():
    fb = np.array([LEFT_C + (RIGHT_C - LEFT_C) * (x / (CROP_W - 1)) for x in range(CROP_W)], np.float64)
    return fb, fb[::-1].copy()


def attenuate(u8, bg, f):
    return np.rint(bg + (u8.astype(np.float64) - bg) * f[None, :]).astype(np.uint8)


def to_u8(t):
    return np.clip(np.rint((np.asarray(t, np.float64) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def to_tensor(u8):
    return u8.astype(np.float32) / 255.0 - 0.5


def ring_contrast(u8, mask):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return 0.0
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & ~mask
    r_ys, r_xs = np.nonzero(ring)
    s = u8[ys, xs].astype(np.float64).mean()
    b = u8[r_ys, r_xs].astype(np.float64).mean() if len(r_ys) else float(np.median(u8[~mask]))
    return float(abs(s - b))


def digit_masks(sp_crop_small, reg, value):
    """레지스트리에서 첫/끝 자리 글자의 획 마스크(144×96). 같은 글자 반복이면 픽셀 x 중심 순."""
    def pick(ch, first=True):
        cands = [e for e in reg if e["ch"] == ch]
        if not cands:
            return None
        cands.sort(key=lambda e: float(np.mean(np.nonzero(np.isin(sp_crop_small, e["ids"]))[1])) if np.isin(sp_crop_small, e["ids"]).any() else 1e9,
                   reverse=not first)
        return np.isin(sp_crop_small, cands[0]["ids"])
    return pick(value[0], True), pick(value[-1], False)


def scene_bg(pool, zg, i):
    """54차 규칙의 장면별 배경 추정 — GT 크롭(144×96)의 비획 픽셀 중앙값. 재렌더 회색 SHA 대포 포함.
    풀은 device 장면으로 구웠다(build_certified_pool.py:87) — 인증 자의 SCENE 만 일시 변경(54차와 같은 조치)."""
    r = pool.rows[i]
    cgm.SCENE = "device"
    try:
        rr = cgm.render_cert(r["seed"])
    finally:
        cgm.SCENE = "panel"
    gray2, sp, reg = rr["panel"], rr["stroke_plane"], rr["stroke_registry"]
    if not np.array_equal(zg[f"g{i:04d}"], gray2):
        return None, None, None
    rng = crop_pixel_range(gray2.shape, [float(v) for v in r["gt_box_orig"]])
    if rng is None:
        return None, None, None
    sp_small = cv2.resize(sp[rng[1]:rng[3], rng[0]:rng[2]], (CROP_W, CROP_H), interpolation=cv2.INTER_NEAREST)
    u8 = to_u8(pool.crops[i])
    mask_all = np.isin(sp_small, [sid for e in reg for sid in e["ids"]])
    if mask_all.sum() < 1:
        return None, None, None
    return int(np.median(u8[~mask_all])), sp_small, reg


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("pool", "run", "three", "r5k", "out"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="관문·배정·동치만 64스텝으로 검사(정본 아님)")
    args = ap.parse_args()
    for a in ("pool", "run", "three", "r5k", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    (out / "ckpt").mkdir(parents=True, exist_ok=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    steps = 64 if args.smoke else STEPS
    ckpts = [c for c in CKPTS if c <= steps] if not args.smoke else []

    # ── 0) A 재현 관문 ──
    run = args.run
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    tj = json.loads((args.three / "w_3seed.json").read_text(encoding="utf-8"))
    rb = json.loads((args.r5k / "reader_budget.json").read_text(encoding="utf-8"))
    hb = prev["hash_bindings"]
    r5k_path = args.r5k / "ckpt" / "RDR_j50_5000.pt"
    pool = cs.Pool(args.pool)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    plan = cs.make_plan(tr_idx, steps)
    plan5k_sha = hashlib.sha256(json.dumps(cs.make_plan(tr_idx, 5000)).encode()).hexdigest()
    torch.manual_seed(cs.SEED)
    _sel = CandidateBSelector()
    rdr_init = cs.clone_state(CandidateBReader())
    sel2k = CandidateBSelector().to(dev).eval()
    sel2k.load_state_dict(torch.load(run / "ckpt" / "SEL_2000.pt", map_location=dev)["state"])
    pool_rows = cs.selector_rows(sel2k, pool, tr_idx)
    pool_e = [r["e"] for r in pool_rows]
    rec = prev["selector"]["error_pool"]
    e = np.abs(np.array(pool_e))
    gate = dict(
        pool_files_ok=all(sha_file(args.pool / n) == hb[k] for n, k in (("pool.json", "pool_json_sha256"),
                                                                        ("pool_inputs.npz", "pool_inputs_sha256"),
                                                                        ("pool_grays.npz", "pool_grays_sha256"))),
        reader_2k_sha_ok=sha_file(run / "ckpt" / "RDR_j50_2000.pt") == prev["reader"]["j50"]["checkpoint_sha256"]["2000"],
        sel_2000_sha_ok=sha_file(run / "ckpt" / "SEL_2000.pt") == prev["selector"]["checkpoint_sha256"]["2000"],
        w4_selector_sha_ok=sha_file(args.three / "seed_20261123" / "ckpt" / "SEL_w_4000.pt") == tj["seeds"]["20261123"]["checkpoint_sha256"]["4000"],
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
    # r5k 재사용 근거 — 22차 기록의 val280 GT 평가와 같은 값이 나오는지.
    rdr5k = CandidateBReader().to(dev).eval()
    rdr5k.load_state_dict(torch.load(r5k_path, map_location=dev)["state"])
    vals = pool.values(va_idx)
    t5, c5 = dbn.decode(rdr5k, pool.crops, va_idx, 1, dbn.fe_r)
    m5 = dbn.text_metrics(t5, c5, vals, keep_texts=False)
    ref = rb["eval"]["5000"]["gt_val280"]
    gate["r5k_eval_repro_ok"] = {k: m5[k] == ref[k] for k in ("n", "exact", "confirmed", "wrong_confirmed", "blank")}
    gate["r5k_eval_repro_ok"] = all(gate["r5k_eval_repro_ok"].values())
    gate["passed"] = all(v is True for k, v in gate.items() if k.endswith("_ok"))
    write_json(out / "gate.json", gate)
    print("gate", json.dumps({k: v for k, v in gate.items() if k != "environment"}), flush=True)
    if not gate["passed"]:
        raise SystemExit("A 재현 관문 미통과 — 본 학습을 시작하지 않는다 (gate.json 참조)")

    # ── 1) 장면별 배경 추정(이 실행의 계획에 등장하는 train 장면) ──
    zg = np.load(args.pool / "pool_grays.npz")
    needed = {i for idx in plan for i in idx}
    bg_of, sp_cache, gray_bad = {}, {}, []
    for i in sorted(needed):
        bg, sp_small, reg = scene_bg(pool, zg, i)
        if bg is None:
            gray_bad.append(i)
            continue
        bg_of[i] = bg
        sp_cache[i] = (sp_small, reg)
    print(f"bg estimated {len(bg_of)}/{len(needed)} | gray mismatch {len(gray_bad)}", flush=True)
    if gray_bad:
        write_json(out / "bg_failed.json", dict(gray_bad=gray_bad))
        raise SystemExit(f"재렌더 회색 불일치 {len(gray_bad)}건 — 학습 중단 (bg_failed.json)")

    # ── 2) 노출 배정(정확한 몫) ──
    exposures = []
    for step_i, idx in enumerate(plan, 1):
        for slot, i in enumerate(idx):
            exposures.append((step_i, slot, i, "jitter" if slot >= cs.BATCH - cs.JIT_SLOTS else "gt"))
    assign = {}
    strata = defaultdict(list)
    for ex in exposures:
        strata[(ex[3], pool.rows[ex[2]]["digit_n"])].append(ex)
    for key, group in sorted(strata.items()):
        group.sort(key=lambda ex: hashlib.sha256(f"55:{ex[0]}:{ex[1]}:{ex[2]}".encode()).hexdigest())
        n_side = int(len(group) * SHARE + 0.5)
        for ex in group[:n_side]:
            assign[(ex[0], ex[1])] = ("L", ex[2])
        for ex in group[n_side:2 * n_side]:
            assign[(ex[0], ex[1])] = ("R", ex[2])
    counts = Counter(d for d, _ in assign.values())
    strata_counts = {f"{k[0]}/d{k[1]}": dict(Counter(d for (st, sl), (d, _i) in assign.items()
                                                  if (st, sl) in {(e[0], e[1]) for e in strata[k]})) for k in strata}
    assert all(pool.rows[i]["split"] == "train" for _d, i in assign.values()), "보호 장면 노출 발견"
    print("assignment", dict(counts), "| strata", strata_counts, flush=True)

    # ── 3) B 학습(변환 지정 노출만 감쇠) ──
    fb, fr = field_arrays()
    assert np.allclose(fr, fb[::-1]) and abs(fb[0] - LEFT_C) < 1e-12 and abs(fb[-1] - RIGHT_C) < 1e-12
    rdr = CandidateBReader().to(dev)
    rdr.load_state_dict(rdr_init)
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    stats, shas, losses, updates = Counter(), {}, [], 0
    replaced = []
    rngA = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)      # A 경로 재현(변환 없는 노출 동치·지터 소비 동일 증명)
    for step, idx in enumerate(plan, 1):
        batch = []
        for slot, i in enumerate(idx):
            if slot >= cs.BATCH - cs.JIT_SLOTS:
                crop, info = cs.jitter_crop(rng, pool_e, i, pool, pool.rows[i]["crop_tensor_sha256"])
                stats["fallback_gt" if info.get("fallback") else "jitter_kept"] += 1
                cropA, _infoA = cs.jitter_crop(rngA, pool_e, i, pool, pool.rows[i]["crop_tensor_sha256"])
                assert cs_np_equal(crop, cropA), ("지터 RNG 소비 어긋남", step, slot)
            else:
                crop = pool.crops[i]
                cropA = crop
                stats["gt"] += 1
            d = assign.get((step, slot))
            if d is None:
                assert cs_np_equal(crop, cropA) or slot >= cs.BATCH - cs.JIT_SLOTS  # 비활성 노출은 A 와 같은 픽셀
                batch.append(crop)
                stats["untransformed"] += 1
                continue
            u8 = to_u8(crop)
            att = attenuate(u8, bg_of[i], fb if d[0] == "L" else fr)
            if not np.any(att != bg_of[i]) or not stroke_survives(u8, att, bg_of[i]):
                batch.append(crop)                                # 숫자가 사라진 노출 — 원본으로 대체(라벨 유지), 분모 기록
                replaced.append(dict(step=step, slot=slot, i=i, dir=d[0]))
                stats["replaced_untransformed"] += 1
                continue
            batch.append(to_tensor(att))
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
            shas[step] = cs.save_ckpt(out / "ckpt" / f"RDR_ls55_{step}.pt", rdr,
                                      dict(arm="reader_ls55", step=step, updates=updates, jitter_slots=cs.JIT_SLOTS))
        if step % 500 == 0:
            print(f"  step {step} loss {np.mean(losses[-500:]):.4f} stats {dict(stats)}", flush=True)
    # ── 4) 스모크 검사 — 변환 노출의 첫/끝 획이 픽셀·대비로 남는지(GT 노출 16개 표본) ──
    stroke_check = []
    for (step, slot), (d, i) in sorted(assign.items()):
        if slot >= cs.BATCH - cs.JIT_SLOTS or len(stroke_check) >= 16:
            continue
        u8 = to_u8(pool.crops[i])
        att = attenuate(u8, bg_of[i], fb if d == "L" else fr)
        sp_small, reg = sp_cache[i]
        m_first, m_last = digit_masks(sp_small, reg, pool.rows[i]["value"])
        stroke_check.append(dict(step=step, i=i, dir=d, value=pool.rows[i]["value"],
                                 first=dict(px=int(m_first.sum()), contrast=round(ring_contrast(att, m_first), 2)),
                                 last=dict(px=int(m_last.sum()), contrast=round(ring_contrast(att, m_last), 2))))
    bad_strokes = [r for r in stroke_check if r["first"]["contrast"] <= 0 or r["last"]["contrast"] <= 0 or r["first"]["px"] < 1 or r["last"]["px"] < 1]
    if bad_strokes:
        write_json(out / "stroke_check_failed.json", bad_strokes)
        raise SystemExit("감쇠 뒤 첫/끝 획이 사라진 노출이 있다 (stroke_check_failed.json)")
    print("stroke check", len(stroke_check), "sample ok | min first contrast", min(r["first"]["contrast"] for r in stroke_check),
          "| min last", min(r["last"]["contrast"] for r in stroke_check), flush=True)

    res = dict(scope="55차 — 22차 r5k 같은 예산 + 54차 좌우 국소 대비 감쇠(학습 크롭의 25%) 단일 축. A(22차 5K) 재사용·B 신규 학습.",
               smoke=args.smoke, device=dev, gate=gate,
               bg=dict(rule="GT 크롭(144×96) 비획 픽셀 중앙값 — 54차 규칙, STROKE_IDS device 재렌더 기반, 장면별 고정·좌우 동일 재사용",
                       n=len(bg_of), needed=len(needed), mismatch=gray_bad),
               assignment=dict(rule=f"(GT/지터 × 2/3자리) 층 안 sha256('55:step:slot:i') 순, 앞 {SHARE:.1%} 좌·다음 {SHARE:.1%} 우(정확한 몫)",
                               counts=dict(counts), strata=strata_counts, total_exposures=len(exposures)),
               replacement=dict(rule="감쇠 뒤 숫자가 실제로 사라진 노출은 원본 크롭으로 대체(라벨 유지)", n=len(replaced), rows=replaced[:50]),
               stroke_check=dict(n=len(stroke_check), min_first_contrast=min((r["first"]["contrast"] for r in stroke_check), default=None),
                                 min_last_contrast=min((r["last"]["contrast"] for r in stroke_check), default=None), sample=stroke_check),
               training=dict(updates=updates, exposures=dict(stats), checkpoint_sha256={str(c): v for c, v in shas.items()},
                             loss_window_means=cs.window_means(losses) if hasattr(cs, "window_means") else None),
               r5k=dict(path=str(r5k_path), sha256=sha_file(r5k_path), provenance="22차 reader_budget_20261125 기록과 동일(관문)"),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                  certify_glyph_masks_sha256=sha_file(HERE / "certify_glyph_masks.py"),
                                  r5k_run_json_sha256=sha_file(args.r5k / "reader_budget.json"),
                                  scale_2k_json_sha256=sha_file(run / "scale_2k.json")),
               environment=gate["environment"], seconds=None)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "lowsided55.json", res)
    print(json.dumps(dict(seconds=res["seconds"], updates=updates, exposures=dict(stats), replaced=len(replaced),
                          ckpt={str(c): v[:12] for c, v in shas.items()}), ensure_ascii=False), flush=True)
    print("out", out / "lowsided55.json", sha_file(out / "lowsided55.json")[:16], flush=True)


def cs_np_equal(a, b):
    return np.array_equal(np.asarray(a, np.float32), np.asarray(b, np.float32))


def stroke_survives(u8, out, bg):
    """숫자가 통째로 사라졌는가 — bg 가 아닌 픽셀(획 포함) 수가 유지되는지. rint(0.6·d)≥1 이라 수학적으로도 성립."""
    return int((out != bg).sum()) >= int((u8 != bg).sum())


if __name__ == "__main__":
    main()
