"""74차 학습 — 같은 원본 범위를 384×240 으로 직접 샘플링한 리더 20K (AC#2, 2026-11-28).
카드 "넓은 LCD를 원본에서 더 높은 해상도로 읽도록 학습한다".

모델은 72차 WideReader 와 같은 층·가중치 이름·생성 순서(같은 시드 → 같은 초기 텐서, conv 는 입력 크기에 파라메트릭)다.
입력만 256×160 → 384×240 으로 바꾼다 — 세로 집계는 균등 평균(72차 B 와 같다), 보조 획 헤드 BCE 0.10, 추가 가중 집계 없음.
CTC 입력 시퀀스 길이가 32 → 48 로 늘어난다(8배 다운샘플 유지). 지터 규칙·RNG 소비는 72차 와 동일 — 빈 범위·획 잘림은
해상도 무관 판정이라 수락·거절 순서가 같고, 크롭만 384×240 으로 계산한다. 대조는 72차 B20K 저장 행.

스모크(학습 전): ① 초기화 = 72차 B(init sha c58b0b28f3e20586...) ② 384 입력 shape (B,256,30,48)·forward (B,11,48)·
CTC T=48 ③ 1 update 유한·VRAM ④ 보조 손실·기울기 경로 ⑤ 200 update 건조 실행. 그 뒤 256 제어 5K(72차 B 와 같은 경로)
를 72차 RDR_B_5000.pt 와 텐서 동치 대조하고, 통과해야 384 팔 20K 를 딱 1회 학습한다. 5K/10K/20K 저장.

사용(assets_dev/train, melotts): python -B -u train_wide_res74.py [--smoke] 
출력 _diag/wide_lcd_resolution74_20261128/ — prereg74.json(학습 전 봉인)·train74.json·ckpt74/RDR_R_{step}.pt
"""
import argparse
import hashlib
import json
import math
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import certify_glyph_masks as cgm
import compare_ab_real_path as car
import compare_scale_2k as cs
import verify_path_contract_32 as vpc
import wide_lcd_pool_72 as wp
import wide_lcd_pool_74 as w74
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, set_deterministic
from train_wide_glyph_72 import WideReader, aux_loss, clone_state, state_sha, jitter_wide, window_means, make_reader
from train_wide_weighted_73 import WeightedReader  # noqa: F401 — 73차 산출 검증용 아님(재사용 금지 문서화)
from train_wide_weighted_73 import tensor_cmp

HERE = Path(__file__).resolve().parent
sys_path_fix = None
import sys
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D74 = HERE / "_diag" / "wide_lcd_resolution74_20261128"
D73 = HERE / "_diag" / "wide_lcd_weighted73_20261128"
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
POOL_DIR = wp.POOL_DIR
STEPS, CKPTS = 20000, [5000, 10000, 20000]
CTRL_STEPS = 5000
AUX_W = {"ctrl": 0.10, "R": 0.10}
W74, H74 = 384, 240
HEAD74 = (30, 48)
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha_file = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()
write_json = lambda p, v: Path(p).write_text(json.dumps(v, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
PREFIXED = {"glucose_batch2/2503": "204", "glucose_batch1/1050": "119", "glucose_batch1/1066": "158", "glucose_batch1/1064": "114", "glucose_batch1/632": "211", "20210808_09_45_48_000_SrR1euGc9XWObcMVhApCggGMteb2_T_2080_4624": "194"}
JUDGE = ("20K 384 팔 R 대 72차 B20K — ① 사람 위치 실촬 553 raw exact 증가 ② Datumo 실경로 정답 확정 증가 ③ Datumo·DC238 오확정 비증가 "
         "④ DC238 양성 정답·보호 합성 exact 비열화 ⑤ 보호 음성 최종 오확정 비증가. 모두 참이어야 한다(사후 변경 없음). 256→384 확대 짝 대조는 학습 분포 밖일 수 있음을 적는다.")
sys_path_fix = None



def jitter_wide_74(rng, pool_e, i, gray, xs, ys, gt_box, gt_sha384):
    """72차 jitter_wide 와 같은 규칙·RNG 소비 — 빈 범위·획 잘림 판정은 해상도 무관(원본 좌표)이라 수락·거절 순서가 같다."""
    g = gt_box
    gw, gh = g[2] - g[0], g[3] - g[1]
    rejected = Counter()
    mask = None
    for _ in range(cs.RESAMPLE_MAX):
        e = pool_e[rng.randrange(len(pool_e))]
        box = [g[0] + e[0] * gw, g[1] + e[1] * gh, g[2] + e[2] * gw, g[3] + e[3] * gh]
        rng_w = wp.wide_range(gray.shape, box)
        if rng_w is None:
            rejected["empty_range"] += 1
            continue
        if cgm.strokes_edge_cut(xs, ys, rng_w[:4]):
            rejected["label_cut"] += 1
            continue
        if mask is None:
            m = np.zeros(gray.shape, np.uint8)
            m[ys, xs] = 1
            mask = m
        crop = w74.crop74(gray, rng_w)
        head = w74.head_target74(w74.mask_input74(mask, rng_w))
        return crop, head, dict(rejected=dict(rejected), identical=sha_bytes(np.ascontiguousarray(crop, np.float32).tobytes()) == gt_sha384)
    return None, None, dict(rejected=dict(rejected), fallback=True)


def run_arm(arm, dev, S, ck_dir, steps, ckpts):
    """한 팔 학습 — 매 step 배치 입력·CTC target 해시 누적. ctrl=72차 B 256 경로(72차 자 그대로), R=384 직접 샘플링(w74 자)."""
    rdr, init_sha = make_reader(dev)
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    pool, pool_e = S["pool"], S["pool_e"]
    crops, heads, pos, wrows = S["crops72"], S["heads72"], S["pos72"], S["wrows"]
    crops74, heads74, pos74 = S["crops74"], S["heads74"], S["pos74"]
    gt_sha74 = S["gt_sha74"]
    h_in, h_tg = hashlib.sha256(), hashlib.sha256()
    losses, auxs, shas, stats = [], [], {}, Counter()
    updates, t_start = 0, time.perf_counter()
    for step, idx in enumerate(S["plan"][:steps], 1):
        batch, tgt = [], []
        for slot, i in enumerate(idx):
            a, b = S["stroke_off"][i], S["stroke_off"][i + 1]
            if slot >= cs.BATCH - cs.JIT_SLOTS:
                if arm == "ctrl":
                    crop, head, info = jitter_wide(rng, pool_e, i, pool.gray(i), S["stroke_xs"][a:b], S["stroke_ys"][a:b], pool.rows[i]["gt_box_orig"], wrows[i]["crop_sha256"])
                else:
                    crop, head, info = jitter_wide_74(rng, pool_e, i, pool.gray(i), S["stroke_xs"][a:b], S["stroke_ys"][a:b], pool.rows[i]["gt_box_orig"], gt_sha74[i])
                if crop is None:
                    crop, head = (crops[pos[i]], heads[pos[i]]) if arm == "ctrl" else (crops74[pos74[i]], heads74[pos74[i]])
                    stats["fallback_gt"] += 1
                else:
                    stats["jitter_kept"] += 1
                    stats["jitter_identical_to_gt"] += int(bool(info.get("identical")))
                for k2, v2 in info["rejected"].items():
                    stats["rejected_" + k2] += v2
            else:
                crop, head = (crops[pos[i]], heads[pos[i]]) if arm == "ctrl" else (crops74[pos74[i]], heads74[pos74[i]])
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
        loss = ctc + AUX_W[arm] * al
        auxs.append(float(al))
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        losses.append(float(ctc))
        if step in ckpts:
            rdr.eval()
            path = ck_dir / f"RDR_{arm}_{step}.pt"
            hw = [H74, W74] if arm == "R" else [wp.H_IN, wp.W_IN]
            torch.save(dict(state=clone_state(rdr), step=step, updates=updates, arm=arm, aux_w=AUX_W[arm], input_hw=hw, seed=cs.SEED), path)
            rdr.train()
            shas[step] = dict(sha256=sha_file(path), seconds_since_start=round(time.perf_counter() - t_start, 1),
                              ctc_loss_window_mean_1000=round(float(np.mean(losses[-1000:])), 6),
                              aux_loss_window_mean_1000=round(float(np.mean(auxs[-1000:])), 6))
    return dict(arm=arm, aux_weight=AUX_W[arm], updates=updates, init_sha256=init_sha, seconds=round(time.perf_counter() - t_start, 1),
                input_sha256=h_in.hexdigest(), target_sha256=h_tg.hexdigest(), checkpoints={str(k2): v2 for k2, v2 in shas.items()},
                ctc_loss_window_means_1000=window_means(losses), aux_loss_window_means_1000=window_means(auxs),
                exposures=dict(stats), exposures_total=sum(stats[k2] for k2 in ("gt", "jitter_kept", "fallback_gt")))




def setup(dev):
    """72차 setup 과 같은 관문 + 384 입력 집합(pool74) 관문. 72차 와 같은 plan·선택자·오차 풀·좌표."""
    wpool = J(D72 / "pool" / "wide_pool.json")
    z72 = np.load(D72 / "pool" / "wide_inputs.npz")
    p74 = J(D74 / "pool" / "pool74.json")
    z74 = np.load(D74 / "pool" / "wide_inputs74.npz")
    tr72 = J(D72 / "train72.json")
    crops74 = np.ascontiguousarray(z74["crops"]).astype(np.float32)
    heads74 = z74["heads"]
    pos74 = {int(i): k for k, i in enumerate(z74["idx"])}
    zi = np.load(POOL_DIR / "pool_inputs.npz")
    stroke_xs, stroke_ys, stroke_off = zi["stroke_xs"], zi["stroke_ys"], zi["stroke_offsets"]
    pool = cs.Pool(POOL_DIR)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    plan = cs.make_plan(tr_idx, STEPS)
    sha20 = hashlib.sha256(json.dumps(plan).encode()).hexdigest()
    pre71 = J(D71 / "prereg71.json")
    sel2k = CandidateBSelector().to(dev).eval()
    sel2k.load_state_dict(torch.load(HERE / "_diag" / "scale_2k_20261123" / "ckpt" / "SEL_2000.pt", map_location=dev)["state"])
    pool_rows = cs.selector_rows(sel2k, pool, tr_idx)
    pool_e = [r["e"] for r in pool_rows]
    prev = J(HERE / "_diag" / "scale_2k_20261123" / "scale_2k.json")["selector"]["error_pool"]
    e = np.abs(np.array(pool_e))
    wrows = {r["i"]: r for r in wpool["rows"]}
    gate = dict(
        pool74_gate_ok=bool(p74["gate"]["passed"] is True and p74["smoke"] is False),
        all_labels_valid=bool(all(r["label_valid"] and r["last_digit_ok"] for r in wpool["rows"])),
        pool_rows_ok=bool(len(wrows) == len(pool.rows) and all(wrows[r["i"]]["seed"] == r["seed"] and wrows[r["i"]]["value"] == r["value"] and wrows[r["i"]]["split"] == r["split"] for r in pool.rows)),
        plan_sha_eq_71=bool(sha20 == pre71["plan"]["sha20k"]),
        train_scenes_only=bool(all(wrows[i]["split"] == "train" for idx_ in plan for i in idx_)),
        error_pool_ok=bool(len(pool_e) == prev["n"] and sum(r["iou"] >= .5 for r in pool_rows) == prev["iou50"] and abs(float(np.median([r["iou"] for r in pool_rows])) - prev["median_iou"]) < 1e-12 and all(abs(a - b) < 1e-12 for a, b in zip(np.median(e, axis=0), prev["edge_abs_median"]))),
        no_protected_in_train=bool(not any(wrows[i]["split"] == "val" for idx_ in plan for i in idx_)),
        ckpt72B_sha_ok=bool(all(sha_file(D72 / "ckpt" / f"RDR_B_{p2}.pt") == tr72["arms"]["B"]["checkpoints"][p2]["sha256"] for p2 in ("5000", "10000", "20000"))))
    gate["passed"] = bool(all(v is True for v in gate.values()))
    return dict(pool=pool, tr_idx=tr_idx, va_idx=va_idx, plan=plan, plan_sha=sha20, pool_e=pool_e,
                crops72=z72["crops"], pos72={int(i): k for k, i in enumerate(z72["idx"])}, heads72=z72["heads"],
                crops74=crops74, heads74=heads74, pos74=pos74, wrows=wrows, wpool=wpool, p74=p74, z74_hash=sha_file(D74 / "pool" / "wide_inputs74.npz"),
                stroke_xs=stroke_xs, stroke_ys=stroke_ys, stroke_off=stroke_off, gate=gate,
                gt_sha74={int(i): sha_bytes(np.ascontiguousarray(crops74[k], np.float32).tobytes()) for k, i in enumerate(z74["idx"])})


def fixtures(dev):
    """384×240 경로 스모크 — 초기화 동치·shape·CTC T=48·균등 forward 동치·기울기 경로·1 update 유한."""
    set_deterministic()
    rdr, init_sha = make_reader(dev)
    INIT72 = "c58b0b28f3e20586103fa0506768a0110752f9d2c84da8c168cd6a87c92d2e86"
    rdr.eval()
    x = torch.from_numpy(np.zeros((2, 1, H74, W74), np.float32)).to(dev)
    with torch.no_grad():
        f = rdr.features(x)
        out = rdr.forward(x)
        seq, lg = rdr.forward_aux(x)
    checks = dict(
        init_eq_72B=bool(init_sha == INIT72),
        state_equal_WideReader=bool(list(rdr.state_dict()) == list(WideReader().state_dict())),
        shapes_ok=bool(tuple(f.shape) == (2, 256, 30, 48) and tuple(out.shape) == (2, 11, 48) and tuple(seq.shape) == (2, 11, 48)),
        forward_uniform_eq=bool(torch.equal(out, seq)),
        ctc_T48=bool(tuple(out.shape)[2] == 48))
    with torch.no_grad():
        pr = torch.sigmoid(lg)
    checks["aux_prob_shape"] = bool(tuple(pr.shape) == (2, 30, 48))
    # 1 update 유한 + VRAM
    rdr.train()
    xt = torch.from_numpy(np.random.RandomState(0).rand(8, 1, H74, W74).astype(np.float32)).to(dev)
    tt = torch.from_numpy(np.random.RandomState(1).randint(0, 2, (8, 30, 48)).astype(np.float32)).to(dev)
    seq, lg = rdr.forward_aux(xt)
    ctc = vpc.ctc_batch(seq, ["12", "34", "56", "78", "90", "11", "22", "33"])
    al = aux_loss(lg, tt)
    loss = ctc + 0.10 * al
    loss.backward()
    g_finite = all(torch.isfinite(p.grad).all().item() for p in rdr.parameters() if p.grad is not None)
    vram = torch.cuda.max_memory_allocated() if dev == "cuda" else 0
    checks["one_update_finite"] = bool(g_finite)
    checks["vram_peak_alloc_bytes_one_update"] = int(vram)
    return checks, init_sha




def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = setup(dev)
    print("setup gate", json.dumps(S["gate"]), flush=True)
    if not S["gate"]["passed"]:
        raise SystemExit(2)
    fx0, init_sha = fixtures(dev)
    fx = dict(checks={k: (bool(v) if k not in ("vram_peak_alloc_bytes_one_update",) else int(v)) for k, v in fx0.items()})
    ok = all(fx["checks"].values())
    print("fixtures", json.dumps(dict(ok=ok, checks=fx["checks"]), ensure_ascii=False), flush=True)
    if args.smoke:
        out = D74 / "smoke74"
        out.mkdir(exist_ok=True)
        rdr, _ = make_reader(dev)
        opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
        fin, losses = True, []
        for step, idx in enumerate(S["plan"][:200], 1):
            xb = np.stack([S["crops74"][S["pos74"][i]] for i in idx])
            tg = np.stack([S["heads74"][S["pos74"][i]] for i in idx])
            x = torch.from_numpy(xb).to(dev).unsqueeze(1)
            t = torch.from_numpy(tg.astype(np.float32)).to(dev)
            rdr.train()
            seq, lg = rdr.forward_aux(x)
            ctc = vpc.ctc_batch(seq, S["pool"].values(idx))
            al = aux_loss(lg, t)
            loss = ctc + 0.10 * al
            opt.zero_grad()
            loss.backward()
            opt.step()
            fin = fin and bool(torch.isfinite(loss).item()) and all(torch.isfinite(p.grad).all().item() for p in rdr.parameters() if p.grad is not None)
            losses.append(float(ctc))
        write_json(out / "smoke74.json", dict(scope="74차 학습 스모크 — fixtures + 200 update 건조(R 384 팔)", ok=bool(ok and fin), fixtures=fx, ctc_first=round(losses[0], 4), ctc_last=round(losses[-1], 4), seconds=round(time.perf_counter() - T0, 1)))
        print("smoke done", json.dumps(dict(ok=ok and fin, ctc_first=round(losses[0], 4), ctc_last=round(losses[-1], 4))), flush=True)
        raise SystemExit(0 if ok and fin else 3)

    # ── 정본: prereg74 봉인 → 256 제어 5K 동치 → 384 팔 20K ──
    if (D74 / "prereg74.json").exists():
        raise SystemExit("prereg74.json 이 이미 있다 — 덮어쓰지 않는다.")
    ref72_path = D72 / "ckpt" / "RDR_B_5000.pt"
    write_json(D74 / "prereg74.json", dict(
        scope="74차 학습 전 봉인 — 같은 원본 범위를 384×240 직접 샘플링한 리더 R 20K + 256 제어 5K(72차 B 와 텐서 동치)",
        constants=dict(steps=STEPS, ckpts=CKPTS, control_steps=CTRL_STEPS, batch=cs.BATCH, jit_slots=cs.JIT_SLOTS, lr=cs.LR, seed=cs.SEED, plan_seed=cs.PLAN_SEED, jitter_seed=cs.JITTER_SEED,
                       input_hw=[H74, W74], head_hw=list(HEAD74), ctc_T=48, aux_weight=0.10, aggregation="균등 세로 평균(72차 B 와 같다 — 추가 가중 집계 없음)"),
        control=dict(reference=str(ref72_path), reference_sha256=sha_file(ref72_path), steps=CTRL_STEPS, ident_tol=1e-4,
                     rule="256 제어 5K 를 72차 RDR_B_5000.pt 와 텐서마다 비교 — 전부 비트 동치여야 한다(73차 와 같은 규칙, identical 아니면 멈춤·handoff)"),
        plan=dict(sha20k=S["plan_sha"], n_train=1585, n_val=280, same_as_72=True),
        input_set=dict(wide_inputs74_npz=S["z74_hash"], pool74_json=sha_file(D74 / "pool" / "pool74.json"),
                       wide_inputs_npz_72=sha_file(D72 / "pool" / "wide_inputs.npz"), pool_json_72=sha_file(D72 / "pool" / "wide_pool.json"),
                       note="384 입력은 72차 장면의 동일 픽셀 범위 직접 샘플링(pool74 관문: 256 복원 SHA·음성 256 동치·마스크 30×48 전부 참)"),
        reference_72B=dict(init_sha256="c58b0b28f3e20586103fa0506768a0110752f9d2c84da8c168cd6a87c92d2e86",
                           input_sha256="1aa7e64f1686e9b5dd0ce3d4325db575140651207825c3fc45fd1fb778dc2c32",
                           target_sha256="ac15ab9634a04684e1cab9829e6d3d619535b8afda2cc2f137eca22f3135f4df",
                           checkpoints={"5000": "abe2eea095c088315604c92482fe95d79f30c46b4aff2889f06f050c44920c40", "10000": "71972f214b8b01f0117d4704d763f5da495b4878b3ade291a648eccccbb4b7c7", "20000": "ea466a648621b1faa7eb86280f6b6e4d550b428b0664f886ae205f076ec559ef"}),
        prefixed=PREFIXED, judge=JUDGE, gate=S["gate"], fixtures=fx,
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), pool74_json=sha_file(D74 / "pool" / "pool74.json"), wide_inputs74_npz=sha_file(D74 / "pool" / "wide_inputs74.npz"),
                           train72_json=sha_file(D72 / "train72.json"), train73_json=sha_file(D73 / "train73.json"),
                           RDR_B_5000_72=sha_file(ref72_path)),
        environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
        created=time.strftime("%Y-%m-%d %H:%M:%S")))
    print("prereg74 sealed", sha_file(D74 / "prereg74.json")[:16], flush=True)


    # ── 256 제어 5K → 동치 대조 → 384 팔 20K ──
    (D74 / "ckpt_ctrl").mkdir(exist_ok=True)
    ctrl = run_arm("ctrl", dev, S, D74 / "ckpt_ctrl", CTRL_STEPS, [CTRL_STEPS])
    write_json(D74 / "train_ctrl.json", ctrl)
    ref72 = D72 / "ckpt" / "RDR_B_5000.pt"
    cmp1 = tensor_cmp(D74 / "ckpt_ctrl" / "RDR_ctrl_5000.pt", ref72, dev)
    print(f"control 5K vs 72차 RDR_B_5000: 동치 {cmp1['n_equal']}/{cmp1['n']} · 최대 절대 차이 {cmp1['max_abs']:.3e} · {ctrl['seconds']}s", flush=True)
    if cmp1["n_equal"] != cmp1["n"] or cmp1["max_abs"] != 0.0:
        write_json(D74 / "train74.json", dict(scope="74차 학습 — 균등 제어 단계에서 멈춤", device=dev, smoke=False,
                                              gate=dict(setup=True, fixtures_ok=ok, control_status="differs", passed=False),
                                              control=dict(status="differs", cmp_control1_vs_72B=cmp1),
                                              prereg_sha256=sha_file(D74 / "prereg74.json"), seconds=round(time.perf_counter() - T0, 1), created=time.strftime("%Y-%m-%d %H:%M:%S")))
        print("control differs — 384 팔을 학습하지 않고 멈춤", flush=True)
        raise SystemExit(3)
    (D74 / "ckpt74").mkdir(exist_ok=True)
    armR = run_arm("R", dev, S, D74 / "ckpt74", STEPS, CKPTS)
    write_json(D74 / "train_R.json", armR)

    b72 = J(D72 / "train72.json")["arms"]["B"]
    gate = dict(setup=True, fixtures_ok=ok, control_status="identical", control_tensor_identity=True,
                init_eq_72B=bool(armR["init_sha256"] == b72["init_sha256"]),
                exposures_eq_72B=bool(armR["exposures"] == b72["exposures"]),
                target_eq_72B=bool(armR["target_sha256"] == b72["target_sha256"]),
                ckpts_saved=bool(all(str(c3) in armR["checkpoints"] and (D74 / "ckpt74" / f"RDR_R_{c3}.pt").is_file() for c3 in CKPTS)))
    gate["passed"] = bool(all(v is True for k, v in gate.items() if k != "control_status"))  # control_status 는 문자열 — 73차 와 같은 집계 버그 재도입을 여기서 막는다(실행 중 프로세스는 구식 코드)
    hb = dict(script_sha256=sha_file(Path(__file__)), pool74_json=sha_file(D74 / "pool" / "pool74.json"),
              wide_inputs74_npz=sha_file(D74 / "pool" / "wide_inputs74.npz"), train72_json=sha_file(D72 / "train72.json"), train73_json=sha_file(D73 / "train73.json"),
              RDR_B_5000_72=sha_file(ref72),
              RDR_R_5000=sha_file(D74 / "ckpt74" / "RDR_R_5000.pt"), RDR_R_10000=sha_file(D74 / "ckpt74" / "RDR_R_10000.pt"), RDR_R_20000=sha_file(D74 / "ckpt74" / "RDR_R_20000.pt"))
    res = dict(scope="74차 학습 — 384×240 직접 샘플링 팔 R 20K, 대조 72차 B20K 저장 행", device=dev, smoke=False, gate=gate, control=cmp1, arm_R=armR,
               prereg_sha256=sha_file(D74 / "prereg74.json"), fixtures=fx, hash_bindings=hb,
               seconds=round(time.perf_counter() - T0, 1), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(D74 / "train74.json", res)
    print("gate", json.dumps(gate), "| seconds", res["seconds"], flush=True)
    raise SystemExit(0 if gate["passed"] else 3)


if __name__ == "__main__":
    main()
