"""선택자 손실 단일변수 A/B — 전체 그리드 mean BCE 대 양성/음성 셀 0.5/0.5 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 10차. Codex 2026-11-23 21:49 판정:
"5K/10K 보류. 다음은 선택자만 단일변수 A/B. 2K 예산, 기존 시드·train/val ID·배치·
optimizer·초기화·샘플 순서·모델 구조·회귀 로스·게이트 임계·지터 독자 체크포인트·크롭 경로
고정. 대조군은 기존 전체 그리드 mean BCE, 실험군은 지정 양성 셀 BCE mean과 나머지 셀 BCE
mean의 0.5/0.5 합. … 양성 장면만 노출하는 두 팔로 먼저 돌려 기존 실험과 비교한다.
별도로 동일한 synthetic no-meter/off-LCD/CODE 입력을 훈련과 중복 없이 두 팔의 reject
평가에만 쓰고 각 n과 실제 통과 단계 보고. … 두 팔 동일한 고정 체크포인트 reader로 raw
decoded exact, reader high-conf wrong, selector gate pass, 최종 gate 후 exact/wrong/reject 를
별도 집계. … 임계 변경 금지. A 는 0/280 raw CTC 기준선으로 동결. … 근접 그룹 0.90 과 280
ID 는 이번 진단에서 유지."

하는 일:
1) 선택자 두 팔을 양성 장면만으로 2K update (train/val·배치 계획·초기화·optimizer·size 손실은
   9차 2K 실험과 같다). 대조군(grid_mean)은 9차 와 같은 식이라 그 체크포인트(SEL_*.pt)와
   텐서 단위로 같은지 확인한다 — 같아야 단일변수다.
2) 평가: 보호 val 280장(학습 노출 3장을 뺀 277장도 따로)·training slice 256장. 리더는
   두 팔 공통으로 9차 의 RDR_j50_2000.pt 로 고정. 게이트는 score ≥ 0.25 AND 면적비 ≥ 0.02
   (기준선 기록 상수 — 제품 앱과의 동치는 검증하지 않았다).
3) 음성 reject 평가: no-meter / off-LCD / CODE 를 generate_scene_groups 와 같은 조리법으로,
   풀의 정수 시드와 격칠 수 없는 문자열 시드로 만든다(훈련 미사용).
4) 근접 경계쌍(썸네일 상관 0.85~0.95) 표와 해시 기반 중복표, 새로 맞은/틀린 장면 짝 익명 큐.

사용(assets_dev/train, melotts):
  python -B -u diagnose_selector_loss_ab.py --pool _diag/scale_pool_20261123 \\
      --run _diag/scale_2k_20261123 --out _diag/sel_loss_ab_20261123
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import verify_path_contract_32 as vpc
from candidate_paths_smoke import (
    CandidateBReader, CandidateBSelector, classify_v2, frame_tensor, make_target, set_deterministic,
    GATE_SCORE, GATE_AREA, IN_SIZE, READ_CONF,
)

HERE = Path(__file__).resolve().parent
DEVICE = cs.DEVICE
SEED, LR, BATCH = cs.SEED, cs.LR, cs.BATCH
ARMS = ("grid_mean", "pos_neg_half")
NEG_SEED_BASE = "selab-neg"           # 문자열 시드 — 풀의 정수 시드(2026112310+k)와 겹칠 수 없다
NEG_GROUPS = 96
BAND = (0.85, 0.95)
QUEUE_PER_KIND = 12
QUEUE_SEED = 20261129


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clone_state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def same_state(a, b):
    return set(a) == set(b) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def window_means(losses, w=250):
    return [round(float(np.mean(losses[s:s + w])), 5) for s in range(0, len(losses), w)]


def q(vals, p):
    return float(np.percentile(vals, p)) if len(vals) else None


# ── 학습 ──────────────────────────────────────────────────────────────────
def gate_loss(arm, obj, target):
    """arm='grid_mean': 9차 와 같은 호출(전체 셀 BCE 평균). 'pos_neg_half': 양성 셀 BCE 평균과
    나머지 셀 BCE 평균의 0.5/0.5 합 — 52×52 에서 양성 1셀이 전체 평균에서 1/2704 로 희석되는
    비중을 바꿔 본다. 셀별 손실 값은 같다."""
    if arm == "grid_mean":
        return F.binary_cross_entropy_with_logits(obj.squeeze(1), target)
    bce = F.binary_cross_entropy_with_logits(obj.squeeze(1), target, reduction="none")
    pos = target > 0.5
    return 0.5 * bce[pos].mean() + 0.5 * bce[~pos].mean()


def train_selector(arm, pool, plan, ckpts, out):
    """cs.train_selector 와 같은 초기화·배치·optimizer·size 손실 — gate 손실만 다르다."""
    torch.manual_seed(SEED)
    sel, rdr = CandidateBSelector().to(DEVICE), CandidateBReader().to(DEVICE)      # 생성 순서도 같다
    opt = torch.optim.Adam(sel.parameters(), lr=LR)
    gate, size, shas, updates = [], [], {}, 0
    for step, idx in enumerate(plan, 1):
        sel.train()
        obj, sz = sel(cs.frame_x(pool.frames_u8, idx))
        G = obj.shape[-1]
        items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]
        target = torch.stack([make_target(b, G) for b in items]).to(DEVICE)
        loss_gate = gate_loss(arm, obj, target)
        loss_size = car.size_loss_at_gt_cell(sz, items, G)
        opt.zero_grad()
        (loss_gate + loss_size).backward()
        opt.step()
        updates += 1
        gate.append(float(loss_gate))
        size.append(float(loss_size))
        if step in ckpts:
            shas[step] = cs.save_ckpt(out / "ckpt" / f"SEL_{arm}_{step}.pt", sel,
                                      dict(arm=f"selector_{arm}", step=step, updates=updates))
    return shas, dict(updates=updates, gate_loss_window_means=window_means(gate),
                      size_loss_window_means=window_means(size))


# ── 평가 ──────────────────────────────────────────────────────────────────
def selector_rows(sel, pool, idxs):
    """선택 셀 점수·GT 양성 셀 점수·최고 배경 셀 점수·게이트 사유(score/area)·중심거리·IoU·획 상태."""
    rows = []
    with torch.no_grad():
        for s in range(0, len(idxs), 32):
            part = idxs[s:s + 32]
            obj, sz = sel(cs.frame_x(pool.frames_u8, part))
            heat = torch.sigmoid(obj[:, 0])
            for j, i in enumerate(part):
                p = car.predict_box(obj[j:j + 1], sz[j:j + 1])
                g = pool.rows[i]["gt_box_letterbox"]
                gc = car.gt_cell(g, p["grid"])
                h = heat[j]
                gt_score = float(h[gc[1], gc[0]]) if gc is not None else None
                mask = torch.ones_like(h, dtype=torch.bool)
                if gc is not None:
                    mask[gc[1], gc[0]] = False
                r, dx, dy = pool.lb(i)
                full, cover, state = cs.stroke_state(pool, i, car.letterbox_to_original(p["lbx"], r, dx, dy))
                gw, gh = g[2] - g[0], g[3] - g[1]
                score_ok, area_ok = p["score"] >= GATE_SCORE, p["fraction"] >= GATE_AREA
                reason = ("pass" if score_ok and area_ok else
                          "score_fail" if (not score_ok and area_ok) else
                          "area_fail" if score_ok else "both_fail")
                rows.append(dict(
                    i=i, iou=vpc.box_iou(p["lbx"], g), cell_hit=gc == p["cell"],
                    sel_score=p["score"], gt_cell_score=gt_score, bg_max_score=float(h[mask].max()),
                    fraction=p["fraction"], score_ok=bool(score_ok), area_ok=bool(area_ok),
                    gate_pass=bool(score_ok and area_ok), gate_reason=reason,
                    center_dist_cells=(float(np.hypot(p["cell"][0] - gc[0], p["cell"][1] - gc[1]))
                                       if gc is not None else None),
                    stroke_full=full, stroke_cover=cover, stroke_state=state,
                    size_ratio_w=(p["lbx"][2] - p["lbx"][0]) / gw, size_ratio_h=(p["lbx"][3] - p["lbx"][1]) / gh))
    return rows


def real_rows(sel, rdr, pool, idxs):
    """실제 경로(run_b·단일 입력·고정 리더). raw 는 게이트와 무관한 리더 출력,
    final 은 classify_v2(채점 계약 어휘)대로 — 게이트→문자열→값 범위→확신도."""
    rows = []
    with torch.no_grad():
        for i in idxs:
            p = car.run_b(sel, rdr, pool.gray(i), cs.frame_x(pool.frames_u8, [i])[0], *pool.lb(i))
            value = pool.rows[i]["value"]
            text, conf = p["text"], p["confidence"]
            v = classify_v2(p["score"], p["fraction"], text, conf, dict(source="human", value=int(value)))
            rows.append(dict(
                i=i, text=text, confidence=conf, score=p["score"], fraction=p["fraction"],
                gate_pass=bool(p["gate_pass"]), iou=vpc.box_iou(p["lbx"], pool.rows[i]["gt_box_letterbox"]),
                raw_exact=text == value, raw_highconf_wrong=bool(text and text != value and conf >= READ_CONF),
                stage=v["stage"], outcome=v["outcome"], crop=p["crop"]))
    return rows


def summarize(srows, rrows):
    n = len(rrows)
    sel_score = [r["sel_score"] for r in srows]
    return dict(
        n=n,
        raw_exact=sum(r["raw_exact"] for r in rrows),
        raw_highconf_wrong=sum(r["raw_highconf_wrong"] for r in rrows),
        gate_pass=sum(r["gate_pass"] for r in rrows),
        gate_reason=dict(Counter(r["gate_reason"] for r in srows)),
        final_exact=sum(r["outcome"] == "correct" for r in rrows),
        final_wrong=sum(r["outcome"] == "wrong" for r in rrows),
        # 양성 장면은 게이트에서 막히면 classify_v2 가 'unconfirmed' 를 돌려준다 — 거절은 단계로 센다.
        final_gate_rejected=sum(r["stage"] == "detector_gate" for r in rrows),
        final_unconfirmed_after_gate=sum(r["outcome"] == "unconfirmed" and r["stage"] != "detector_gate" for r in rrows),
        stage=dict(Counter(r["stage"] for r in rrows)),
        selector=dict(iou50=sum(r["iou"] >= .5 for r in srows), iou75=sum(r["iou"] >= .75 for r in srows),
                      median_iou=q([r["iou"] for r in srows], 50), cell_hit=sum(r["cell_hit"] for r in srows),
                      median_center_dist_cells=q([r["center_dist_cells"] for r in srows if r["center_dist_cells"] is not None], 50),
                      stroke_state=dict(Counter(r["stroke_state"] for r in srows)),
                      median_size_ratio=[q([r["size_ratio_w"] for r in srows], 50), q([r["size_ratio_h"] for r in srows], 50)],
                      score=dict(sel_median=q(sel_score, 50), sel_p10=q(sel_score, 10), sel_p90=q(sel_score, 90),
                                 gt_cell_median=q([r["gt_cell_score"] for r in srows if r["gt_cell_score"] is not None], 50),
                                 bg_max_median=q([r["bg_max_score"] for r in srows], 50),
                                 bg_max_p90=q([r["bg_max_score"] for r in srows], 90),
                                 area_median=q([r["fraction"] for r in srows], 50))),
        final_wrong_confirmed_ids=[r["i"] for r in rrows if r["outcome"] == "wrong"],
        final_correct_ids=[r["i"] for r in rrows if r["outcome"] == "correct"],
        raw_exact_ids=[r["i"] for r in rrows if r["raw_exact"]],
        raw_highconf_wrong_ids=[r["i"] for r in rrows if r["raw_highconf_wrong"]])


# ── 음성 장면 ──────────────────────────────────────────────────────────────
def render_neg_group(seed):
    """generate_scene_groups 의 음성 조리법 그대로 — 한 장면에서 세 변형:
    no-meter(render_panel 의 neg_frame) / off-LCD(skip_digits) / CODE(screen_mode='code')."""
    import synth_panel as synth
    synth.STROKE_IDS = False
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        s = synth.render_panel(synth.sample_value(rng), rng, scene="device")
        rng_o = random.Random(seed)
        s_off = synth.render_panel(synth.sample_value(rng_o), rng_o, scene="device", skip_digits=True)
        rng_c = random.Random(seed)
        cr = random.Random(f"{seed}:code")
        code_val = cr.randint(601, 999) if cr.random() < 0.7 else cr.randint(1, 9)
        s_code = synth.render_panel(code_val, rng_c, scene="device", screen_mode="code")
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
    if s.get("neg_frame") is None:
        raise ValueError(f"no neg_frame for {seed}")
    gray = lambda p: p if p.ndim == 2 else cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    return dict(no_meter=gray(s["neg_frame"]), off_lcd=gray(s_off["panel"]), code=gray(s_code["panel"])), \
        dict(value=str(s["label"]), code_value=str(code_val))


def build_negatives():
    groups, meta = {}, []
    for k in range(NEG_GROUPS):
        seed = f"{NEG_SEED_BASE}:{k}"
        frames, info = render_neg_group(seed)
        for kind, g in frames.items():
            x, r, dx, dy = frame_tensor(g)
            groups.setdefault(kind, []).append(dict(seed=seed, gray=g, x=x, r=r, dx=dx, dy=dy,
                                                    gray_sha256=hashlib.sha256(np.ascontiguousarray(g).tobytes()).hexdigest()))
        meta.append(dict(seed=seed, **info))
    return groups, meta


def eval_negatives(sel, rdr, groups):
    out = {}
    for kind, items in groups.items():
        rows = []
        with torch.no_grad():
            for it in items:
                p = car.run_b(sel, rdr, it["gray"], it["x"], it["r"], it["dx"], it["dy"])
                v = classify_v2(p["score"], p["fraction"], p["text"], p["confidence"], dict(source="synthetic_negative", value=None))
                rows.append(dict(seed=it["seed"], score=p["score"], fraction=p["fraction"], text=p["text"],
                                 confidence=p["confidence"], stage=v["stage"], outcome=v["outcome"]))
        out[kind] = dict(n=len(rows), gate_pass=sum(r["stage"] != "detector_gate" for r in rows),
                         stage=dict(Counter(r["stage"] for r in rows)),
                         outcome=dict(Counter(r["outcome"] for r in rows)),
                         score_median=q([r["score"] for r in rows], 50), score_max=q([r["score"] for r in rows], 100),
                         area_median=q([r["fraction"] for r in rows], 50),
                         confirmed=[dict(seed=r["seed"], text=r["text"], confidence=r["confidence"])
                                    for r in rows if r["stage"] == "confirmed"])
    return out


# ── 근접 경계쌍·중복표·익명 큐 ─────────────────────────────────────────────
def near_tables(pool):
    z = np.load(pool.dir / "pool_inputs.npz")
    th = z["thumbs"].reshape(len(pool.rows), -1)
    zz = th - th.mean(axis=1, keepdims=True)
    zz /= np.linalg.norm(zz, axis=1, keepdims=True)
    c = zz @ zz.T
    iu = np.triu_indices(len(pool.rows), 1)
    corr = c[iu]
    keys = ["seed", "split", "value", "profile", "digit_n", "gt_box_orig", "gray_sha256", "frame_u8_sha256", "crop_tensor_sha256"]
    pairs = []
    for k in np.nonzero((corr >= BAND[0]) & (corr < BAND[1]))[0]:
        a, b = int(iu[0][k]), int(iu[1][k])
        pairs.append(dict(corr=round(float(corr[k]), 4), crosses_split=pool.rows[a]["split"] != pool.rows[b]["split"],
                          a={kk: pool.rows[a][kk] for kk in keys}, b={kk: pool.rows[b][kk] for kk in keys}))
    pairs.sort(key=lambda p: -p["corr"])
    dups = {}
    for kk in ("gray_sha256", "frame_u8_sha256", "crop_tensor_sha256"):
        cnt = Counter(r[kk] for r in pool.rows)
        dups[kk] = dict(groups_with_2plus=sum(1 for v in cnt.values() if v > 1), rows_in_duplicate_groups=sum(v for v in cnt.values() if v > 1))
    return dict(band=list(BAND), n_pairs=len(pairs), n_crossing_split=sum(p["crosses_split"] for p in pairs),
                max_corr=float(corr.max()), exact_duplicates_by_hash=dups), pairs


def panel(u8):
    big_wh = (int(round(u8.shape[1] * IN_SIZE / u8.shape[0])), IN_SIZE)
    return cv2.cvtColor(cv2.resize(u8, big_wh, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def to_u8(t):
    return np.clip(np.round((np.asarray(t) + 0.5) * 255), 0, 255).astype(np.uint8)


def build_queue(out_dir, pool, picks, ctl, trt):
    """picks: [(kind, scene i)] — [전체 프레임 | GT 크롭 | 대조군 예측 크롭 | 실험군 예측 크롭]."""
    items = []
    for kind, i in picks:
        r = pool.rows[i]
        tiles = [cv2.cvtColor(pool.frames_u8[i], cv2.COLOR_GRAY2BGR), panel(to_u8(pool.crops[i]))]
        sealed = dict(scene=i, seed=r["seed"], value=r["value"], kind=kind, exposed_in_training=r["frozen"])
        for name, by in (("control", ctl), ("treatment", trt)):
            row = by[i]
            tiles.append(panel(to_u8(row["crop"])) if row["crop"] is not None else np.zeros((IN_SIZE, 624, 3), np.uint8))
            sealed[name] = dict(text=row["text"], confidence=row["confidence"], score=row["score"], fraction=row["fraction"],
                                gate_pass=row["gate_pass"], iou=row["iou"], stage=row["stage"], outcome=row["outcome"])
        items.append(dict(img=np.hstack(tiles), sealed=sealed))
    order = list(range(len(items)))
    random.Random(QUEUE_SEED).shuffle(order)
    q = out_dir / "queue"
    q.mkdir()
    public, sealed = [], []
    for n, j in enumerate(order, 1):
        anon = f"a{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, png_roundtrip_identical=bool(np.array_equal(back, items[j]["img"])), **items[j]["sealed"]))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(public_rows=len(public), by_kind=dict(Counter(k for k, _ in picks)),
                public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                all_png_roundtrip_identical=all(s["png_roundtrip_identical"] for s in sealed))


# ── 본문 ──────────────────────────────────────────────────────────────────
def main():
    global DEVICE
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="9차 2K 실행(SEL_*.pt·RDR_j50_2000.pt·scale_2k.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=None, help="연기 검사용 — 기본은 9차 와 같은 예산")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    DEVICE = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()

    pool = cs.Pool(args.pool.resolve())
    run = args.run.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    steps = args.steps or prev["design"]["steps"]
    ckpts = cs.ckpts_for(steps) if args.steps else prev["design"]["checkpoints"]
    full_run = steps == prev["design"]["steps"]
    # ── 0) 관문: 9차 산출물의 해시가 기록과 같은지, 고정 리더는 9차 의 지터 팔 ──
    prev_last = prev["design"]["checkpoints"][-1]              # 고정 리더는 9차 의 마지막 체크포인트
    reader_ck = run / "ckpt" / f"RDR_j50_{prev_last}.pt"
    gate = dict(pool_json_sha_ok=prev["hash_bindings"]["pool_json_sha256"] == sha_file(pool.dir / "pool.json"),
                pool_inputs_sha_ok=prev["hash_bindings"]["pool_inputs_sha256"] == pool.summary["hash_bindings"]["pool_inputs_sha256"],
                selector_ckpt_sha_ok=all(prev["selector"]["checkpoint_sha256"][str(s)] == sha_file(run / "ckpt" / f"SEL_{s}.pt")
                                      for s in prev["design"]["checkpoints"]),
                reader_ckpt_sha_ok=prev["reader"]["j50"]["checkpoint_sha256"][str(prev_last)] == sha_file(reader_ck),
                gate_rule=f"score ≥ {GATE_SCORE} AND 면적비 ≥ {GATE_AREA} (기준선 기록 상수 — 제품 앱과의 동치 미검증)")
    gate["passed"] = bool(gate["pool_json_sha_ok"] and gate["pool_inputs_sha_ok"] and gate["selector_ckpt_sha_ok"]
                          and gate["reader_ckpt_sha_ok"])
    print(f"gate passed={gate['passed']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 9차 산출물 해시가 기록과 다르다")

    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    tr_sub = tr_idx[:cs.READOUT_N]
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}   # 학습 노출이 있던 동결 장면 3장(9차 관문 기록)
    va277 = [i for i in va_idx if pool.rows[i]["seed"] not in exposed]
    assert len(va_idx) == 280 and len(va277) == 277, (len(va_idx), len(va277))
    plan = cs.make_plan(tr_idx, steps)
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(torch.load(reader_ck, map_location=DEVICE)["state"])
    res = dict(scope="선택자 손실 단일변수 A/B — grid mean BCE 대 양성/음성 셀 0.5/0.5", device=DEVICE, gate=gate,
               design=dict(seed=SEED, steps=steps, checkpoints=ckpts, batch=BATCH, lr=LR, train_n=len(tr_idx),
                           val_n=len(va_idx), val_unexposed_n=len(va277), train_slice_n=len(tr_sub),
                           fixed_reader=dict(file=reader_ck.name, sha256=sha_file(reader_ck)),
                           arms=dict(grid_mean="전체 셀 BCE 평균(9차 와 같은 호출)",
                                     pos_neg_half="0.5·양성 셀 BCE 평균 + 0.5·나머지 셀 BCE 평균"),
                           exposed_train_scenes=[dict(seed=s, reason="동결 32장(학습 승인) 중 보호 장면과 근접 그룹이라 val 로 간 3장")
                                                 for s in sorted(exposed)],
                           a_baseline="A 는 0/280 raw CTC 기준선으로 동결 — train_a 의 gate 출력은 손실에 연결되지 않는다(계약)"),
               arms={})

    # ── 1) 두 팔 학습 ──
    states = {}
    for arm in ARMS:
        shas, info = train_selector(arm, pool, plan, ckpts, out)
        states[arm] = {s: torch.load(out / "ckpt" / f"SEL_{arm}_{s}.pt", map_location=DEVICE)["state"] for s in ckpts}
        res["arms"][arm] = dict(training=info, checkpoint_sha256={str(k): v for k, v in shas.items()})
        if arm == "grid_mean" and full_run:                      # 전체 예산일 때만 9차 체크포인트와 비교한다
            res["arms"][arm]["identical_to_run_selector"] = {
                str(s): same_state(states[arm][s], torch.load(run / "ckpt" / f"SEL_{s}.pt", map_location=DEVICE)["state"])
                for s in ckpts}
        print(f"[{arm}] trained updates {info['updates']} gate loss {info['gate_loss_window_means']} "
              f"identical_to_run={res['arms'][arm].get('identical_to_run_selector')}", flush=True)

    # ── 2) 평가 ──
    sets = dict(val280=va_idx, val277_unexposed=va277, train_slice=tr_sub)
    last_rows = {}
    for arm in ARMS:
        res["arms"][arm]["eval"] = {}
        for s in ckpts:
            sel = CandidateBSelector().to(DEVICE).eval()
            sel.load_state_dict(states[arm][s])
            res["arms"][arm]["eval"][str(s)] = {}
            for name, idxs in sets.items():
                srows, rrows = selector_rows(sel, pool, idxs), real_rows(sel, rdr, pool, idxs)
                res["arms"][arm]["eval"][str(s)][name] = summarize(srows, rrows)
                if name == "val280":
                    last_rows[(arm, s)] = rrows
            v = res["arms"][arm]["eval"][str(s)]["val280"]
            print(f"[{arm} {s}] val280 raw_exact {v['raw_exact']} raw_hi_conf_wrong {v['raw_highconf_wrong']} gate_pass "
                  f"{v['gate_pass']} {v['gate_reason']} final exact/wrong/rej/unconf {v['final_exact']}/"
                  f"{v['final_wrong']}/{v['final_gate_rejected']}/{v['final_unconfirmed_after_gate']} · IoU≥.5 "
                  f"{v['selector']['iou50']} "
                  f"strokes {v['selector']['stroke_state']} sel_score med/p10/p90 "
                  f"{v['selector']['score']['sel_median']:.3f}/{v['selector']['score']['sel_p10']:.3f}/"
                  f"{v['selector']['score']['sel_p90']:.3f} gt_cell {v['selector']['score']['gt_cell_median']:.3f} "
                  f"bg_max med/p90 {v['selector']['score']['bg_max_median']:.3f}/{v['selector']['score']['bg_max_p90']:.3f} "
                  f"area med {v['selector']['score']['area_median']:.3f} · train_slice IoU≥.5 "
                  f"{res['arms'][arm]['eval'][str(s)]['train_slice']['selector']['iou50']} raw_exact "
                  f"{res['arms'][arm]['eval'][str(s)]['train_slice']['raw_exact']}", flush=True)
            json.dump(vpc.jsonable(res), open(out / "sel_loss_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 새로 맞은/틀린 보호 장면 짝 (실험군 대 대조군, 게이트 뒤·raw 따로)
    cmp = {}
    for s in ckpts:
        c_, t_ = res["arms"]["grid_mean"]["eval"][str(s)]["val280"], res["arms"]["pos_neg_half"]["eval"][str(s)]["val280"]
        cmp[str(s)] = dict(
            final_exact_gained=sorted(set(t_["final_correct_ids"]) - set(c_["final_correct_ids"])),
            final_exact_lost=sorted(set(c_["final_correct_ids"]) - set(t_["final_correct_ids"])),
            final_wrong_new=sorted(set(t_["final_wrong_confirmed_ids"]) - set(c_["final_wrong_confirmed_ids"])),
            final_wrong_gone=sorted(set(c_["final_wrong_confirmed_ids"]) - set(t_["final_wrong_confirmed_ids"])),
            raw_exact_gained=sorted(set(t_["raw_exact_ids"]) - set(c_["raw_exact_ids"])),
            raw_exact_lost=sorted(set(c_["raw_exact_ids"]) - set(t_["raw_exact_ids"])),
            raw_highconf_wrong_new=sorted(set(t_["raw_highconf_wrong_ids"]) - set(c_["raw_highconf_wrong_ids"])))
    res["compare_treatment_vs_control"] = cmp
    res["compare_counts"] = {s: {k: len(v) for k, v in d.items()} for s, d in cmp.items()}

    # ── 3) 음성 reject 평가(두 팔, 마지막 체크포인트) ──
    groups, neg_meta = build_negatives()
    pool_seeds = {r["seed"] for r in pool.rows}
    assert not any(m["seed"] in pool_seeds for m in neg_meta)
    res["negatives"] = dict(rule=("generate_scene_groups 와 같은 조리법·문자열 시드(훈련 미사용) — no-meter(render_panel neg_frame)·"
                                  "off-LCD(skip_digits)·CODE(screen_mode='code', 601~999 또는 1~9)"), n_groups=len(neg_meta),
                            seeds_sha256=hashlib.sha256(json.dumps(neg_meta).encode()).hexdigest(), arms={})
    for arm in ARMS:
        sel = CandidateBSelector().to(DEVICE).eval()
        sel.load_state_dict(states[arm][ckpts[-1]])
        res["negatives"]["arms"][arm] = eval_negatives(sel, rdr, groups)
        print(f"[neg {arm}] " + " · ".join(f"{k} gate_pass {v['gate_pass']}/{v['n']} stage {v['stage']}" for k, v in
                                          res["negatives"]["arms"][arm].items()), flush=True)
    json.dump(vpc.jsonable(res), open(out / "sel_loss_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ── 4) 근접 경계쌍·해시 중복표 ──
    tables, pairs = near_tables(pool)
    res["near_boundary"] = tables
    (out / "near_boundary_pairs.json").write_text(json.dumps(dict(summary=tables, pairs=pairs), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 5) 익명 큐: 마지막 체크포인트의 새로 맞은/틀린 짝 ──
    last = str(ckpts[-1])
    rng = random.Random(QUEUE_SEED)
    picks = []
    for kind, key in (("final_exact_gained", "final_exact_gained"), ("final_exact_lost", "final_exact_lost"),
                      ("final_wrong_new", "final_wrong_new"), ("raw_highconf_wrong_new", "raw_highconf_wrong_new")):
        picks += [(kind, i) for i in rng.sample(sorted(cmp[last][key]), min(QUEUE_PER_KIND, len(cmp[last][key])))]
    seen, uniq = set(), []
    for k, i in picks:
        if i not in seen:
            seen.add(i)
            uniq.append((k, i))
    ctl = {r["i"]: r for r in last_rows[("grid_mean", ckpts[-1])]}
    trt = {r["i"]: r for r in last_rows[("pos_neg_half", ckpts[-1])]}
    res["queue"] = build_queue(out, pool, uniq, ctl, trt)
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=DEVICE,
                              gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                                compare_ab_real_path_sha256=sha_file(HERE / "compare_ab_real_path.py"),
                                synth_panel_sha256=sha_file(HERE / "synth_panel.py"),
                                run_scale_2k_json_sha256=sha_file(run / "scale_2k.json"),
                                near_boundary_pairs_sha256=sha_file(out / "near_boundary_pairs.json"))
    res["not_claimed"] = ["원인 확정(결과 뒤)", "임계 변경", "음성 장면 훈련 효과(별도 변인)", "제품 앱과의 게이트 동치", "실촬 성적"]
    json.dump(vpc.jsonable(res), open(out / "sel_loss_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), compare=res["compare_counts"], near=tables,
                          queue=res["queue"], sha256=sha_file(out / "sel_loss_ab.json")), ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
