"""B 선택자/판독기 불일치 matched 진단 — 학습 예측 오차 지터 크롭 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" — Codex 19:51 결정의 둘째 단계.
선행 카드에서 B 리더는 정확 GT 크롭으로만 배워 32/32 를 읽었지만 실제 예측 경로는
10/32 였다(예측 크롭이 GT 크롭과 픽셀 동일인 장 0). 리더 학습 입력에 **선택자의
학습 예측 오차**(동결 선택자가 학습 32장에서 낸 상자 오차)로 만든 소량의 지터 크롭을
섞어 그 간극이 좁는지 본다. 선택자는 동결본과 텐서 단위로 같은 복제본으로 고정한다.

고정 조건(Codex 19:51):
- 동일 selector 초기화/경로: 선택자를 verify_path_contract_32.train_32 의 B 팔과 같은
  시드·같은 배치 계획으로 다시 학습해 동결 체크포인트의 sel 상태와 텐서 단위로
  같은지 확인한다(128/512/1,024). GT 크롭만 쓰는 리더 팔(gt_only)도 동결 rdr 와 같은지
  확인한다 — 같아야 matched 다.
- 지터 크롭은 **리더 학습에만** 추가한다. 총 노출(크롭 노출 수)은 팔마다 같다 —
  배치 8 가운데 뒤 n 슬롯만 지터, 나머지는 GT 크롭(n=0/2/4 → gt_only/j25/j50).
- 지터 오차는 보호 검증이 아니라 **학습 32장**에서 잰다(실촬 지터 학습 금지).
- 완전 획 증거: 지터 크롭의 픽셀 범위 안에 그 장면의 획 픽셀(인증과 같은 STROKE_IDS
  렌더)이 전부 들어와야 한다 — 인증의 경계 규칙(certify_glyph_masks.strokes_edge_cut)
  과 같은 식. 라벨이 잘리는 표본은 무시하고 다시 뽑아 총 노출을 지킨다.
  승인된 32장 GT 크롭의 텐서 해시는 그대로다(장마다 대조).
- 보호 합성에서 GT 크롭 진단·실제 예측 위치·획 보존·문자열·오확정을 따로 기록한다.
- 배치 크기·리더 시점 수는 바꾸지 않는다. BN 통계는 바꾸지 않는다(공식 경로 = eval).

사용(assets_dev/train, melotts):
  python -B -u diagnose_b_jitter.py --frozen _diag/path_contract_32_final_20261123 \\
      --bn-run _diag/bn_stats_20261123 --out _diag/b_jitter_20261123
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

import certify_glyph_masks as cgm
import compare_ab_real_path as car
import diagnose_bn_stats as dbn
import verify_path_contract_32 as vpc
from candidate_paths_smoke import (
    CandidateBReader, CandidateBSelector, crop_loader_path, crop_pixel_range, make_target,
    set_deterministic,
)

HERE = Path(__file__).resolve().parent
DEVICE = dbn.DEV
TRAIN_SEED, BATCH, LR, BUDGETS, CROP_HW = vpc.TRAIN_SEED, vpc.BATCH, vpc.LR, vpc.BUDGETS, vpc.CROP_HW
JITTER_SEED = 20261124
RESAMPLE_MAX = 200            # 라벨이 잘리지 않는 오차를 다시 뽑는 최대 횟수
LOG_FIRST = 12                # 검수 큐에 올릴 실제 학습 지터 표본(앞에서부터)
REVIEW_PROTECTED = 12
REVIEW_SEED = 20261125
ARMS = (("gt_only", 0), ("j25", 2), ("j50", 4))   # (이름, 배치 8 중 지터 슬롯 수)


def clone_state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def same_state(a, b):
    return set(a) == set(b) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def state_sha(st):
    h = hashlib.sha256()
    for k in sorted(st):
        h.update(k.encode())
        h.update(st[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def to_u8(t):
    return np.clip(np.round((np.asarray(t) + 0.5) * 255), 0, 255).astype(np.uint8)


# ── 선택자 복제 ────────────────────────────────────────────────────────────
def train_selector_replica(frames, rows_f, plan):
    """verify_path_contract_32.train_32 의 B 팔 가운데 선택자 부분을 그대로(같은 시드·같은
    배치·같은 손실·같은 optimizer). 모델 생성 순서(선택자 → 리더)도 동결 실행과 같아서
    리더 초기 상태도 동결 실행의 초기 상태다."""
    torch.manual_seed(TRAIN_SEED)
    sel, rdr = CandidateBSelector().to(DEVICE), CandidateBReader().to(DEVICE)
    rdr_init = clone_state(rdr)
    opt = torch.optim.Adam(sel.parameters(), lr=LR)
    states = {}
    for step in range(max(BUDGETS)):
        idx = plan[step]
        sel.train()
        obj, size = sel(dbn.x_frames(frames, idx))
        G = obj.shape[-1]
        items = [dict(positive=True, box=rows_f[i]["gt_box_letterbox"]) for i in idx]
        loss_gate = F.binary_cross_entropy_with_logits(
            obj.squeeze(1), torch.stack([make_target(b, G) for b in items]).to(DEVICE))
        loss_size = car.size_loss_at_gt_cell(size, items, G)
        opt.zero_grad()
        (loss_gate + loss_size).backward()
        opt.step()
        if step + 1 in BUDGETS:
            states[step + 1] = clone_state(sel)
    return states, rdr_init


def error_pool(sel_state, frames, rows_f):
    """동결 선택자(eval = 실제 경로)가 학습 32장에서 낸 상자 오차 — 네 변을 GT 크기로 나눈 값."""
    sel = CandidateBSelector().to(DEVICE).eval()
    sel.load_state_dict(sel_state)
    pool = []
    with torch.no_grad():
        obj, size = sel(dbn.x_frames(frames, list(range(len(rows_f)))))
        for i, r in enumerate(rows_f):
            p = car.predict_box(obj[i:i + 1], size[i:i + 1])
            g = r["gt_box_letterbox"]
            gw, gh = g[2] - g[0], g[3] - g[1]
            pool.append(dict(scene=i, seed=r["seed"], value=r["value"], iou=vpc.box_iou(p["lbx"], g),
                             score=p["score"], cell_hit=car.gt_cell(g, p["grid"]) == p["cell"],
                             e=[(p["lbx"][0] - g[0]) / gw, (p["lbx"][1] - g[1]) / gh,
                                (p["lbx"][2] - g[2]) / gw, (p["lbx"][3] - g[3]) / gh]))
    return pool


def pool_summary(pool):
    e = np.array([p["e"] for p in pool])
    return dict(n=len(pool), iou50=sum(p["iou"] >= .5 for p in pool),
                median_iou=float(np.median([p["iou"] for p in pool])),
                edge_abs_median=[float(v) for v in np.median(np.abs(e), axis=0)],
                edge_abs_p90=[float(v) for v in np.percentile(np.abs(e), 90, axis=0)],
                edge_min=[float(v) for v in e.min(axis=0)], edge_max=[float(v) for v in e.max(axis=0)],
                note="e = (예측 변 − GT 변) / GT 크기, letterbox 좌표. 네 변은 같은 장면의 것을 함께 뽑는다")


# ── 획 증거 ────────────────────────────────────────────────────────────────
def stroke_pixels(rows_f, grays, gt_orig):
    """학습 32장의 획 픽셀 좌표(원본 패널 좌표) — 인증과 같은 STROKE_IDS 렌더.
    픽셀·라벨이 car.render_frame 과 같은지, GT 크롭(반올림 없는 상자)이 획을 전부 담는지 장마다 확인한다."""
    cgm.SCENE = "device"
    out = []
    for i, r in enumerate(rows_f):
        o = cgm.render_cert(r["seed"])
        ids = [sid for entry in o["stroke_registry"] for sid in entry["ids"]]
        ys, xs = np.nonzero(np.isin(o["stroke_plane"], ids))
        out.append(dict(xs=xs, ys=ys, n_strokes=len(ids), label=o["label"],
                        panel_identical=bool(np.array_equal(o["panel"], grays[i])),
                        gt_crop_keeps_strokes=not cgm.strokes_edge_cut(
                            xs, ys, crop_pixel_range(grays[i].shape, gt_orig[i])),
                        px=int(len(xs))))
    return out


# ── 지터 크롭 ──────────────────────────────────────────────────────────────
def jitter_crop(rng, pool, i, g_lbx, gray, lb, strokes, gt_crop, gt_sha):
    """오차 풀에서 오차 하나를 뽑아 이 장면의 GT 상자(letterbox)에 더하고 공용 경로로 자른다.
    획 픽셀 하나라도 크롭 밖이면(= 라벨이 잘리면) 그 표본은 무시하고 다시 뽑는다."""
    r, dx, dy = lb
    gw, gh = g_lbx[2] - g_lbx[0], g_lbx[3] - g_lbx[1]
    rejected = Counter()
    for _ in range(RESAMPLE_MAX):
        k = rng.randrange(len(pool))
        e = pool[k]["e"]
        box = [g_lbx[0] + e[0] * gw, g_lbx[1] + e[1] * gh, g_lbx[2] + e[2] * gw, g_lbx[3] + e[3] * gh]
        orig = car.letterbox_to_original(box, r, dx, dy)
        rng4 = crop_pixel_range(gray.shape, orig)
        if rng4 is None:
            rejected["empty_range"] += 1
            continue
        if cgm.strokes_edge_cut(strokes["xs"], strokes["ys"], rng4):
            rejected["label_cut"] += 1
            continue
        crop = crop_loader_path(gray, orig)
        return crop, dict(outcome="kept", pool_scene=k, e=[float(v) for v in e], rejected=dict(rejected),
                          identical_to_gt=vpc.tensor_sha(crop) == gt_sha,
                          box_orig=[round(v, 2) for v in orig], crop_sha256=vpc.tensor_sha(crop))
    return gt_crop, dict(outcome="fallback_gt", rejected=dict(rejected))


def train_reader(n_jit, rdr_init, plan, crops, rows_f, grays, lbs, strokes, pool, gt_shas):
    """리더만 학습한다(선택자는 고정). 배치 8 중 뒤 n_jit 슬롯이 지터 크롭 — 총 노출은 팔마다 같다."""
    rdr = CandidateBReader().to(DEVICE)
    rdr.load_state_dict(rdr_init)
    opt = torch.optim.Adam(rdr.parameters(), lr=LR)
    rng = random.Random(JITTER_SEED + n_jit)
    stats, per_scene, log, log_arrays, states = Counter(), Counter(), [], [], {}
    exposures = Counter()
    for step in range(max(BUDGETS)):
        idx = plan[step]
        batch = []
        for slot, i in enumerate(idx):
            if slot >= BATCH - n_jit:
                crop, info = jitter_crop(rng, pool, i, rows_f[i]["gt_box_letterbox"], grays[i], lbs[i],
                                         strokes[i], crops[i], gt_shas[i])
                stats[info["outcome"]] += 1
                for k, v in info["rejected"].items():
                    stats["rejected_" + k] += v
                if info["outcome"] == "kept":
                    stats["kept_identical_to_gt"] += int(info["identical_to_gt"])
                    per_scene[i] += 1
                    if len(log) < LOG_FIRST:
                        log.append(dict(step=step, scene=i, **info))
                        log_arrays.append((crop, crops[i]))
                exposures["jitter" if info["outcome"] == "kept" else "gt_fallback"] += 1
                batch.append(crop)
            else:
                exposures["gt"] += 1
                batch.append(crops[i])
        rdr.train()
        seq = rdr(torch.from_numpy(np.stack(batch)).to(DEVICE).reshape(len(idx), 1, *CROP_HW))
        loss = vpc.ctc_batch(seq, [rows_f[i]["value"] for i in idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step + 1 in BUDGETS:
            states[step + 1] = clone_state(rdr)
    return states, dict(exposures=dict(exposures), exposures_total=sum(exposures.values()),
                        jitter=dict(stats), scenes_never_jittered=sorted(set(range(len(rows_f))) - set(per_scene)),
                        scenes_jittered=len(per_scene)), log, log_arrays


# ── 평가 ──────────────────────────────────────────────────────────────────
def evaluate(rdr_state, sel_state, ctx):
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(rdr_state)
    sel = CandidateBSelector().to(DEVICE).eval()
    sel.load_state_dict(sel_state)
    n, vn = len(ctx["values"]), len(ctx["vv"])
    t, c = dbn.decode(rdr, ctx["crops"], list(range(n)), 1, dbn.fe_r)
    pt, pc = dbn.decode(rdr, ctx["prot"]["crops"], list(range(vn)), 1, dbn.fe_r)
    return dict(
        train_gt_crop=dbn.text_metrics(t, c, ctx["values"], keep_texts=False),
        train_real_path=dbn.real_path_summary(
            dbn.real_path_rows(sel, rdr, ctx["frames"], ctx["grays"], ctx["lbs"], ctx["gt_orig"], ctx["gt_lbx"]),
            ctx["values"]),
        protected_gt_crop=dbn.text_metrics(pt, pc, ctx["vv"], keep_texts=False),
        protected_real_path=dbn.real_path_summary(
            dbn.real_path_rows(sel, rdr, ctx["prot"]["frames"], ctx["prot"]["grays"], ctx["prot"]["lbs"],
                               ctx["prot"]["gt_orig"], ctx["v_lbx"]), ctx["vv"]))


# ── 익명 검수 큐 ───────────────────────────────────────────────────────────
def build_review(out_dir, log, log_arrays, picks, prot_meta, prot, preds, rows_f):
    items = []
    for (crop, gt), info in zip(log_arrays, log):                  # 실제 학습 지터 표본 + 짝 GT 크롭
        f = rows_f[info["scene"]]
        sealed = dict(value=f["value"], seed=f["seed"], scene=info["scene"])
        items.append(dict(kind="train_jitter_crop", u8=to_u8(crop),
                          sealed=dict(**sealed, step=info["step"], e=info["e"], pool_scene=info["pool_scene"],
                                      identical_to_gt=info["identical_to_gt"], crop_sha256=info["crop_sha256"])))
        items.append(dict(kind="train_gt_crop_pair", u8=to_u8(gt),
                          sealed=dict(**sealed, gt_crop_sha256=f["gt_crop_tensor_sha256"])))
    for i in picks:
        f = prot_meta["rows"][i]
        base = dict(value=f["value"], seed=f["seed"], k=f["k"])
        items.append(dict(kind="protected_gt_crop", u8=prot["crops_u8"][i],
                          sealed=dict(**base, gt_crop_sha256=f["crop_tensor_sha256"])))
        items.append(dict(kind="protected_full_frame_A_input", u8=prot["frames_u8"][i],
                          sealed=dict(**base, frame_u8_sha256=f["frame_u8_sha256"])))
        for arm in ("gt_only", "j50"):
            p = preds[arm][i]
            items.append(dict(kind=f"protected_predicted_crop_{arm}_1024", u8=to_u8(p["crop"]) if p["crop"] is not None else None,
                              sealed=dict(**base, text=p["text"], confidence=float(p["confidence"]),
                                          iou=float(p["iou"]), crop_sha256=(vpc.tensor_sha(p["crop"]) if p["crop"] is not None else None))))
    items = [it for it in items if it["u8"] is not None]
    order = list(range(len(items)))
    random.Random(REVIEW_SEED).shuffle(order)
    rev = out_dir / "review"
    rev.mkdir()
    public, sealed = [], []
    for n, j in enumerate(order, 1):
        it = items[j]
        anon = f"v{n:03d}"
        png = rev / f"{anon}.png"
        if not cv2.imwrite(str(png), it["u8"]):
            raise RuntimeError(f"imwrite failed: {png}")
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        public.append(dict(anon_id=anon, png=png.name, sha256=vpc.sha256_file(png)))
        sealed.append(dict(anon=anon, kind=it["kind"], png_roundtrip_identical=bool(np.array_equal(back, it["u8"])),
                           **it["sealed"]))
    vpc.write_json(rev / "manifest_public.json", dict(rows=public))
    vpc.write_json(rev / "manifest_sealed.json", dict(rows=sealed))
    return dict(public_rows=len(public), by_kind=dict(Counter(it["kind"] for it in items)),
                public_sha256=vpc.sha256_file(rev / "manifest_public.json"),
                sealed_sha256=vpc.sha256_file(rev / "manifest_sealed.json"),
                all_png_roundtrip_identical=all(s["png_roundtrip_identical"] for s in sealed))


def predicted_crops(sel_state, rdr_state, ctx, idxs):
    sel = CandidateBSelector().to(DEVICE).eval()
    sel.load_state_dict(sel_state)
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(rdr_state)
    out = {}
    with torch.no_grad():
        for i in idxs:
            p = car.run_b(sel, rdr, ctx["prot"]["grays"][i], dbn.x_frames(ctx["prot"]["frames"], [i])[0],
                           *ctx["prot"]["lbs"][i])
            p["iou"] = vpc.box_iou(p["lbx"], ctx["v_lbx"][i])       # run_b 출력에는 없다 — 판정은 호출자의 몫
            out[i] = p
    return out


# ── 본문 ──────────────────────────────────────────────────────────────────
def main():
    global DEVICE
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--frozen", type=Path, default=HERE / "_diag/path_contract_32_final_20261123")
    ap.add_argument("--bn-run", type=Path, default=None, help="보호 합성을 BN 진단 실행의 것과 대조")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    DEVICE = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문: 동결 산출물·계약 fixture·승인 GT 크롭 해시 ──
    fz, frames, crops, grays, lbs, gt_orig, cks, gate = dbn.load_frozen(args.frozen.resolve())
    rows_f = fz["rows"]
    gt_shas = [r["gt_crop_tensor_sha256"] for r in rows_f]
    approved_ok = all(vpc.tensor_sha(crops[i]) == gt_shas[i] for i in range(len(rows_f)))
    fx_rows, fx_checks = vpc.contract_fixture()
    failed = [f"{c['name']}:{k}" for c in fx_checks for k, v in c.items() if k != "name" and not v]
    strokes = stroke_pixels(rows_f, grays, gt_orig)
    gate.update(fixture_failed=failed, approved_gt_crops_unchanged=approved_ok,
                stroke_render_panel_identical=all(s["panel_identical"] for s in strokes),
                stroke_render_label_identical=all(s["label"] == r["value"] for s, r in zip(strokes, rows_f)),
                gt_crops_keep_all_strokes=all(s["gt_crop_keeps_strokes"] for s in strokes),
                stroke_px_total=sum(s["px"] for s in strokes), stroke_n_total=sum(s["n_strokes"] for s in strokes))
    gate["passed"] = bool(not failed and approved_ok and not gate["input_drift"] and not gate["checkpoint_drift"]
                          and gate["freeze_32_reproduces_frozen"] and gate["rerender_gray_identical"]
                          and gate["rerender_crop_sha_matches"] and gate["stroke_render_panel_identical"]
                          and gate["stroke_render_label_identical"] and gate["gt_crops_keep_all_strokes"])
    vpc.write_json(out / "gate.json", gate)
    print(f"gate passed={gate['passed']} fixture_failed={failed} approved_gt={approved_ok} "
          f"stroke_render={gate['stroke_render_panel_identical']}/{gate['stroke_render_label_identical']} "
          f"gt_keeps_strokes={gate['gt_crops_keep_all_strokes']} stroke_px={gate['stroke_px_total']} "
          f"strokes={gate['stroke_n_total']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 진단을 실행하지 않는다 (gate.json 참조)")

    # ── 1) 보호 합성(BN 진단 실행과 같은 집합인지 대조) ──
    prot_meta, prot = dbn.build_protected(rows_f)
    same_as_bn = None
    if args.bn_run is not None:
        ref = np.load(args.bn_run.resolve() / "protected_val_inputs.npz")
        same_as_bn = bool(np.array_equal(ref["frames"], prot["frames"]) and np.array_equal(ref["crops"], prot["crops"]))
        if not same_as_bn:
            raise SystemExit("보호 합성이 BN 진단 실행의 것과 다르다")
    plan = vpc.make_plan(len(rows_f))
    plan4 = plan[:4]
    if sorted(sum(plan4, [])) != list(range(len(rows_f))):
        raise SystemExit("첫 epoch 4배치가 32장을 정확히 한 번씩 덮지 않는다")
    ctx = dict(frames=frames, crops=crops, grays=grays, lbs=lbs, gt_orig=gt_orig,
               gt_lbx=[r["gt_box_letterbox"] for r in rows_f], values=[r["value"] for r in rows_f],
               prot=prot, v_lbx=[r["gt_box_letterbox"] for r in prot_meta["rows"]],
               vv=[r["value"] for r in prot_meta["rows"]], gt_shas=gt_shas)

    # ── 2) 선택자 복제 — 동결본과 텐서 단위로 같아야 한다 ──
    sel_states, rdr_init = train_selector_replica(frames, rows_f, plan)
    replica = dict(selector={}, reader_gt_only=None)
    for b in BUDGETS:
        frozen_sel = cks[f"B_{b}"]["state"]["sel"]
        replica["selector"][str(b)] = dict(identical_to_frozen=same_state(sel_states[b], frozen_sel),
                                           sha256=state_sha(sel_states[b]), frozen_sha256=state_sha(frozen_sel))
        torch.save(dict(sel=sel_states[b], budget=b, seed=TRAIN_SEED), out / "ckpt" / f"sel_replica_{b}.pt")
    identical = {str(b): replica["selector"][str(b)]["identical_to_frozen"] for b in BUDGETS}
    print(f"selector replica identical to frozen: {identical}", flush=True)

    # ── 3) 오차 풀(최종 선택자, 학습 32장) ──
    pools = {str(b): error_pool(sel_states[b], frames, rows_f) for b in BUDGETS}
    vpc.write_json(out / "jitter_pool.json", dict(summary={k: pool_summary(v) for k, v in pools.items()},
                                                   rule="최종(1,024) 선택자의 학습 32장 오차를 지터 분포로 쓴다", **pools))
    print("error pool (1024):", json.dumps(pool_summary(pools["1024"]), ensure_ascii=False), flush=True)

    # ── 4) 리더 팔 학습 ──
    res = dict(scope="B 선택자/판독기 불일치 matched 진단(학습 예측 오차 지터)", device=DEVICE, gate=gate,
               protected=dict(n=prot_meta["n"], distinct_values=prot_meta["distinct_values"],
                              identical_to_bn_run=same_as_bn),
               selector_replica=replica, error_pool={k: pool_summary(v) for k, v in pools.items()}, arms={})
    logs = {}
    for name, n_jit in ARMS:
        t1 = time.perf_counter()
        states, info, log, log_arrays = train_reader(n_jit, rdr_init, plan, crops, rows_f, grays, lbs, strokes,
                                                     pools["1024"], gt_shas)
        arm = dict(jitter_slots=n_jit, training=info, budgets={})
        if name == "gt_only":
            arm["identical_to_frozen_rdr"] = {str(b): same_state(states[b], cks[f"B_{b}"]["state"]["rdr"]) for b in BUDGETS}
            replica["reader_gt_only"] = arm["identical_to_frozen_rdr"]
        for b in BUDGETS:
            ck = out / "ckpt" / f"{name}_{b}.pt"
            torch.save(dict(rdr=states[b], arm=name, budget=b, seed=TRAIN_SEED, jitter_slots=n_jit), ck)
            ev = evaluate(states[b], sel_states[b], ctx)
            ev.update(checkpoint=ck.name, checkpoint_sha256=vpc.sha256_file(ck))
            arm["budgets"][str(b)] = ev
        res["arms"][name] = arm
        logs[name] = (log, log_arrays)
        vpc.write_json(out / "b_jitter.json", res)                # 팔마다 저장(중단 보존)
        print(f"[{name}] jitter {info['jitter']} never_jittered {len(info['scenes_never_jittered'])} "
              f"identical_to_frozen={arm.get('identical_to_frozen_rdr')} {round(time.perf_counter() - t1, 1)}s",
              flush=True)
        for b in BUDGETS:
            ev = arm["budgets"][str(b)]
            print(f"   [{b}] train GT {ev['train_gt_crop']['exact']}/{ev['train_gt_crop']['n']} · train real path "
                  f"{ev['train_real_path']['exact']} (pos {ev['train_real_path']['position_reached_iou50']}, strokes "
                  f"{ev['train_real_path']['strokes_retained']}, confirmed {ev['train_real_path']['confirmed']}, fail "
                  f"{ev['train_real_path']['failure_classes']}) · protected GT "
                  f"{ev['protected_gt_crop']['exact']}/{ev['protected_gt_crop']['n']} · protected real path "
                  f"{ev['protected_real_path']['exact']} (pos {ev['protected_real_path']['position_reached_iou50']}, "
                  f"strokes {ev['protected_real_path']['strokes_retained']}, wrong_conf "
                  f"{ev['protected_real_path']['wrong_confirmed']})", flush=True)
    vpc.write_json(out / "jitter_log.json", {k: v[0] for k, v in logs.items()})

    # ── 5) 익명 검수 큐: 실제 학습 지터 표본 + 보호 장면(GT 크롭·A 전체 프레임·예측 크롭) ──
    picks = sorted(random.Random(REVIEW_SEED).sample(range(len(ctx["vv"])), REVIEW_PROTECTED))
    last = str(max(BUDGETS))
    preds = {arm: predicted_crops(sel_states[max(BUDGETS)], torch.load(out / "ckpt" / f"{arm}_{last}.pt",
                                                                      map_location=DEVICE)["rdr"], ctx, picks)
             for arm in ("gt_only", "j50")}
    res["review"] = build_review(out, logs["j50"][0], logs["j50"][1], picks, prot_meta, prot, preds, rows_f)
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=DEVICE,
                              gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None))
    res["hash_bindings"] = dict(
        script_sha256=vpc.sha256_file(Path(__file__)), diagnose_bn_stats_sha256=vpc.sha256_file(HERE / "diagnose_bn_stats.py"),
        candidate_paths_smoke_sha256=vpc.sha256_file(HERE / "candidate_paths_smoke.py"),
        certify_glyph_masks_sha256=vpc.sha256_file(HERE / "certify_glyph_masks.py"),
        compare_ab_real_path_sha256=vpc.sha256_file(HERE / "compare_ab_real_path.py"),
        verify_path_contract_32_sha256=vpc.sha256_file(HERE / "verify_path_contract_32.py"),
        synth_panel_sha256=vpc.sha256_file(HERE / "synth_panel.py"),
        jitter_pool_sha256=vpc.sha256_file(out / "jitter_pool.json"))
    res["not_claimed"] = ["배포 성적", "구조 우열", "일반화(보호 합성 127장은 32장 학습의 검증일 뿐)",
                          "실촬 성적", "BN 통계 효과(공식 경로 eval 고정)"]
    vpc.write_json(out / "b_jitter.json", res)
    print(json.dumps(vpc.jsonable(dict(seconds=round(time.perf_counter() - t0, 1), review=res["review"])),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
