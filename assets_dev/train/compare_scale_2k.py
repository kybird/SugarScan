"""2K 1차 — 인증 장면 풀에서 A 전체 프레임과 B 선택자+리더의 학습곡선 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 8차. Codex 2026-11-23 20:56 판정:
"인증 사례 증거를 양팔으로 보장한 뒤 시드 20261123·batch 8·Adam 2e-3·2K 실제 update
1차를 승인. A 는 배포와 같은 eval 을 주 결과로. BN 재계산은 학습 이미지만으로 진단 열 …
B 는 위치 선택자 수렴과 일반화가 우선: 선택자 동일 checkpoint/위치 고정→GT only 대
지터50% 를 같은 총 숫자 노출로 비교. … 2K 에서 A 전체·B 위치/GT/실제 예측 성적과
학습곡선·예측 큐 handoff."

설계(통과한 경로 = verify_path_contract_32.train_32 계약):
- 데이터: build_certified_pool 의 분할(train/val) 그대로. 배치 계획은 한 벌 — A·선택자·
  리더가 같은 스텝에 같은 장면을 본다(스텝마다 배치 8).
- A: 전체 416 프레임 8장 CTC. 2K update.
- B 선택자: 같은 8장에 BCE + GT 셀 size MSE. 2K update. **마지막 체크포인트를 고정**하고
- B 리더 두 팔(GT only / 지터 50%): 고정 선택자가 **학습 장면 전체**에서 낸 상자 오차를
  오차 풀로 쓴다(주기 갱신 없음 — Codex 보류). 배치 8 중 뒤 4슬롯이 지터 크롭. 두 팔의
  총 크롭 노출은 같다. 지터 50% 는 시험 팔이고 채택 비율이 아니다.
- 라벨 잘림: 획 픽셀 기준(certify_glyph_masks.strokes_edge_cut) — 잘리면 버리고 다시 뽑는다.
- 평가: 보호 val 단일 입력. A 는 eval() 이 주 결과, BN 재계산(학습 256장)은 진단 열.
  B 선택자는 라벨 IoU 와 별개로 획 전체 포함·상자 크기·배경 오위치를 적는다.
  실촬은 채점하지 않는다(이 지시는 합성 개발 실험 승인에 한한다).

사용(assets_dev/train, melotts):
  python -B -u compare_scale_2k.py --pool _diag/scale_pool_20261123 --out _diag/scale_2k_20261123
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
    CandidateA, CandidateBReader, CandidateBSelector,
    crop_loader_path, crop_pixel_range, make_target, set_deterministic,
    READ_CONF, GATE_SCORE, GATE_AREA, IN_SIZE,
)

HERE = Path(__file__).resolve().parent
DEVICE = dbn.DEV
SEED, LR, BATCH = 20261123, 2e-3, 8
PLAN_SEED, JITTER_SEED, QUEUE_SEED = SEED + 1, 20261127, 20261128
JIT_SLOTS = 4
RESAMPLE_MAX = 200
READOUT_N = 256
QUEUE_N = dict(a_confirmed=8, a_wrong_confirmed=8, a_wrong_lowconf=4, a_blank=4,
               b_gt_exact=8, b_gt_position_but_strokes_cut=8, b_j50_exact_where_gt_not=8)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(t):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()


def clone_state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def ckpts_for(steps):
    return sorted({steps // 8, steps // 4, steps // 2, 3 * steps // 4, steps})


# ── 풀 ────────────────────────────────────────────────────────────────────
class Pool:
    def __init__(self, d):
        self.dir = Path(d)
        self.meta = json.loads((self.dir / "pool.json").read_text(encoding="utf-8"))
        self.summary, self.rows = self.meta["summary"], self.meta["rows"]
        z = np.load(self.dir / "pool_inputs.npz")
        self.frames_u8, self.crops = z["frames_u8"], z["crops"]
        self.xs, self.ys, self.offs = z["stroke_xs"], z["stroke_ys"], z["stroke_offsets"]
        self._gz = np.load(self.dir / "pool_grays.npz")
        self._gray = {}

    def gray(self, i):
        if i not in self._gray:
            self._gray[i] = self._gz[f"g{i:04d}"]
        return self._gray[i]

    def strokes(self, i):
        a, b = self.offs[i], self.offs[i + 1]
        return self.xs[a:b], self.ys[a:b]

    def lb(self, i):
        r = self.rows[i]["letterbox"]
        return r["r"], r["dx"], r["dy"]

    def values(self, idxs):
        return [self.rows[i]["value"] for i in idxs]


def frame_x(frames_u8, idx):
    """frame_tensor 과 같은 값 — letterbox u8 → float32/255, (B,1,S,S)."""
    return torch.from_numpy(frames_u8[idx]).to(DEVICE).float().div(255).unsqueeze(1)


def stroke_state(pool, i, pred_orig):
    """예측 상자 크롭이 그 장면의 획 픽셀을 다 담는가(인증 경계 규칙), 덮는 비율은 얼마인가."""
    rng4 = crop_pixel_range(tuple(pool.rows[i]["gray_hw"]), pred_orig)
    if rng4 is None:
        return False, 0.0, "none"
    xs, ys = pool.strokes(i)
    full = not cgm.strokes_edge_cut(xs, ys, rng4)
    cover = float(((xs >= rng4[0]) & (xs < rng4[2]) & (ys >= rng4[1]) & (ys < rng4[3])).mean())
    return bool(full), cover, ("full" if full else ("partial" if cover > 0 else "none"))


def pool_gate(pool, frozen_dir, prot_path):
    """양 팔이 같은 인증 증거를 보게 — 풀 해시·행별 텐서 해시·동결 32·보호 127 의 텐서가
    각각의 승인 기록과 같은지."""
    hb = pool.summary["hash_bindings"]
    fz = json.loads((frozen_dir / "frozen32.json").read_text(encoding="utf-8"))["rows"]
    prot = json.loads(Path(prot_path).read_text(encoding="utf-8"))["rows"]
    fsha, psha = {r["seed"]: r for r in fz}, {r["seed"]: r for r in prot}
    drift, ok_f, ok_p = [], 0, 0
    for i, r in enumerate(pool.rows):
        x = torch.from_numpy(pool.frames_u8[i]).float().div(255).numpy()
        f, c = tensor_sha(x), tensor_sha(pool.crops[i])
        if f != r["frame_tensor_sha256"] or c != r["crop_tensor_sha256"]:
            drift.append(i)
        if r["seed"] in fsha:
            ok_f += int(fsha[r["seed"]]["frame_tensor_sha256"] == f and fsha[r["seed"]]["gt_crop_tensor_sha256"] == c)
        if r["seed"] in psha:
            ok_p += int(psha[r["seed"]]["frame_tensor_sha256"] == f and psha[r["seed"]]["crop_tensor_sha256"] == c)
    g = dict(pool_inputs_sha_ok=hb["pool_inputs_sha256"] == sha_file(pool.dir / "pool_inputs.npz"),
             pool_grays_sha_ok=hb["pool_grays_sha256"] == sha_file(pool.dir / "pool_grays.npz"),
             row_tensor_drift=drift, frozen32_tensors_identical=f"{ok_f}/{len(fsha)}",
             protected127_tensors_identical=f"{ok_p}/{len(prot)}",
             frozen32_in_train=sum(r["frozen"] and r["split"] == "train" for r in pool.rows),
             protected127_in_pool=sum(r["protected127"] for r in pool.rows),
             protected127_in_val=sum(r["protected127"] and r["split"] == "val" for r in pool.rows),
             protected127_ignored_as_damaged=len(psha) - sum(r["protected127"] for r in pool.rows))
    moved = [r for r in pool.rows if r["frozen"] and r["split"] != "train"]
    prot_groups = {r["near_group"] for r in pool.rows if r["protected127"]}
    # 동결 32장은 학습 승인 장면이지만, 보호 장면과 한 근접 그룹이면 보호 규칙이 우선해 val 로 간다.
    g["frozen32_moved_to_val"] = [dict(seed=r["seed"], near_group=r["near_group"]) for r in moved]
    g["frozen32_moved_all_val_and_grouped_with_protected"] = all(
        r["split"] == "val" and r["near_group"] in prot_groups for r in moved)
    g["passed"] = bool(g["pool_inputs_sha_ok"] and g["pool_grays_sha_ok"] and not drift
                       and ok_f == len(fsha) == 32 and ok_p == g["protected127_in_pool"]
                       and g["protected127_in_val"] == g["protected127_in_pool"]
                       and g["frozen32_moved_all_val_and_grouped_with_protected"])
    return g


def by_profile(pool, va_idx, *flag_lists):
    """보호 val 을 프로파일별로 가른다 — 근접 그룹 규칙이 val 의 프로파일 구성을 기울일 수 있어서.
    flag_lists: val 순서와 정렬된 불리언 리스트들(이름은 names)."""
    out = {}
    for i, *fs in zip(va_idx, *flag_lists):
        d = out.setdefault(pool.rows[i]["profile"], [0] + [0] * len(fs))
        d[0] += 1
        for k, f in enumerate(fs):
            d[k + 1] += int(bool(f))
    return out


def make_plan(train_idx, steps):
    """배치 순서 — 고정 시드로 매 epoch 다시 섞는다. 한 벌을 A·선택자·리더가 같이 쓴다."""
    rng = random.Random(PLAN_SEED)
    plan = []
    while len(plan) < steps:
        p = list(train_idx)
        rng.shuffle(p)
        for s in range(0, len(p) - len(p) % BATCH, BATCH):
            plan.append(p[s:s + BATCH])
            if len(plan) >= steps:
                break
    return plan


# ── 학습 ──────────────────────────────────────────────────────────────────
def save_ckpt(path, module, extra):
    module.eval()
    torch.save(dict(state=clone_state(module), seed=SEED, **extra), path)
    return sha_file(path)


def window_means(losses, w=250):
    return [round(float(np.mean(losses[s:s + w])), 4) for s in range(0, len(losses), w)]


def train_a(pool, plan, ckpts, out):
    torch.manual_seed(SEED)
    model = CandidateA().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    losses, shas, updates = [], {}, 0
    for step, idx in enumerate(plan, 1):
        model.train()
        seq, _ = model(frame_x(pool.frames_u8, idx))
        loss = vpc.ctc_batch(seq, pool.values(idx))
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        losses.append(float(loss))
        if step in ckpts:
            shas[step] = save_ckpt(out / "ckpt" / f"A_{step}.pt", model, dict(arm="A", step=step, updates=updates))
    return shas, dict(updates=updates, ctc_loss_window_means=window_means(losses))


def train_selector(pool, plan, ckpts, out):
    """선택자만 학습한다. 모델 생성 순서(선택자→리더)는 train_32 계약과 같아서 리더 초기
    상태도 그 실행과 같다."""
    torch.manual_seed(SEED)
    sel, rdr = CandidateBSelector().to(DEVICE), CandidateBReader().to(DEVICE)
    rdr_init = clone_state(rdr)
    opt = torch.optim.Adam(sel.parameters(), lr=LR)
    gate, size, shas, updates = [], [], {}, 0
    for step, idx in enumerate(plan, 1):
        sel.train()
        obj, sz = sel(frame_x(pool.frames_u8, idx))
        G = obj.shape[-1]
        items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]
        loss_gate = F.binary_cross_entropy_with_logits(
            obj.squeeze(1), torch.stack([make_target(b, G) for b in items]).to(DEVICE))
        loss_size = car.size_loss_at_gt_cell(sz, items, G)
        opt.zero_grad()
        (loss_gate + loss_size).backward()
        opt.step()
        updates += 1
        gate.append(float(loss_gate))
        size.append(float(loss_size))
        if step in ckpts:
            shas[step] = save_ckpt(out / "ckpt" / f"SEL_{step}.pt", sel, dict(arm="selector", step=step, updates=updates))
    return sel, rdr_init, shas, dict(updates=updates, gate_loss_window_means=window_means(gate),
                                     size_loss_window_means=window_means(size))


def train_reader(arm, n_jit, rdr_init, pool, plan, ckpts, pool_e, out):
    """리더만 학습(선택자 고정과 무관). 배치 8 중 뒤 n_jit 슬롯이 지터 — 총 노출은 팔마다 같다."""
    rdr = CandidateBReader().to(DEVICE)
    rdr.load_state_dict(rdr_init)
    opt = torch.optim.Adam(rdr.parameters(), lr=LR)
    rng = random.Random(JITTER_SEED + n_jit)
    losses, shas, stats, updates = [], {}, Counter(), 0
    for step, idx in enumerate(plan, 1):
        batch = []
        for slot, i in enumerate(idx):
            if slot >= BATCH - n_jit:
                crop, info = jitter_crop(rng, pool_e, i, pool, pool.rows[i]["crop_tensor_sha256"])
                stats["fallback_gt" if info.get("fallback") else "jitter_kept"] += 1
                stats["jitter_identical_to_gt"] += int(bool(info.get("identical")))
                for k, v in info["rejected"].items():
                    stats["rejected_" + k] += v
            else:
                crop = pool.crops[i]
                stats["gt"] += 1
            batch.append(crop)
        rdr.train()
        seq = rdr(torch.from_numpy(np.stack(batch)).to(DEVICE).unsqueeze(1))
        loss = vpc.ctc_batch(seq, pool.values(idx))
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        losses.append(float(loss))
        if step in ckpts:
            shas[step] = save_ckpt(out / "ckpt" / f"RDR_{arm}_{step}.pt", rdr,
                                   dict(arm=f"reader_{arm}", step=step, updates=updates, jitter_slots=n_jit))
    return shas, dict(updates=updates, ctc_loss_window_means=window_means(losses), exposures=dict(stats),
                      exposures_total=sum(stats[k] for k in ("gt", "jitter_kept", "fallback_gt")))


def jitter_crop(rng, pool_e, i, pool, gt_sha):
    """고정 선택자의 학습 장면 오차 하나를 이 장면의 GT 상자에 더해 공용 경로로 자른다.
    획 픽셀 하나라도 크롭 밖이면(라벨 잘림) 버리고 다시 뽑는다."""
    g = pool.rows[i]["gt_box_letterbox"]
    gw, gh = g[2] - g[0], g[3] - g[1]
    gray, (xs, ys), (r, dx, dy) = pool.gray(i), pool.strokes(i), pool.lb(i)
    rejected = Counter()
    for _ in range(RESAMPLE_MAX):
        e = pool_e[rng.randrange(len(pool_e))]
        box = [g[0] + e[0] * gw, g[1] + e[1] * gh, g[2] + e[2] * gw, g[3] + e[3] * gh]
        orig = car.letterbox_to_original(box, r, dx, dy)
        rng4 = crop_pixel_range(gray.shape, orig)
        if rng4 is None:
            rejected["empty_range"] += 1
            continue
        if cgm.strokes_edge_cut(xs, ys, rng4):
            rejected["label_cut"] += 1
            continue
        crop = crop_loader_path(gray, orig)
        return crop, dict(rejected=dict(rejected), identical=tensor_sha(crop) == gt_sha)
    return pool.crops[i], dict(rejected=dict(rejected), fallback=True)


# ── 평가 ──────────────────────────────────────────────────────────────────
def selector_rows(sel, pool, idxs):
    """라벨 IoU 와 별개로 — 예측 상자가 획 픽셀을 다 담는가·상자 크기·배경 오위치.
    e 는 네 변 오차를 GT 크기로 나눈 값(지터 오차 풀)."""
    rows = []
    with torch.no_grad():
        for s in range(0, len(idxs), 32):
            part = idxs[s:s + 32]
            obj, sz = sel(frame_x(pool.frames_u8, part))
            for j, i in enumerate(part):
                p = car.predict_box(obj[j:j + 1], sz[j:j + 1])
                g = pool.rows[i]["gt_box_letterbox"]
                gw, gh = g[2] - g[0], g[3] - g[1]
                r, dx, dy = pool.lb(i)
                orig = car.letterbox_to_original(p["lbx"], r, dx, dy)
                full, cover, state = stroke_state(pool, i, orig)
                rows.append(dict(
                    i=i, iou=vpc.box_iou(p["lbx"], g), cell_hit=car.gt_cell(g, p["grid"]) == p["cell"],
                    gate_pass=bool(p["score"] >= GATE_SCORE and p["fraction"] >= GATE_AREA),
                    score=p["score"], fraction=p["fraction"], stroke_full=full, stroke_cover=cover, stroke_state=state,
                    center_dx=((p["lbx"][0] + p["lbx"][2]) - (g[0] + g[2])) / 2 / gw,
                    center_dy=((p["lbx"][1] + p["lbx"][3]) - (g[1] + g[3])) / 2 / gh,
                    size_ratio_w=(p["lbx"][2] - p["lbx"][0]) / gw, size_ratio_h=(p["lbx"][3] - p["lbx"][1]) / gh,
                    e=[(p["lbx"][0] - g[0]) / gw, (p["lbx"][1] - g[1]) / gh,
                       (p["lbx"][2] - g[2]) / gw, (p["lbx"][3] - g[3]) / gh]))
    return rows


def selector_summary(rows):
    med = lambda k: float(np.median([r[k] for r in rows]))
    return dict(n=len(rows), iou50=sum(r["iou"] >= .5 for r in rows), iou75=sum(r["iou"] >= .75 for r in rows),
                median_iou=med("iou"), cell_hit=sum(r["cell_hit"] for r in rows),
                gate_pass=sum(r["gate_pass"] for r in rows), stroke_full=sum(r["stroke_full"] for r in rows),
                stroke_state=dict(Counter(r["stroke_state"] for r in rows)), median_stroke_cover=med("stroke_cover"),
                background_mislocalized_gated=sum(1 for r in rows if r["stroke_state"] == "none" and r["gate_pass"]),
                median_abs_center_offset=[float(np.median([abs(r["center_dx"]) for r in rows])),
                                          float(np.median([abs(r["center_dy"]) for r in rows]))],
                median_size_ratio=[med("size_ratio_w"), med("size_ratio_h")], median_score=med("score"))


def real_rows(sel, rdr, pool, idxs):
    """실제 경로(run_b, 단일 입력·eval). 획 보존은 기하가 아니라 획 픽셀 기준."""
    rows = []
    with torch.no_grad():
        for i in idxs:
            p = car.run_b(sel, rdr, pool.gray(i), frame_x(pool.frames_u8, [i])[0], *pool.lb(i))
            full, cover, state = stroke_state(pool, i, p["orig_box"])
            rows.append(dict(i=i, text=p["text"], confidence=p["confidence"], score=p["score"], fraction=p["fraction"],
                             iou=vpc.box_iou(p["lbx"], pool.rows[i]["gt_box_letterbox"]),
                             cell_hit=car.gt_cell(pool.rows[i]["gt_box_letterbox"], p["grid"]) == p["cell"],
                             gate_pass=bool(p["gate_pass"]), crop_ok=bool(p["crop_ok"]),
                             strokes_retained=full, gt_cover=cover, stroke_state=state, crop=p["crop"]))
    return rows


def eval_a(state, ctx, pool):
    model = CandidateA().to(DEVICE).eval()
    model.load_state_dict(state)
    n_tr, n_va = len(ctx["tr_sub"]), len(ctx["va_idx"])
    out = {}
    t, c = dbn.decode(model, ctx["f_tr"], list(range(n_tr)), 1, dbn.fe_a)
    out["train_readout_eval"] = dbn.text_metrics(t, c, ctx["vals_tr"], keep_texts=False)
    t, c = dbn.decode(model, ctx["f_va"], list(range(n_va)), 1, dbn.fe_a)
    out["val_eval"] = dbn.text_metrics(t, c, ctx["vals_va"], keep_texts=False)            # 주 결과(배포와 같은 eval)
    for name, pos in (("val_value_seen_in_train", ctx["seen_pos"]), ("val_value_unseen_in_train", ctx["unseen_pos"])):
        out[name] = dbn.text_metrics([t[k] for k in pos], [c[k] for k in pos], [ctx["vals_va"][k] for k in pos],
                                     keep_texts=False) if pos else None
    m32 = dbn.recalibrate(model, [list(range(s, min(s + 32, n_tr))) for s in range(0, n_tr, 32)], ctx["f_tr"], dbn.fe_a)
    t2, c2 = dbn.decode(m32, ctx["f_tr"], list(range(n_tr)), 1, dbn.fe_a)
    out["diag_train_readout_bn_recalculated_on_train256"] = dbn.text_metrics(t2, c2, ctx["vals_tr"], keep_texts=False)
    t2, c2 = dbn.decode(m32, ctx["f_va"], list(range(n_va)), 1, dbn.fe_a)
    out["diag_val_eval_bn_recalculated_on_train256"] = dbn.text_metrics(t2, c2, ctx["vals_va"], keep_texts=False)
    out["val_by_profile_exact"] = by_profile(pool, ctx["va_idx"], [t[k] == ctx["vals_va"][k] for k in range(n_va)])
    rows = [dict(i=ctx["va_idx"][k], text=t[k], confidence=float(c[k])) for k in range(n_va)]
    return out, rows


def eval_reader(state, sel, pool, ctx):
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(state)
    n_tr, n_va = len(ctx["tr_sub"]), len(ctx["va_idx"])
    t, c = dbn.decode(rdr, pool.crops, ctx["tr_sub"], 1, dbn.fe_r)
    out = dict(train_readout_gt=dbn.text_metrics(t, c, ctx["vals_tr"], keep_texts=False))
    t, c = dbn.decode(rdr, pool.crops, ctx["va_idx"], 1, dbn.fe_r)
    out["val_gt_crop"] = dbn.text_metrics(t, c, ctx["vals_va"], keep_texts=False)
    for name, pos in (("val_gt_crop_value_unseen_in_train", ctx["unseen_pos"]),):
        out[name] = dbn.text_metrics([t[k] for k in pos], [c[k] for k in pos], [ctx["vals_va"][k] for k in pos],
                                     keep_texts=False) if pos else None
    rows = real_rows(sel, rdr, pool, ctx["va_idx"])
    out["val_real_path"] = dbn.real_path_summary(rows, ctx["vals_va"])
    for name, pos in (("val_real_path_value_seen_in_train", ctx["seen_pos"]),
                      ("val_real_path_value_unseen_in_train", ctx["unseen_pos"])):
        out[name] = dbn.real_path_summary([rows[k] for k in pos], [ctx["vals_va"][k] for k in pos]) if pos else None
    out["val_real_path_by_profile_n_position_exact"] = by_profile(
        pool, ctx["va_idx"], [r["iou"] >= .5 for r in rows], [r["text"] == ctx["vals_va"][k] for k, r in enumerate(rows)])
    out["val_real_path_wrong_confirmed_ids"] = [rows[k]["i"] for k in range(n_va)
                                                if rows[k]["text"] != "" and rows[k]["text"] != ctx["vals_va"][k]
                                                and rows[k]["confidence"] >= READ_CONF]
    return out, rows


# ── 예측 큐 ────────────────────────────────────────────────────────────────
def panel(u8):
    big_wh = (int(round(u8.shape[1] * IN_SIZE / u8.shape[0])), IN_SIZE)
    return cv2.cvtColor(cv2.resize(u8, big_wh, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def to_u8(t):
    return np.clip(np.round((np.asarray(t) + 0.5) * 255), 0, 255).astype(np.uint8)


def build_queue(out_dir, pool, ctx, a_by, sel_by, gt_by, j_by, step):
    vals = {i: pool.rows[i]["value"] for i in ctx["va_idx"]}
    rng = random.Random(QUEUE_SEED)
    strata = {
        "a_confirmed": [i for i in vals if a_by[i]["text"] == vals[i] and a_by[i]["confidence"] >= READ_CONF],
        "a_wrong_confirmed": [i for i in vals if a_by[i]["text"] not in ("", vals[i]) and a_by[i]["confidence"] >= READ_CONF],
        "a_wrong_lowconf": [i for i in vals if a_by[i]["text"] not in ("", vals[i]) and a_by[i]["confidence"] < READ_CONF],
        "a_blank": [i for i in vals if a_by[i]["text"] == ""],
        "b_gt_exact": [i for i in vals if gt_by[i]["text"] == vals[i]],
        "b_gt_position_but_strokes_cut": [i for i in vals if gt_by[i]["iou"] >= .5 and not gt_by[i]["strokes_retained"]],
        "b_j50_exact_where_gt_not": [i for i in vals if j_by[i]["text"] == vals[i] and gt_by[i]["text"] != vals[i]],
    }
    chosen = {}
    for k, cand in strata.items():
        for i in rng.sample(sorted(cand), min(QUEUE_N[k], len(cand))):
            chosen.setdefault(i, []).append(k)
    items = []
    for i in sorted(chosen):
        r = pool.rows[i]
        crops = [panel(to_u8(pool.crops[i]))]
        for by in (gt_by, j_by):
            crops.append(panel(to_u8(by[i]["crop"])) if by[i]["crop_ok"] else np.zeros((IN_SIZE, 624, 3), np.uint8))
        img = np.hstack([cv2.cvtColor(pool.frames_u8[i], cv2.COLOR_GRAY2BGR)] + crops)
        items.append(dict(img=img, sealed=dict(
            scene=i, seed=r["seed"], value=r["value"], value_seen_in_train=r["value_seen_in_train"], strata=chosen[i],
            A_text=a_by[i]["text"], A_confidence=a_by[i]["confidence"],
            selector=dict(iou=sel_by[i]["iou"], stroke_state=sel_by[i]["stroke_state"], score=sel_by[i]["score"],
                          gate_pass=sel_by[i]["gate_pass"]),
            B_gt_only=dict(text=gt_by[i]["text"], confidence=gt_by[i]["confidence"], iou=gt_by[i]["iou"],
                           stroke_state=gt_by[i]["stroke_state"]),
            B_j50=dict(text=j_by[i]["text"], confidence=j_by[i]["confidence"], iou=j_by[i]["iou"],
                       stroke_state=j_by[i]["stroke_state"]),
            frame_u8_sha256=r["frame_u8_sha256"], crop_tensor_sha256=r["crop_tensor_sha256"])))
    order = list(range(len(items)))
    random.Random(QUEUE_SEED + 1).shuffle(order)
    q = out_dir / "queue"
    q.mkdir()
    public, sealed = [], []
    for n, j in enumerate(order, 1):
        anon = f"p{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, png_roundtrip_identical=bool(np.array_equal(back, items[j]["img"])),
                           **items[j]["sealed"]))
    write_json(q / "manifest_public.json", dict(rows=public))
    write_json(q / "manifest_sealed.json", dict(step=step, strata_sizes={k: len(v) for k, v in strata.items()}, rows=sealed))
    return dict(public_rows=len(public), strata_sizes={k: len(v) for k, v in strata.items()},
                public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                all_png_roundtrip_identical=all(s["png_roundtrip_identical"] for s in sealed))


# ── 본문 ──────────────────────────────────────────────────────────────────
def main():
    global DEVICE
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--frozen", type=Path, default=HERE / "_diag/path_contract_32_final_20261123")
    ap.add_argument("--protected", type=Path, default=HERE / "_diag/bn_stats_20261123/protected_val.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    DEVICE = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()
    steps, ckpts = args.steps, ckpts_for(args.steps)

    pool = Pool(args.pool.resolve())
    gate = pool_gate(pool, args.frozen.resolve(), args.protected.resolve())
    write_json(out / "gate.json", gate)
    print(f"gate passed={gate['passed']} frozen32={gate['frozen32_tensors_identical']} "
          f"protected127={gate['protected127_tensors_identical']} drift={len(gate['row_tensor_drift'])}", flush=True)
    if not gate["passed"]:
        raise SystemExit("풀 관문 미통과 — 학습을 실행하지 않는다 (gate.json 참조)")
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    tr_sub = tr_idx[:READOUT_N]
    vals_tr, vals_va = pool.values(tr_sub), pool.values(va_idx)
    ctx = dict(tr_sub=tr_sub, va_idx=va_idx, vals_tr=vals_tr, vals_va=vals_va,
               f_tr=np.stack([torch.from_numpy(pool.frames_u8[i]).float().div(255).numpy() for i in tr_sub]),
               f_va=np.stack([torch.from_numpy(pool.frames_u8[i]).float().div(255).numpy() for i in va_idx]),
               seen_pos=[k for k, i in enumerate(va_idx) if pool.rows[i]["value_seen_in_train"]],
               unseen_pos=[k for k, i in enumerate(va_idx) if not pool.rows[i]["value_seen_in_train"]])
    plan = make_plan(tr_idx, steps)
    res = dict(scope="2K 1차 — 인증 장면 풀 학습곡선(A 전체 프레임 / B 선택자+리더)", device=DEVICE, gate=gate,
               design=dict(seed=SEED, plan_seed=PLAN_SEED, jitter_seed=JITTER_SEED, lr=LR, batch=BATCH, steps=steps,
                           checkpoints=ckpts, train_n=len(tr_idx), val_n=len(va_idx), readout_n=len(tr_sub),
                           val_value_unseen_n=len(ctx["unseen_pos"]),
                           b_reader="선택자 마지막 체크포인트 고정 · GT only 대 지터 50%(뒤 4슬롯) · 총 크롭 노출 동일",
                           a_main="eval() 단일 입력 — BN 재계산(학습 256장)은 진단 열",
                           plan_sha256=hashlib.sha256(json.dumps(plan).encode()).hexdigest()),
               A={}, selector={}, reader={"gt_only": {}, "j50": {}})
    print(f"train {len(tr_idx)} val {len(va_idx)} (value unseen in train {len(ctx['unseen_pos'])}) steps {steps} "
          f"ckpts {ckpts}", flush=True)

    # ── A ──
    shas, info = train_a(pool, plan, ckpts, out)
    res["A"]["training"], res["A"]["checkpoint_sha256"] = info, {str(k): v for k, v in shas.items()}
    a_rows_last = None
    for step in ckpts:
        st = torch.load(out / "ckpt" / f"A_{step}.pt", map_location=DEVICE)["state"]
        res["A"][str(step)], rows = eval_a(st, ctx, pool)
        a_rows_last = rows if step == ckpts[-1] else a_rows_last
        v = res["A"][str(step)]["val_eval"]
        d = res["A"][str(step)]["diag_val_eval_bn_recalculated_on_train256"]
        print(f"[A {step}] val {v['exact']}/{v['n']} confirmed {v['confirmed']} lowconf {v['exact_lowconf']} blank "
              f"{v['blank']} wrong {v['wrong_nonblank']} wrong_conf {v['wrong_confirmed']} | train readout eval/recal "
              f"{res['A'][str(step)]['train_readout_eval']['exact']}/"
              f"{res['A'][str(step)]['diag_train_readout_bn_recalculated_on_train256']['exact']} | diag val recal "
              f"{d['exact']} wrong_conf {d['wrong_confirmed']} | loss {info['ctc_loss_window_means']}", flush=True)
        write_json(out / "scale_2k.json", res)

    # ── B 선택자 ──
    sel, rdr_init, shas, info = train_selector(pool, plan, ckpts, out)
    res["selector"]["training"], res["selector"]["checkpoint_sha256"] = info, {str(k): v for k, v in shas.items()}
    sel_rows = {}
    for step in ckpts:
        s2 = CandidateBSelector().to(DEVICE).eval()
        s2.load_state_dict(torch.load(out / "ckpt" / f"SEL_{step}.pt", map_location=DEVICE)["state"])
        rows = selector_rows(s2, pool, va_idx)
        sel_rows[step] = rows
        res["selector"][str(step)] = dict(
            val=selector_summary(rows), train_readout=selector_summary(selector_rows(s2, pool, tr_sub)),
            val_by_profile_n_iou50_strokefull=by_profile(pool, va_idx, [r["iou"] >= .5 for r in rows],
                                                         [r["stroke_full"] for r in rows]))
        v = res["selector"][str(step)]["val"]
        print(f"[SEL {step}] val iou50 {v['iou50']} iou75 {v['iou75']} medIoU {v['median_iou']:.3f} cell {v['cell_hit']} "
              f"gate {v['gate_pass']} strokes {v['stroke_state']} bg_misloc_gated {v['background_mislocalized_gated']} "
              f"size {[round(x, 3) for x in v['median_size_ratio']]} | train readout iou50 "
              f"{res['selector'][str(step)]['train_readout']['iou50']} medIoU "
              f"{res['selector'][str(step)]['train_readout']['median_iou']:.3f}", flush=True)
        write_json(out / "scale_2k.json", res)
    # 고정 선택자(마지막 체크포인트) — 리더 두 팔과 오차 풀이 같은 선택자를 본다
    sel_fixed = CandidateBSelector().to(DEVICE).eval()
    sel_fixed.load_state_dict(torch.load(out / "ckpt" / f"SEL_{ckpts[-1]}.pt", map_location=DEVICE)["state"])
    # 오차 풀 — 고정 선택자가 학습 장면 전체에서 낸 오차(보호 검증 미사용)
    pool_rows = selector_rows(sel_fixed, pool, tr_idx)
    pool_e = [r["e"] for r in pool_rows]
    e = np.abs(np.array(pool_e))
    res["selector"]["error_pool"] = dict(
        n=len(pool_e), source="선택자 마지막 체크포인트의 학습 장면 전체 예측(보호 val 미사용)",
        iou50=sum(r["iou"] >= .5 for r in pool_rows), median_iou=float(np.median([r["iou"] for r in pool_rows])),
        stroke_full=sum(r["stroke_full"] for r in pool_rows),
        edge_abs_median=[float(x) for x in np.median(e, axis=0)], edge_abs_p90=[float(x) for x in np.percentile(e, 90, axis=0)])

    # ── B 리더: 선택자 고정(마지막 체크포인트), GT only 대 지터 50% ──
    real = {}
    for arm, n_jit in (("gt_only", 0), ("j50", JIT_SLOTS)):
        shas, info = train_reader(arm, n_jit, rdr_init, pool, plan, ckpts, pool_e, out)
        res["reader"][arm]["training"], res["reader"][arm]["checkpoint_sha256"] = info, {str(k): v for k, v in shas.items()}
        for step in ckpts:
            st = torch.load(out / "ckpt" / f"RDR_{arm}_{step}.pt", map_location=DEVICE)["state"]
            res["reader"][arm][str(step)], rows = eval_reader(st, sel_fixed, pool, ctx)
            real[(arm, step)] = rows
            v, g = res["reader"][arm][str(step)]["val_real_path"], res["reader"][arm][str(step)]["val_gt_crop"]
            print(f"[RDR {arm} {step}] val real path {v['exact']}/{v['n']} confirmed {v['confirmed']} · chain pos "
                  f"{v['chain']['position']} strokes {v['chain']['position_and_strokes']} exact "
                  f"{v['chain']['exact_of_position_and_strokes']} · wrong_conf {v['wrong_confirmed']} fail "
                  f"{v['failure_classes']} | val GT crop {g['exact']} confirmed {g['confirmed']} wrong_conf "
                  f"{g['wrong_confirmed']} | train GT {res['reader'][arm][str(step)]['train_readout_gt']['exact']} | loss "
                  f"{info['ctc_loss_window_means']}", flush=True)
            write_json(out / "scale_2k.json", res)
    last = ckpts[-1]
    wc = {arm: set(res["reader"][arm][str(last)]["val_real_path_wrong_confirmed_ids"]) for arm in ("gt_only", "j50")}
    res["reader"]["compare_at_last"] = dict(
        new_wrong_confirmed_in_j50=sorted(wc["j50"] - wc["gt_only"]),
        wrong_confirmed_resolved_by_j50=sorted(wc["gt_only"] - wc["j50"]),
        wrong_confirmed_both=sorted(wc["gt_only"] & wc["j50"]),
        real_path_exact_gt_only=res["reader"]["gt_only"][str(last)]["val_real_path"]["exact"],
        real_path_exact_j50=res["reader"]["j50"][str(last)]["val_real_path"]["exact"])

    # ── 예측 큐(마지막 체크포인트) ──
    a_by = {r["i"]: r for r in a_rows_last}
    sel_by = {r["i"]: r for r in sel_rows[last]}
    gt_by = {r["i"]: r for r in real[("gt_only", last)]}          # 크롭 배열은 큐 판에 쓴다(기록에서는 뺀다)
    j_by = {r["i"]: r for r in real[("j50", last)]}
    res["queue"] = build_queue(out, pool, ctx, a_by, sel_by, gt_by, j_by, last)
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=DEVICE,
                              gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None))
    res["hash_bindings"] = dict(
        script_sha256=sha_file(Path(__file__)), diagnose_bn_stats_sha256=sha_file(HERE / "diagnose_bn_stats.py"),
        certify_glyph_masks_sha256=sha_file(HERE / "certify_glyph_masks.py"),
        candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
        compare_ab_real_path_sha256=sha_file(HERE / "compare_ab_real_path.py"),
        verify_path_contract_32_sha256=sha_file(HERE / "verify_path_contract_32.py"),
        synth_panel_sha256=sha_file(HERE / "synth_panel.py"),
        build_certified_pool_sha256=sha_file(HERE / "build_certified_pool.py"),
        pool_json_sha256=sha_file(pool.dir / "pool.json"),
        pool_inputs_sha256=pool.summary["hash_bindings"]["pool_inputs_sha256"],
        pool_grays_sha256=pool.summary["hash_bindings"]["pool_grays_sha256"])
    res["not_claimed"] = ["실촬 성적(이 단계는 미채점)", "구조 우열 확정", "지터 50% 채택(시험 팔)", "BN 재계산 채택"]
    write_json(out / "scale_2k.json", res)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), queue=res["queue"],
                          compare=res["reader"]["compare_at_last"], scale_2k_sha256=sha_file(out / "scale_2k.json")),
                     ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
