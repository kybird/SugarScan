"""동결 후보의 BatchNorm 통계 정식 진단 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" — Codex 19:51 결정의 첫 단계.
선행 카드(path_contract_32_final_20261123)의 비공식 검산 "A_1024 eval() 10/32,
train 모드 순전파·BN 재계산 30/32"를 공식 도구·명령·n 으로 재현하고, 학습 32장과
분리된 **보호 합성**(기기 장면 인증 통과행 − Codex 보류 seed − 동결 32장)에서도
같은 비교를 한다. A 만이 아니라 B 의 선택자·리더(둘 다 BatchNorm 구조)도 같은
방식으로 본다 — compare_ab_real_path.py 는 두 팔을 모두 eval() 로 평가한다.

규칙(Codex 19:51):
- 동결 체크포인트의 가중치는 바꾸지 않는다 — 모든 진단은 복제 모델의 no_grad 순전파다.
- BN 재계산은 BN 층만 train() 상태로 두고 reset_running_stats()·momentum=None 으로
  **학습 32장**(A·선택자는 전체 프레임, 리더는 정확 GT 크롭)을 통과시켜 통계를 다시
  쌓는다. 학습 라벨·보호 검증·실촬으로 통계를 갱신하지 않는다.
- 배치 8·32 와 단일 입력 추론을 함께 기록한다. 단일 입력 eval() 이 배포 구성이다.
- train 모드 결과를 배포 성적으로 세지 않는다(배치 통계를 쓰는 진단일 뿐).
- 가중치 해시 불변과 BN running buffer 해시를 기록한다.

보호 합성은 값 비교에만 쓰인다 — 어떤 통계도 여기서 가져오지 않는다.

사용(assets_dev/train, melotts):
  python -B -u diagnose_bn_stats.py --frozen _diag/path_contract_32_final_20261123 \\
      --out _diag/bn_stats_20261123 [--device cuda|cpu]
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import torch.nn as nn

import compare_ab_real_path as car
import verify_path_contract_32 as vpc
from candidate_paths_smoke import (
    CandidateA, CandidateBSelector, CandidateBReader,
    greedy, ctc_conf, crop_loader_path, crop_pixel_range, load_first_batch,
    set_deterministic, IN_SIZE, READ_CONF, GATE_SCORE, GATE_AREA,
)
from train_band import letterbox

HERE = Path(__file__).resolve().parent
BUDGETS = vpc.BUDGETS
CROP_HW = vpc.CROP_HW
CERT_SRC = HERE / "_diag/glyph_mask_cert_device_r2_20261123/cert.json"
DEV = "cuda"                      # main 이 바꾼다(car.run_b 도 car.DEVICE 로 같이)


def x_frames(arr, idx):
    return torch.from_numpy(np.asarray(arr)[idx]).to(DEV).reshape(len(idx), 1, IN_SIZE, IN_SIZE)


def x_crops(arr, idx):
    return torch.from_numpy(np.asarray(arr)[idx]).to(DEV).reshape(len(idx), 1, *CROP_HW)


fe_a = lambda m, arr, idx: m(x_frames(arr, idx))[0]      # A: (B,C,T)
fe_sel = lambda m, arr, idx: m(x_frames(arr, idx))[0]    # 선택자: obj (재계산·통계용 순전파)
fe_r = lambda m, arr, idx: m(x_crops(arr, idx))          # 리더: (B,C,T)


# ── BN 조작 ────────────────────────────────────────────────────────────────
def bn_layers(model):
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]


def bn_variant(model, layers=None):
    """복제 모델을 eval 로 두고 BN 층(layers 를 주면 그것만)을 재계산 대기 상태로:
    reset_running_stats() · momentum=None(누적 평균) · BN 만 train()."""
    m = copy.deepcopy(model)
    m.eval()
    for j, mod in enumerate(bn_layers(m)):
        if layers is not None and j not in layers:
            continue
        mod.reset_running_stats()
        mod.momentum = None
        mod.train()
    return m


def recalibrate(model, batches, arr, featurize, layers=None):
    """BN 통계만 주어진 배치로 다시 쌓은 복제 모델(eval 로 되돌림)."""
    m = bn_variant(model, layers)
    with torch.no_grad():
        for idx in batches:
            featurize(m, arr, idx)
    m.eval()
    return m


def trainmode(model):
    """복제 모델을 BN 만 train 모드로 — 순전파가 저장 통계 대신 배치 통계를 쓴다."""
    m = copy.deepcopy(model)
    m.eval()
    for mod in bn_layers(m):
        mod.train()
    return m


def params_sha(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().numpy().astype(np.float32).tobytes())
    return h.hexdigest()


def buffers_sha(model):
    """BN running_mean·running_var·num_batches_tracked — 모델의 버퍼는 이것뿐이다."""
    h = hashlib.sha256()
    for name, b in model.named_buffers():
        h.update(name.encode())
        h.update(b.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def bn_stat_gap(model, batches, arr, featurize):
    """eval 모드(=저장 통계로 정규화)로 순전파하며 각 BN **입력**의 모집단 통계를 모아
    저장된 running 통계와 비교한다. gap_mean = |실제 평균 − 저장 평균| / sqrt(저장 분산)
    (채널 최댓값·중앙값), var_ratio = 실제 분산 / 저장 분산. 최종 가중치가 내는 활성
    분포와 저장 통계가 어긋나는지를 층별로 잰다."""
    m = copy.deepcopy(model)
    m.eval()
    acc = {}
    names = {id(mod): n for n, mod in m.named_modules() if isinstance(mod, nn.BatchNorm2d)}

    def grab(mod, inp, out):
        x = inp[0].double()
        acc.setdefault(names[id(mod)], []).append(
            (float(x.shape[0] * x.shape[2] * x.shape[3]), x.sum(dim=(0, 2, 3)), (x * x).sum(dim=(0, 2, 3))))

    hooks = [mod.register_forward_hook(grab) for mod in bn_layers(m)]
    with torch.no_grad():
        for idx in batches:
            featurize(m, arr, idx)
    for h in hooks:
        h.remove()
    rows = []
    for n, mod in m.named_modules():
        if not isinstance(mod, nn.BatchNorm2d):
            continue
        cnt = sum(a[0] for a in acc[n])
        mean = sum(a[1] for a in acc[n]) / cnt
        var = sum(a[2] for a in acc[n]) / cnt - mean ** 2
        rm, rv = mod.running_mean.double().to(mean.device), mod.running_var.double().to(mean.device)
        gap = (mean - rm).abs() / (rv + mod.eps).sqrt()
        ratio = var / (rv + mod.eps)
        rows.append(dict(layer=n, momentum_at_save=mod.momentum,
                         num_batches_tracked=int(mod.num_batches_tracked),
                         gap_mean_max=float(gap.max()), gap_mean_median=float(gap.median()),
                         var_ratio_min=float(ratio.min()), var_ratio_median=float(ratio.median()),
                         var_ratio_max=float(ratio.max())))
    return rows


# ── 판독·집계 ──────────────────────────────────────────────────────────────
def decode(model, arr, idxs, batch, featurize):
    """idxs 를 batch 장씩 순전파해 (texts, confs). batch=1 은 한 장씩 — 배포 구성."""
    texts, confs = [], []
    with torch.no_grad():
        for s in range(0, len(idxs), batch):
            seq = featurize(model, arr, idxs[s:s + batch])
            for i in range(seq.shape[0]):
                texts.append(greedy(seq[i].cpu().numpy()))
                confs.append(ctc_conf(seq[i]))
    return texts, confs


def decode_grouped(model, arr, batches, featurize):
    """주어진 배치 조성(인덱스 리스트의 리스트)으로 순전파 — 배치 통계가 조성에
    달려 있어 train 모드 비교는 학습 배치 구성을 그대로 쓴다. 결과는 장 번호 순."""
    n = sum(len(b) for b in batches)
    texts, confs = [None] * n, [None] * n
    with torch.no_grad():
        for idx in batches:
            seq = featurize(model, arr, idx)
            for j, i in enumerate(idx):
                texts[i], confs[i] = greedy(seq[j].cpu().numpy()), ctc_conf(seq[j])
    return texts, confs


def text_metrics(texts, confs, values, keep_texts=True):
    ex = [t == v for t, v in zip(texts, values)]
    cf = [float(c) for c in confs]
    wrong = [t != "" and not e for t, e in zip(texts, ex)]
    m = dict(
        n=len(ex), exact=sum(ex),
        confirmed=sum(e and c >= READ_CONF for e, c in zip(ex, cf)),
        exact_lowconf=sum(e and c < READ_CONF for e, c in zip(ex, cf)),
        blank=sum(t == "" for t in texts),
        wrong_nonblank=sum(wrong),
        wrong_confirmed=sum(w and c >= READ_CONF for w, c in zip(wrong, cf)),
        median_conf_correct=(float(np.median([c for e, c in zip(ex, cf) if e])) if any(ex) else None))
    if keep_texts:
        m["texts"] = list(texts)
    return m


def selector_rows(sel, arr, batches, gt_lbx):
    """선택자 예측 상자를 GT 상자(letterbox 좌표)와 비교 — 결과는 장 번호 순."""
    n = sum(len(b) for b in batches)
    rows = [None] * n
    with torch.no_grad():
        for idx in batches:
            obj, size = sel(x_frames(arr, idx))
            for j, i in enumerate(idx):
                p = car.predict_box(obj[j:j + 1], size[j:j + 1])
                g = gt_lbx[i]
                gw, gh = g[2] - g[0], g[3] - g[1]
                gc = car.gt_cell(g, p["grid"])
                rows[i] = dict(
                    iou=vpc.box_iou(p["lbx"], g), score=p["score"], fraction=p["fraction"],
                    cell=(list(p["cell"]), None if gc is None else list(gc)), cell_hit=gc == p["cell"],
                    gate_pass=bool(p["score"] >= GATE_SCORE and p["fraction"] >= GATE_AREA),
                    center_dx=((p["lbx"][0] + p["lbx"][2]) - (g[0] + g[2])) / 2 / gw,
                    center_dy=((p["lbx"][1] + p["lbx"][3]) - (g[1] + g[3])) / 2 / gh,
                    size_ratio_w=(p["lbx"][2] - p["lbx"][0]) / gw,
                    size_ratio_h=(p["lbx"][3] - p["lbx"][1]) / gh,
                    lbx=[round(v, 3) for v in p["lbx"]])
    return rows


def selector_summary(rows):
    med = lambda k: float(np.median([r[k] for r in rows]))
    return dict(n=len(rows), iou50=sum(r["iou"] >= .5 for r in rows), iou75=sum(r["iou"] >= .75 for r in rows),
                median_iou=med("iou"), cell_hit=sum(r["cell_hit"] for r in rows),
                gate_pass=sum(r["gate_pass"] for r in rows),
                median_abs_center_offset=[float(np.median([abs(r["center_dx"]) for r in rows])),
                                          float(np.median([abs(r["center_dy"]) for r in rows]))],
                median_size_ratio=[med("size_ratio_w"), med("size_ratio_h")],
                median_score=med("score"))


def stroke_retention(shape, pred_orig, gt_orig):
    """예측 상자로 자른 픽셀 범위가 GT 상자로 자른 범위(±2px 패드 포함 = 획 전체)를
    통째로 담는가, 그리고 GT 범위 중 덮는 면적 비율. 범위 식은 crop_loader_path 것 하나다."""
    g = crop_pixel_range(shape, gt_orig)
    p = crop_pixel_range(shape, pred_orig)
    if g is None:
        raise ValueError("GT crop range is empty")
    if p is None:
        return False, 0.0
    inside = p[0] <= g[0] and p[1] <= g[1] and p[2] >= g[2] and p[3] >= g[3]
    ix, iy = max(0, min(p[2], g[2]) - max(p[0], g[0])), max(0, min(p[3], g[3]) - max(p[1], g[1]))
    return bool(inside), float(ix * iy) / float((g[2] - g[0]) * (g[3] - g[1]))


def real_path_rows(sel, rdr, frames, grays, lbs, gt_orig, gt_lbx):
    """합성 검증과 실촬 e2e 가 쓰는 run_b 하나로 장마다 돌린다(단일 입력·eval).
    run_b 는 (1,S,S) 텐서를 받아 스스로 배치 축을 단다(frame_tensor 의 반환형)."""
    rows = []
    with torch.no_grad():
        for i in range(len(frames)):
            x = x_frames(frames, [i])[0]
            p = car.run_b(sel, rdr, grays[i], x, *lbs[i])
            inside, cover = stroke_retention(grays[i].shape[:2], p["orig_box"], gt_orig[i])
            rows.append(dict(
                text=p["text"], confidence=p["confidence"], score=p["score"], fraction=p["fraction"],
                iou=vpc.box_iou(p["lbx"], gt_lbx[i]), cell_hit=car.gt_cell(gt_lbx[i], p["grid"]) == p["cell"],
                gate_pass=bool(p["gate_pass"]), crop_ok=bool(p["crop_ok"]),
                strokes_retained=inside, gt_cover=cover,
                pred_box_orig=[round(v, 3) for v in p["orig_box"]],
                pred_box_lbx=[round(v, 3) for v in p["lbx"]]))
    return rows


def failure_class(row, value):
    c = vpc.classify_failure(row, value)
    if c not in ("position_miss", "gate_fail", "crop_fail") and not row["strokes_retained"]:
        return "strokes_cut+" + c
    return c


def real_path_summary(rows, values):
    m = text_metrics([r["text"] for r in rows], [r["confidence"] for r in rows], values, keep_texts=False)
    pos = [r for r in rows if r["iou"] >= .5]
    keep = [r for r in pos if r["strokes_retained"]]
    by = {id(r): v for r, v in zip(rows, values)}
    m.update(
        position_reached_iou50=len(pos), cell_hit=sum(r["cell_hit"] for r in rows),
        gate_pass=sum(r["gate_pass"] for r in rows), crop_ok=sum(r["crop_ok"] for r in rows),
        strokes_retained=sum(r["strokes_retained"] for r in rows),
        median_iou=float(np.median([r["iou"] for r in rows])),
        median_gt_cover=float(np.median([r["gt_cover"] for r in rows])),
        chain=dict(
            position=len(pos), position_and_strokes=len(keep),
            exact_of_position_and_strokes=sum(1 for r in keep if r["text"] == by[id(r)]),
            confirmed_of_position_and_strokes=sum(1 for r in keep if r["text"] == by[id(r)]
                                                 and r["confidence"] >= READ_CONF)),
        failure_classes=dict(Counter(failure_class(r, v) for r, v in zip(rows, values))))
    return m


# ── 데이터 ────────────────────────────────────────────────────────────────
def gt_box_of(quad):
    q = np.asarray(quad, np.float32)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def load_frozen(frozen_dir):
    """동결 산출물 — 체크포인트·입력 SHA 를 기록과 대조하고, 같은 규칙으로 다시 동결해도
    같은 텐서인지 확인한다. grays·letterbox 인자·반올림 없는 GT 상자는 여기서 얻는다."""
    train_32 = json.loads((frozen_dir / "train_32.json").read_text(encoding="utf-8"))
    fz = json.loads((frozen_dir / "frozen32.json").read_text(encoding="utf-8"))
    npz = np.load(frozen_dir / "frozen32_inputs.npz")
    frames, crops = npz["frames"], npz["crops"]
    drift = [f"frame:{r['seed']}" for i, r in enumerate(fz["rows"]) if vpc.tensor_sha(frames[i]) != r["frame_tensor_sha256"]]
    drift += [f"crop:{r['seed']}" for i, r in enumerate(fz["rows"]) if vpc.tensor_sha(crops[i]) != r["gt_crop_tensor_sha256"]]
    meta, (fr2, _, cr2, _, grays, lbs) = vpc.freeze_32()
    reproduced = ([r["seed"] for r in meta["rows"]] == [r["seed"] for r in fz["rows"]]
                  and len(fr2) == len(frames) and all(vpc.tensor_sha(a) == vpc.tensor_sha(b) for a, b in zip(fr2, frames))
                  and all(vpc.tensor_sha(a) == vpc.tensor_sha(b) for a, b in zip(cr2, crops)))
    # 반올림 없는 GT 상자(기록은 소수 셋째 자리까지라 int() 경계에서 1px 어길 수 있다).
    gt_exact, same_gray, same_crop = [], [], []
    for i, r in enumerate(fz["rows"]):
        _, label, gray, quad, _ = car.render_frame(r["seed"])
        box = gt_box_of(quad)
        gt_exact.append(box)
        same_gray.append(bool(np.array_equal(gray, grays[i])) and label == r["value"])
        same_crop.append(vpc.tensor_sha(crop_loader_path(gray, box)) == r["gt_crop_tensor_sha256"])
    cks, ck_drift = {}, []
    for arm in ("A", "B"):
        for b in BUDGETS:
            ck = frozen_dir / "ckpt" / f"{arm}_{b}_last.pt"
            sha = vpc.sha256_file(ck)
            if sha != train_32[f"{arm}_{b}"]["checkpoint_sha256"]:
                ck_drift.append(ck.name)
            cks[f"{arm}_{b}"] = dict(file=ck.name, sha256=sha, state=torch.load(ck, map_location=DEV))
    gate = dict(frozen_dir=str(frozen_dir), frozen32_json_sha256=vpc.sha256_file(frozen_dir / "frozen32.json"),
                frozen32_inputs_sha256=vpc.sha256_file(frozen_dir / "frozen32_inputs.npz"),
                input_drift=drift, freeze_32_reproduces_frozen=reproduced,
                rerender_gray_identical=all(same_gray), rerender_crop_sha_matches=all(same_crop),
                checkpoint_drift=ck_drift)
    return fz, frames, crops, grays, lbs, gt_exact, cks, gate


def build_protected(frozen_rows):
    """보호 합성 — 인증 통과행에서 보류 seed 와 동결 32장을 뺀 나머지 전부(시드 오름차순)."""
    certified = [r for r in json.loads(CERT_SRC.read_text(encoding="utf-8"))["rows"] if r["certified"]]
    frozen_seeds = {r["seed"] for r in frozen_rows}
    held_in = sorted({r["seed"] for r in certified if r["seed"] in car.HELD_SEEDS})
    pool = sorted((r for r in certified if r["seed"] not in car.HELD_SEEDS and r["seed"] not in frozen_seeds),
                  key=lambda r: r["seed"])
    rows, frames, frames_u8, crops, crops_u8, grays, lbs, gt_orig = [], [], [], [], [], [], [], []
    for k, r in enumerate(pool, 1):
        x, label, gray, quad, (ra, dxa, dya) = car.render_frame(r["seed"])
        if label != r["value"]:
            raise ValueError(f"label drift {r['seed']}: {label} != {r['value']}")
        box = gt_box_of(quad)
        crop = crop_loader_path(gray, box)
        if crop is None:
            raise ValueError(f"empty certified crop: {r['seed']}")
        lb = letterbox(gray, IN_SIZE)[0]
        sha = vpc.tensor_sha(crop)
        rows.append(dict(
            k=k, seed=r["seed"], value=r["value"], digit_n=len(r["value"]), repeat=vpc.has_repeat(r["value"]),
            min_sep=r["min_sep"], gt_box_orig=[round(v, 3) for v in box],
            gt_box_letterbox=[round(v, 3) for v in (box[0] * ra + dxa, box[1] * ra + dya,
                                                    box[2] * ra + dxa, box[3] * ra + dya)],
            crop_tensor_sha256=sha, certified_tensor_sha256=r["tensor_sha256"],
            crop_matches_certification=sha == r["tensor_sha256"],
            frame_tensor_sha256=vpc.tensor_sha(x.numpy()),
            frame_u8_sha256=vpc.sha256_bytes(np.ascontiguousarray(lb).tobytes())))
        frames.append(x.numpy()[0])
        frames_u8.append(lb)
        crops.append(crop)
        crops_u8.append(np.clip(np.round((crop + 0.5) * 255), 0, 255).astype(np.uint8))
        grays.append(gray)
        lbs.append((ra, dxa, dya))
        gt_orig.append(box)
    meta = dict(
        source=str(CERT_SRC.relative_to(HERE)), source_sha256=vpc.sha256_file(CERT_SRC),
        rule=(f"기기 장면 인증 통과행({len(certified)})에서 Codex 보류 seed 와 동결 32장(학습·BN 재계산에 쓴 장)을 "
              "빼고 시드 오름차순으로 전부. 값은 비교에만 쓰고 어떤 통계도 여기서 가져오지 않는다."),
        certified_pool=len(certified), held_still_certified=held_in, frozen_seeds_n=len(frozen_seeds),
        n=len(rows), distinct_values=len({r["value"] for r in rows}),
        repeat_n=sum(r["repeat"] for r in rows),
        strata=dict(Counter(f"d{r['digit_n']}" for r in rows)),
        min_sep_range=[min(r["min_sep"] for r in rows), max(r["min_sep"] for r in rows)],
        all_crop_matches_certification=all(r["crop_matches_certification"] for r in rows),
        rows=rows)
    return meta, dict(frames=np.stack(frames), frames_u8=np.stack(frames_u8), crops=np.stack(crops),
                      crops_u8=np.stack(crops_u8), grays=grays, lbs=lbs, gt_orig=gt_orig)


# ── A ─────────────────────────────────────────────────────────────────────
def diagnose_a(ck, frames, values, plan4, vf, vv):
    model = CandidateA().to(DEV).eval()
    model.load_state_dict(ck["state"]["model"])
    w0, buf0 = params_sha(model), buffers_sha(model)
    tr_idx, va_idx = list(range(len(values))), list(range(len(vv)))
    all32 = [tr_idx]
    out = dict(checkpoint=ck["file"], checkpoint_sha256=ck["sha256"], train32={}, protected={},
               prefix_recal=[], bn_layers=None, hashes={})
    texts = {}

    def run(bucket, name, m, arr, idxs, batch, vals):
        t, c = decode(m, arr, idxs, batch, fe_a)
        out[bucket][name] = text_metrics(t, c, vals)
        texts[f"{bucket}:{name}"] = t

    run("train32", "eval_b32", model, frames, tr_idx, 32, values)
    run("train32", "eval_b8", model, frames, tr_idx, 8, values)
    run("train32", "eval_single", model, frames, tr_idx, 1, values)
    tm = trainmode(model)
    t, c = decode_grouped(tm, frames, all32, fe_a)
    out["train32"]["trainmode_b32"] = text_metrics(t, c, values)
    texts["train32:trainmode_b32"] = t
    t, c = decode_grouped(tm, frames, plan4, fe_a)                 # 학습 배치 구성(첫 epoch 4배치)
    out["train32"]["trainmode_b8_plan"] = text_metrics(t, c, values)
    texts["train32:trainmode_b8_plan"] = t
    run("train32", "trainmode_single", tm, frames, tr_idx, 1, values)
    m32 = recalibrate(model, all32, frames, fe_a)
    run("train32", "recal_b32_eval_b32", m32, frames, tr_idx, 32, values)
    run("train32", "recal_b32_eval_b8", m32, frames, tr_idx, 8, values)
    run("train32", "recal_b32_eval_single", m32, frames, tr_idx, 1, values)
    m8 = recalibrate(model, plan4, frames, fe_a)
    run("train32", "recal_b8_eval_single", m8, frames, tr_idx, 1, values)
    run("protected", "eval_single", model, vf, va_idx, 1, vv)
    run("protected", "eval_b32", model, vf, va_idx, 32, vv)
    run("protected", "recal_b32_eval_single", m32, vf, va_idx, 1, vv)
    run("protected", "recal_b8_eval_single", m8, vf, va_idx, 1, vv)
    # 앞쪽 k 개 BN 층만 재계산 — 어느 층의 통계가 결과를 바꾸는가(k=0 은 재계산 없음 = 원본과 같아야 한다)
    for k in range(len(bn_layers(model)) + 1):
        mk = model if k == 0 else recalibrate(model, all32, frames, fe_a, layers=set(range(k)))
        t, c = decode(mk, frames, tr_idx, 1, fe_a)
        out["prefix_recal"].append(dict(k=k, **text_metrics(t, c, values, keep_texts=False)))
    out["bn_layers"] = bn_stat_gap(model, all32, frames, fe_a)
    out["hashes"] = dict(params_sha256_orig=w0, buffers_sha256_orig=buf0,
                         params_sha256_after=[params_sha(model), params_sha(m32), params_sha(m8)],
                         params_unchanged=w0 == params_sha(model) == params_sha(m32) == params_sha(m8),
                         buffers_sha256_recal_b32=buffers_sha(m32), buffers_sha256_recal_b8=buffers_sha(m8),
                         recal_b32_differs_from_orig=buffers_sha(m32) != buf0)
    return out, texts


# ── B ─────────────────────────────────────────────────────────────────────
def diagnose_b(ck, frames, crops, grays, lbs, gt_lbx, gt_orig, values, plan4, prot, vrows):
    sel = CandidateBSelector().to(DEV).eval()
    sel.load_state_dict(ck["state"]["sel"])
    rdr = CandidateBReader().to(DEV).eval()
    rdr.load_state_dict(ck["state"]["rdr"])
    n = len(values)
    all_n, b8_seq = [list(range(n))], [list(range(s, s + 8)) for s in range(0, n, 8)]
    vf, vc = prot["frames"], prot["crops"]
    v_idx = list(range(len(vrows)))
    v_all = [v_idx]
    v_lbx, v_orig = [r["gt_box_letterbox"] for r in vrows], prot["gt_orig"]
    vv = [r["value"] for r in vrows]
    s32, s8 = recalibrate(sel, all_n, frames, fe_sel), recalibrate(sel, plan4, frames, fe_sel)
    r32, r8 = recalibrate(rdr, all_n, crops, fe_r), recalibrate(rdr, plan4, crops, fe_r)
    s_rows = dict(
        train_eval_single=selector_rows(sel, frames, all_n, gt_lbx),
        train_eval_b8=selector_rows(sel, frames, b8_seq, gt_lbx),
        train_trainmode_b8_plan=selector_rows(trainmode(sel), frames, plan4, gt_lbx),
        train_trainmode_b32=selector_rows(trainmode(sel), frames, all_n, gt_lbx),
        train_recal_b32=selector_rows(s32, frames, all_n, gt_lbx),
        train_recal_b8=selector_rows(s8, frames, all_n, gt_lbx),
        protected_eval_single=selector_rows(sel, vf, v_all, v_lbx),
        protected_recal_b32=selector_rows(s32, vf, v_all, v_lbx),
        protected_recal_b8=selector_rows(s8, vf, v_all, v_lbx))
    r_txt = {}

    def rd(name, m, arr, idxs, batch, vals):
        t, c = decode(m, arr, idxs, batch, fe_r)
        r_txt[name] = t
        return text_metrics(t, c, vals)

    t, c = decode_grouped(trainmode(rdr), crops, plan4, fe_r)
    r_txt["train_trainmode_b8_plan"] = t
    r = dict(train_gt_crop=dict(
        eval_b32=rd("train_eval_b32", rdr, crops, all_n[0], 32, values),
        eval_b8=rd("train_eval_b8", rdr, crops, all_n[0], 8, values),
        eval_single=rd("train_eval_single", rdr, crops, all_n[0], 1, values),
        trainmode_b8_plan=text_metrics(t, c, values),
        recal_b32_eval_single=rd("train_recal_b32", r32, crops, all_n[0], 1, values),
        recal_b8_eval_single=rd("train_recal_b8", r8, crops, all_n[0], 1, values)))
    r["protected_gt_crop"] = dict(
        eval_single=rd("protected_eval_single", rdr, vc, v_idx, 1, vv),
        eval_b32=rd("protected_eval_b32", rdr, vc, v_idx, 32, vv),
        recal_b32_eval_single=rd("protected_recal_b32", r32, vc, v_idx, 1, vv),
        recal_b8_eval_single=rd("protected_recal_b8", r8, vc, v_idx, 1, vv))

    def path(a, b, fr, gr, lb, go, gl, vals):
        return real_path_summary(real_path_rows(a, b, fr, gr, lb, go, gl), vals)
    r["real_path_train32"] = dict(
        official=path(sel, rdr, frames, grays, lbs, gt_orig, gt_lbx, values),
        recal_b32=path(s32, r32, frames, grays, lbs, gt_orig, gt_lbx, values),
        recal_b8=path(s8, r8, frames, grays, lbs, gt_orig, gt_lbx, values))
    r["real_path_protected"] = dict(
        official=path(sel, rdr, vf, prot["grays"], prot["lbs"], v_orig, v_lbx, vv),
        recal_b32=path(s32, r32, vf, prot["grays"], prot["lbs"], v_orig, v_lbx, vv),
        recal_b8=path(s8, r8, vf, prot["grays"], prot["lbs"], v_orig, v_lbx, vv))
    out = dict(checkpoint=ck["file"], checkpoint_sha256=ck["sha256"],
               selector={k: selector_summary(v) for k, v in s_rows.items()},
               reader=r,
               hashes=dict(selector=dict(params_orig=params_sha(sel), buffers_orig=buffers_sha(sel),
                                         buffers_recal_b32=buffers_sha(s32), buffers_recal_b8=buffers_sha(s8),
                                         params_unchanged=params_sha(sel) == params_sha(s32) == params_sha(s8)),
                          reader=dict(params_orig=params_sha(rdr), buffers_orig=buffers_sha(rdr),
                                      buffers_recal_b32=buffers_sha(r32), buffers_recal_b8=buffers_sha(r8),
                                      params_unchanged=params_sha(rdr) == params_sha(r32) == params_sha(r8))))
    out["selector"]["bn_layers"] = bn_stat_gap(sel, all_n, frames, fe_sel)
    out["reader"]["bn_layers"] = bn_stat_gap(rdr, all_n, crops, fe_r)
    return out, dict(selector_rows=s_rows, reader_texts=r_txt)


# ── 본문 ──────────────────────────────────────────────────────────────────
def main():
    global DEV
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--frozen", type=Path, default=HERE / "_diag/path_contract_32_final_20261123")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    DEV = args.device
    car.DEVICE = DEV
    vpc.DEVICE = DEV
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 계약 관문 — 크롭 범위를 crop_pixel_range 로 묶은 뒤에도 기존 검산이 그대로 통과해야 한다 ──
    fz, frames, crops, grays, lbs, gt_orig, cks, gate = load_frozen(args.frozen.resolve())
    fx_rows, fx_checks = vpc.contract_fixture()
    failed = [f"{c['name']}:{k}" for c in fx_checks for k, v in c.items() if k != "name" and not v]
    try:
        approved, approved_sha = load_first_batch(HERE / "_diag/fromscratch_data_20261122_v3/first_batch_queue")
        first_batch = dict(n=len(approved), review_sha256=approved_sha, tensors_unchanged=True)
    except ValueError as e:
        first_batch = dict(n=None, tensors_unchanged=False, error=str(e))
    gate.update(fixture_failed=failed, fixture_n=len(fx_rows), first_batch=first_batch,
                passed=bool(not failed and first_batch["tensors_unchanged"] and not gate["input_drift"]
                            and gate["freeze_32_reproduces_frozen"] and not gate["checkpoint_drift"]
                            and gate["rerender_gray_identical"] and gate["rerender_crop_sha_matches"]))
    vpc.write_json(out / "gate.json", gate)
    print(f"gate passed={gate['passed']} fixture_failed={failed} first_batch={first_batch} "
          f"drift={gate['input_drift']} ckpt_drift={gate['checkpoint_drift']} "
          f"reproduces={gate['freeze_32_reproduces_frozen']} rerender={gate['rerender_gray_identical']}/"
          f"{gate['rerender_crop_sha_matches']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("계약 관문 미통과 — 진단을 실행하지 않는다 (gate.json 참조)")

    # ── 1) 보호 합성 ──
    prot_meta, prot = build_protected(fz["rows"])
    vpc.write_json(out / "protected_val.json", prot_meta)
    np.savez_compressed(out / "protected_val_inputs.npz", frames=prot["frames"], frames_u8=prot["frames_u8"],
                        crops=prot["crops"], crops_u8=prot["crops_u8"])
    if not prot_meta["all_crop_matches_certification"]:
        raise SystemExit("보호 합성 크롭 SHA 가 인증 기록과 다르다 — 렌더 경로를 먼저 본다")
    plan = vpc.make_plan(fz["n"])
    plan4 = plan[:4]
    if sorted(sum(plan4, [])) != list(range(fz["n"])):
        raise SystemExit("첫 epoch 4배치가 32장을 정확히 한 번씩 덮지 않는다")
    values = [r["value"] for r in fz["rows"]]
    vv = [r["value"] for r in prot_meta["rows"]]
    print(f"protected synthetic n={prot_meta['n']} distinct values={prot_meta['distinct_values']} "
          f"held-still-certified={prot_meta['held_still_certified']}", flush=True)

    res = dict(scope="동결 후보 BN 통계 정식 진단", device=DEV, gate=gate,
               protected=dict(n=prot_meta["n"], distinct_values=prot_meta["distinct_values"]),
               A={}, B={})
    gt_lbx = [r["gt_box_letterbox"] for r in fz["rows"]]

    # ── 2) A ──
    for b in BUDGETS:
        res["A"][str(b)], a_texts = diagnose_a(cks[f"A_{b}"], frames, values, plan4, prot["frames"], vv)
        vpc.write_json(out / f"A_{b}_texts.json", a_texts)
        vpc.write_json(out / "bn_diagnosis.json", res)          # 체크포인트마다 저장(중단 보존)
        r, p = res["A"][str(b)]["train32"], res["A"][str(b)]["protected"]
        print(f"[A {b}] train32 eval b32/b8/1 {r['eval_b32']['exact']}/{r['eval_b8']['exact']}/{r['eval_single']['exact']}"
              f" · trainmode b32/b8plan/1 {r['trainmode_b32']['exact']}/{r['trainmode_b8_plan']['exact']}/"
              f"{r['trainmode_single']['exact']} · recal b32→b32/b8/1 {r['recal_b32_eval_b32']['exact']}/"
              f"{r['recal_b32_eval_b8']['exact']}/{r['recal_b32_eval_single']['exact']} · recal b8→1 "
              f"{r['recal_b8_eval_single']['exact']} | protected({len(vv)}) eval 1/32 {p['eval_single']['exact']}/"
              f"{p['eval_b32']['exact']} confirmed {p['eval_single']['confirmed']} wrong_conf "
              f"{p['eval_single']['wrong_confirmed']} · recal 32/8 {p['recal_b32_eval_single']['exact']}/"
              f"{p['recal_b8_eval_single']['exact']} confirmed {p['recal_b32_eval_single']['confirmed']} · prefix "
              f"{[q['exact'] for q in res['A'][str(b)]['prefix_recal']]} · params_unchanged="
              f"{res['A'][str(b)]['hashes']['params_unchanged']}", flush=True)

    # ── 3) B ──
    for b in BUDGETS:
        res["B"][str(b)], b_rows = diagnose_b(cks[f"B_{b}"], frames, crops, grays, lbs, gt_lbx, gt_orig,
                                              values, plan4, prot, prot_meta["rows"])
        vpc.write_json(out / f"B_{b}_rows.json", b_rows)
        vpc.write_json(out / "bn_diagnosis.json", res)
        s, rd = res["B"][str(b)]["selector"], res["B"][str(b)]["reader"]
        print(f"[B sel {b}] train eval/recal32/recal8 medianIoU {s['train_eval_single']['median_iou']:.3f}/"
              f"{s['train_recal_b32']['median_iou']:.3f}/{s['train_recal_b8']['median_iou']:.3f} · trainmode b8plan/b32 "
              f"{s['train_trainmode_b8_plan']['median_iou']:.3f}/{s['train_trainmode_b32']['median_iou']:.3f} · "
              f"protected({len(vv)}) medianIoU eval/recal32/recal8 {s['protected_eval_single']['median_iou']:.3f}/"
              f"{s['protected_recal_b32']['median_iou']:.3f}/{s['protected_recal_b8']['median_iou']:.3f} iou50 "
              f"{s['protected_eval_single']['iou50']}/{s['protected_recal_b32']['iou50']}/"
              f"{s['protected_recal_b8']['iou50']} | params_unchanged="
              f"{res['B'][str(b)]['hashes']['selector']['params_unchanged']}", flush=True)
        print(f"[B rdr {b}] train GT eval/recal {rd['train_gt_crop']['eval_single']['exact']}/"
              f"{rd['train_gt_crop']['recal_b32_eval_single']['exact']} · protected GT eval/recal32/recal8 "
              f"{rd['protected_gt_crop']['eval_single']['exact']}/{rd['protected_gt_crop']['recal_b32_eval_single']['exact']}/"
              f"{rd['protected_gt_crop']['recal_b8_eval_single']['exact']} · real path protected official/recal32/recal8 "
              f"{rd['real_path_protected']['official']['exact']}/{rd['real_path_protected']['recal_b32']['exact']}/"
              f"{rd['real_path_protected']['recal_b8']['exact']} confirmed "
              f"{rd['real_path_protected']['official']['confirmed']}/"
              f"{rd['real_path_protected']['recal_b32']['confirmed']} | params_unchanged="
              f"{res['B'][str(b)]['hashes']['reader']['params_unchanged']}", flush=True)

    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=DEV,
                              gpu=(torch.cuda.get_device_name(0) if DEV == "cuda" else None))
    res["hash_bindings"] = dict(
        script_sha256=vpc.sha256_file(Path(__file__)),
        candidate_paths_smoke_sha256=vpc.sha256_file(HERE / "candidate_paths_smoke.py"),
        compare_ab_real_path_sha256=vpc.sha256_file(HERE / "compare_ab_real_path.py"),
        verify_path_contract_32_sha256=vpc.sha256_file(HERE / "verify_path_contract_32.py"),
        train_band_sha256=vpc.sha256_file(HERE / "train_band.py"),
        synth_panel_sha256=vpc.sha256_file(HERE / "synth_panel.py"),
        protected_val_json_sha256=vpc.sha256_file(out / "protected_val.json"),
        protected_val_inputs_sha256=vpc.sha256_file(out / "protected_val_inputs.npz"))
    res["not_claimed"] = ["배포 성적", "구조 우열", "예산 병목", "GroupNorm 비교", "실촬 성적"]
    vpc.write_json(out / "bn_diagnosis.json", res)
    print(json.dumps(vpc.jsonable(dict(seconds=round(time.perf_counter() - t0, 1),
                                       bn_diagnosis_sha256=vpc.sha256_file(out / "bn_diagnosis.json"))),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
