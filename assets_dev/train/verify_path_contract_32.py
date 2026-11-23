"""판독 실험의 크롭·학습 계약 검산 + 동결 32장 경로 점검 (2026-11-23).

카드 "판독 실험의 크롭과 학습 계약을 검증한다". 2026-11-23 13:10 코드 QA 가
요구한 검산을 먼저 남기고(계약이 틀리면 학습 결과를 해석할 수 없다), 그
다음 읽기 쉬운 합성 기기 장면 32장을 해시 동결해 128/512/1,024 실제
optimizer update 로 양 팔이 그 입력을 외우는지 본다. **이 카드는 큰 학습이
아니다.** 최대 예산에서 외우지 못하면 원인을 단정하지 않고 기대·실제·반례를
handoff 한다.

AC#1 공용 경로 — compare_ab_real_path 의 predict_box → letterbox_to_original
     → crop_loader_path → 리더(run_b)를 합성 검증과 실촬 e2e 가 같이 부른다.
     80×140·140×80 fixture, 음수 절단·프레임 끝 초과 포함.
AC#2 학습 계약 — 보류 seed 제외, B size 손실과 디코더의 같은 셀·같은 스케일,
     CTC blank·반복 숫자·목표 포맷.
AC#3 32장 점검 — 실제 update 수·예측·마지막 체크포인트 SHA·익명 PNG.

사용(저장소 루트, melotts):
  python -B -u assets_dev/train/verify_path_contract_32.py \
      --out assets_dev/train/_diag/path_contract_32_20261123
"""
import argparse
from collections import Counter
import hashlib
import inspect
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
from candidate_paths_smoke import (
    CandidateA, CandidateBSelector, CandidateBReader,
    encode_label, greedy, ctc_conf, crop_loader_path, load_first_batch,
    make_target, set_deterministic, IN_SIZE, READ_CONF,
)
from eval_reject_stages import conf_of
from train_band import letterbox

HERE = Path(__file__).resolve().parent
DEVICE = car.DEVICE
BLANK = 10
TRAIN_SEED = 20261123          # 양 팔 같은 시드(1시드 학습곡선 진단)
BATCH = 8
LR = 2e-3                      # 기존 reader_crnn 학습 관례와 같은 값
BUDGETS = [128, 512, 1024]
N_FROZEN = 32
REPEAT_CAP = 8                 # 반복값(11·100·222 류)을 우선 확보할 상한
REVIEW_PRED_CROPS = 8
CROP_HW = (96, 144)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(t):
    return sha256_bytes(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes())


def jsonable(v):
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, (np.ndarray, torch.Tensor)):
        return None                      # 행에 붙은 크롭 등 — 기록하지 않는다
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def write_json(path, value):
    Path(path).write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def has_repeat(value):
    return any(value[i] == value[i - 1] for i in range(1, len(value)))


# ── AC#1-① 두 추론 경로가 공용 run_b 를 같은 인자로 부르는지 ─────────────────
def path_call_audit(sel, rdr, synth_seeds):
    """합성 검증·실촬 e2e 를 실제로 돌려 run_b 호출 인자를 캡처한다.
    두 호출자 모두 (원본 해상도 gray, letterbox 텐서, r, dx, dy) 만 넘기는지."""
    src_e2e = inspect.getsource(car.e2e_dc238)
    src_val = inspect.getsource(car.val_through_real_path)
    calls = {"synthetic": [], "real": []}
    real_run_b = car.run_b

    def spy(sel_, rdr_, im_, x_, r_, dx_, dy_):
        calls[spy.bucket].append(dict(im_shape=tuple(im_.shape), x_shape=tuple(x_.shape),
                                      r=float(r_), dx=int(dx_), dy=int(dy_)))
        return real_run_b(sel_, rdr_, im_, x_, r_, dx_, dy_)

    car.run_b = spy
    try:
        spy.bucket = "synthetic"
        car.val_through_real_path(None, sel, rdr, "B", synth_seeds, ["0"] * len(synth_seeds))
        spy.bucket = "real"
        car.e2e_dc238(None, sel, rdr, "B")
    finally:
        car.run_b = real_run_b

    def consistent(c):
        """호출 인자가 letterbox 규약을 만족하는가: r=min(S/H,S/W), pad=(S−round(n·r))//2."""
        H, W = c["im_shape"]
        r = min(IN_SIZE / H, IN_SIZE / W)
        dx = (IN_SIZE - int(round(W * r))) // 2
        dy = (IN_SIZE - int(round(H * r))) // 2
        return (c["x_shape"] == (1, IN_SIZE, IN_SIZE)
                and abs(c["r"] - r) < 1e-9 and c["dx"] == dx and c["dy"] == dy)

    real_shapes = Counter(c["im_shape"] for c in calls["real"])
    audit = dict(
        synthetic=dict(calls=len(calls["synthetic"]),
                       letterbox_args_consistent=all(map(consistent, calls["synthetic"]))),
        real=dict(calls=len(calls["real"]),
                  letterbox_args_consistent=all(map(consistent, calls["real"])),
                  distinct_original_shapes=len(real_shapes),
                  non_square_originals=sum(1 for c in calls["real"] if c["im_shape"][0] != c["im_shape"][1])),
        e2e_calls_run_b="run_b(" in src_e2e, val_calls_run_b="run_b(" in src_val,
        e2e_has_own_slice=("im[" in src_e2e), val_has_own_slice=("gray[" in src_val),
        sample=dict(synthetic=calls["synthetic"][0], real=calls["real"][0]),
    )
    audit["ok"] = bool(
        audit["synthetic"]["letterbox_args_consistent"] and audit["real"]["letterbox_args_consistent"]
        and audit["synthetic"]["calls"] == len(synth_seeds) and audit["real"]["calls"] > 0
        and audit["e2e_calls_run_b"] and audit["val_calls_run_b"]
        and not audit["e2e_has_own_slice"] and not audit["val_has_own_slice"])
    return audit


# ── AC#1-② 공용 경로 fixture ────────────────────────────────────────────────
def _injected(cell, grid, w_norm, h_norm):
    """선택자 출력을 직접 만든다: cell 만 뜨겁고, size 는 모든 셀에 같은 logit."""
    gy, gx = cell
    obj = torch.full((1, 1, grid, grid), -12.0, device=DEVICE)
    obj[0, 0, gy, gx] = 12.0
    logit = lambda v: float(np.log(v / (1 - v)))
    size = torch.zeros((1, 2, grid, grid), device=DEVICE)
    size[0, 0] = logit(w_norm)
    size[0, 1] = logit(h_norm)
    return obj, size


def _ref_range(orig, H, W):
    """crop_loader_path 규격의 픽셀 범위를 따로 적은 식. int() 는 0 향해 절단한다."""
    x0, y0, x1, y1 = (int(v) for v in orig)
    return (max(0, int(x0 - 2.0)), max(0, int(y0 - 2.0)),
            min(W, int(x1 + 2.0) + 1), min(H, int(y1 + 2.0) + 1))


def _ref_tensor(im, rng4):
    """참조 범위로 직접 만든 리더 입력 텐서. 범위가 비면 None."""
    PX0, PY0, PX1, PY1 = rng4
    if not (PX0 < PX1 and PY0 < PY1):
        return None
    return cv2.resize(im[PY0:PY1, PX0:PX1], CROP_HW[::-1]).astype(np.float32) / 255.0 - 0.5


def _legacy_val_crop(gray, lbx, r, dxa, dya):
    """13:10 코드 QA 가 적발한 옛 val_through_real_path 의 slice — 재현 전용.
    시작점만 경계로 자르고 원래 폭·높이를 다시 더한다(±2px 패드·끝점 clamp 없음)."""
    orig = [(v - d) / rr for v, d, rr in zip(lbx, (dxa, dya, dxa, dya), (r, r, r, r))]
    x0o, y0o, x1o, y1o = (int(v) for v in orig)
    crop = gray[max(0, y0o):max(0, y0o) + max(1, y1o - y0o),
                max(0, x0o):max(0, x0o) + max(1, x1o - x0o)]
    if crop.size < 10:
        return None
    return cv2.resize(crop, CROP_HW[::-1]).astype(np.float32) / 255.0 - 0.5


def contract_fixture():
    rows, checks = [], []
    grid = IN_SIZE // 8
    for (h, w) in ((80, 140), (140, 80)):
        rng = np.random.RandomState(1000 + h)
        im = ((rng.rand(h, w) * 0.6 + np.linspace(0, 0.4, w)[None, :]) * 255).astype(np.uint8)
        lb, r, dx, dy = letterbox(im, IN_SIZE)
        H, W = im.shape
        for w_norm, h_norm, tag in ((0.05, 0.05, "small"), (0.9, 0.9, "large")):
            for gy, gx, where in ((grid // 2, grid // 2, "center"), (0, 0, "top-left"),
                                  (grid - 1, grid - 1, "bottom-right")):
                obj, size = _injected((gy, gx), grid, w_norm, h_norm)
                pred = car.predict_box(obj, size)
                cx, cy = (gx + .5) / grid * IN_SIZE, (gy + .5) / grid * IN_SIZE
                exp = [cx - w_norm * IN_SIZE / 2, cy - h_norm * IN_SIZE / 2,
                       cx + w_norm * IN_SIZE / 2, cy + h_norm * IN_SIZE / 2]
                box_err = max(abs(a - b) for a, b in zip(pred["lbx"], exp))
                orig = car.letterbox_to_original(pred["lbx"], r, dx, dy)
                back = [orig[0] * r + dx, orig[1] * r + dy, orig[2] * r + dx, orig[3] * r + dy]
                round_err = max(abs(a - b) for a, b in zip(back, pred["lbx"]))
                crop = crop_loader_path(im, orig)
                legacy = _legacy_val_crop(im, pred["lbx"], r, dx, dy)
                PX0, PY0, PX1, PY1 = _ref_range(orig, H, W)
                ref = _ref_tensor(im, (PX0, PY0, PX1, PY1))
                # 학습 쪽 size 손실이 디코더와 같은 셀·스케일인지(GT 상자 = 예측 상자).
                # size_cold: GT 셀만 정답 logit, 나머지 셀은 전부 0.9 — GT 셀 손실은 그대로 0,
                # 옛 계약(전역 로짓 평균 ↔ 정규화 폭·높이)은 다른 셀에 끌린다.
                item = dict(positive=True, box=pred["lbx"])
                size_cold = torch.full_like(size, _injected((0, 0), grid, 0.9, 0.9)[1][0, 0, 0, 0])
                size_cold[0, :, gy, gx] = size[0, :, gy, gx]
                loss = float(car.size_loss_at_gt_cell(size, [item], grid))
                loss_cold = float(car.size_loss_at_gt_cell(size_cold, [item], grid))
                legacy_err = float((size_cold.mean(dim=(2, 3))[0]
                                    - torch.tensor([w_norm, h_norm], device=DEVICE)).abs().max())
                row = dict(
                    image=f"{h}x{w}", size_tag=tag, where=where,
                    letterbox=dict(r=r, dx=dx, dy=dy),
                    lbx=[round(v, 4) for v in pred["lbx"]],
                    orig=[round(v, 4) for v in orig],
                    orig_negative_coords=int(sum(1 for v in orig if v < 0)),
                    orig_beyond_frame=int(sum(1 for i, v in enumerate(orig) if v > (W if i % 2 == 0 else H))),
                    ref_range=[PX0, PY0, PX1, PY1],
                    crop_ok=crop is not None,
                    crop_raw_size=[PY1 - PY0, PX1 - PX0] if ref is not None else None,
                    crop_tensor_sha256=tensor_sha(crop) if crop is not None else None,
                    ref_tensor_sha256=tensor_sha(ref) if ref is not None else None,
                    legacy_slice_tensor_sha256=tensor_sha(legacy) if legacy is not None else None,
                    size_loss_at_gt_cell=loss,
                    size_loss_at_gt_cell_with_cold_other_cells=loss_cold,
                    legacy_global_logit_mean_max_err=legacy_err,
                )
                # 빈 범위면 None, 아니면 참조 텐서와 픽셀 단위로 같아야 한다(SHA).
                ok_crop = ((crop is None) == (ref is None)
                           and (crop is None or tensor_sha(crop) == tensor_sha(ref)))
                row["crop_range_ok"] = bool(ok_crop)
                row["legacy_slice_differs"] = bool(
                    (crop is None) != (legacy is None)
                    or (crop is not None and tensor_sha(crop) != tensor_sha(legacy)))
                rows.append(row)
                checks.append(dict(
                    name=f"{h}x{w}/{tag}/{where}",
                    box_reconstruction=box_err < 1e-3,
                    letterbox_roundtrip=round_err < 1e-6,
                    size_loss_zero_at_gt_cell=abs(loss) < 1e-9,
                    size_loss_ignores_other_cells=abs(loss_cold) < 1e-9,
                    size_loss_decodes_same_box=abs(
                        float(torch.sigmoid(size[0, 0, gy, gx])) - w_norm) < 1e-6
                        and abs(float(torch.sigmoid(size[0, 1, gy, gx])) - h_norm) < 1e-6,
                    crop_range=bool(ok_crop),
                ))
    return rows, checks


# ── AC#2 CTC 계약 ──────────────────────────────────────────────────────────
def min_path_len(s):
    """CTC 가 이 문자열을 낼 수 있는 최소 스텝 — 같은 숫자이 붙으면 blank 하나가 필요."""
    return len(s) + sum(1 for i in range(1, len(s)) if s[i] == s[i - 1])


def ctc_contract(a_model, b_reader, values):
    def seq_of(ids):
        t = torch.full((11, len(ids)), -8.0)
        for i, k in enumerate(ids):
            t[k, i] = 8.0
        return t

    def blank_separated(s):
        out = []
        for i, ch in enumerate(s):
            if i and ch == s[i - 1]:
                out.append(BLANK)
            out.append(int(ch))
        return out

    dec = {}
    for s in ("11", "100", "222", "7", "135"):
        tgt = encode_label(s)
        dec[s] = dict(
            target=tgt, target_has_blank=BLANK in tgt,
            greedy_of_direct_path=greedy(seq_of(tgt).numpy()),
            greedy_of_blank_separated_path=greedy(seq_of(blank_separated(s)).numpy()),
        )
    with torch.no_grad():
        ta = int(a_model(torch.zeros(1, 1, IN_SIZE, IN_SIZE, device=DEVICE))[0].shape[-1])
        tb = int(b_reader(torch.zeros(1, 1, *CROP_HW, device=DEVICE)).shape[-1])
        seq = b_reader(torch.zeros(2, 1, *CROP_HW, device=DEVICE))            # (B,C,T)
        tgt = torch.tensor([encode_label("222") + [0], encode_label("11") + [0, 0]], device=DEVICE)
        lens = torch.tensor([3, 2], device=DEVICE)
        logp = seq.permute(2, 0, 1).log_softmax(2)                           # (T,B,C)
        loss = F.ctc_loss(logp, tgt, torch.full((2,), tb, dtype=torch.long, device=DEVICE), lens,
                          blank=BLANK, zero_infinity=True)
        unsatisfiable = F.ctc_loss(logp, tgt, torch.tensor([2, 2], device=DEVICE), lens,
                                   blank=BLANK, zero_infinity=True)
    return dict(
        blank_index=BLANK, charset="0..9 → 0..9, blank → 10",
        target_format="(B,S) 정수, 반복 숫자 사이에 blank 를 넣지 않는다",
        call_format="log_probs (T,B,C) = seq.permute(2,0,1).log_softmax(2) · input_lengths (B,) · target_lengths (B,)",
        decode=dec,
        time_steps=dict(A_full_frame=ta, B_digit_crop=tb),
        min_path_len={v: min_path_len(v) for v in values},
        frozen_values_fit_both_time_axes=all(min_path_len(v) <= ta and min_path_len(v) <= tb for v in values),
        ctc_loss_finite=bool(torch.isfinite(loss)), ctc_loss_value=float(loss),
        zero_infinity_returns_for_unsatisfiable_targets=float(unsatisfiable),
        confidence=confidence_contract(),
        eval_label_reaches_model_input=False,
    )


def _legacy_time_axis_conf(l):
    """초판 ctc_conf — (C,T) 에서 dim=1, 즉 시간 축으로 정규화했다(재현 전용)."""
    logp = F.log_softmax(torch.tensor(l), dim=1)
    ids = logp.argmax(dim=0)
    prev = torch.cat([torch.tensor([-1]), ids[:-1]])
    mask = (ids != prev) & (ids != 10)
    return float(torch.exp(logp.max(dim=0).values)[mask].min()) if bool(mask.any()) else 0.0


def confidence_contract():
    """확신도는 앱 규약(eval_reject_stages.conf_of, (T,C)) 한 벌이다. ctc_conf((C,T)) 와 값이
    같아야 한다. r3 에서 정답 32/32·CTC 손실 0.0014 인데 confirmed 0/32 가 나온 것이 이 검사의 계기다."""
    rng = np.random.RandomState(7)
    agree = [abs(ctc_conf(l) - float(conf_of(np.ascontiguousarray(l.T)))) < 1e-9
             for l in (rng.randn(11, 18).astype(np.float32) * 3 for _ in range(200))]
    weak = np.full((11, 6), -6.0, np.float32)
    weak[3, 1] = 6.0                                   # 3
    weak[10, 2] = 6.0                                  # blank
    weak[5, 3] = 0.0                                  # 5 (다른 숫자 클래스는 −2 → 확률 0.45)
    weak[np.r_[0:5, 6:10], 3] = -2.0
    weak[10, 4] = 6.0
    weak[10, 5] = 6.0
    # 가장 약한 스텝은 첫 스텝이다 — 전부 −6 이라 균등(확률 1/11)하고 argmax 가 0 을 낸다.
    blank_only = np.full((11, 4), -6.0, np.float32)
    blank_only[10, :] = 6.0
    return dict(
        matches_app_rule=all(agree), n=len(agree),
        weak_step_example=dict(text=greedy(weak), app_rule=float(conf_of(np.ascontiguousarray(weak.T))),
                               ctc_conf=ctc_conf(weak), legacy_time_axis=_legacy_time_axis_conf(weak)),
        blank_only=dict(app_rule=float(conf_of(np.ascontiguousarray(blank_only.T))), ctc_conf=ctc_conf(blank_only)),
        rule="글자가 나온(비blank·비반복) 스텝의 클래스 softmax 최대확률 중 최솟값")


# ── 32장 동결 ──────────────────────────────────────────────────────────────
def _quadrant(gray, quad):
    cx = (quad[:, 0].min() + quad[:, 0].max()) / 2 / gray.shape[1]
    cy = (quad[:, 1].min() + quad[:, 1].max()) / 2 / gray.shape[0]
    return int(cx >= .5) + 2 * int(cy >= .5)


def freeze_32():
    src = HERE / "_diag/glyph_mask_cert_device_r2_20261123/cert.json"
    certified = [r for r in json.loads(src.read_text(encoding="utf-8"))["rows"] if r["certified"]]
    held_in_cert = sorted({r["seed"] for r in certified if r["seed"] in car.HELD_SEEDS})
    cands = [r for r in certified if r["seed"] not in car.HELD_SEEDS]
    best = {}
    for r in cands:                                   # 값은 한 번만 — 분리 여유가 큰 쪽
        if r["value"] not in best or r["min_sep"] > best[r["value"]]["min_sep"]:
            best[r["value"]] = r
    cands = sorted(best.values(), key=lambda r: (-r["min_sep"], r["seed"]))
    chosen = [r for r in cands if has_repeat(r["value"])][:REPEAT_CAP]
    remaining = [r for r in cands if r["seed"] not in {c["seed"] for c in chosen}]
    strata = {}

    def stratum(r):
        if r["seed"] not in strata:
            _, label, gray, quad, _ = car.render_frame(r["seed"])
            strata[r["seed"]] = (len(label), _quadrant(gray, np.asarray(quad, np.float32)))
        return strata[r["seed"]]

    covered = {stratum(r) for r in chosen}
    while len(chosen) < N_FROZEN and remaining:
        fresh = [r for r in remaining if stratum(r) not in covered]
        nxt = fresh[0] if fresh else remaining[0]     # 둘 다 분리 여유 내림차순
        chosen.append(nxt)
        remaining = [r for r in remaining if r["seed"] != nxt["seed"]]
        covered.add(stratum(nxt))

    rows, frames, frames_u8, crops, crops_u8, grays, lbs = [], [], [], [], [], [], []
    for k, r in enumerate(chosen, 1):
        x_frame, label, gray, quad, (ra, dxa, dya) = car.render_frame(r["seed"])
        if label != r["value"]:
            raise ValueError(f"label drift {r['seed']}: {label} != {r['value']}")
        quad = np.asarray(quad, np.float32)
        gt_box = [float(quad[:, 0].min()), float(quad[:, 1].min()),
                  float(quad[:, 0].max()), float(quad[:, 1].max())]
        crop = crop_loader_path(gray, gt_box)
        if crop is None:
            raise ValueError(f"empty certified crop: {r['seed']}")
        lb = letterbox(gray, IN_SIZE)[0]
        row = dict(
            k=k, seed=r["seed"], value=r["value"], digit_n=len(r["value"]),
            repeat=has_repeat(r["value"]), quadrant=_quadrant(gray, quad),
            min_sep=r["min_sep"], min_px=r["min_px"],
            gt_box_orig=[round(v, 3) for v in gt_box],
            gt_box_letterbox=[round(v, 3) for v in (gt_box[0] * ra + dxa, gt_box[1] * ra + dya,
                                                    gt_box[2] * ra + dxa, gt_box[3] * ra + dya)],
            panel_sha256=sha256_bytes(np.ascontiguousarray(gray).tobytes()),
            frame_u8_sha256=sha256_bytes(np.ascontiguousarray(lb).tobytes()),
            frame_tensor_sha256=tensor_sha(x_frame.numpy()),
            gt_crop_tensor_sha256=tensor_sha(crop),
            certified_tensor_sha256=r["tensor_sha256"],
        )
        row["crop_matches_certification"] = row["gt_crop_tensor_sha256"] == row["certified_tensor_sha256"]
        rows.append(row)
        frames.append(x_frame.numpy()[0])
        frames_u8.append(lb)
        crops.append(crop)
        crops_u8.append(np.clip(np.round((crop + 0.5) * 255), 0, 255).astype(np.uint8))
        grays.append(gray)
        lbs.append((ra, dxa, dya))
    meta = dict(
        source=str(src.relative_to(HERE)), source_sha256=sha256_file(src),
        certified_pool=len(certified),
        rule=("기기 장면 인증 통과행에서 Codex 보류 seed 를 빼고, 같은 값이면 분리 여유가 큰 쪽만 남긴다. "
              "반복값(인접 같은 숫자)을 분리 여유 순으로 최대 %d장 먼저 두고, 이후 자릿수×사분면 조합을 "
              "먼저 덮도록 분리 여유 순으로 %d장을 채운다. '읽기 쉬움'은 기계 인증의 분리 여유"
              "(획 평균 대비 최솟값)이며, 최종 승인은 Codex 익명 재검토다." % (REPEAT_CAP, N_FROZEN)),
        held_seeds=list(car.HELD_SEEDS), held_still_certified=held_in_cert,
        held_in_frozen=[r["seed"] for r in rows if r["seed"] in car.HELD_SEEDS],
        n=len(rows), strata=dict(Counter(f"d{r['digit_n']}/q{r['quadrant']}" for r in rows)),
        pool=dict(n=len(cands), repeat=sum(1 for r in cands if has_repeat(r["value"])),
                  strata=dict(Counter(f"d{stratum(r)[0]}/q{stratum(r)[1]}" for r in cands))),
        quadrant_note="q0=좌상 q1=우상 q2=좌하 q3=우하 (밴드 중심, 원본 좌표 정규화)",
        repeat_n=sum(1 for r in rows if r["repeat"]),
        two_digit_n=sum(1 for r in rows if r["digit_n"] == 2),
        three_digit_n=sum(1 for r in rows if r["digit_n"] == 3),
        min_sep_range=[min(r["min_sep"] for r in rows), max(r["min_sep"] for r in rows)],
        all_crop_matches_certification=all(r["crop_matches_certification"] for r in rows),
        rows=rows,
    )
    return meta, (np.stack(frames), np.stack(frames_u8), np.stack(crops),
                  np.stack(crops_u8), grays, lbs)


# ── 32장 학습·평가 ────────────────────────────────────────────────────────
def make_plan(n):
    """배치 순서 — 고정 시드 순열을 매 epoch 다시 뽑는다. 양 팔이 같다."""
    rng = random.Random(TRAIN_SEED + 1)
    plan = []
    while len(plan) < max(BUDGETS):
        p = list(range(n))
        rng.shuffle(p)
        for s in range(0, n - n % BATCH, BATCH):
            plan.append(p[s:s + BATCH])
            if len(plan) >= max(BUDGETS):
                break
    return plan


def ctc_batch(seq, labels):
    T = seq.shape[-1]
    tg = [encode_label(s) for s in labels]
    tgt = torch.zeros(len(tg), max(len(t) for t in tg), dtype=torch.long, device=DEVICE)
    for i, t in enumerate(tg):
        tgt[i, :len(t)] = torch.tensor(t, device=DEVICE)
    return F.ctc_loss(seq.permute(2, 0, 1).log_softmax(2), tgt,
                      torch.full((len(tg),), T, dtype=torch.long, device=DEVICE),
                      torch.tensor([len(t) for t in tg], device=DEVICE),
                      blank=BLANK, zero_infinity=True)


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def classify_failure(row, value):
    """실제 예측 경로 한 장이 어디서 멈췄는가 — A 에는 쓰지 않는다(B 전용)."""
    if row["iou"] < 0.5:
        return "position_miss"
    if not row["gate_pass"]:
        return "gate_fail"
    if not row["crop_ok"]:
        return "crop_fail"
    if row["text"] == "":
        return "blank"
    if len(row["text"]) != len(value):
        return "collapsed_repeat" if has_repeat(value) else "length_mismatch"
    if row["text"] == value:
        return "correct_lowconf" if row["confidence"] < READ_CONF else "confirmed"
    return "wrong_digits"


def evaluate(arm, models, frames, crops, frozen_rows, grays, lbs):
    """라벨(값)은 반환 행의 비교에만 쓰인다 — 모델 입력으로 넘어가지 않는다."""
    rows = []
    with torch.no_grad():
        if arm == "A":
            seq, _ = models(torch.from_numpy(frames).to(DEVICE).reshape(len(frames), 1, IN_SIZE, IN_SIZE))
            for i in range(len(frozen_rows)):
                text = greedy(seq[i].cpu().numpy())
                rows.append(dict(text=text, confidence=ctc_conf(seq[i]), exact=None))
        else:
            sel, rdr = models
            seq = rdr(torch.from_numpy(crops).to(DEVICE).reshape(len(crops), 1, *CROP_HW))
            for i in range(len(frozen_rows)):
                p = car.run_b(sel, rdr, grays[i],
                              torch.from_numpy(frames[i:i + 1]).reshape(1, IN_SIZE, IN_SIZE), *lbs[i])
                gt_crop = crops[i]
                same = p["crop"] is not None and tensor_sha(p["crop"]) == frozen_rows[i]["gt_crop_tensor_sha256"]
                rows.append(dict(
                    text=p["text"], confidence=p["confidence"], iou=box_iou(p["lbx"], frozen_rows[i]["gt_box_letterbox"]),
                    cell_hit=car.gt_cell(frozen_rows[i]["gt_box_letterbox"], p["grid"]) == p["cell"],
                    gate_pass=p["gate_pass"], score=p["score"], fraction=p["fraction"],
                    pred_box_letterbox=[round(v, 3) for v in p["lbx"]], crop_ok=p["crop_ok"],
                    crop=p["crop"], orig_box=p["orig_box"],
                    crop_identical_to_gt=bool(same),
                    crop_mae_vs_gt=(float(np.abs(p["crop"] - gt_crop).mean()) if p["crop"] is not None else None),
                    gt_crop_text=greedy(seq[i].cpu().numpy()), gt_crop_confidence=ctc_conf(seq[i]),
                    exact=None,
                ))
    return rows


def summarize(arm, rows, frozen_rows, budget, updates, sec, last_loss):
    n = len(rows)
    values = [f["value"] for f in frozen_rows]
    if arm == "A":
        exact = sum(1 for r, v in zip(rows, values) if r["text"] == v)
        conf = sum(1 for r, v in zip(rows, values) if r["text"] == v and r["confidence"] >= READ_CONF)
        return dict(budget=budget, seconds=sec, n=n, exact=exact, confirmed=conf,
                    blank=sum(1 for r in rows if r["text"] == ""),
                    wrong_nonblank=sum(1 for r, v in zip(rows, values) if r["text"] != "" and r["text"] != v),
                    optimizer_updates=dict(updates), last_batch_loss=last_loss,
                    input="full_frame", texts=[r["text"] for r in rows])
    fail = Counter(classify_failure(r, v) for r, v in zip(rows, values))
    # 예측 크롭이 학습에 쓴 GT 크롭과 픽셀 단위로 같은가 — 리더는 GT 크롭으로만 배웠다.
    same = [r for r in rows if r["crop_identical_to_gt"]]
    diff = [r for r in rows if not r["crop_identical_to_gt"]]
    by_val = {id(r): v for r, v in zip(rows, values)}
    return dict(
        budget=budget, seconds=sec, n=n, optimizer_updates=dict(updates), last_batch_loss=last_loss,
        real_path=dict(
            exact=sum(1 for r, v in zip(rows, values) if r["text"] == v),
            confirmed=sum(1 for r, v in zip(rows, values) if r["text"] == v and r["confidence"] >= READ_CONF),
            position_reached_iou50=sum(1 for r in rows if r["iou"] >= 0.5),
            cell_hit=sum(1 for r in rows if r["cell_hit"]),
            gate_pass=sum(1 for r in rows if r["gate_pass"]),
            median_iou=float(np.median([r["iou"] for r in rows])),
            failure_classes=dict(fail), texts=[r["text"] for r in rows]),
        real_path_by_crop_identity=dict(
            crop_identical_to_gt=dict(n=len(same), exact=sum(1 for r in same if r["text"] == by_val[id(r)])),
            crop_differs_from_gt=dict(n=len(diff), exact=sum(1 for r in diff if r["text"] == by_val[id(r)]),
                                      median_crop_mae=(float(np.median([r["crop_mae_vs_gt"] for r in diff]))
                                                       if diff else None),
                                      median_iou=(float(np.median([r["iou"] for r in diff])) if diff else None))),
        digit_crop_alone=dict(
            exact=sum(1 for r, v in zip(rows, values) if r["gt_crop_text"] == v),
            confirmed=sum(1 for r, v in zip(rows, values)
                          if r["gt_crop_text"] == v and r["gt_crop_confidence"] >= READ_CONF),
            blank=sum(1 for r in rows if r["gt_crop_text"] == ""),
            texts=[r["gt_crop_text"] for r in rows]),
    )


def train_32(frames, crops, frozen_rows, grays, lbs, out_dir, plan):
    rows_f = frozen_rows["rows"]
    results, final_rows = {}, {"A": {}, "B": {}}
    for arm in ("A", "B"):
        torch.manual_seed(TRAIN_SEED)
        if arm == "A":
            model, sel, rdr = CandidateA().to(DEVICE), None, None
            opt = torch.optim.Adam(model.parameters(), lr=LR)
        else:
            model, sel, rdr = None, CandidateBSelector().to(DEVICE), CandidateBReader().to(DEVICE)
            opt_sel = torch.optim.Adam(sel.parameters(), lr=LR)
            opt_rdr = torch.optim.Adam(rdr.parameters(), lr=LR)
        updates, last_loss = Counter(), {}
        t0 = time.perf_counter()
        for step in range(max(BUDGETS)):
            idx = plan[step]
            xb = torch.from_numpy(frames[idx]).to(DEVICE).reshape(len(idx), 1, IN_SIZE, IN_SIZE)
            labels = [rows_f[i]["value"] for i in idx]
            if arm == "A":
                model.train()
                seq, _ = model(xb)
                loss = ctc_batch(seq, labels)
                opt.zero_grad(); loss.backward(); opt.step()
                updates["A"] += 1
                last_loss = dict(ctc=float(loss))
            else:
                sel.train(); rdr.train()
                obj, size = sel(xb)
                G = obj.shape[-1]
                items = [dict(positive=True, box=rows_f[i]["gt_box_letterbox"]) for i in idx]
                loss_gate = F.binary_cross_entropy_with_logits(
                    obj.squeeze(1), torch.stack([make_target(b, G) for b in items]).to(DEVICE))
                loss_size = car.size_loss_at_gt_cell(size, items, G)
                opt_sel.zero_grad(); (loss_gate + loss_size).backward(); opt_sel.step()
                updates["selector"] += 1
                seq = rdr(torch.from_numpy(crops[idx]).to(DEVICE).reshape(len(idx), 1, *CROP_HW))
                loss_ctc = ctc_batch(seq, labels)
                opt_rdr.zero_grad(); loss_ctc.backward(); opt_rdr.step()
                updates["reader"] += 1
                last_loss = dict(gate=float(loss_gate), size=float(loss_size), ctc=float(loss_ctc))
            if step + 1 in BUDGETS:
                budget = step + 1
                sec = round(time.perf_counter() - t0, 1)
                meta = dict(arm=arm, budget=budget, updates=dict(updates), seed=TRAIN_SEED,
                            lr=LR, batch=BATCH, data="frozen32")
                ck = out_dir / "ckpt" / f"{arm}_{budget}_last.pt"
                with torch.no_grad():
                    if arm == "A":
                        model.eval()
                        torch.save(dict(model=model.state_dict(), **meta), ck)
                        fresh = CandidateA().to(DEVICE).eval()
                        fresh.load_state_dict(torch.load(ck, map_location=DEVICE)["model"])
                        probe = torch.from_numpy(frames[:1]).to(DEVICE).reshape(1, 1, IN_SIZE, IN_SIZE)
                        restore_ok = torch.equal(model(probe)[0], fresh(probe)[0])
                        models = model
                    else:
                        sel.eval(); rdr.eval()
                        torch.save(dict(sel=sel.state_dict(), rdr=rdr.state_dict(), **meta), ck)
                        fs, fr = CandidateBSelector().to(DEVICE).eval(), CandidateBReader().to(DEVICE).eval()
                        st = torch.load(ck, map_location=DEVICE)
                        fs.load_state_dict(st["sel"]); fr.load_state_dict(st["rdr"])
                        probe = torch.from_numpy(frames[:1]).to(DEVICE).reshape(1, 1, IN_SIZE, IN_SIZE)
                        probe_c = torch.from_numpy(crops[:1]).to(DEVICE).reshape(1, 1, *CROP_HW)
                        o1, s1 = sel(probe)
                        o2, s2 = fs(probe)
                        restore_ok = (torch.equal(o1, o2) and torch.equal(s1, s2)
                                      and torch.equal(rdr(probe_c), fr(probe_c)))
                        models = (sel, rdr)
                ev = evaluate(arm, models, frames, crops, rows_f, grays, lbs)
                results[f"{arm}_{budget}"] = summarize(arm, ev, rows_f, budget, updates, sec, last_loss)
                results[f"{arm}_{budget}"].update(checkpoint=ck.name, checkpoint_sha256=sha256_file(ck),
                                                  restore_forward_identical=bool(restore_ok),
                                                  trained_updates_at_save=step + 1)
                final_rows[arm][budget] = ev
                write_json(out_dir / "train_32.json", results)        # 런마다 저장(중단 보존)
                write_json(out_dir / f"eval_rows_{arm}_{budget}.json", ev)
                r = results[f"{arm}_{budget}"]
                line = (f"A exact {r['exact']}/{r['n']} blank {r['blank']}" if arm == "A" else
                        f"B digit-crop-alone exact {r['digit_crop_alone']['exact']}/{r['n']} · "
                        f"real-path exact {r['real_path']['exact']}/{r['n']} "
                        f"pos(IoU≥.5) {r['real_path']['position_reached_iou50']} "
                        f"fail {r['real_path']['failure_classes']}")
                print(f"[{arm} {budget}] updates {dict(updates)} loss {last_loss} | {line} | "
                      f"restore_ok {bool(restore_ok)}", flush=True)
    return results, final_rows


# ── 익명 검수 큐 ───────────────────────────────────────────────────────────
def pick_representative(rows, frozen_rows, k=REVIEW_PRED_CROPS):
    """실패 분류가 큰 순으로, 분류마다 한 장씩 돌아가며 k장을 고른다."""
    groups = {}
    for i, (r, f) in enumerate(zip(rows, frozen_rows)):
        groups.setdefault(classify_failure(r, f["value"]), []).append(i)
    counts = {c: len(v) for c, v in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    order = list(counts)
    picked, cap = [], min(k, len(rows))
    while len(picked) < cap:
        progressed = False
        for c in order:
            if len(picked) >= cap:
                break
            if groups[c]:
                picked.append(groups[c].pop(0)); progressed = True
        if not progressed:
            break
    return picked, counts


def a_outcome(value, text):
    """A(전체 프레임) 한 장의 출력 분류 — 1,024 update 검수 봉인 파일용."""
    if text == "":
        return "blank"
    if len(text) < len(value):
        return "dropped_digits"
    if len(text) > len(value):
        return "extra_digits"
    return "exact" if text == value else "digit_wrong"


def build_review(out_dir, frozen_rows, frames_u8, crops_u8, pred_rows, a_rows):
    rev = out_dir / "review" / "public"
    rev.mkdir(parents=True)
    picks, class_order = pick_representative(pred_rows, frozen_rows)
    items = []
    for i, f in enumerate(frozen_rows):
        items.append(dict(kind="gt_digit_crop", index=i, u8=crops_u8[i],
                          sealed=dict(value=f["value"], seed=f["seed"], tensor_sha256=f["gt_crop_tensor_sha256"])))
        items.append(dict(kind="A_full_frame_input", index=i, u8=frames_u8[i],
                          sealed=dict(value=f["value"], seed=f["seed"], frame_u8_sha256=f["frame_u8_sha256"],
                                      A_1024_text=a_rows[i]["text"], A_1024_confidence=float(a_rows[i]["confidence"]),
                                      A_1024_outcome=a_outcome(f["value"], a_rows[i]["text"]))))
    for i in picks:
        r = pred_rows[i]
        u8 = np.clip(np.round((r["crop"] + 0.5) * 255), 0, 255).astype(np.uint8)
        items.append(dict(kind="B_predicted_crop_1024", index=i, u8=u8,
                          sealed=dict(value=frozen_rows[i]["value"], seed=frozen_rows[i]["seed"],
                                      model_text=r["text"], confidence=float(r["confidence"]),
                                      iou=float(r["iou"]), failure=classify_failure(r, frozen_rows[i]["value"]),
                                      pred_box_orig=[round(v, 3) for v in r["orig_box"]],
                                      crop_tensor_sha256=tensor_sha(r["crop"]))))
    rng = random.Random(TRAIN_SEED + 7)
    rng.shuffle(items)
    public, sealed = [], []
    for n, it in enumerate(items, 1):
        anon = f"v{n:03d}"
        png = rev / f"{anon}.png"
        if not cv2.imwrite(str(png), it["u8"]):
            raise RuntimeError(f"imwrite failed: {png}")
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        public.append(dict(anon_id=anon, png=png.name, sha256=sha256_file(png)))
        sealed.append(dict(anon=anon, kind=it["kind"], index=it["index"],
                           png_roundtrip_identical=bool(np.array_equal(back, it["u8"])), **it["sealed"]))
    write_json(out_dir / "review" / "manifest_public.json", dict(rows=public))
    write_json(out_dir / "review" / "manifest_sealed.json",
               dict(prediction_crop_rule=("1,024 update 예측 경로 32장을 실패 분류별로 묶어 분류가 큰 순으로, "
                                          "분류마다 한 장씩 돌아가며 %d장을 고른다." % REVIEW_PRED_CROPS),
                    failure_class_counts=class_order, rows=sealed))
    return dict(public_rows=len(public), by_kind=dict(Counter(it["kind"] for it in items)),
                public_sha256=sha256_file(out_dir / "review" / "manifest_public.json"),
                sealed_sha256=sha256_file(out_dir / "review" / "manifest_sealed.json"),
                all_png_roundtrip_identical=all(s["png_roundtrip_identical"] for s in sealed))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    t_start = time.perf_counter()
    set_deterministic()                     # 동결 기준선과 같은 설정 — 같은 명령이 같은 체크포인트를 내야 한다
    torch.manual_seed(TRAIN_SEED)
    sel0, rdr0 = CandidateBSelector().to(DEVICE).eval(), CandidateBReader().to(DEVICE).eval()
    a0 = CandidateA().to(DEVICE).eval()

    # ── 1) 공용 경로·계약 검산 ──
    synth_seeds = [2026112310, 2026112311, 2026112312, 2026112313]
    path_audit = path_call_audit(sel0, rdr0, synth_seeds)
    fx_rows, fx_checks = contract_fixture()
    frozen, (frames, frames_u8, crops, crops_u8, grays, lbs) = freeze_32()
    values = sorted({r["value"] for r in frozen["rows"]})
    ctc = ctc_contract(a0, rdr0, values)
    # 공용 크롭 함수를 고친 뒤에도 Codex 승인 첫 배치 11장의 텐서는 그대로여야 한다.
    try:
        approved, approved_sha = load_first_batch(HERE / "_diag/fromscratch_data_20261122_v3/first_batch_queue")
        first_batch = dict(n=len(approved), review_sha256=approved_sha, tensors_unchanged=True)
    except ValueError as e:                       # load_first_batch 이 해시 불일치를 던진다
        first_batch = dict(n=None, tensors_unchanged=False, error=str(e))
    failed = [f"{c['name']}:{k}" for c in fx_checks for k, v in c.items() if k != "name" and not v]
    contract = dict(
        path_call_audit=path_audit,
        fixture_checks_passed=not failed, fixture_failed=failed,
        fixture_rows=fx_rows,
        fixture_summary=dict(
            n=len(fx_rows),
            with_negative_original_coords=sum(1 for r in fx_rows if r["orig_negative_coords"]),
            with_beyond_frame_coords=sum(1 for r in fx_rows if r["orig_beyond_frame"]),
            crop_invalid_cases=sum(1 for r in fx_rows if not r["crop_ok"]),
            legacy_val_slice_differs_n=sum(1 for r in fx_rows if r["legacy_slice_differs"]),
            legacy_global_logit_mean_max_err=max(r["legacy_global_logit_mean_max_err"] for r in fx_rows)),
        ctc=ctc,
        held=dict(seeds=list(car.HELD_SEEDS), still_certified=frozen["held_still_certified"],
                  in_frozen=frozen["held_in_frozen"]),
        first_batch_approved_tensors=first_batch,
        crop_loader_fix=("끝점이 음수이거나 시작점 앞인 빈 범위는 None — 이전엔 numpy 음수 slice 로 "
                         "틀린 영역을 정상 크롭처럼 돌려줬다(첫 실행 path_contract_32_20261123 에서 "
                         "80×140·140×80 small/top-left 2케이스로 적발). 프레임 안 상자의 텐서는 불변."),
    )
    contract["passed"] = bool(path_audit["ok"] and contract["fixture_checks_passed"]
                              and frozen["all_crop_matches_certification"] and ctc["frozen_values_fit_both_time_axes"]
                              and not frozen["held_in_frozen"] and ctc["ctc_loss_finite"]
                              and first_batch["tensors_unchanged"] and ctc["confidence"]["matches_app_rule"]
                              and all(not d["target_has_blank"] for d in ctc["decode"].values())
                              and all(d["greedy_of_blank_separated_path"] == s for s, d in ctc["decode"].items()))
    write_json(out / "contract_checks.json", contract)
    write_json(out / "frozen32.json", frozen)
    np.savez_compressed(out / "frozen32_inputs.npz", frames=frames, frames_u8=frames_u8,
                        crops=crops, crops_u8=crops_u8)
    print(f"contract passed={contract['passed']}", flush=True)
    print(json.dumps(jsonable(dict(
        path_call_audit=dict(ok=path_audit["ok"], synthetic=path_audit["synthetic"],
                             real=path_audit["real"]),
        fixture=contract["fixture_summary"], fixture_failed=failed,
        ctc=dict(time_steps=ctc["time_steps"], fits=ctc["frozen_values_fit_both_time_axes"],
                 finite=ctc["ctc_loss_finite"],
                 blank_separated={s: d["greedy_of_blank_separated_path"] for s, d in ctc["decode"].items()},
                 direct_path={s: d["greedy_of_direct_path"] for s, d in ctc["decode"].items()}),
        held=contract["held"], first_batch=first_batch,
        confidence=ctc["confidence"],
        frozen=dict(n=frozen["n"], repeat_n=frozen["repeat_n"], strata=frozen["strata"],
                    pool=frozen["pool"], min_sep_range=frozen["min_sep_range"],
                    crops_match_certification=frozen["all_crop_matches_certification"]))),
        ensure_ascii=False, indent=2), flush=True)
    if not contract["passed"]:
        raise SystemExit("계약 검산 미통과 — 학습을 실행하지 않는다 (contract_checks.json 참조)")

    # ── 2) 동결 32장 점검 ──
    plan = make_plan(frozen["n"])
    results, final_rows = train_32(frames, crops, frozen, grays, lbs, out, plan)
    review = build_review(out, frozen["rows"], frames_u8, crops_u8,
                          final_rows["B"][max(BUDGETS)], final_rows["A"][max(BUDGETS)])

    b = results[f"B_{max(BUDGETS)}"]
    summary = dict(
        scope="동결 32장 경로 점검(128/512/1,024 실제 optimizer update) — 큰 학습 아님",
        contract_passed=contract["passed"],
        frozen=dict(n=frozen["n"], repeat_n=frozen["repeat_n"], strata=frozen["strata"],
                    min_sep_range=frozen["min_sep_range"], rule=frozen["rule"]),
        expectations=dict(
            B_digit_crop_alone="읽기 쉬운 32장의 정확 크롭이면 리더가 1,024 update 안에 대부분 exact 일 것(가설)",
            B_real_path="선택자의 위치 도달에 좌우 — 32장·1,024 update 로 GT 셀을 얼마나 맞히는지는 몰랐다",
            A_full_frame="전체 416 에서 숫자가 작아 위치 병목일 수 있다 — 못 외우더라도 원인 단정 금지"),
        final=dict(
            A_1024=dict(exact=results["A_1024"]["exact"], blank=results["A_1024"]["blank"], n=frozen["n"]),
            B_digit_crop_alone=b["digit_crop_alone"],
            B_real_path=dict(exact=b["real_path"]["exact"], confirmed=b["real_path"]["confirmed"],
                             position_reached_iou50=b["real_path"]["position_reached_iou50"],
                             cell_hit=b["real_path"]["cell_hit"], gate_pass=b["real_path"]["gate_pass"],
                             median_iou=b["real_path"]["median_iou"], failure_classes=b["real_path"]["failure_classes"],
                             by_crop_identity=b["real_path_by_crop_identity"]),
            curve={f"{arm}_{budget}": (results[f"{arm}_{budget}"]["exact"] if arm == "A"
                                      else [results[f"B_{budget}"]["digit_crop_alone"]["exact"],
                                            results[f"B_{budget}"]["real_path"]["exact"]])
                   for arm in ("A", "B") for budget in BUDGETS}),
        memorized_at_max_budget=dict(
            A=results["A_1024"]["exact"] == frozen["n"],
            B_digit_crop_alone=b["digit_crop_alone"]["exact"] == frozen["n"],
            B_real_path=b["real_path"]["exact"] == frozen["n"]),
        review=review,
        settings=dict(seed=TRAIN_SEED, batch=BATCH, lr=LR, budgets=BUDGETS,
                      plan_sha256=sha256_bytes(json.dumps(plan).encode()),
                      deterministic="cudnn.deterministic + use_deterministic_algorithms(warn_only) — 동결 기준선과 같음"),
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         device=DEVICE, gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else None),
        hash_bindings=dict(
            script_sha256=sha256_file(Path(__file__)),
            compare_ab_real_path_sha256=sha256_file(HERE / "compare_ab_real_path.py"),
            candidate_paths_smoke_sha256=sha256_file(HERE / "candidate_paths_smoke.py"),
            train_band_sha256=sha256_file(HERE / "train_band.py"),
            synth_panel_sha256=sha256_file(HERE / "synth_panel.py"),
            frozen32_inputs_sha256=sha256_file(out / "frozen32_inputs.npz"),
            frozen32_json_sha256=sha256_file(out / "frozen32.json"),
            contract_checks_sha256=sha256_file(out / "contract_checks.json"),
            train_32_sha256=sha256_file(out / "train_32.json")),
        seconds_total=round(time.perf_counter() - t_start, 1),
        not_claimed=["구조 우열", "예산 병목 확정", "채택", "실촬 성적"],
    )
    write_json(out / "summary.json", summary)
    print(json.dumps(jsonable(dict(final=summary["final"], memorized=summary["memorized_at_max_budget"],
                                   review=review, seconds=summary["seconds_total"])),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
