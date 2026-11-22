"""Glyph-mask 숫자 증거 인증 — 글자별·획 가시성 (2026-11-22).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". 2026-11-22 Codex 가
주 인증 경로로 확정한 glyph-mask 규칙 구현: 렌더 활성획(skip_digits 짝 렌더
차분) → 광학이 이미 적용된 최종 프레임에서 글자별 마스크(연결요소) → 실제
로더 경로(밴드 상자 ±2px 패드 → 144×96) 리사이즈 → 글자별 (a)경계 절단
(b)획/배경 분리도 검사. 대비·가림·경계 절단 불명은 numeric 후보에서 제외
(ignore). 문턱은 잠정(보호 분할 최종 기준·Codex 검산 전)이며 분포와 함께
기록한다.

출력: 행별 인증표(값·글자별 마진·판정)·요약(통과/기각 사유별)·검산 큐
(통과행 중 최저 마진 12행 — 익명 144×96, Codex 검산용).

사용:
  python -B -u assets_dev/train/certify_glyph_masks.py \
      --n 300 --out assets_dev/train/_diag/glyph_mask_cert_20261122
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np

import synth_panel as synth

HERE = Path(__file__).resolve().parent
SEED_BASE = 2026112230
CROP_W, CROP_H = 144, 96
PAD = 2.0
# 잠정 문턱(분포 기록과 함께 제시 — 보호 분할 최종 기준은 별도 확정)
MIN_SEP = 30.0        # 글자 획 평균 대비 배경 평균의 최소 분리(밝기 단위, 양극 무관)
MIN_STROKE_PX = 40    # 144×96 리사이즈 후 글자 마스크 최소 픽셀(획 소실 방지)
MIN_COMPONENT_AREA = 30  # 원프레임 글자 성분 최소 면적(먼지 제거)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def render_pair(seed):
    options = dict(shared_numeric_layout=True, pose_scale=1.0, isolated_optics=True,
                   allow_clip_shot=False, min_band_frac=0.0)
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        value = synth.sample_value(rng)
        full = synth.render_panel(value, rng, scene="device", render_options=options)
        rng2 = random.Random(seed)
        value2 = synth.sample_value(rng2)
        bare = synth.render_panel(value2, rng2, scene="device", render_options=options,
                                  skip_digits=True)
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
    if full["profile"] != bare["profile"] or not np.allclose(full["quad"], bare["quad"]):
        raise ValueError(f"skip_digits pairing drift: {seed}")
    return full, bare, value


def to_gray(panel):
    return panel if panel.ndim == 2 else cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)


def certify(seed):
    full, bare, value = render_pair(seed)
    gray, bare_gray = to_gray(full["panel"]), to_gray(bare["panel"])
    diff = cv2.absdiff(gray, bare_gray)
    mask = (diff > 8).astype(np.uint8)          # 광학 후 활성획(양극 무관)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    quad = np.asarray(full["quad"], np.float32)
    box = [float(quad[:, 0].min()), float(quad[:, 1].min()),
           float(quad[:, 0].max()), float(quad[:, 1].max())]
    band_h = box[3] - box[1]
    # 로더 경로 크롭(원프레임 좌표)
    x0, y0, x1, y1 = (int(v) for v in box)
    PX0, PY0 = max(0, int(x0 - PAD)), max(0, int(y0 - PAD))
    PX1, PY1 = min(gray.shape[1], int(x1 + PAD) + 1), min(gray.shape[0], int(y1 + PAD) + 1)
    crop = gray[PY0:PY1, PX0:PX1]
    crop_u8 = cv2.resize(crop, (CROP_W, CROP_H))
    glyphs = []
    for i in range(1, n):
        gx, gy, gw, gh, area = stats[i]
        if area < MIN_COMPONENT_AREA or gh < 0.35 * band_h:
            continue                          # 숫자 아닌 성분/먼지
        glyphs.append((i, gx, gy, gw, gh))
    glyphs.sort(key=lambda g: g[1])            # 좌→우
    checks = []
    for i, gx, gy, gw, gh in glyphs:
        gm = (labels == i).astype(np.uint8)
        gm_crop = gm[PY0:PY1, PX0:PX1]
        edge_cut = not (gx >= PX0 + 1 and gy >= PY0 + 1 and gx + gw <= PX1 - 1 and gy + gh <= PY1 - 1)
        gm_small = cv2.resize(gm_crop, (CROP_W, CROP_H), interpolation=cv2.INTER_NEAREST)
        stroke_px = int(gm_small.sum())
        ys, xs = np.nonzero(gm_small)
        if stroke_px:
            stroke = crop_u8[ys, xs].astype(np.float32)
            ring = cv2.dilate(gm_small, np.ones((15, 15), np.uint8)) - gm_small
            rys, rxs = np.nonzero(ring)
            bg = crop_u8[rys, rxs].astype(np.float32) if len(rys) else np.array([])
            sep = float(abs(stroke.mean() - bg.mean())) if len(bg) else 0.0
        else:
            sep = 0.0
        reason = None
        if edge_cut:
            reason = "boundary_cut"
        elif stroke_px < MIN_STROKE_PX:
            reason = "stroke_vanish_after_resize"
        elif sep < MIN_SEP:
            reason = "contrast_ambiguous"
        checks.append(dict(x=int(gx), w=int(gw), h=int(gh), stroke_px=stroke_px,
                           separation=round(sep, 1), reason=reason))
    value_str = str(value)
    digit_n = len(value_str)
    passed = (len(checks) == digit_n and digit_n > 0
              and all(c["reason"] is None for c in checks))
    return dict(seed=seed, value=value_str, glyphs=checks, certified=bool(passed),
                min_separation=min((c["separation"] for c in checks), default=0.0),
                fail_reasons=[c["reason"] for c in checks if c["reason"]],
                crop_u8=crop_u8, glyph_n=len(checks), digit_n=digit_n)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for k in range(args.n):
        r = certify(SEED_BASE + k)
        r.pop("crop_u8")
        rows.append(r)
    certified = [r for r in rows if r["certified"]]
    failed = [r for r in rows if not r["certified"]]
    reasons = Counter(fr for r in failed for fr in (r["fail_reasons"] or ["glyph_count_mismatch"]))
    # 검산 큐: 통과행 중 최저 마진 12행 — 익명 144×96
    queue = args.out / "verify_queue"
    queue.mkdir()
    low = sorted(certified, key=lambda r: r["min_separation"])[:12]
    public, sealed = [], []
    import random as _r
    order = list(range(len(low)))
    _r.Random(SEED_BASE).shuffle(order)
    for k, idx in enumerate(order, 1):
        r = low[idx]
        full, _, value = render_pair(r["seed"])
        gray = to_gray(full["panel"])
        quad = np.asarray(full["quad"], np.float32)
        b = [quad[:, 0].min(), quad[:, 1].min(), quad[:, 0].max(), quad[:, 1].max()]
        x0, y0, x1, y1 = (int(v) for v in b)
        PX0, PY0 = max(0, int(x0 - PAD)), max(0, int(y0 - PAD))
        PX1, PY1 = min(gray.shape[1], int(x1 + PAD) + 1), min(gray.shape[0], int(y1 + PAD) + 1)
        crop = cv2.resize(gray[PY0:PY1, PX0:PX1], (CROP_W, CROP_H))
        anon = f"g{k:02d}"
        png = queue / f"{anon}.png"
        cv2.imwrite(str(png), crop)
        public.append(dict(anon_id=anon, png=png.name, sha256=sha256(png)))
        sealed.append(dict(anon=anon, seed=r["seed"], value=r["value"],
                           min_separation=r["min_separation"],
                           stroke_px=[c["stroke_px"] for c in r["glyphs"]]))
    (queue / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (queue / "manifest_sealed.json").write_text(json.dumps(dict(pairs=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    summary = dict(n=args.n, certified=len(certified), failed=len(failed),
                   fail_reasons=dict(reasons),
                   certified_min_sep_distribution=dict(
                       p10=float(np.percentile([r["min_separation"] for r in certified], 10)) if certified else None,
                       median=float(np.percentile([r["min_separation"] for r in certified], 50)) if certified else None,
                       min=min((r["min_separation"] for r in certified), default=None)),
                   thresholds=dict(min_sep=MIN_SEP, min_stroke_px=MIN_STROKE_PX,
                                   note="잠정 문턱 — 보호 분할 최종 기준은 별도 확정·Codex 검산 전"),
                   glyph_count_mismatch=[r["seed"] for r in failed if not r["fail_reasons"]][:10],
                   verify_queue=dict(rows=len(low), sealed_sha256=sha256(queue / "manifest_sealed.json")),
                   hash_bindings=dict(script_sha256=sha256(Path(__file__)),
                                      synth_panel_sha256=sha256(HERE / "synth_panel.py")))
    (args.out / "cert.json").write_text(json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
