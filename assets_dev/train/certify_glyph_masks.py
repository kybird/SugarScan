"""Glyph-mask 숫자 증거 인증 v2 — 획별(세그먼트별) 검증 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다"(2026-11-22 Codex 재작업
판정 반영): "켜진 획 ID별 투영 마스크를 보존·실제 144×96 입력에서 획별 최소
대비/유지·경계 손실 및 tensor SHA 확인. 꺼진 획 혼입 검사도 포함."

구현: synth_panel.STROKE_IDS 플래그(픽셀·난수 불변 실증)로 렌더의 켜진 획
성분별 ID 평면을 glyph_plane 과 같은 변환 사슬(리사이즈·워프 모두
INTER_NEAREST)로 최종 프레임까지 전달받는다. 인증은 **패널 장면**(캔버스=
최종 — 기기 몸체 경로의 추가 워프는 미포함, 기록)에서:

- 획별 (a)경계 손실(로더 크롭 경계) (b)유지(144×96 NEAREST 리사이즈 후
  최소 픽셀) (c)최소 대비(획 픽셀 대 주변 링, 양극 무관) — 전 획 최소값이
  행 판정. (d)tensor SHA 기록.
- 꺼진 획 혼입: registry 의 feat(kill/subtle=감쇠 획 기록·offghost=행 표시)
  — off-세그 잔상의 정량 검사는 미포함(기록).
- 잠정 문턱(보존·동결 아님): 분리≥30·리사이즈 후 획≥8px(획 단위로 축소).
- 경계 표본 재검산: 통과·기각 양쪽 마진 경계행을 익명 큐로.

사용:
  python -B -u assets_dev/train/certify_glyph_masks.py \
      --n 300 --out _diag/glyph_mask_cert_v2_20261123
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
SEED_BASE = 2026112310
CROP_W, CROP_H = 144, 96
PAD = 2.0
MIN_SEP = 30.0
MIN_STROKE_PX = 8          # 144×96 리사이즈 후 획별 최소 픽셀(획 단위 축소)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


SCENE = "panel"   # --device 로 'device' 장면 확장(2026-11-23 Codex)


def render_cert(seed):
    """지정 장면 + 획 ID 평면(픽셀·난수 불변 — STROKE_IDS 는 평행 기록만)."""
    synth.STROKE_IDS = True
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = SCENE == "device", SCENE == "device"
        if SCENE == "device":
            synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        value = synth.sample_value(rng)
        out = synth.render_panel(value, rng, scene=SCENE)
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
        synth.STROKE_IDS = False
    return out


def strokes_edge_cut(xs, ys, rng):
    """획 픽셀 (xs, ys) 이 크롭 픽셀 범위 rng=(PX0,PY0,PX1,PY1) 안에 전부 들어오는가(들어오면 False).
    인증의 경계 손실 규칙의 정본 — 지터 크롭의 '라벨 잘림' 판정(diagnose_b_jitter)도 이 함수를 쓴다."""
    PX0, PY0, PX1, PY1 = rng
    return not (xs.min() >= PX0 + 1 and ys.min() >= PY0 + 1 and xs.max() <= PX1 - 1 and ys.max() <= PY1 - 1)


def certify(seed):
    r = render_cert(seed)
    gray = r["panel"]
    sp = r["stroke_plane"]
    reg = r["stroke_registry"]
    quad = np.asarray(r["quad"], np.float32)
    box = [float(quad[:, 0].min()), float(quad[:, 1].min()),
            float(quad[:, 0].max()), float(quad[:, 1].max())]
    x0, y0, x1, y1 = (int(v) for v in box)
    PX0, PY0 = max(0, int(x0 - PAD)), max(0, int(y0 - PAD))
    PX1, PY1 = min(gray.shape[1], int(x1 + PAD) + 1), min(gray.shape[0], int(y1 + PAD) + 1)
    crop = gray[PY0:PY1, PX0:PX1]
    crop_u8 = cv2.resize(crop, (CROP_W, CROP_H))
    sp_crop = sp[PY0:PY1, PX0:PX1]
    sp_small = cv2.resize(sp_crop, (CROP_W, CROP_H), interpolation=cv2.INTER_NEAREST)
    tensor = crop_u8.astype(np.float32) / 255.0 - 0.5
    tensor_sha = hashlib.sha256(np.ascontiguousarray(tensor).tobytes()).hexdigest()
    strokes = []
    for entry in reg:
        for sid in entry["ids"]:
            m_final = (sp == sid)
            ys, xs = np.nonzero(m_final)
            if not len(xs):
                strokes.append(dict(id=sid, ch=entry["ch"], reason="no_pixels"))
                continue
            edge_cut = strokes_edge_cut(xs, ys, (PX0, PY0, PX1, PY1))
            m_small = (sp_small == sid)
            px = int(m_small.sum())
            if px:
                s_ys, s_xs = np.nonzero(m_small)
                stroke = crop_u8[s_ys, s_xs].astype(np.float32)
                ring = cv2.dilate(m_small.astype(np.uint8), np.ones((13, 13), np.uint8)) - m_small
                r_ys, r_xs = np.nonzero(ring)
                bg = crop_u8[r_ys, r_xs].astype(np.float32) if len(r_ys) else np.array([])
                sep = float(abs(stroke.mean() - bg.mean())) if len(bg) else 0.0
            else:
                sep = 0.0
            reason = None
            if edge_cut:
                reason = "boundary_cut"
            elif px < MIN_STROKE_PX:
                reason = "stroke_lost_after_resize"
            elif sep < MIN_SEP:
                reason = "contrast_ambiguous"
            feat = entry.get("feat") or {}
            strokes.append(dict(id=sid, ch=entry["ch"], px=px, sep=round(sep, 1),
                                reason=reason,
                                dimmed=feat.get("kind") in ("kill", "subtle")))
    feats = [e.get("feat") for e in reg if e.get("feat")]
    offghost = any(f.get("kind") == "offghost" for f in feats)
    passed = (len(strokes) > 0 and all(s.get("reason") is None for s in strokes)
              and not offghost)
    margins = [s.get("sep", 0.0) for s in strokes if s.get("reason") is None]
    return dict(seed=seed, value=r["label"], strokes=strokes,
                certified=bool(passed),
                min_sep=min(margins) if margins else 0.0,
                min_px=min((s["px"] for s in strokes if s.get("px") is not None), default=0),
                fail_reasons=[s["reason"] for s in strokes if s.get("reason")],
                offghost_row=offghost, tensor_sha256=tensor_sha,
                stroke_n=len(strokes), digit_n=len(r["label"]),
                crop_u8=crop_u8)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", action="store_true", help="기기 장면으로 확장")
    args = ap.parse_args()
    if args.device:
        globals()["SCENE"] = "device"
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for k in range(args.n):
        r = certify(SEED_BASE + k)
        r.pop("crop_u8")
        rows.append(r)
    certified = [r for r in rows if r["certified"]]
    failed = [r for r in rows if not r["certified"]]
    reasons = Counter(fr for r in failed for fr in (r["fail_reasons"] or ["row_level"]))
    offghost_rows = sum(1 for r in rows if r["offghost_row"])
    dimmed_strokes = sum(1 for r in rows for s in r["strokes"] if s.get("dimmed"))
    # 경계 표본 재검산 큐 — 통과 최저마진 8 + 기각(대비/유지 사유만) 최고마진 8
    low_pass = sorted(certified, key=lambda r: r["min_sep"])[:8]
    near_fail = sorted([r for r in failed
                        if r["fail_reasons"] and all(fr in ("contrast_ambiguous",
                                                            "stroke_lost_after_resize")
                                                     for fr in r["fail_reasons"])],
                       key=lambda r: -r["min_sep"])[:8]
    queue = args.out / "verify_queue"
    queue.mkdir()
    public, sealed = [], []
    picks = low_pass + near_fail
    order = list(range(len(picks)))
    random.Random(SEED_BASE).shuffle(order)
    for k, idx in enumerate(order, 1):
        r = picks[idx]
        rr = certify(r["seed"])
        anon = f"h{k:02d}"
        png = queue / f"{anon}.png"
        cv2.imwrite(str(png), cv2.resize(rr.pop("crop_u8"), (CROP_W, CROP_H)))
        public.append(dict(anon_id=anon, png=png.name, sha256=sha256(png)))
        sealed.append(dict(anon=anon, seed=r["seed"], value=r["value"],
                           row_certified=r["certified"], min_sep=r["min_sep"],
                           min_px=r["min_px"], fail_reasons=r["fail_reasons"]))
    (queue / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (queue / "manifest_sealed.json").write_text(json.dumps(dict(pairs=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    summary = dict(n=args.n, certified=len(certified), failed=len(failed),
                   fail_reasons=dict(reasons),
                   offghost_rows_excluded=offghost_rows,
                   dimmed_strokes=dimmed_strokes,
                   certified_min_sep=dict(p10=float(np.percentile([r["min_sep"] for r in certified], 10)) if certified else None,
                                          median=float(np.percentile([r["min_sep"] for r in certified], 50)) if certified else None,
                                          min=min((r["min_sep"] for r in certified), default=None)),
                   thresholds=dict(min_sep=MIN_SEP, min_stroke_px=MIN_STROKE_PX,
                                   note="잠정(시범 재현값) — 최종 동결 아님(2026-11-22 Codex)"),
                   scene=(SCENE + " — 기기 장면 확장(2026-11-23 Codex 지시)" if SCENE == "device"
                          else "panel(캔버스=최종)"),
                   offghost_quant_check="미포함 — 행 표시만",
                   boundary_queue=dict(pass_side=len(low_pass), fail_side=len(near_fail),
                                       sealed_sha256=sha256(queue / "manifest_sealed.json")),
                   hash_bindings=dict(script_sha256=sha256(Path(__file__)),
                                      synth_panel_sha256=sha256(HERE / "synth_panel.py")))
    (args.out / "cert.json").write_text(json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
