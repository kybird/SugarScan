"""숫자 줄 가로 위치 학습 A/B — B 팔 풀: eligible 가로형 장면에만 +0.08 (2026-11-24, 20차-A).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-24 21:53:23 판정:
"처리 설계는 오른쪽 여백이 넉넉한 가로형 장면에만 +0.08, 여백 부족 292/803과 기타 train 장면은 대조군과
완전 같은 프레임을 유지. 잘린 시도 13/32를 재학습에 넣지 않고 전체 보고에 유지. 렌더 후 온전함 기계 검증으로
최종 배정을 동결. … 장면 seed 재샘플·val 이동·마스크 불일치·crop padding·raw 배경 절차 변경 금지. B 렌더
자체를 합성 인증기로 검사, 대조 A 1,865/1,865 해시, unshifted 1:1 해시, shifted 오른쪽 여백·처치 폭·
LCD/활성 획 100%·원본/416 통계, 기준 밖이면 기록 후 학습 전에 handoff."

하는 일(A 풀 _diag/scale_pool_20261123 은 읽기만 한다):
1) 1,865장 전부를 인증과 같은 렌더(build_certified_pool.bake 와 같은 식)로 다시 굽고 행별 해시 5종(회색·416
   프레임·프레임 텐서·GT 크롭·획 좌표)를 pool.json 기록과 대조 — 대조 A 1,865/1,865.
2) 후보(train·가로 프로파일·숫자 줄 중심 x ≤ 0.40 — 19차 와 같은 803장)에만 shift_x_frac 0.08 로 다시 그려
   기계 검증한다. 하나라도 어긋나면 처치하지 않고 사유를 남긴다:
   프레임 크기·조리법(값·프로파일·방해물 계열·반전·요청 줌·c_deg·세그 축·획 레지스트리 ID) 동일,
   획 평면·커버리지가 정확히 (dx, 0) 만큼 평행이동, 기기 몸통 손실 0(오른쪽 여백 ≥ dx), 유리·라벨 쿼드가
   프레임 안에서 정확히 이동, 기기 내부 픽셀 원본 해상도 완전 일치, **합성 인증기**(certify_glyph_masks.certify,
   파일은 손대지 않고 렌더 함수만 바꿔 끼움)의 행 판정·획별 결과가 A 인증 기록과 동일, 크롭 텐서 SHA 가
   인증 기록과 동일.
3) B 풀을 새 경로에 쓴다 — 처치 행은 새 텐서, 나머지 행(처치 안 한 후보·val·기타 train)은 A 배열을 그대로
   복사. split·근접 그룹은 A 그대로(val 이동 0). 쓴 뒤 다시 읽어 처치하지 않은 행이 A 와 1:1 같은지 잰다.
4) assignment.json 에 행별 배정·사유·통계와 B 풀 파일 해시를 남긴다(동결 기록).

사용(assets_dev/train, melotts):
  python -B -u build_shift_pool.py --pool _diag/scale_pool_20261123 \\
      --cert _diag/glyph_mask_cert_device_scale_20261123/cert.json --out _diag/shift_pool_20261124
"""
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import time

import cv2
import numpy as np

import build_certified_pool as bcp
import certify_glyph_masks as cgm
from candidate_paths_smoke import IN_SIZE, crop_loader_path, frame_tensor
import synth_panel as synth
from train_band import letterbox

HERE = Path(__file__).resolve().parent
SHIFT = 0.08                                   # Codex 2026-11-24 20:41 — 위치 가설용 미리 정한 값
WIDE_PROFILES = ("onetouch_ultramini", "wide_unknown")
X_CUT = 0.40
INTERIOR_TOL = 2                             # 기기 내부 픽셀 차이 허용치(19차 outcome 의 pixel_mismatch 문턱과 같다)
HASH_KEYS = ("gray_sha256", "frame_u8_sha256", "frame_tensor_sha256", "crop_tensor_sha256", "stroke_coords_sha256")
META_KEYS = ("profile", "family", "inverted", "bezel", "zoom", "c_deg", "seg_axis", "label_kinds")
SHAPE = {}


def render_like(seed, options=None):
    """certify_glyph_masks.render_cert(SCENE='device') 와 같은 렌더에 render_options 만 더한다(난수 흐름 동일)."""
    synth.STROKE_IDS = True
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        value = synth.sample_value(rng)
        out = synth.render_panel(value, rng, scene="device", render_options=options)
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
        synth.STROKE_IDS = False
    return out


def tensors(o):
    """build_certified_pool.bake 의 텐서 조립과 같은 식(렌더 딕셔너리만 받는다)."""
    gray = np.ascontiguousarray(o["panel"])
    ids = [sid for entry in o["stroke_registry"] for sid in entry["ids"]]
    plane = np.isin(o["stroke_plane"], ids)
    ys, xs = np.nonzero(plane)
    x, r, dx, dy = frame_tensor(gray)
    lb = letterbox(gray, IN_SIZE)[0]
    if not np.array_equal(np.clip(np.round(x.numpy()[0] * 255), 0, 255).astype(np.uint8), lb):
        raise ValueError(f"frame tensor does not round-trip to letterbox u8: {o['label']}")
    box = bcp.quad_box(o["quad"])
    crop = crop_loader_path(gray, box)
    if crop is None:
        raise ValueError("empty crop")
    xf = x.numpy()[0]
    return dict(gray=gray, lb=np.ascontiguousarray(lb), crop=crop, ys=ys.astype(np.int32), xs=xs.astype(np.int32),
                plane=plane, r=float(r), dx=int(dx), dy=int(dy), box=box,
                thumb=cv2.resize(lb, (bcp.THUMB, bcp.THUMB), interpolation=cv2.INTER_AREA).astype(np.float32),
                hashes=dict(gray_sha256=bcp.sha_bytes(gray.tobytes()), frame_u8_sha256=bcp.sha_bytes(lb.tobytes()),
                            frame_tensor_sha256=bcp.tensor_sha(xf), crop_tensor_sha256=bcp.tensor_sha(crop),
                            stroke_coords_sha256=bcp.sha_bytes(ys.astype(np.int32).tobytes() + xs.astype(np.int32).tobytes())),
                meta=dict(profile=o["profile"], family=o["distractor_family"], inverted=bool(o["inverted"]),
                          bezel=o.get("bezel"), zoom=(o.get("camera_diagnostic") or {}).get("requested_zoom"),
                          c_deg=o.get("c_deg"), seg_axis=o.get("seg_axis") or "",
                          label_kinds=sorted({e["ch"] for e in o["stroke_registry"]})),
                label=o["label"], n_strokes=len(ids))


def lb4_stroke_px(t):
    """416 입력 안의 활성 획 픽셀 수 — 리사이즈 뒤 위상이 바뀌면 조금 달라진다(통계용)."""
    g = t["gray"]
    r = min(IN_SIZE / g.shape[0], IN_SIZE / g.shape[1])
    nh, nw = int(round(g.shape[0] * r)), int(round(g.shape[1] * r))
    return int(cv2.resize(t["plane"].astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).sum())


def cert_signature(c):
    return (bool(c["certified"]), [(s["id"], s.get("px"), s.get("sep"), s.get("reason"), s.get("dimmed")) for s in c["strokes"]],
            bool(c["offghost_row"]))


def job(arg):
    i, seed, cand, cert_a = arg
    cv2.setNumThreads(1)
    out = dict(i=i, seed=seed, candidate=bool(cand), shifted=False, reasons=[])
    a = render_like(seed)
    ta = tensors(a)
    out["a_hashes"] = ta["hashes"]
    out["a_meta"] = ta["meta"]
    if not cand:
        return out
    b = render_like(seed, {"shift_x_frac": SHIFT})
    tb = tensors(b)
    W, H = int(a["W"]), int(a["H"])
    dx = int(b["camera_diagnostic"]["shift_x_px"])
    out.update(shift_x_px=dx, frame_a=[W, H], frame_b=[int(b["W"]), int(b["H"])])
    reasons = out["reasons"]

    def need(cond, why):
        if not cond:
            reasons.append(why)
    need((int(b["W"]), int(b["H"])) == (W, H), "frame_size_changed")
    need(dx == int(round(SHIFT * max(W, H))), "shift_px_not_target")
    need(ta["label"] == tb["label"], "label_changed")
    need(ta["meta"] == tb["meta"], "recipe_changed")
    need(ta["n_strokes"] == tb["n_strokes"], "stroke_count_changed")
    spa, spb = np.asarray(a["stroke_plane"]), np.asarray(b["stroke_plane"])
    stroke_translated = bool(np.array_equal(spb[:, dx:], spa[:, :W - dx]))
    need(stroke_translated, "stroke_plane_not_translated")
    ca, cb = np.asarray(a["cover"], np.uint8), np.asarray(b["cover"], np.uint8)
    area_a, area_b = int((ca > 0).sum()), int((cb > 0).sum())
    out["device_px_a"], out["device_px_b"] = area_a, area_b
    need(area_a == area_b, "body_clipped")
    need(np.array_equal(cb[:, dx:], ca[:, :W - dx]), "cover_not_translated")
    cols = np.where((ca > 0).any(axis=0))[0]
    cols_b = np.where((cb > 0).any(axis=0))[0]
    out["right_margin_a"] = float(W - 1 - cols.max())
    out["right_margin_b"] = float(W - 1 - cols_b.max())
    need(out["right_margin_a"] >= dx, "right_margin_lt_shift")
    core_full = cv2.erode((ca > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    core = core_full[:, :W - dx]
    core[:2, :] = False
    core[-2:, :] = False
    fdiff = np.abs(tb["gray"][:, dx:].astype(np.int16) - ta["gray"][:, :W - dx].astype(np.int16))
    out["interior_max_abs_diff"] = int(fdiff[core].max()) if core.any() else None
    out["interior_px"] = int(core.sum())
    # 기기 내부 픽셀: 19차 파일럿의 온전 판정과 같은 문턱(최댓값 ≤ 2). 정수 평행이동인데 워프 보간 계수의 양자화로
    # 1~2 단계 차이가 드는 장면이 드물게 있다(19차 p42 와 같은 결). 2 초과는 렌더 결함으로 보고 처치하지 않는다.
    need(out["interior_max_abs_diff"] <= INTERIOR_TOL, "interior_pixels_differ_gt2")
    da, db = np.asarray(a["digit_box"], np.float64), np.asarray(b["digit_box"], np.float64)
    out["digit_box_shift_err_px"] = float(np.abs(db - da - np.float64([dx, 0, dx, 0])).max())
    need(out["digit_box_shift_err_px"] <= 1e-3, "digit_box_not_translated")
    for key in ("quad", "glass_quad"):
        qa, qb = np.asarray(a[key], np.float64), np.asarray(b[key], np.float64)
        need(float(np.abs(qb - qa - np.float64([dx, 0])).max()) <= 1e-3, f"{key}_not_translated")
        need(bool(qb[:, 0].min() >= 0 and qb[:, 0].max() <= W - 1 and qb[:, 1].min() >= 0 and qb[:, 1].max() <= H - 1),
             f"{key}_outside_frame")
    # 합성 인증기 — 파일은 그대로 두고 이 장면의 렌더 함수만 B 로 바꿔 끼운다(작업 프로세스 안에서만).
    orig = cgm.render_cert
    cgm.render_cert = lambda s, _b=b: _b
    try:
        cert_b = cgm.certify(seed)
    finally:
        cgm.render_cert = orig
    out["cert_equal"] = bool(cert_signature(cert_b) == cert_signature(cert_a))
    need(cert_b["certified"], "certifier_rejected_shifted_render")
    need(out["cert_equal"], "certifier_result_differs_from_A")
    out["crop_sha_equal_cert"] = bool(tb["hashes"]["crop_tensor_sha256"] == cert_b["tensor_sha256"])
    need(out["crop_sha_equal_cert"], "crop_tensor_sha_differs_from_certifier")
    out["cert_min_sep_a"] = cert_a["min_sep"]
    out["cert_min_sep_b"] = cert_b["min_sep"]
    # 원본/416 통계 — 처치는 옮기기만 해야 한다(크기 불변).
    out["stats"] = dict(
        box_w_a=ta["box"][2] - ta["box"][0], box_h_a=ta["box"][3] - ta["box"][1],
        box_w_b=tb["box"][2] - tb["box"][0], box_h_b=tb["box"][3] - tb["box"][1],
        stroke_px_a=len(ta["ys"]), stroke_px_b=len(tb["ys"]), stroke416_px_a=lb4_stroke_px(ta), stroke416_px_b=lb4_stroke_px(tb),
        letterbox_r=ta["r"], shift_x_px_letterbox=dx * ta["r"],
        same_letterbox=(ta["r"], ta["dx"], ta["dy"]) == (tb["r"], tb["dx"], tb["dy"]))
    out["shifted"] = not reasons
    if out["shifted"]:
        out["b"] = dict(gray=tb["gray"], lb=tb["lb"], crop=tb["crop"], ys=tb["ys"], xs=tb["xs"], thumb=tb["thumb"],
                        r=tb["r"], dx=tb["dx"], dy=tb["dy"], box=tb["box"], hashes=tb["hashes"])
    return out


def q(v, ps=(0, 5, 50, 95, 100)):
    v = np.asarray([x for x in v if x is not None], np.float64)
    return {f"p{p}": round(float(np.percentile(v, p)), 4) for p in ps} if len(v) else {}


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--cert", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, min(12, (mp.cpu_count() or 2) - 4)))
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 처치 행 수 상한(보고는 0=전체)")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    cv2.setNumThreads(1)
    a_pool = args.pool.resolve()
    meta = json.loads((a_pool / "pool.json").read_text(encoding="utf-8"))
    rows_a = meta["rows"]
    cert = json.loads(args.cert.read_text(encoding="utf-8"))
    cert_by_seed = {r["seed"]: r for r in cert["rows"]}
    gate = dict(cert_sha_ok=bcp.sha_file(args.cert) == meta["summary"]["source"]["cert_sha256"],
                a_pool_files=dict(pool_json_sha256=bcp.sha_file(a_pool / "pool.json"),
                                  pool_inputs_sha256=bcp.sha_file(a_pool / "pool_inputs.npz"),
                                  pool_grays_sha256=bcp.sha_file(a_pool / "pool_grays.npz")),
                recorded_inputs_sha_ok=(meta["summary"]["hash_bindings"]["pool_inputs_sha256"] == bcp.sha_file(a_pool / "pool_inputs.npz")
                                       and meta["summary"]["hash_bindings"]["pool_grays_sha256"] == bcp.sha_file(a_pool / "pool_grays.npz")))
    print(f"gate cert_sha_ok={gate['cert_sha_ok']} recorded_inputs_sha_ok={gate['recorded_inputs_sha_ok']}", flush=True)
    if not (gate["cert_sha_ok"] and gate["recorded_inputs_sha_ok"]):
        raise SystemExit("관문 미통과 — A 풀·인증 파일이 기록과 다르다")
    z_a = np.load(a_pool / "pool_inputs.npz")
    gz_a = np.load(a_pool / "pool_grays.npz")

    cand = [bool(r["split"] == "train" and r["profile"] in WIDE_PROFILES
                 and (r["gt_box_letterbox"][0] + r["gt_box_letterbox"][2]) / 2 / IN_SIZE <= X_CUT) for r in rows_a]
    cand_idx = [i for i, c in enumerate(cand) if c]
    if args.limit:
        cand_idx = cand_idx[:args.limit]
        cand = [i in set(cand_idx) for i in range(len(rows_a))]
    jobs = [(i, r["seed"], cand[i], cert_by_seed[r["seed"]]) for i, r in enumerate(rows_a)]
    with mp.Pool(args.workers) as wk:
        res = wk.map(job, jobs, chunksize=4)
    res.sort(key=lambda r: r["i"])
    print(f"rendered {len(res)} scenes ({sum(cand)} candidates) {round(time.perf_counter() - t0, 1)}s", flush=True)

    # ── 1) 대조 A 1,865/1,865 — 다시 굽힌 A 해시·메타가 pool.json 기록과 같은가 ──
    bad = []
    for r, row in zip(res, rows_a):
        diffs = [k for k in HASH_KEYS if r["a_hashes"][k] != row[k]]
        md = [k for k in META_KEYS if r["a_meta"][k] != row.get(k)]
        if diffs or md:
            bad.append(dict(i=r["i"], seed=r["seed"], hash_keys=diffs, meta_keys=md))
    a_identity = dict(n=len(res), hash_equal=len(res) - len(bad), mismatches=bad[:10])
    print(f"A identity {a_identity['hash_equal']}/{a_identity['n']}", flush=True)
    if bad:
        (out / "a_identity_failed.json").write_text(json.dumps(a_identity, ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit("다시 굽힌 A 가 pool.json 기록과 다르다 — 렌더 경로가 바뀌었다(a_identity_failed.json)")

    # ── 2) 배정 ──
    cand_res = [r for r in res if r["candidate"]]
    shifted = {r["i"]: r for r in cand_res if r["shifted"]}
    reasons = Counter(x for r in cand_res for x in r["reasons"])
    assign = [dict(i=r["i"], seed=r["seed"], split=rows_a[r["i"]]["split"], candidate=r["candidate"], shifted=r["shifted"],
                   reasons=r["reasons"]) for r in res]
    cand_detail = [dict(i=r["i"], seed=r["seed"], shifted=r["shifted"], reasons=r["reasons"], right_margin_a=r.get("right_margin_a"),
                        right_margin_b=r.get("right_margin_b"), interior_max_abs_diff=r.get("interior_max_abs_diff"),
                        digit_box_shift_err_px=r.get("digit_box_shift_err_px"), cert_equal=r.get("cert_equal"),
                        crop_sha_equal_cert=r.get("crop_sha_equal_cert"), stats=r.get("stats")) for r in cand_res]
    (out / "candidates.json").write_text(json.dumps(dict(rows=cand_detail), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"candidates {len(cand_res)} shifted {len(shifted)} reasons {dict(reasons)}", flush=True)
    print("not shifted:", [(r["i"], r["seed"], r["reasons"], r.get("interior_max_abs_diff"), r.get("right_margin_a")) for r in cand_res if not r["shifted"]][:40], flush=True)

    # ── 3) B 풀 조립 ──
    frames, crops, thumbs, ys_all, xs_all, offs = [], [], [], [], [], [0]
    # npz 멤버를 행마다 읽으면 매번 전체 배열을 풀어 메모리가 터진다(308 MiB × 1,865) — 한 번만 읽는다.
    fa, ca_, th, sy, sx, of = (z_a[k] for k in ("frames_u8", "crops", "thumbs", "stroke_ys", "stroke_xs", "stroke_offsets"))
    rows_b = []
    for i, row in enumerate(rows_a):
        r = dict(row)
        if i in shifted:
            b = shifted[i]["b"]
            assert (row["letterbox"]["r"], row["letterbox"]["dx"], row["letterbox"]["dy"]) == (b["r"], b["dx"], b["dy"]), i
            r.update(gt_box_orig=b["box"],
                     gt_box_letterbox=[b["box"][0] * b["r"] + b["dx"], b["box"][1] * b["r"] + b["dy"],
                                       b["box"][2] * b["r"] + b["dx"], b["box"][3] * b["r"] + b["dy"]],
                     stroke_px=int(len(b["ys"])), **b["hashes"],
                     shift=dict(x_px_native=shifted[i]["shift_x_px"], x_px_letterbox=round(shifted[i]["shift_x_px"] * b["r"], 4),
                                a_gt_box_letterbox=row["gt_box_letterbox"], a_gt_box_orig=row["gt_box_orig"]))
            frames.append(b["lb"])
            crops.append(b["crop"])
            thumbs.append(b["thumb"])
            ys_all.append(b["ys"])
            xs_all.append(b["xs"])
        else:
            r["shift"] = None
            a0, a1 = of[i], of[i + 1]
            frames.append(fa[i])
            crops.append(ca_[i])
            thumbs.append(th[i])
            ys_all.append(sy[a0:a1])
            xs_all.append(sx[a0:a1])
        offs.append(offs[-1] + len(ys_all[-1]))
        rows_b.append(r)
    np.savez_compressed(out / "pool_inputs.npz", frames_u8=np.stack(frames), crops=np.stack(crops), thumbs=np.stack(thumbs),
                        stroke_ys=np.concatenate(ys_all), stroke_xs=np.concatenate(xs_all), stroke_offsets=np.asarray(offs, np.int64))
    np.savez_compressed(out / "pool_grays.npz", **{f"g{i:04d}": (shifted[i]["b"]["gray"] if i in shifted else gz_a[f"g{i:04d}"])
                                                  for i in range(len(rows_a))})
    summary = dict(
        scope="B 팔 풀 — eligible 가로형 train 장면에만 숫자 줄 가로 이동 +0.08 (20차, Codex 2026-11-24 21:53 판정)",
        a_pool=dict(dir=str(a_pool.relative_to(HERE)), **gate["a_pool_files"]),
        rule=dict(candidate="train split · 가로 프로파일(onetouch_ultramini·wide_unknown) · 숫자 줄 중심 x ≤ 0.40 (19차 와 같은 803장)",
                  shifted="후보 중 기계 검증을 전부 통과한 장면 — synth_panel render_options shift_x_frac 0.08",
                  unshifted="나머지 전부(검증에 걸린 후보·val·기타 train)는 A 배열을 그대로 복사 — 대조군과 완전 같은 프레임",
                  split="A 의 split·근접 그룹 그대로 — val 이동 0"),
        counts=dict(rows=len(rows_a), candidates=len(cand_res), shifted=len(shifted),
                    shifted_by_profile=dict(Counter(rows_a[i]["profile"] for i in shifted)),
                    shifted_share_of_train=round(len(shifted) / sum(1 for r in rows_a if r["split"] == "train"), 4),
                    shifted_share_of_candidates=round(len(shifted) / len(cand_res), 4),
                    unshifted_candidates=len(cand_res) - len(shifted), not_shifted_reasons=dict(reasons)),
        limits=dict(limit=args.limit))
    (out / "pool.json").write_text(json.dumps(dict(summary=summary, rows=rows_b), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"B pool written {round(time.perf_counter() - t0, 1)}s", flush=True)

    # ── 4) 다시 읽어 검증 — unshifted 1:1·val 0 이동·처치 행 통계 ──
    z_b, gz_b = np.load(out / "pool_inputs.npz"), np.load(out / "pool_grays.npz")
    fb, cb_, tb_, syb, sxb, ofb = (z_b[k] for k in ("frames_u8", "crops", "thumbs", "stroke_ys", "stroke_xs", "stroke_offsets"))
    meta_b = json.loads((out / "pool.json").read_text(encoding="utf-8"))
    uns = [i for i in range(len(rows_a)) if i not in shifted]
    uns_ok, uns_bad = 0, []
    for i in uns:
        a0, a1 = of[i], of[i + 1]
        b0, b1 = ofb[i], ofb[i + 1]
        ok = (np.array_equal(fb[i], fa[i]) and np.array_equal(cb_[i], ca_[i])
              and np.array_equal(tb_[i], th[i]) and (a1 - a0) == (b1 - b0)
              and np.array_equal(syb[b0:b1], sy[a0:a1]) and np.array_equal(sxb[b0:b1], sx[a0:a1])
              and np.array_equal(gz_b[f"g{i:04d}"], gz_a[f"g{i:04d}"])
              and all(meta_b["rows"][i][k] == rows_a[i][k] for k in ("gt_box_orig", "gt_box_letterbox", *HASH_KEYS)))
        uns_ok += bool(ok)
        if not ok:
            uns_bad.append(i)
    val_shifted = [i for i in shifted if rows_a[i]["split"] != "train"]
    split_moved = [i for i in range(len(rows_a)) if meta_b["rows"][i]["split"] != rows_a[i]["split"]
                   or meta_b["rows"][i]["near_group"] != rows_a[i]["near_group"]]
    sh = list(shifted.values())
    st = lambda k: q([r["stats"][k] for r in sh])
    verify = dict(
        a_identity=a_identity,
        unshifted_1to1=dict(n=len(uns), equal=uns_ok, mismatched=uns_bad[:10],
                            frame_shape=list(z_b["frames_u8"].shape), arrays=list(z_b.keys())),
        shifted_rows=dict(
            n=len(sh), val_or_nontrain_shifted=[i for i in val_shifted], split_or_group_moved=split_moved,
            right_margin_a=q([r["right_margin_a"] for r in sh]), right_margin_b=q([r["right_margin_b"] for r in sh]),
            shift_x_px_native=dict(Counter(r["shift_x_px"] for r in sh)),
            interior_max_abs_diff=dict(Counter(r["interior_max_abs_diff"] for r in sh)), interior_px=q([r["interior_px"] for r in sh]),
            digit_box_shift_err_px=q([r["digit_box_shift_err_px"] for r in sh]),
            device_px_lost=sum(r["device_px_a"] - r["device_px_b"] for r in sh), device_px=q([r["device_px_a"] for r in sh]),
            certifier_equal_all=all(r["cert_equal"] for r in sh), crop_sha_equal_certifier_all=all(r["crop_sha_equal_cert"] for r in sh),
            cert_min_sep_a=q([r["cert_min_sep_a"] for r in sh]), cert_min_sep_b=q([r["cert_min_sep_b"] for r in sh]),
            interior_tolerance=INTERIOR_TOL, interior_exact=sum(1 for r in sh if r["interior_max_abs_diff"] == 0),
            same_letterbox_all=all(r["stats"]["same_letterbox"] for r in sh),
            orig=dict(box_w_a=st("box_w_a"), box_w_b=st("box_w_b"), box_h_a=st("box_h_a"), box_h_b=st("box_h_b"),
                      stroke_px_a=st("stroke_px_a"), stroke_px_b=st("stroke_px_b")),
            input416=dict(shift_x_px=st("shift_x_px_letterbox"), stroke_px_a=st("stroke416_px_a"), stroke_px_b=st("stroke416_px_b"),
                          stroke_px_ratio_b_over_a=q([r["stats"]["stroke416_px_b"] / r["stats"]["stroke416_px_a"] for r in sh]))))
    frozen = dict(scope=summary["scope"], gate=gate, counts=summary["counts"], rule=summary["rule"], verify=verify,
                  assignment=assign,
                  b_pool_files=dict(dir=str(out.relative_to(HERE)), pool_json_sha256=bcp.sha_file(out / "pool.json"),
                                    pool_inputs_sha256=bcp.sha_file(out / "pool_inputs.npz"),
                                    pool_grays_sha256=bcp.sha_file(out / "pool_grays.npz")),
                  hash_bindings=dict(script_sha256=bcp.sha_file(Path(__file__)), synth_panel_sha256=bcp.sha_file(HERE / "synth_panel.py"),
                                     certify_glyph_masks_sha256=bcp.sha_file(HERE / "certify_glyph_masks.py"),
                                     build_certified_pool_sha256=bcp.sha_file(HERE / "build_certified_pool.py"),
                                     candidate_paths_smoke_sha256=bcp.sha_file(HERE / "candidate_paths_smoke.py"),
                                     train_band_sha256=bcp.sha_file(HERE / "train_band.py")),
                  seconds=round(time.perf_counter() - t0, 1))
    (out / "assignment.json").write_text(json.dumps(frozen, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(dict(counts=summary["counts"], a_identity=f"{a_identity['hash_equal']}/{a_identity['n']}",
                          unshifted_1to1=f"{uns_ok}/{len(uns)}", shifted=dict(
                              right_margin_a=verify["shifted_rows"]["right_margin_a"], right_margin_b=verify["shifted_rows"]["right_margin_b"],
                              interior=dict(verify["shifted_rows"]["interior_max_abs_diff"]), certifier_equal_all=verify["shifted_rows"]["certifier_equal_all"],
                              crop_sha_equal_certifier_all=verify["shifted_rows"]["crop_sha_equal_certifier_all"],
                              input416=verify["shifted_rows"]["input416"], val_or_nontrain=val_shifted, split_moved=split_moved),
                          seconds=frozen["seconds"], assignment_sha256=bcp.sha_file(out / "assignment.json"),
                          b_pool_files=frozen["b_pool_files"]), ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
