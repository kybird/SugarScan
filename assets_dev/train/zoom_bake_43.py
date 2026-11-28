"""43차 — 합성 촬영 배율(줌) 상향 B 팔 풀 굽기 (2026-11-26).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 00:02 지시(원문):
"B는 같은 목록과 줌 난수 u, zoom_range만 0.70~1.0을 적용. … B에서 포즈 또는 기기 내용 변동, 좌표 불일치, B에만 새 혈당 획 절단이
발생한 행은 A의 평판 그대로 쓴다. 무효 비율과 ID·이유 및 줌이 실제 줄어든 유효 샷도 기록한다. 효과 크기를 본 뒤 샷을 골라 넣거나
다른 배율/혼합 팔을 시도하지 않는다."
Codex 2026-11-26 00:22: "B 생성에는 현 synth_panel.py 파일 SHA를 바인딩하고, B 렌더에서 줌 외 변경 또는 실패 시 A 행을 쓰는 계약은 유지한다."

하는 일:
1. 훈련 1,585 행마다 같은 seed 로 A(zoom_range 현행)·B(0.70~1.0) 두 팔을 렌더한다(42차 자 zoom_up_pilot_42.arm — 풀 조리 + 렌더 옵션,
   측정은 17차·18차 자). val 280 행은 다시 그리지 않고 원본 그대로 둔다.
2. A 평판 재현 관문 — 훅으로 구운 A 가 원본 풀 행과 해시 5종·GT 상자·letterbox·캔버스 크기·라벨·메타데이터(profile·family·
   inverted·bezel·zoom·c_deg·seg_axis·label_kinds·n_strokes)와 같아야 한다. 한 행이라도 어긋나면 B 팔을 쓰지 않고 멈춘다.
3. 행 규칙(사전 등록 2026-11-26 00:07 note, 실행 전에 정함) — 아래를 전부 지키면 B 프레임, 어긋나면 원본(A) 행 그대로. 이유·ID 를 남긴다.
   고정 조건 동치(값·프로파일·극성·라벨·워프 전 배치·획 레지스트리)·같은 u·두 팔 자 오류 없음(17차 자의 카메라 행렬 재구성 단언 =
   밴드 쿼드↔digit_box 0.6px 이 이 안이다)·포즈 상태 동일·캔버스 크기·letterbox 동일·A 절단 없음·B 절단 없음(숫자 줄 프레임 안 비율 1.0·
   획 ID 누락 0)·GT 크롭 비어 있지 않음. A 절단이 원본에 이미 있는 행은 B 를 적용하지 않는다(B 가 고치거나 악화시키는 일 없게 — 실행 전 결정).
   효과 크기로 행을 고르지 않는다.
4. B 팔 풀 쓰기 — 바뀐 행만 프레임·크롭·썸네일·회색 패널·획 좌표·행 필드(gt_box_orig·gt_box_letterbox·letterbox·gray_hw·stroke_px·
   zoom·해시 5종)를 바꾸고 나머지는 원본 배열 그대로.
5. 디스크에서 다시 읽어 원본 대조(안 바뀐 행·val 행 동치, 바뀐 행 해시·상자 재계산).

산출: <out>/B/ (pool.json·pool_inputs.npz·pool_grays.npz — cs.Pool 이 그대로 읽는다), <out>/bake43.json.
사용(assets_dev/train, melotts python -B -u): zoom_bake_43.py --pool _diag/scale_pool_20261123 --out <새 폴더> [--workers 6] [--limit N]
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

import compare_scale_2k as cs
import zoom_up_pilot_42 as z42
from candidate_paths_smoke import IN_SIZE, crop_loader_path, frame_tensor
from train_band import letterbox

HERE = Path(__file__).resolve().parent
RANGE_A, RANGE_B = z42.RANGE_A, z42.RANGE_B
THUMB = 32
KEYS = ("gray_sha256", "frame_u8_sha256", "frame_tensor_sha256", "crop_tensor_sha256", "stroke_coords_sha256")
META = ("profile", "family", "inverted", "bezel", "zoom", "c_deg", "seg_axis", "label_kinds", "n_strokes")
IDENT = ("i", "seed", "value", "digit_n", "min_sep", "frozen", "protected127", "profile", "family", "inverted", "bezel", "c_deg", "seg_axis",
         "label_kinds", "split", "near_group", "value_seen_in_train")
MSUB = ("digit_lb_w", "digit_lb_h", "digit_row_inside", "lcd_lb_w", "lcd_lb_h", "digit_lb_cx", "digit_lb_cy")
RSUB = ("stroke_px", "digit_h", "stroke_ratio", "contrast", "flags")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quad_box(quad):
    q = np.asarray(quad, np.float32)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def pack(o):
    """build_certified_pool.bake 와 같은 식 — 회색 패널·416 letterbox u8·GT 크롭·획 좌표·썸네일."""
    gray = np.ascontiguousarray(o["panel"])
    ids = [sid for entry in o["stroke_registry"] for sid in entry["ids"]]
    ys, xs = np.nonzero(np.isin(o["stroke_plane"], ids))
    x, r, dx, dy = frame_tensor(gray)
    lb = letterbox(gray, IN_SIZE)[0]
    if not np.array_equal(np.clip(np.round(x.numpy()[0] * 255), 0, 255).astype(np.uint8), lb):
        raise ValueError("frame tensor does not round-trip to letterbox u8")
    box = quad_box(o["quad"])
    return dict(gray=gray, lb=np.ascontiguousarray(lb), crop=crop_loader_path(gray, box), ys=ys.astype(np.int32), xs=xs.astype(np.int32),
                r=float(r), dx=int(dx), dy=int(dy), box=box, label=o["label"], n_strokes=len(ids),
                thumb=cv2.resize(lb, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32),
                meta=dict(profile=o["profile"], family=o["distractor_family"], inverted=bool(o["inverted"]), bezel=o.get("bezel"),
                          zoom=(o.get("camera_diagnostic") or {}).get("requested_zoom"), c_deg=o.get("c_deg"),
                          seg_axis=o.get("seg_axis") or "", label_kinds=sorted({e["ch"] for e in o["stroke_registry"]})))


def hashes(b):
    x = torch.from_numpy(np.ascontiguousarray(b["lb"])).float().div(255)
    return dict(gray_sha256=sha_bytes(b["gray"].tobytes()), frame_u8_sha256=sha_bytes(b["lb"].tobytes()),
                frame_tensor_sha256=cs.tensor_sha(x.numpy()), crop_tensor_sha256=cs.tensor_sha(b["crop"]),
                stroke_coords_sha256=sha_bytes(b["ys"].tobytes() + b["xs"].tobytes()))


def lb_box(box, r, dx, dy):
    return [box[0] * r + dx, box[1] * r + dy, box[2] * r + dx, box[3] * r + dy]


def sub(x):
    m = x["measure"] or {}
    rz = x["ruler"]
    return dict(requested_zoom=x["requested_zoom"], s_eff=x["s_eff"], pose_kept=x["pose_kept"], tilt_deg=x["tilt_deg"],
                missing_stroke_ids=x["missing_stroke_ids"], stroke_ids=x["stroke_ids"], measure_error=x["measure_error"],
                measure={k: m.get(k) for k in MSUB}, ruler={k: rz.get(k) for k in RSUB})


def trunc(x):
    return bool((x["measure"] is not None and x["measure"]["digit_row_inside"] < 1.0) or x["missing_stroke_ids"] > 0)


def job(arg):
    i, seed, row = arg
    cv2.setNumThreads(1)
    rec = dict(i=i, seed=seed, profile=row["profile"], value=row["value"], digit_n=int(row["digit_n"]), used=False, reason=None, category=None, px=None)
    try:
        A, oa, _la = z42.arm(seed, RANGE_A)
        pa = pack(oa)
    except Exception as e:                                        # 원본 행은 있으므로 A 가 못 그려지면 관문 실패로
        rec.update(reason="A_render_error", a_bad=[f"A_render_error:{type(e).__name__}: {e}"])
        return rec
    ha = hashes(pa)
    a_bad = [k for k in KEYS if ha[k] != row[k]]
    if pa["box"] != row["gt_box_orig"]:
        a_bad.append("gt_box_orig")
    if [pa["r"], pa["dx"], pa["dy"]] != [row["letterbox"]["r"], row["letterbox"]["dx"], row["letterbox"]["dy"]]:
        a_bad.append("letterbox")
    if list(pa["gray"].shape) != list(row["gray_hw"]):
        a_bad.append("gray_hw")
    if pa["label"] != row["value"]:
        a_bad.append("label")
    a_bad += [f"meta:{k}" for k in META if (pa["meta"][k] if k in pa["meta"] else pa[k]) != row[k]]
    rec.update(a_bad=a_bad, A=sub(A))
    try:
        B, ob, _lb = z42.arm(seed, RANGE_B)
        pb = pack(ob)
    except Exception as e:                                        # B 렌더 실패 → A 행 그대로
        rec.update(reason="B_render_error", error=f"{type(e).__name__}: {e}")
        return rec
    hb = hashes(pb)
    cat, cls = z42.classify(A, B)
    wide = bool(A["W"] > 1.5 * A["H"])
    rec.update(a_bad=a_bad, category=cat, cls=cls, wide=wide, A=sub(A), B=sub(B), hashes=dict(A=ha, B=hb),
               box=dict(A=pa["box"], B=pb["box"]), letterbox=dict(A=[pa["r"], pa["dx"], pa["dy"]], B=[pb["r"], pb["dx"], pb["dy"]]))
    reason = None
    if a_bad:
        reason = "A_repro_mismatch"
    elif not cls["fixed_equal"]:
        reason = "fixed_mismatch"
    elif not cls["same_u"]:
        reason = "u_mismatch"
    elif A["measure_error"] or B["measure_error"]:
        reason = "measure_error"
    elif A["pose_kept"] != B["pose_kept"]:
        reason = "pose_change"
    elif list(pb["gray"].shape) != list(pa["gray"].shape) or rec["letterbox"]["B"] != rec["letterbox"]["A"]:
        reason = "geometry"
    elif trunc(A):
        reason = "A_truncated"
    elif trunc(B):
        reason = "B_truncated_new"
    elif pb["crop"] is None:
        reason = "empty_crop"
    rec.update(reason=reason, used=reason is None)
    if reason is None:
        rec["px"] = dict(gray=pb["gray"], lb=pb["lb"], crop=pb["crop"], thumb=pb["thumb"], ys=pb["ys"], xs=pb["xs"], r=pb["r"], dx=pb["dx"],
                         dy=pb["dy"], box=pb["box"], zoom=pb["meta"]["zoom"])
    return rec


def q(vals):
    return z42.q(vals)


def sizes(recs, arm):
    if not recs:
        return dict(n=0)
    g = lambda f: [f(r[arm]) for r in recs]
    mv = lambda k: [r[arm]["measure"][k] for r in recs if r[arm]["measure"][k] is not None]
    sp = [r[arm]["ruler"]["stroke_px"] for r in recs if r[arm]["ruler"]["stroke_px"] is not None]
    dh = [r[arm]["ruler"]["digit_h"] for r in recs if r[arm]["ruler"]["digit_h"]]
    return dict(n=len(recs), requested_zoom=q(g(lambda x: x["requested_zoom"])), s_eff=q(g(lambda x: x["s_eff"])),
                band_lb_w=q(mv("digit_lb_w")), band_lb_h=q(mv("digit_lb_h")), lcd_lb_w=q(mv("lcd_lb_w")), lcd_lb_h=q(mv("lcd_lb_h")),
                stroke_px=q(sp), digit_h_416=q(dh),
                stroke_le4=sum(1 for v in sp if v <= 4), digit_row_inside_lt1=sum(1 for r in recs if r[arm]["measure"]["digit_row_inside"] is not None and r[arm]["measure"]["digit_row_inside"] < 1.0),
                pose_kept=sum(1 for r in recs if r[arm]["pose_kept"]), by_profile=dict(Counter(r["profile"] for r in recs)),
                by_digit_n=dict(Counter(r["digit_n"] for r in recs)), wide=dict(Counter(r["wide"] for r in recs)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 훈련 행을 일정 간격으로 N 장만")
    args = ap.parse_args()
    import multiprocessing as mp
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    pool_dir = args.pool.resolve()
    meta = json.loads((pool_dir / "pool.json").read_text(encoding="utf-8"))
    rows = meta["rows"]
    n = len(rows)
    train = [int(r["i"]) for r in rows if r["split"] == "train"]
    val = [int(r["i"]) for r in rows if r["split"] != "train"]
    # 표본 구성 — 결과 앞에서 먼저
    comp = dict(n_rows=n, n_train=len(train), n_val=len(val), train_by_profile=dict(Counter(rows[i]["profile"] for i in train)),
                train_by_digit_n=dict(Counter(rows[i]["digit_n"] for i in train)), train_frozen=sum(bool(rows[i]["frozen"]) for i in train),
                train_by_family=dict(Counter(rows[i]["family"] for i in train)))
    print("composition " + json.dumps(comp, ensure_ascii=False), flush=True)
    sel = train[::max(1, len(train) // args.limit)][:args.limit] if args.limit else train
    jobs = [(i, rows[i]["seed"], rows[i]) for i in sel]
    res = {}
    with mp.Pool(args.workers) as p:
        for k, r in enumerate(p.imap_unordered(job, jobs, chunksize=4), 1):
            res[r["i"]] = r
            if k % 200 == 0 or k == len(jobs):
                print(f"bake {k}/{len(jobs)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    # 집계 중 오류가 나도 렌더 결과(판결·측정·해시)가 남도록 먼저 쓴다 — 픽셀 없음
    (out / "records_raw.json").write_text(json.dumps({str(r["i"]): {k: v for k, v in r.items() if k != "px"} for r in res.values()},
                                                      ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    # ① A 평판 재현 관문 — 훅으로 구운 A 가 원본 풀 행과 같은가
    a_bad = {i: res[i]["a_bad"] for i in sel if res[i].get("a_bad")}
    print(f"A repro gate {len(sel) - len(a_bad)}/{len(sel)}", flush=True)
    # ② 행 규칙 집계
    reasons = Counter(res[i]["reason"] for i in sel)
    used = sorted(i for i in sel if res[i]["used"])
    used_set = set(used)
    cats = Counter(res[i]["category"] for i in sel if res[i]["category"])
    used_recs = [res[i] for i in used]
    inc = [i for i in used if res[i]["category"] == "valid:increased"]
    ratio_lt1 = [i for i in used if res[i]["cls"]["s_eff_ratio"] is not None and res[i]["cls"]["s_eff_ratio"] < 1.0]
    share = lambda idx: dict(n=len(idx), by_profile=dict(Counter(res[i]["profile"] for i in idx)), by_digit_n=dict(Counter(res[i]["digit_n"] for i in idx)),
                             wide=dict(Counter(res[i].get("wide") for i in idx)), frozen=dict(Counter(bool(rows[i]["frozen"]) for i in idx)))
    reason_rows = {r: [dict(i=i, seed=res[i]["seed"], profile=res[i]["profile"], value=res[i]["value"], digit_n=res[i]["digit_n"], category=res[i].get("category"),
                           error=res[i].get("error"), measure_error_A=(res[i].get("A") or {}).get("measure_error"), measure_error_B=(res[i].get("B") or {}).get("measure_error"))
                      for i in sel if res[i]["reason"] == r] for r in sorted(r for r in reasons if r)}
    print("decisions " + json.dumps(dict(reasons={k: v for k, v in reasons.items() if k}, used=len(used), categories=dict(cats)), ensure_ascii=False), flush=True)
    hb = dict(pool_json_sha256=sha_file(pool_dir / "pool.json"), pool_inputs_sha256=sha_file(pool_dir / "pool_inputs.npz"), pool_grays_sha256=sha_file(pool_dir / "pool_grays.npz"),
              scripts={k: sha_file(HERE / k) for k in ("zoom_bake_43.py", "zoom_up_pilot_42.py", "synth_panel.py", "measure_synth_aux_rows.py", "measure_digit_appearance.py",
                                                       "candidate_paths_smoke.py", "train_band.py", "certify_glyph_masks.py", "compare_scale_2k.py")})
    base = dict(scope="43차 — 합성 촬영 배율(줌) 상향 B 팔 풀 굽기(A = 원본 풀, B = 같은 목록·같은 u 에 zoom_range 0.70~1.0; val 280 행은 원본 그대로)",
                range_A=list(RANGE_A), range_B=list(RANGE_B), smoke=bool(args.limit), composition=comp, selected=len(sel),
                a_repro_gate=dict(ok=len(sel) - len(a_bad), n=len(sel), bad=a_bad, keys=list(KEYS) + ["gt_box_orig", "letterbox", "gray_hw", "label"] + [f"meta:{k}" for k in META]))
    if a_bad:
        doc = dict(base, passed=False, stop="A 평판 재현 관문 미통과 — B 팔을 쓰지 않았다", decisions=dict(reasons={k: v for k, v in reasons.items() if k}, categories=dict(cats)),
                   hash_bindings=hb, seconds=round(time.perf_counter() - t0, 1))
        (out / "bake43.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(json.dumps(dict(passed=False, a_bad=len(a_bad), first=list(a_bad.items())[:5], sha256=sha_file(out / "bake43.json")), ensure_ascii=False), flush=True)
        raise SystemExit("A 평판 재현 관문 미통과 — bake43.json 참조")

    # ③ B 팔 풀 쓰기 — 바뀐 행만 바꾸고 나머지는 원본 배열 그대로
    zi = np.load(pool_dir / "pool_inputs.npz")
    zg = np.load(pool_dir / "pool_grays.npz")
    frames, crops, thumbs = zi["frames_u8"], zi["crops"], zi["thumbs"]
    ys0, xs0, offs0 = zi["stroke_ys"], zi["stroke_xs"], zi["stroke_offsets"]
    f, c, t = frames.copy(), crops.copy(), thumbs.copy()
    grays = {f"g{i:04d}": zg[f"g{i:04d}"] for i in range(n)}
    new_rows = [dict(r) for r in rows]
    ys_all, xs_all, offs = [], [], [0]
    for i in range(n):
        if i in used_set:
            b, hh = res[i]["px"], res[i]["hashes"]["B"]
            f[i], c[i], t[i], grays[f"g{i:04d}"] = b["lb"], b["crop"], b["thumb"], b["gray"]
            ys, xs = b["ys"], b["xs"]
            new_rows[i].update(gt_box_orig=b["box"], gt_box_letterbox=lb_box(b["box"], b["r"], b["dx"], b["dy"]),
                               letterbox=dict(r=b["r"], dx=b["dx"], dy=b["dy"]), gray_hw=list(b["gray"].shape), stroke_px=int(len(ys)), zoom=b["zoom"], **hh)
        else:
            a, e = int(offs0[i]), int(offs0[i + 1])
            ys, xs = ys0[a:e], xs0[a:e]
        ys_all.append(ys)
        xs_all.append(xs)
        offs.append(offs[-1] + len(ys))
    d = out / "B"
    d.mkdir()
    np.savez_compressed(d / "pool_inputs.npz", frames_u8=f, crops=c, thumbs=t, stroke_ys=np.concatenate(ys_all), stroke_xs=np.concatenate(xs_all),
                        stroke_offsets=np.asarray(offs, np.int64))
    np.savez_compressed(d / "pool_grays.npz", **grays)
    new_meta = dict(meta)
    new_meta["rows"] = new_rows
    new_meta["summary"] = dict(meta["summary"], arm_b43=dict(
        what="43차 B 팔 — 훈련 행 중 행 규칙을 통과한 행만 같은 seed·같은 줌 난수 u 에 zoom_range 0.70~1.0 으로 다시 구웠다. 나머지 훈련 행과 val 행은 원본 그대로.",
        range_A=list(RANGE_A), range_B=list(RANGE_B), changed=len(used), changed_indices_file="bake43.json"))
    (d / "pool.json").write_text(json.dumps(new_meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"wrote B {round(time.perf_counter() - t0, 1)}s", flush=True)

    # ④ 디스크에서 다시 읽어 원본 대조
    z = np.load(d / "pool_inputs.npz")
    gz = np.load(d / "pool_grays.npz")
    fa, ca, ta, ya, xa, oa = z["frames_u8"], z["crops"], z["thumbs"], z["stroke_ys"], z["stroke_xs"], z["stroke_offsets"]
    g_disk = {k: gz[k] for k in gz.files}
    same_idx = [i for i in range(n) if i not in used_set]
    same_bad = [i for i in same_idx if not (np.array_equal(fa[i], frames[i]) and np.array_equal(ca[i], crops[i]) and np.array_equal(ta[i], thumbs[i])
                                           and np.array_equal(g_disk[f"g{i:04d}"], zg[f"g{i:04d}"])
                                           and np.array_equal(ya[oa[i]:oa[i + 1]], ys0[offs0[i]:offs0[i + 1]]) and np.array_equal(xa[oa[i]:oa[i + 1]], xs0[offs0[i]:offs0[i + 1]]))]
    val_bad = [i for i in val if i in set(same_bad)]
    ch_bad = []
    for i in used:
        x = torch.from_numpy(np.ascontiguousarray(fa[i])).float().div(255)
        a, e = int(oa[i]), int(oa[i + 1])
        hh = dict(gray_sha256=sha_bytes(np.ascontiguousarray(g_disk[f"g{i:04d}"]).tobytes()), frame_u8_sha256=sha_bytes(fa[i].tobytes()),
                  frame_tensor_sha256=cs.tensor_sha(x.numpy()), crop_tensor_sha256=cs.tensor_sha(ca[i]), stroke_coords_sha256=sha_bytes(ya[a:e].tobytes() + xa[a:e].tobytes()))
        rr = new_rows[i]
        if any(hh[k] != res[i]["hashes"]["B"][k] for k in hh) or rr["gt_box_letterbox"] != lb_box(rr["gt_box_orig"], rr["letterbox"]["r"], rr["letterbox"]["dx"], rr["letterbox"]["dy"]) \
                or (e - a) != rr["stroke_px"] or list(g_disk[f"g{i:04d}"].shape) != rr["gray_hw"]:
            ch_bad.append(i)
    rows_bad = [i for i in range(n) if any(new_rows[i][k] != rows[i][k] for k in IDENT)] + [i for i in same_idx if new_rows[i] != rows[i]]
    frames_differ = sum(bool(np.any(fa[i] != frames[i])) for i in used)
    verify = dict(keys_match=(sorted(z.files) == sorted(zi.files) and sorted(gz.files) == sorted(zg.files)), offsets_ok=bool(len(oa) == n + 1 and oa[-1] == len(ya) == len(xa)),
                  unchanged_rows_equal_original=f"{len(same_idx) - len(same_bad)}/{len(same_idx)}", val_rows_equal_original=f"{len(val) - len(val_bad)}/{len(val)}",
                  changed_rows_match_record=f"{len(used) - len(ch_bad)}/{len(used)}", rows_identity_and_unchanged_equal_original=len(rows_bad) == 0,
                  used_all_train=bool(all(rows[i]["split"] == "train" for i in used)), changed_frames_differ_from_original=f"{frames_differ}/{len(used)}",
                  changed_crops_differ_from_original=f"{sum(bool(np.any(ca[i] != crops[i])) for i in used)}/{len(used)}")
    passed = bool(verify["keys_match"] and verify["offsets_ok"] and not same_bad and not ch_bad and not rows_bad and verify["used_all_train"])
    doc = dict(base, passed=passed,
               decisions=dict(reasons={k: v for k, v in reasons.items() if k}, categories=dict(cats), used=len(used), used_ratio=round(len(used) / len(sel), 4),
                                used_categories=dict(Counter(res[i]["category"] for i in used)), used_share=share(used), selected_share=share(sel)),
               reason_rows=reason_rows, smaller_effective_zoom=dict(n=len(ratio_lt1), rows=[dict(i=i, seed=res[i]["seed"], profile=res[i]["profile"], value=res[i]["value"],
                                                                                                     s_eff_A=res[i]["A"]["s_eff"], s_eff_B=res[i]["B"]["s_eff"], ratio=res[i]["cls"]["s_eff_ratio"]) for i in ratio_lt1]),
               sizes=dict(used_A=sizes(used_recs, "A"), used_B=sizes(used_recs, "B"), increased_A=sizes([res[i] for i in inc], "A"), increased_B=sizes([res[i] for i in inc], "B"),
                          all_selected_A=sizes([res[i] for i in sel if "A" in res[i]], "A")),
               eff_ratio_used=q([res[i]["cls"]["s_eff_ratio"] for i in used]), eff_ratio_increased=q([res[i]["cls"]["s_eff_ratio"] for i in inc]),
               verify=verify, changed_indices=used, records={str(i): {k: v for k, v in res[i].items() if k != "px"} for i in sel},
               hash_bindings=dict(hb, B={k: sha_file(d / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")}),
               seconds=round(time.perf_counter() - t0, 1), not_used=["val 280 행(원본 그대로)", "행 규칙에 어긋난 훈련 행(원본 그대로)"])
    (out / "bake43.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(dict(passed=passed, a_repro=f"{len(sel) - len(a_bad)}/{len(sel)}", used=len(used), of=len(sel), reasons={k: v for k, v in reasons.items() if k},
                          used_categories=doc["decisions"]["used_categories"], smaller_effective_zoom=len(ratio_lt1), verify=verify, seconds=doc["seconds"],
                          sha256=sha_file(out / "bake43.json")), ensure_ascii=False), flush=True)
    if not passed:
        raise SystemExit("굽기 검증 미통과 — bake43.json 참조")


if __name__ == "__main__":
    main()
