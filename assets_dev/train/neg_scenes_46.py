"""46차 — 혈당값 없는 합성 장면 음성(장면 단위) 생성·QA (2026-11-26, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 10:35 RESUMED(원문):
"46차는 검출기가 혈당이 없는 장면에서 낮은 점수를 내도록 합성 장면 단위 음성 신호 한 축을 넣는다. … 날짜·시간이 보이되 혈당값이 없는
합성 LCD가 새 음성이다. 기존 synth_panel과 같은 기기·렌즈·광학 조리법을 재사용하고, 혈당 숫자 그리는 경로에서만 획을 생략한다. 숫자
자리·레이아웃·난수 소비를 유지하고 날짜/시간의 실제 렌더 잔존, 혈당 획 0, 픽셀 패치 복제 0을 확인한다. 혈당 자체가 없는 장면으로 라벨링하며
고장·잘린 양성이나 실촬은 넣지 않는다. 훈련·보호셋 seed를 공유하지 않는 새 합성 seed로 최대 384장 생성. 기존 합성 음성 288과 보호 양성 280은
평가 전용. QA 전체 통과 및 대표 정상/실패 8판 이하 생성 후 같은 작업 안에서 계속한다."

조리: 풀과 같은 device 조리(STROKE_IDS·PROCEDURAL_BG·DISTRACT_LAYER, DISTRACT_FAMILY=Random(f"{seed}:family")) 로
같은 seed 를 두 번 — 양성 쌍(skip_digits=False)과 음성(skip_digits=True: 글리프 렌더를 그리기 전에 건너뜀, 드로우 함수는 rng 를
소비하지 않는다). 생성기 코드 변경 0.

QA(장면마다, 전부 통과해야 음성으로 씀):
  C1 혈당 획 0            — 획 레지스트리 빈칸·획 평면 픽셀 0
  C2 자리·레이아웃 유지    — 양성 쌍과 워프 전 배치(rects)·글자 높이·밴드 쿼드·라벨·프로파일·극성·캔버스 크기가 같음
  C3 숫자 경로만 다름 — 유리(glass_quad)+16px 밖에서 양성 쌍과 픽셀 차이 0. 유리 쪽의 차이는 숫자·빈 슬롯 잔상·숫자와 묶인 광학
                           효과(그림자·내용을 비추는 반사 줄)로 밴드 쿼드 밖·유리 밖 몇 px 까지 뻗는다 — 최대 거리를 기록한다
  C4 패치 복제 0(채움·이음새 없음) — 숫자 자리(밴드 쿼드 안쪽 2px)의 음성 배경 중앙값이 양성 쌍의 비숫자 픽셀 중앙값과 6 밝기 이내
  C5 날짜/시간 실제 잔존   — 이름에 time·date 를 품은 보조 줄(time·wide:time·timedate·date·wide:date) 중 하나 이상이 워프 뒤 프레임 안에
                           99.9% 남고 그 안에 잉크(배경과 12 밝기 이상 차이)가 1% 이상
  C6 판 유일              — 회색 패널 SHA 가 다른 음성과 같지 않음
seed 는 새 정수 블록(SEED_BASE~) — 풀(train+val) seed 와 겹치면 관문 실패. 후보를 CAP 장까지 보며 통과 장면 N장을 모은다.

산출: <out>/neg46.npz(frames_u8)·neg46_grays.npz·neg46.json·panels/ (정상·실패 대표 판, 8장 이하)
사용(assets_dev/train, melotts python -B -u): neg_scenes_46.py --pool _diag/scale_pool_20261123 --out <새 폴더> [--n 384] [--cap 768] [--workers 6]
"""
import argparse
from collections import Counter
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

import synth_panel as synth
import verify_path_contract_32 as vpc
from candidate_paths_smoke import IN_SIZE, frame_tensor
from train_band import letterbox

HERE = Path(__file__).resolve().parent
SEED_BASE = 46000001
INK_D, INK_FRAC = 12.0, 0.01
GLASS_MARGIN, MEDIAN_TOL = 16, 6.0      # C3 유리 밖 여유(px)·C4 배경 중앙값 허용치 — 스모크 48장 실측(유리 밖 최대 13.0px·중앙값 차 최대 4.0),
                                        # C4 허용 6 은 옛 패치 지문(지운 영역 경계 단차 > 12)의 절반
AUX = ("time", "date")            # 이름에 이 문자열을 품은 보조 줄 전부 — time·wide:time·timedate·date·wide:date
SEAM_D, SEAM_Q = 12.0, 98.0       # 패치 복제 지문 임계(구판 _erase_digits 실측: 지운 영역 std 0.00·경계 단차 > 12)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def render(seed, skip):
    """풀 조리(device) — skip_digits 만 다르다."""
    old = (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY)
    try:
        synth.STROKE_IDS = True
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        return synth.render_panel(synth.sample_value(rng), rng, scene="device", skip_digits=skip)
    finally:
        (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY) = old


def corners(box):
    return np.float32([[[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]])


def cam(o):
    """유리 사각형(워프 전) → glass_quad(워프 후) 카메라 행렬 — 17차 자(measure_synth_aux_rows.measure)와 같은 식."""
    gl = o["glass_rect_panel"]
    return cv2.getPerspectiveTransform(corners(gl)[0], np.asarray(o["glass_quad"], np.float32).reshape(4, 2))


def poly_mask(shape, poly):
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(poly).astype(np.int32), 255)
    return m


def job(arg):
    seed = arg
    cv2.setNumThreads(1)
    try:
        pos, neg = render(seed, False), render(seed, True)
    except Exception as e:
        return dict(seed=seed, error=f"{type(e).__name__}: {e}")
    H, W = neg["panel"].shape
    rec = dict(seed=seed, label=neg["label"], profile=neg["profile"], inverted=bool(neg["inverted"]), W=int(W), H=int(H), fails=[])
    # C1 혈당 획 0
    c1 = bool(len(neg["stroke_registry"]) == 0 and int((neg["stroke_plane"] != 0).sum()) == 0 and len(pos["stroke_registry"]) > 0)
    # C2 자리·레이아웃 유지
    q = lambda o: np.asarray(o["quad"], np.float64)
    c2 = bool(neg["rects"] == pos["rects"] and neg["text_heights"] == pos["text_heights"] and np.allclose(q(neg), q(pos), atol=1e-6)
              and neg["label"] == pos["label"] and neg["profile"] == pos["profile"] and neg["inverted"] == pos["inverted"]
              and pos["panel"].shape == neg["panel"].shape)
    # C3 숫자 경로만 다름 — 유리 밖은 양성 쌍과 같다; 유리 안의 차이는 숫자·빈 슬롯 잔상·숫자와 묶인 광학 효과다
    band0 = poly_mask(neg["panel"].shape, q(neg))
    glass = poly_mask(neg["panel"].shape, np.asarray(neg["glass_quad"], np.float32).reshape(4, 2))
    glass = cv2.dilate(glass, np.ones((2 * GLASS_MARGIN + 1,) * 2, np.uint8))
    diff = cv2.absdiff(neg["panel"], pos["panel"]) > 0
    out_px = int((diff & (glass == 0)).sum())
    c3 = bool(out_px == 0)
    dist = cv2.distanceTransform((band0 == 0).astype(np.uint8), cv2.DIST_L2, 5)
    d_in = dist[diff & (glass > 0)]
    band_h = float(q(neg)[:, 1].max() - q(neg)[:, 1].min())
    max_dist = float(d_in.max()) if len(d_in) else 0.0
    # C4 패치 복제 0(채움·이음새 없음): 숫자 자리의 음성 배경 중앙값 ≈ 양성 쌍의 비숫자 픽셀 중앙값
    field = cv2.erode(band0, np.ones((5, 5), np.uint8)) > 0
    nonink = field & ~(cv2.dilate(diff.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    med_neg = float(np.median(neg["panel"][field])) if int(field.sum()) else None
    med_bg = float(np.median(pos["panel"][nonink])) if int(nonink.sum()) else None
    gap = abs(med_neg - med_bg) if (med_neg is not None and med_bg is not None) else None
    c4 = bool(gap is not None and gap <= MEDIAN_TOL)
    # C5 날짜/시간 실제 잔존
    Mk = cam(neg)
    canvas = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    rows = []
    for x0, y0, x1, y1, name in neg["rects"]:
        if not any(a in name for a in AUX):        # time·wide:time·timedate·date·wide:date
            continue
        poly = cv2.perspectiveTransform(corners([x0, y0, x1, y1]), Mk)[0]
        area = max(1e-6, float(cv2.contourArea(poly)))
        inter = float(cv2.intersectConvexConvex(poly, canvas)[0])
        m = poly_mask(neg["panel"].shape, poly) > 0
        vals = neg["panel"][m].astype(np.float64)
        ink = float((np.abs(vals - np.median(vals)) >= INK_D).mean()) if len(vals) else 0.0
        rows.append(dict(name=name, inside=round(inter / area, 4), ink=round(ink, 4), poly=np.round(poly, 1).tolist()))
    vis = [r for r in rows if r["inside"] >= 0.999 and r["ink"] >= INK_FRAC]
    c5 = bool(vis)
    rec.update(C1_glucose_strokes_zero=c1, C2_layout_equal=c2, C3_pixels_equal_outside_band=c3, C3_diff_px_outside_band=out_px,
               C4_band_background=c4, C4_median_gap=gap, C4_median_neg=med_neg, C4_median_positive_bg=med_bg,
               C3_diff_px_outside_glass=out_px, C3_max_dist_from_band_px=round(max_dist, 1),
               C3_max_dist_outside_glass_px=round(float(cv2.distanceTransform((poly_mask(neg["panel"].shape, np.asarray(neg["glass_quad"], np.float32).reshape(4, 2)) == 0).astype(np.uint8), cv2.DIST_L2, 5)[diff].max()), 1),
               C3_max_dist_over_band_h=round(max_dist / band_h, 3) if band_h else None, C3_diff_frac_of_glass=round(float((diff & (glass > 0)).sum() / max(1, int((glass > 0).sum()))), 4),
               C5_time_date_visible=c5, aux_rows=rows, n_aux_rows=len(rows), pos_strokes=len(pos["stroke_registry"]))
    for k in ("C1_glucose_strokes_zero", "C2_layout_equal", "C3_pixels_equal_outside_band", "C4_band_background", "C5_time_date_visible"):   # C3 키 이름은 유지(뜻은 유리 밖 동일)
        if not rec[k]:
            rec["fails"].append(k)
    rec["passed"] = not rec["fails"]
    rec["gray_sha256"] = sha(neg["panel"])
    return dict(rec=rec, gray=neg["panel"] if rec["passed"] else None)


def strip(text, w, color=(235, 235, 235)):
    s = np.full((20, int(w), 3), 40, np.uint8)
    cv2.putText(s, text, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    return s


def tile(gray, rec, W=600, HT=400):
    """한 장 = 부제목 두 줄 + 원본 회색 패널을 600×400 상자에 맞춰 넣은 것 + 노랑 날짜/시간 줄 폴리곤(원본 좌표 → 타일 좌표)."""
    im = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    s = min(W / im.shape[1], HT / im.shape[0])
    im = cv2.resize(im, (max(1, int(round(im.shape[1] * s))), max(1, int(round(im.shape[0] * s)))), interpolation=cv2.INTER_AREA)
    box = np.full((HT, W, 3), 40, np.uint8)
    box[:im.shape[0], :im.shape[1]] = im
    tq = lambda p: (int(round(p[0] * s)), int(round(p[1] * s)))
    for r in rec.get("aux_rows", []):
        cv2.polylines(box, [np.array([tq(p) for p in r["poly"]], np.int32)], True, (0, 220, 255), 1)
    a = f"seed {rec['seed']} {rec['profile']} value {rec['label']} | {'PASS' if rec['passed'] else 'FAIL ' + ','.join(k.split('_')[0] for k in rec['fails'])}"
    b = " · ".join(f"{r['name']} inside {r['inside']} ink {r['ink']}" for r in rec.get("aux_rows", [])) or "no time/date row"
    head = np.vstack([strip(a, W), strip(b, W, (200, 200, 200))])
    return np.vstack([head, box])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--panels", type=int, default=8)
    args = ap.parse_args()
    import multiprocessing as mp
    t0 = time.perf_counter()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pool = json.loads((args.pool.resolve() / "pool.json").read_text(encoding="utf-8"))
    seeds = {int(r["seed"]) for r in pool["rows"]}
    cand = list(range(SEED_BASE, SEED_BASE + args.cap))
    overlap = sorted(set(cand) & seeds)
    res, passing, errs = {}, {}, []
    with mp.Pool(args.workers) as p:
        for k, r in enumerate(p.imap_unordered(job, cand, chunksize=4), 1):
            if "error" in r:
                errs.append(dict(seed=r["seed"], error=r["error"]))
                continue
            res[r["rec"]["seed"]] = r["rec"]
            if r["rec"]["passed"]:
                passing[r["rec"]["seed"]] = r["gray"]
            if k % 96 == 0 or k == len(cand):
                print(f"neg {k}/{len(cand)} pass {len(passing)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    used = sorted(passing)[:args.n]                       # 시드 순 — 도착 순서와 무관하게 결정적
    keep = {s_: passing[s_] for s_ in used}
    fails = Counter(f for s, r in res.items() if not r["passed"] for f in r["fails"])
    # C6 판 유일
    hs = Counter(sha(keep[s]) for s in used)
    dup = [s for s in used if hs[sha(keep[s])] > 1]
    ok = bool(used and not dup and not overlap)
    rows = []
    for i, s in enumerate(used):
        r = res[s]
        x, rr, dx, dy = frame_tensor(keep[s])
        lb, r2, dx2, dy2 = letterbox(keep[s], IN_SIZE)
        assert (rr, dx, dy) == (r2, dx2, dy2) and np.array_equal(np.clip(np.round(x.numpy()[0] * 255), 0, 255).astype(np.uint8), lb)
        rows.append(dict(i=i, seed=s, value=r["label"], profile=r["profile"], inverted=r["inverted"], W=r["W"], H=r["H"],
                         letterbox=dict(r=float(rr), dx=int(dx), dy=int(dy)), gray_sha256=r["gray_sha256"], frame_u8_sha256=sha(lb),
                         aux_rows=[{k: v for k, v in a.items() if k != "poly"} for a in r["aux_rows"]]))
    if used:
        np.savez_compressed(out / "neg46.npz", frames_u8=np.stack([letterbox(keep[s], IN_SIZE)[0] for s in used]))
        np.savez_compressed(out / "neg46_grays.npz", **{f"g{i:04d}": keep[s] for i, s in enumerate(used)})
    # 판 — 정상·실패 대표(시드 순, 장당 6 타일), 8장 이하
    pd_ = out / "panels"
    pd_.mkdir()
    pub = []
    failed_ids = [s for s in cand if s in res and not res[s]["passed"]]
    passed_sample = sorted([s for s in cand if s in res and res[s]["passed"]], key=lambda s: hashlib.sha256(f"46p:{s}".encode()).hexdigest())
    order = [("pass", passed_sample, 2 if failed_ids else args.panels), ("fail", failed_ids, args.panels)]   # 통과 2장(해시 순 표본) + 실패 나머지
    n_png = 0
    for tag, ids, cap in order:
        for k in range(0, min(len(ids), cap * 6), 6):
            if n_png >= args.panels:
                break
            grp = ids[k:k + 6]
            tiles = [tile(keep[s] if s in keep else render(s, True)["panel"], res[s]) for s in grp]   # 저장본이 없으면 다시 그린다
            img = np.vstack(sum([[t, np.full((8, t.shape[1], 3), 40, np.uint8)] for t in tiles[:-1]], []) + [tiles[-1]])
            png = pd_ / f"{tag}_{n_png + 1:02d}.png"
            cv2.imwrite(str(png), img)
            pub.append(dict(png=png.name, kind=tag, seeds=grp, sha256=sha_file(png)))
            n_png += 1
        if n_png >= args.panels:
            break
    comp = dict(candidates=len(cand), rendered=len(res), errors=len(errs), used=len(used),
                by_profile=dict(Counter(res[s]["profile"] for s in used)), inverted=dict(Counter(res[s]["inverted"] for s in used)),
                aux_rows_per_scene=dict(Counter(res[s]["n_aux_rows"] for s in used)),
                visible_rows=dict(Counter(a["name"] for s in used for a in res[s]["aux_rows"] if a["inside"] >= 0.999 and a["ink"] >= INK_FRAC)),
                canvas=dict(Counter(f"{res[s]['W']}x{res[s]['H']}" for s in used)))
    doc = dict(scope="46차 — 혈당값 없는 합성 장면 음성 생성·QA(무학습, 생성기 코드 변경 0 — skip_digits)", seed_base=SEED_BASE, seed_cap=args.cap,
               thresholds=dict(ink_d=INK_D, ink_frac=INK_FRAC, glass_margin=GLASS_MARGIN, median_tol=MEDIAN_TOL), composition=comp,
               checks=dict(C1_glucose_strokes_zero=sum(res[s]["C1_glucose_strokes_zero"] for s in res), C2_layout_equal=sum(res[s]["C2_layout_equal"] for s in res),
                           C3_pixels_equal_outside_band=sum(res[s]["C3_pixels_equal_outside_band"] for s in res), C4_band_background=sum(res[s]["C4_band_background"] for s in res),
                           C5_time_date_visible=sum(res[s]["C5_time_date_visible"] for s in res), C6_unique=len(dup) == 0, seeds_disjoint_from_pool=not overlap),
               fail_scenes=dict(fails), failed=[dict(seed=s, fails=res[s]["fails"], n_aux_rows=res[s]["n_aux_rows"], profile=res[s]["profile"], aux=[(a["name"], a["inside"], a["ink"]) for a in res[s]["aux_rows"]]) for s in sorted(res) if not res[s]["passed"]][:1024],
               render_errors=errs[:20], passed=ok, n=ok and len(used) == args.n, rows=rows, panels=pub,
               c4_median_gap=dict(max=max(res[s]["C4_median_gap"] for s in res if res[s]["C4_median_gap"] is not None), used_max=max(res[s]["C4_median_gap"] for s in used)),
               c3_spill_outside_glass_px=dict(max=max(res[s]["C3_max_dist_outside_glass_px"] for s in res), n_over_0=sum(1 for s in res if res[s]["C3_max_dist_outside_glass_px"] > 0)),
               c3_max_dist_over_band_h=dict(Counter(round(res[s]["C3_max_dist_over_band_h"], 1) for s in res)),
               c3_max_dist_px=dict(max=max(res[s]["C3_max_dist_from_band_px"] for s in res), median=round(float(np.median([res[s]["C3_max_dist_from_band_px"] for s in res])), 1)),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), synth_panel_sha256=sha_file(HERE / "synth_panel.py"), pool_json_sha256=sha_file(args.pool / "pool.json"),
                                  neg46_npz=sha_file(out / "neg46.npz") if used else None, neg46_grays_npz=sha_file(out / "neg46_grays.npz") if used else None),
               seconds=round(time.perf_counter() - t0, 1))
    (out / "neg46.json").write_text(json.dumps(vpc.jsonable(doc), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(passed=ok, n=len(used), comp=comp, checks=doc["checks"], fails=dict(fails), errors=len(errs), panels=len(pub), seconds=doc["seconds"],
                          sha256=sha_file(out / "neg46.json")[:16]), ensure_ascii=False), flush=True)
    if not ok:
        raise SystemExit("음성 QA 미통과 — neg46.json 참조")


if __name__ == "__main__":
    main()
