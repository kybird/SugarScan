"""60차 — LCD 라벨: 같은 합성 장면의 최종 좌표 glass_quad AABB 를 원본→416(letterbox 포함)으로 옮기고 검증한다 (2026-11-27).

Codex 2026-11-27 00:43 RESUMED(원문은 lcd_train_60.py 머리말에): "양성 LCD 목표는 같은 합성 장면의 최종 좌표 glass_quad AABB 를 원본→416
(letterbox 포함)으로 변환한다. … 라벨이 없거나 다른 워프인 장면은 LCD 손실만 마스크하고 기존 혈당 샘플·순서는 보존한다. 픽셀 불일치
장면에 복원 좌표를 주입하지 않는다. B의 화면 분기 검증 가능한 양성 커버리지가 90% 미만이면 실행 전에 차단과 누락 원인만 보고."

하는 일(학습 없음):
- 풀(_diag/scale_pool_20261123)의 각 장면을 인증·풀 굽기와 같은 조리법(cgm.render_cert, SCENE=device)으로 다시 렌더해
  synsth_panel.render_panel 이 돌려주는 glass_quad(최종 좌표)를 받는다.
- 검증 = ① 다시 렌더한 회색의 sha256 이 풀 행의 gray_sha256 과 같을 것(픽셀 동치) ② 같은 렌더의 quad AABB 가 풀 행의
  gt_box_orig 과 같을 것(같은 워프) ③ glass_quad 가 있고 AABB 가 양수 면적일 것. 어긋나는 장면은 '검증 안 됨'으로 두고
  LCD 손실을 마스크한다(복원 좌표를 주입하지 않는다).
- 커버리지 = 검증된 장면 / 장면 (train·val 따로). train 이 90% 미만이면 차단 보고.

사용(assets_dev/train, melotts python -B -u): lcd_labels_60.py --out <새 폴더> [--workers 16] [--limit N]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import certify_glyph_masks as cgm
import compare_scale_2k as cs
from build_certified_pool import quad_box
from candidate_paths_smoke import IN_SIZE

HERE = Path(__file__).resolve().parent
COVERAGE_MIN = 0.90
G_LCD = 26                                              # LCD 격자 = 52 → 2×2 평균 풀링


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _worker_init():
    cv2.setNumThreads(1)


def bake_lcd(seed):
    """한 장면을 다시 렌더해 glass_quad(최종 좌표)와 회색 해시를 돌려준다. 픽셀은 건네지 않는다(해시만)."""
    cv2.setNumThreads(1)
    cgm.SCENE = "device"
    t0 = time.perf_counter()
    o = cgm.render_cert(seed)
    gray = np.ascontiguousarray(o["panel"])
    gq = o.get("glass_quad")
    gq = None if gq is None else np.asarray(gq, np.float64)
    return dict(seed=seed, gray_sha256=sha_bytes(gray.tobytes()), gray_hw=[int(gray.shape[0]), int(gray.shape[1])],
                glass_quad=None if gq is None else [[round(float(v), 6) for v in row] for row in gq],
                glass_box=None if gq is None else [float(gq[:, 0].min()), float(gq[:, 1].min()), float(gq[:, 0].max()), float(gq[:, 1].max())],
                quad_box=[float(v) for v in quad_box(o["quad"])], label=str(o.get("label")), profile=o.get("profile"),
                seconds=round(time.perf_counter() - t0, 3))


def to416(box, lb):
    """원본 좌표 상자 → letterbox(416) 좌표 (train_band.letterbox 의 정방향 v*r+pad)."""
    return [box[0] * lb["r"] + lb["dx"], box[1] * lb["r"] + lb["dy"], box[2] * lb["r"] + lb["dx"], box[3] * lb["r"] + lb["dy"]]


def lcd_cell(box416, G=G_LCD):
    """LCD AABB 중심이 드는 LCD 격자 셀 — candidate_paths_smoke.make_target 과 같은 식. 격자 밖이면 None."""
    cx = (box416[0] + box416[2]) / 2 / IN_SIZE * G
    cy = (box416[1] + box416[3]) / 2 / IN_SIZE * G
    xi, yi = int(cx), int(cy)
    return [xi, yi] if 0 <= xi < G and 0 <= yi < G else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 풀 행 앞 N장만")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    pool = cs.Pool(args.pool.resolve())
    rows = pool.rows[:args.limit] if args.limit else pool.rows
    seeds = [r["seed"] for r in rows]
    bakes = {}
    with mp.Pool(args.workers, initializer=_worker_init) as mpp:
        for k, b in enumerate(mpp.imap_unordered(bake_lcd, seeds, chunksize=8), 1):
            bakes[b["seed"]] = b
            if k % 400 == 0 or k == len(seeds):
                print(f"  rendered {k}/{len(seeds)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    assert set(bakes) == set(seeds)
    recs = []
    for r in rows:
        b = bakes[r["seed"]]
        lb = r["letterbox"]
        same_gray = b["gray_sha256"] == r["gray_sha256"]
        same_quad = bool(np.allclose(np.asarray(b["quad_box"], np.float64), np.asarray(r["gt_box_orig"], np.float64), atol=1e-4))
        g = b["glass_box"]
        box416 = to416(g, lb) if g is not None else None
        w416 = (box416[2] - box416[0]) if box416 else None
        h416 = (box416[3] - box416[1]) if box416 else None
        area_ok = bool(box416 and w416 > 0 and h416 > 0)
        cell = lcd_cell(box416) if area_ok else None
        if not same_gray:
            reason = "pixel_mismatch"
        elif not same_quad:
            reason = "quad_mismatch"
        elif g is None:
            reason = "no_glass_quad"
        elif not area_ok:
            reason = "empty_box"
        elif cell is None:
            reason = "centre_outside_grid"
        else:
            reason = "ok"
        recs.append(dict(i=r["i"], seed=r["seed"], split=r["split"], profile=r["profile"], verified=reason == "ok", reason=reason,
                         gray_hw=b["gray_hw"], letterbox=dict(r=lb["r"], dx=lb["dx"], dy=lb["dy"]),
                         glass_quad=b["glass_quad"], glass_box_orig=g, glass_box_letterbox=None if box416 is None else [round(v, 6) for v in box416],
                         glass_w416=None if w416 is None else round(w416, 6), glass_h416=None if h416 is None else round(h416, 6),
                         glass_frac416=None if not area_ok else round(w416 * h416 / (IN_SIZE * IN_SIZE), 6),
                         lcd_size_norm=None if not area_ok else [round(w416 / IN_SIZE, 6), round(h416 / IN_SIZE, 6)],
                         lcd_cell=cell, label=b["label"], value=r["value"],
                         glass_contains_band=None if not area_ok else bool(g[0] <= r["gt_box_orig"][0] + 1e-6 and g[1] <= r["gt_box_orig"][1] + 1e-6
                                                                         and g[2] >= r["gt_box_orig"][2] - 1e-6 and g[3] >= r["gt_box_orig"][3] - 1e-6)))
    cov = {}
    for sp in ("train", "val"):
        rs = [x for x in recs if x["split"] == sp]
        v = [x for x in rs if x["verified"]]
        cov[sp] = dict(n=len(rs), verified=len(v), coverage=(len(v) / len(rs) if rs else None),
                       reasons=dict(sorted(Counter(x["reason"] for x in rs).items())),
                       unverified_by_profile=dict(sorted(Counter(x["profile"] for x in rs if not x["verified"]).items())),
                       band_inside_glass=sum(1 for x in v if x["glass_contains_band"]),
                       band_not_inside_glass=[x["i"] for x in v if not x["glass_contains_band"]][:40],
                       glass_frac416=dict(min=min(x["glass_frac416"] for x in v) if v else None, median=float(np.median([x["glass_frac416"] for x in v])) if v else None,
                                          max=max(x["glass_frac416"] for x in v) if v else None, below_002=sum(1 for x in v if x["glass_frac416"] < 0.02)),
                       seconds_render_median=float(np.median([bakes[x["seed"]]["seconds"] for x in rs])) if rs else None)
    res = dict(scope="60차 LCD 라벨 — 같은 장면 glass_quad AABB(원본→416)와 검증(저장 회색 sha·혈당 quad 동치)", smoke=bool(args.limit),
               gate=dict(train_coverage_min=COVERAGE_MIN, train_coverage=cov["train"]["coverage"],
                         passed=bool(cov["train"]["coverage"] is not None and cov["train"]["coverage"] >= COVERAGE_MIN) and not args.limit),
               coverage=cov, n=len(recs), G_lcd=G_LCD,
               hash_bindings=dict(script_sha256=sha_bytes(Path(__file__).read_bytes()), pool_json_sha256=sha_bytes((args.pool / "pool.json").read_bytes()),
                                  synth_panel_sha256=sha_bytes((HERE / "synth_panel.py").read_bytes()), certify_glyph_masks_sha256=sha_bytes((HERE / "certify_glyph_masks.py").read_bytes())),
               environment=dict(python=platform.python_version(), workers=args.workers), seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "lcd_labels.json", dict(summary=res, rows=recs))
    print(json.dumps(dict(gate=res["gate"], coverage=cov, seconds=res["seconds"]), ensure_ascii=False), flush=True)
    print("out", out / "lcd_labels.json", sha_bytes((out / "lcd_labels.json").read_bytes())[:16], flush=True)


if __name__ == "__main__":
    main()
