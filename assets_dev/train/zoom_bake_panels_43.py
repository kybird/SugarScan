"""43차 — B 팔 풀 눈검 판: 한 행 = [원본(A) 416 입력 + GT 상자 | B 416 입력 + GT 상자] (2026-11-26, 읽기 전용).

GT 상자는 pool.json 의 gt_box_letterbox(416 letterbox 좌표) 를 그대로 그린다 — 빌더식 box*r + (dx,dy) 로 만들어진 값이
실제 숫자에 맞는지를 본다(역식을 넣으면 위치 학습이 조용히 깨진다 — antipatterns/letterbox-gt-forward-mapping).
표본: 사용 행을 프로파일별 sha256('43p:'+seed) 순서로 돌아가며 뽑는다(결과와 무관). 필요하면 범주별로 따로 뽑는다(--category).

사용(assets_dev/train, melotts python -B -u):
  zoom_bake_panels_43.py --bake <굽기 폴더> --pool _diag/scale_pool_20261123 --n 12 [--category valid:increased] [--smaller] [--tag 이름]
산출: <굽기 폴더>/panels_<tag>/pNN.png + manifest.json(판 SHA·행·상자·해시)
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

IN_SIZE = 416


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strip(text, w, h=16, color=(235, 235, 235)):
    s = np.full((h, int(w), 3), 40, np.uint8)
    cv2.putText(s, text, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)
    return s


def label(arm, r, i, x):
    """세 줄 — 식별 · 줌·밴드 크기 · 획·포즈. 416px 안에 들어가게 짧게."""
    m, z, c = x["measure"], x["ruler"], x
    return np.vstack([
        strip(f"{arm} i{i} s{r['seed']} {r['profile']} value {r['value']} | {r['category'].split(':')[-1]} r{r['cls']['s_eff_ratio']}", IN_SIZE),
        strip(f"zoom req {c['requested_zoom']:.3f} eff {c['s_eff']:.3f} | band lb w/h {m['digit_lb_w']}/{m['digit_lb_h']} inside {m['digit_row_inside']} miss {c['missing_stroke_ids']}", IN_SIZE),
        strip(f"stroke px {z['stroke_px']} digit h {z['digit_h']} | pose {'kept' if c['pose_kept'] else 'FLAT'} tilt {c['tilt_deg']} | u {r['cls']['u']}", IN_SIZE)])


def tile(frame, box, color):
    im = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    cv2.rectangle(im, (x0, y0), (x1, y1), color, 2)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bake", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--category", default="", help="이 범주만(예: valid:increased)")
    ap.add_argument("--smaller", action="store_true", help="실제 배율이 A 보다 작은 사용 행만")
    ap.add_argument("--tag", default="used")
    args = ap.parse_args()
    bake = json.loads((args.bake / "bake43.json").read_text(encoding="utf-8"))
    rows_a = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    rows_b = json.loads((args.bake / "B" / "pool.json").read_text(encoding="utf-8"))["rows"]
    fa = np.load(args.pool / "pool_inputs.npz")["frames_u8"]
    fb = np.load(args.bake / "B" / "pool_inputs.npz")["frames_u8"]
    recs = {int(k): v for k, v in bake["records"].items()}
    used = [int(i) for i in recs if recs[i]["used"]]
    if args.category:
        used = [i for i in used if recs[i]["category"] == args.category]
    if args.smaller:
        used = set(i for i in used if recs[i]["cls"]["s_eff_ratio"] is not None and recs[i]["cls"]["s_eff_ratio"] < 1.0) & set(used)
        used = sorted(used)
    by = defaultdict(list)
    for i in used:
        by[recs[i]["profile"]].append(i)
    for p in by:
        by[p].sort(key=lambda i: hashlib.sha256(f"43p:{recs[i]['seed']}".encode()).hexdigest())
    picked = []
    while len(picked) < args.n:
        got = False
        for p in sorted(by):
            k = sum(recs[i]["profile"] == p for i in picked)
            if k < len(by[p]) and len(picked) < args.n:
                picked.append(by[p][k])
                got = True
        if not got:
            break
    out = args.bake / f"panels_{args.tag}"
    out.mkdir(exist_ok=False)
    tiles = []
    for i in picked:
        r = recs[i]
        a = np.vstack([label("A", r, i, r["A"]), tile(fa[i], rows_a[i]["gt_box_letterbox"], (0, 0, 255))])
        b = np.vstack([label("B", r, i, r["B"]), tile(fb[i], rows_b[i]["gt_box_letterbox"], (0, 0, 255))])
        tiles.append(np.hstack([a, np.full((a.shape[0], 6, 3), 40, np.uint8), b]))
    public = []
    for n in range(0, len(tiles), 4):
        grp = tiles[n:n + 4]
        img = np.vstack(sum([[g, np.full((8, g.shape[1], 3), 40, np.uint8)] for g in grp[:-1]], []) + [grp[-1]])
        png = out / f"p{n // 4 + 1:02d}.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(png=png.name, sha256=sha_file(png), shape=list(img.shape), rows=[dict(i=i, seed=recs[i]["seed"], profile=recs[i]["profile"], value=recs[i]["value"], category=recs[i]["category"],
                      gt_box_letterbox_A=rows_a[i]["gt_box_letterbox"], gt_box_letterbox_B=rows_b[i]["gt_box_letterbox"], frame_u8_sha256_A=rows_a[i]["frame_u8_sha256"],
                      frame_u8_sha256_B=rows_b[i]["frame_u8_sha256"]) for i in picked[n:n + 4]]))
    man = dict(scope="43차 B 팔 눈검 판 — [A 416 + GT 상자 | B 416 + GT 상자]", n=len(picked), by_profile=dict(Counter(recs[i]["profile"] for i in picked)),
               by_category=dict(Counter(recs[i]["category"] for i in picked)), by_digit_n=dict(Counter(recs[i]["digit_n"] for i in picked)),
               composition_of_source=dict(n=len(used), by_profile=dict(Counter(recs[i]["profile"] for i in used))), panels=public,
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), bake43_json_sha256=sha_file(args.bake / "bake43.json")))
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(n=len(picked), by_profile=man["by_profile"], by_category=man["by_category"], by_digit_n=man["by_digit_n"],
                          panels=[(p["png"], p["sha256"][:12], p["shape"]) for p in public], out=str(out), manifest_sha256=sha_file(out / "manifest.json")[:12]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
