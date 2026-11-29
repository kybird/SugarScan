"""78차 검수판 (카드 AC#4 — A/B 실제 입력 판 최대 6장, 자동 선정, GLM 은 열지 않는다).
선정(prereg78_settings panels 규칙): 정답 획득(A 오답→B 정답) 2장·정답 상실(A 정답→B 오답) 2장·양쪽 오답(판독문 변경) 1장·관문 제외 1장(제외 사유 순서 E3→E7→E6, i 오름차순).
범주가 모자라는 칸은 남은 관문 제외 장면(같은 사유 순서)로, 그래도 모자라면 판독문이 안 바뀐 적격 장면(i 오름차순)으로 채운다 — 최대 6장.
판 구성: 머리글(장면·값·날짜/시간 줄 텍스트·B20K A/B 판독문·확신도) → 256×160 입력 A|B 3배(빨강 테두리 = 혈당 획, 청록 테두리 = 영향 영역) → 원본 프레임의 줄 영역 A|B 3배.
산출: _diag/wide_aux_rows78_20261129/panels/ — {k}_{category}_{i}.png·manifest.json (연기 panels_smoke/, 앞 2장)
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u make_panels78.py [--smoke]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import aux_rows78 as ax
import certify_glyph_masks as cgm
import wide_lcd_pool_72 as wp
import eval_wide_glyph_72 as e72

ROOT78 = HERE / "_diag" / "wide_aux_rows78_20261129"
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
RED, CYAN = (0, 0, 255), (255, 255, 0)
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = e72.sha_file


def to_u8(c):
    return np.clip(np.round((np.asarray(c, np.float32) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def up(u8, k):
    return cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (u8.shape[1] * k, u8.shape[0] * k), interpolation=cv2.INTER_NEAREST)


def ring(tile, mask_u8, color):
    big = cv2.resize(mask_u8, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)
    r = (cv2.dilate(big, np.ones((3, 3), np.uint8)) - cv2.erode(big, np.ones((3, 3), np.uint8))) > 0
    tile[r] = color
    return int(r.sum())


def header(lines, w, h=26):
    img = np.full((h * len(lines) + 8, w, 3), 30, np.uint8)
    for n, s in enumerate(lines):
        cv2.putText(img, s, (8, 20 + n * h), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    pan = ROOT78 / ("panels_smoke" if args.smoke else "panels")
    if pan.exists() and any(pan.iterdir()):
        raise SystemExit(f"{pan.name}/ 에 파일이 이미 있다 — 덮어쓰지 않는다.")
    pj, seal = J(ROOT78 / "pairs78.json"), J(ROOT78 / "prereg78_seal.json")
    assert sha(ROOT78 / "pairs78.json") == seal["hashes"]["pairs78_json"], "짝 기록이 봉인 뒤 바뀌었다"
    prow = {int(r["i"]): r for r in pj["rows"]}
    rd = {}
    for r in jsonl(ROOT78 / "rows78.jsonl"):
        rd.setdefault(r["k"], {})[r["arm"]] = r
    z = np.load(ROOT78 / "pairs78.npz")
    a256, b256, idx = z["a256"], z["b256"], [int(v) for v in z["idx"]]
    pos = {k: j for j, k in enumerate(idx)}
    cgm.SCENE = "device"
    pool = {r["i"]: r for r in J(D72 / "pool" / "wide_pool.json")["rows"]}
    el = [x for x in pj["rows"] if x["eligible"]]
    gains = sorted(x["i"] for x in el if rd[x["i"]]["A"]["text"] != x["value"] and rd[x["i"]]["B"]["text"] == x["value"])
    losses = sorted(x["i"] for x in el if rd[x["i"]]["A"]["text"] == x["value"] and rd[x["i"]]["B"]["text"] != x["value"])
    both = sorted(x["i"] for x in el if rd[x["i"]]["A"]["text"] != x["value"] and rd[x["i"]]["B"]["text"] != x["value"] and rd[x["i"]]["A"]["text"] != rd[x["i"]]["B"]["text"])
    order = ("E3_lcd_change_outside_row", "E7_overlap_elements", "E6_row_not_visible_in_input")
    exc = sorted((x for x in pj["rows"] if not x["eligible"] and any(k in x["reasons"] for k in order)), key=lambda x: (min(order.index(k) for k in order if k in x["reasons"]), x["i"]))
    sel = [("gain_A_wrong_B_exact", i) for i in gains[:2]] + [("loss_A_exact_B_wrong", i) for i in losses[:2]] + [("both_wrong_text_changed", i) for i in both[:1]]
    picked = {i for _, i in sel}
    for x in exc:                                                   # 관문 제외 1장 + 모자란 칸 채우기(사유 순서)
        if len(sel) >= 6:
            break
        if x["i"] not in picked:
            sel.append((f"excluded_{[k for k in order if k in x['reasons']][0].split('_')[0]}", x["i"]))
            picked.add(x["i"])
    for x in el:                                                    # 그래도 모자라면 판독문이 안 바뀐 적격 장면
        if len(sel) >= 6:
            break
        if x["i"] not in picked and rd[x["i"]]["A"]["text"] == rd[x["i"]]["B"]["text"]:
            sel.append(("eligible_unchanged", x["i"]))
            picked.add(x["i"])
    if args.smoke:
        sel = sel[:2]
    pan.mkdir(parents=True, exist_ok=True)
    man = []
    W = 768 * 2 + 8
    for n, (cat, i) in enumerate(sel, 1):
        pr, row = prow[i], pool[i]
        A, oA, auxA, _, compA = ax.render(row["seed"], False)
        B, oB, auxB, _, compB = ax.render(row["seed"], True)
        rng = row["range"]
        PX0, PY0, PX1, PY1 = rng[:4]
        if pr["eligible"]:
            ua, ub = to_u8(a256[pos[i]]), to_u8(b256[pos[i]])
            ok_in = bool(np.array_equal(wp.wide_crop(A, rng), a256[pos[i]]) and np.array_equal(wp.wide_crop(B, rng), b256[pos[i]]))
        else:
            ua, ub = to_u8(wp.wide_crop(A, rng)), to_u8(wp.wide_crop(B, rng))
            ok_in = True
        rowsx = [(r, q) for r, q in zip(auxA, auxB) if r.get("box") and q["pattern"]]
        M = ax.pre_to_frame(oA) @ ax.lcd_to_pre(oA, compA)
        rm = np.zeros(A.shape, bool)
        for r, _ in rowsx:
            x0, y0, x1, y1 = r["rect_body"]
            pts = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), M)[0]
            m = np.zeros(A.shape, np.uint8)
            cv2.fillConvexPoly(m, np.round(pts).astype(np.int32), 1)
            rm |= cv2.dilate(m, np.ones((7, 7), np.uint8)).astype(bool)
        rm_c = cv2.resize(rm[PY0:PY1, PX0:PX1].astype(np.uint8), (wp.W_IN, wp.H_IN), interpolation=cv2.INTER_NEAREST)
        sp_c = cv2.resize((oA["stroke_plane"] > 0)[PY0:PY1, PX0:PX1].astype(np.uint8), (wp.W_IN, wp.H_IN), interpolation=cv2.INTER_NEAREST)
        checks = dict(png_roundtrip_identical=None, tiles_pixel_identical_outside_overlay=True, input_tiles_equal_npz=ok_in, tile_shapes_equal=True, overlay_counts={})
        ta, tb = up(ua, 3), up(ub, 3)
        for t in (ta, tb):
            checks["overlay_counts"]["stroke"] = ring(t, sp_c, RED)
            checks["overlay_counts"]["region"] = ring(t, rm_c, CYAN)
        for t, src in ((ta, ua), (tb, ub)):
            pure = up(src, 3)
            marked = (t == np.array(RED, np.uint8)).all(axis=2) | (t == np.array(CYAN, np.uint8)).all(axis=2)
            checks["tiles_pixel_identical_outside_overlay"] = checks["tiles_pixel_identical_outside_overlay"] and bool(np.array_equal(t[~marked], pure[~marked]))
        ys, xs = np.nonzero(rm)
        detail = header([f"original frame, date/time row region (A left | B right): {' | '.join(r['text'] for r, _ in rowsx) if rowsx else 'no row replaced'}"], W)
        if len(ys):
            bx0, by0, bx1, by1 = max(0, int(xs.min()) - 12), max(0, int(ys.min()) - 12), min(A.shape[1], int(xs.max()) + 13), min(A.shape[0], int(ys.max()) + 13)
            ca, cb = A[by0:by1, bx0:bx1], B[by0:by1, bx0:bx1]
            k = max(1, min(3, int(240 / max(1, ca.shape[0]))))
            da, db = up(ca, k), up(cb, k)
            dw = min(da.shape[1], W // 2 - 4)
            da, db = da[:, :dw], db[:, :dw]
            pad = np.full((max(da.shape[0], db.shape[0]), W, 3), 60, np.uint8)
            pad[:da.shape[0], :da.shape[1]] = da
            pad[:db.shape[0], da.shape[1] + 8:da.shape[1] + 8 + db.shape[1]] = db
            checks["tile_shapes_equal"] = da.shape == db.shape
            detail = np.vstack([detail, pad])
        ra, rb = rd.get(i, {}).get("A"), rd.get(i, {}).get("B")
        rl = f"B20K  A '{ra['text']}' {ra['conf']:.3f} -> B '{rb['text']}' {rb['conf']:.3f}" if ra and rb else "B20K  not read (excluded before reading)"
        parts = [header([f"{n}/{len(sel)} [{cat}] scene i={i} seed={pr['seed']} value={pr['value']} profile={pr['profile']} inverted={pr['inverted']} | "
                         f"rows: {' | '.join(r['text'] for r, _ in rowsx) if rowsx else 'none'} | reasons: {pr['reasons'] or '-'}",
                         f"{rl} | row region (cyan) = date/time ink box mapped to frame +3px; glucose strokes (red)"], W),
                 np.hstack([ta, np.full((ta.shape[0], 8, 3), 60, np.uint8), tb]), detail]
        h = sum(p.shape[0] for p in parts) + 6 * (len(parts) - 1)
        img = np.full((h, W, 3), 60, np.uint8)
        y = 0
        for p in parts:
            img[y:y + p.shape[0]] = p
            y += p.shape[0] + 6
        png = pan / f"{n}_{cat}_i{i}.png"
        assert cv2.imwrite(str(png), img), png
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        checks["png_roundtrip_identical"] = bool(np.array_equal(back, img))
        man.append(dict(k=n, i=i, category=cat, seed=pr["seed"], value=pr["value"], profile=pr["profile"], inverted=pr["inverted"], eligible=bool(pr["eligible"]), reasons=pr["reasons"],
                        rows=pr["rows"], readings=dict(A={k: ra[k] for k in ("text", "conf", "kind")} if ra else None, B={k: rb[k] for k in ("text", "conf", "kind")} if rb else None),
                        region_bbox_frame=pr["frame"]["region_bbox"] if pr.get("frame") else None, file=png.name, width=int(img.shape[1]), height=int(img.shape[0]), sha256=sha(png), checks=checks))
        print(f"  {n}/{len(sel)} [{cat}] i={i} value={pr['value']} A '{ra['text'] if ra else '-'}' B '{rb['text'] if rb else '-'}' | {img.shape[1]}x{img.shape[0]} | 검사 {checks}", flush=True)
    mres = dict(rule=J(ROOT78 / "prereg78_settings.json")["panels"]["rule"], n=len(man), rows=man, smoke=bool(args.smoke),
                selection=dict(gains=gains, losses=losses, both_wrong_changed=both, excluded_order=[x["i"] for x in exc[:8]]),
                layout="머리글 → 256×160 입력 A|B 3배(빨강 = 혈당 획, 청록 = 영향 영역) → 원본 프레임의 줄 영역 A|B",
                all_checks_ok=bool(man) and all(r["checks"]["png_roundtrip_identical"] and r["checks"]["tiles_pixel_identical_outside_overlay"] and r["checks"]["input_tiles_equal_npz"] and r["checks"]["tile_shapes_equal"] for r in man),
                hash_bindings=dict(script_sha256=sha(Path(__file__)), pairs78_json=sha(ROOT78 / "pairs78.json"), pairs78_npz=sha(ROOT78 / "pairs78.npz"), eval78_json=sha(ROOT78 / "eval78.json"),
                                   rows78=sha(ROOT78 / "rows78.jsonl"), prereg78_seal=sha(ROOT78 / "prereg78_seal.json"), aux_rows78=sha(HERE / "aux_rows78.py")),
                seconds=round(time.perf_counter() - T0, 1))
    (pan / "manifest.json").write_text(json.dumps(mres, ensure_ascii=False, indent=2), encoding="utf-8")
    print("판", len(man), "장 · 자동 검사 전부", mres["all_checks_ok"], "| manifest", sha(pan / "manifest.json")[:16], f"{mres['seconds']}s | 선정", sel)
    raise SystemExit(0 if mres["all_checks_ok"] else 3)


if __name__ == "__main__":
    main()
