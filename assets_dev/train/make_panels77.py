"""77차 검수판 (카드 AC#4 — n<60 분기: 판독 없음. 정량 자동 선정 최대 6장, GLM 은 열지 않는다).
선정(prereg77_seal.json panels_n_lt_60): 전 위치 탐색으로 새로 생긴 C 중 이동 거리(제곱거리)가 큰 순 3장 + 적격 이동이 없는 대표 장면(전수 검산 대표 중 i 오름차순) 2장
+ 76차 유지 장면 중 i 가장 작은 1장. 판 구성은 75차 꼴: 머리글 → 72차 B20K 256×160 A|B|C 3배 → 74차 R20K 384×240 A|B|C 2배.
빨강 테두리 = 혈당 획, 청록 테두리 = 그림자 지지집합. C 없는 장면은 C 자리에 자유 영역(초록)·제외 구역(마젠타)을 A 위에 표시한다.
산출: _diag/shadow_fullplacement77_20261129/panels/ — {k}_{category}_{i}.png·manifest.json (연기는 panels_smoke/, 최대 3장)
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u make_panels77.py [--smoke]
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
import certify_glyph_masks as cgm
import shadow_pairs75 as sp
import shadow_profile76 as s76
import wide_lcd_pool_72 as wp
import wide_lcd_pool_74 as w74
import eval_wide_glyph_72 as e72

SETTINGS = s76.bind()
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
ROOT77 = HERE / "_diag" / "shadow_fullplacement77_20261129"
RED, CYAN, GREEN, MAG = (0, 0, 255), (255, 255, 0), (0, 200, 0), (255, 0, 255)
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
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


def tint(tile, mask_u8, color):
    big = cv2.resize(mask_u8, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    t = tile.astype(np.int16)
    t[big] = (3 * t[big] + np.array(color, np.int16)) // 4
    tile[:] = np.clip(t, 0, 255).astype(np.uint8)
    return int(big.sum())


def header(lines, w, h=26):
    img = np.full((h * len(lines) + 8, w, 3), 30, np.uint8)
    for n, s in enumerate(lines):
        cv2.putText(img, s, (8, 20 + n * h), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="연기 — panels_smoke/ 에 최대 3장(정본 아님)")
    args = ap.parse_args()
    pan = ROOT77 / ("panels_smoke" if args.smoke else "panels")
    if pan.exists() and any(pan.iterdir()):
        raise SystemExit(f"{pan.name}/ 에 파일이 이미 있다 — 덮어쓰지 않는다.")
    pj = J(ROOT77 / "pairs77.json")
    seal = J(ROOT77 / "prereg77_seal.json")
    assert not (ROOT77 / "eval77.json").exists() and seal["branch"]["decision"].startswith("n<60"), "n<60 분기가 아니다"
    assert sha(ROOT77 / "pairs77.json") == seal["hashes"]["pairs77_json"] and sha(ROOT77 / "pairs77.npz") == seal["hashes"]["pairs77_npz"], "짝 기록이 봉인 뒤 바뀌었다"
    prow = {int(r["i"]): r for r in pj["rows"]}
    el = [x for x in pj["rows"] if x.get("eligible")]
    new = sorted((x for x in el if x["source"] == "full_search"), key=lambda x: -(x["c"]["dx"] ** 2 + x["c"]["dy"] ** 2))
    non = sorted((x for x in pj["rows"] if x["source"] == "full_search" and x.get("n_admissible_shifts") == 0 and x.get("exhaustive_check", {}).get("is_representative")), key=lambda x: x["i"])
    kept = sorted((x for x in el if x["source"] == "kept_76"), key=lambda x: x["i"])
    sel = [("new_full_search_C", x["i"]) for x in new[:3]] + [("no_admissible_shift", x["i"]) for x in non[:2]] + [("kept_76_C", kept[0]["i"])]
    if args.smoke:
        sel = sel[:1] + sel[3:5]
    z = np.load(ROOT77 / "pairs77.npz")
    arrs = {k: z[k] for k in ("a256", "b256", "c256", "a384", "b384", "c384")}
    pos = {int(v): j for j, v in enumerate(z["idx"])}
    cgm.SCENE = "device"
    pool = {r["i"]: r for r in J(D72 / "pool" / "wide_pool.json")["rows"]}
    pan.mkdir(parents=True, exist_ok=True)
    man = []
    W = 768 * 3 + 8
    for n, (cat, i) in enumerate(sel, 1):
        pr, row = prow[i], pool[i]
        o = cgm.render_cert(row["seed"])
        geo = sp.b_geometry(o)
        rng = pr["range"]
        r4 = [int(v) for v in rng[:4]]
        soft_b = s76.rect_soft(o["panel"].shape, geo["cx"], geo["cy"], geo["L"], geo["wdt"], geo["t"], ang=geo["angle"])
        glass = sp.glass_mask(o["panel"].shape, o["glass_quad"])
        rects = sp.element_rects_frame(o)
        excl = sp.exclusion_mask(o, rects)
        inbox = np.zeros(o["panel"].shape, bool)
        inbox[r4[1]:r4[3], r4[0]:r4[2]] = True
        gm = sp.glucose_stroke_mask(o).astype(np.uint8)
        c = pr.get("c")
        if c:
            soft_c = sp.shift_soft(soft_b, c["dx"], c["dy"])
            crops = {k: arrs[k][pos[i]] for k in arrs}
        else:
            base = np.ascontiguousarray(o["panel"])
            crops = dict(a256=wp.wide_crop(base, rng), b256=wp.wide_crop(sp.apply_soft(base, soft_b), rng), a384=w74.crop74(base, rng), b384=w74.crop74(sp.apply_soft(base, soft_b), rng))
            soft_c = None
        checks = dict(png_roundtrip_identical=None, tiles_pixel_identical_outside_overlay=True, tile_shapes_equal=True, overlay_counts={})
        parts = []
        for sn, size, kf in (("256", (wp.H_IN, wp.W_IN), 3), ("384", (w74.H74, w74.W74), 2)):
            m_in = cv2.resize(gm[r4[1]:r4[3], r4[0]:r4[2]], size, interpolation=cv2.INTER_NEAREST)
            rowt = []
            for arm in ("a", "b", "c"):
                if arm == "c" and soft_c is None:                                   # C 없는 장면 — 아래에서 A 위에 표시
                    continue
                t = up(to_u8(crops[f"{arm}{sn}"]), kf)
                checks["overlay_counts"][f"{sn}_{arm}_stroke"] = ring(t, m_in, RED)
                if arm in ("b", "c"):
                    s_in = cv2.resize(((soft_b if arm == "b" else soft_c)[r4[1]:r4[3], r4[0]:r4[2]] > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
                    checks["overlay_counts"][f"{sn}_{arm}_shadow"] = ring(t, s_in, CYAN)
                rowt.append(t)
            if soft_c is None:                                                   # C 자리: A 위에 자유 영역·제외 구역
                t = up(to_u8(crops[f"a{sn}"]), kf)
                fr = (glass & inbox & ~excl).astype(np.uint8)
                checks["overlay_counts"][f"{sn}_free_tint"] = tint(t, cv2.resize(fr[r4[1]:r4[3], r4[0]:r4[2]], size, interpolation=cv2.INTER_NEAREST), GREEN)
                checks["overlay_counts"][f"{sn}_exclusion_tint"] = tint(t, cv2.resize(excl[r4[1]:r4[3], r4[0]:r4[2]].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST), MAG)
                checks["overlay_counts"][f"{sn}_c_stroke"] = ring(t, m_in, RED)
                if len(rowt) == 2:
                    rowt.append(t)
                else:
                    rowt[2] = t
            for t, src in zip(rowt, (to_u8(crops[f"a{sn}"]), to_u8(crops[f"b{sn}"]), to_u8(crops[f"c{sn}" if soft_c is not None else f"a{sn}"]))):
                pure = up(src, kf)
                marked = np.zeros(t.shape[:2], bool)
                for col in (RED, CYAN, GREEN, MAG):
                    marked |= (t == np.array(col, np.uint8)).all(axis=2)
                if t is rowt[2] and soft_c is None:
                    marked |= (t != pure).any(axis=2)
                same = bool(np.array_equal(t[~marked], pure[~marked]) and np.array_equal(cv2.cvtColor(pure, cv2.COLOR_BGR2GRAY)[::kf, ::kf], src))
                checks["tiles_pixel_identical_outside_overlay"] = checks["tiles_pixel_identical_outside_overlay"] and same
            checks["tile_shapes_equal"] = checks["tile_shapes_equal"] and len({t.shape for t in rowt}) == 1
            gap = np.full((rowt[0].shape[0], 4, 3), 60, np.uint8)
            parts.append(np.hstack([rowt[0], gap, rowt[1], gap, rowt[2]]))
            parts.insert(len(parts) - 1, header([f"{ck_name(sn)} input {'256x160' if sn == '256' else '384x240'}: A original | B shadow over digits | C same shadow (control)", ""], W))
        cline = (f"control C: {c['zone']} dx={c['dx']} dy={c['dy']} dist={c['shift_px']:.0f}px (admissible shifts: {pr.get('n_admissible_shifts')})" if c else
                 f"control C: NONE - 0 admissible integer shifts (exhaustive {pr['exhaustive_check']['exhaustive_n']} = FFT {pr['exhaustive_check']['fft_n']}) | green = free region, magenta = exclusion (strokes + elements)")
        parts.insert(0, header([f"{n}/{len(sel)} [{cat}] scene i={i} seed={pr['seed']} value={pr['value']} profile={pr['profile']} inverted={pr['inverted']} contact={pr.get('contact')}",
                                f"shadow B: depth<=8% width={pr['geo']['wdt']:.1f}px (36% band) kernel={pr['geo']['t']} length={pr['geo']['L']:.1f}px | {cline} | readings: none (n<60)"], W))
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
        man.append(dict(k=n, i=i, category=cat, seed=pr["seed"], value=pr["value"], profile=pr["profile"], inverted=pr["inverted"], digit_n=pr["digit_n"], source=pr["source"],
                        eligible77=bool(pr.get("eligible")), reasons=pr["reasons"], contact=pr.get("contact"), contact_px=pr.get("contact_px"), geo=pr["geo"], b=pr.get("b"), c=c,
                        n_admissible_shifts=pr.get("n_admissible_shifts"), exhaustive_check=pr.get("exhaustive_check"), readings=None,
                        crops_sha256={k: pr.get(f"sha_{k}") for k in ("a256", "b256", "c256", "a384", "b384", "c384")},
                        file=png.name, width=int(img.shape[1]), height=int(img.shape[0]), sha256=sha(png), checks=checks))
        print(f"  {n}/{len(sel)} [{cat}] i={i} value={pr['value']} C={(c['dx'], c['dy']) if c else None} | {img.shape[1]}x{img.shape[0]} | 검사 {checks['png_roundtrip_identical']} "
              f"{checks['tiles_pixel_identical_outside_overlay']} {checks['tile_shapes_equal']}", flush=True)
    mres = dict(rule=seal["panels_n_lt_60"], branch="n<60 — 판독 없음", smoke=bool(args.smoke), n=len(man), rows=man,
                selection=dict(new_ranked_by_shift=[dict(i=x["i"], dx=x["c"]["dx"], dy=x["c"]["dy"], dist=x["c"]["shift_px"], n_adm=x["n_admissible_shifts"]) for x in new[:6]],
                               no_shift_representatives=[x["i"] for x in non[:4]], kept_first=kept[0]["i"]),
                colors=dict(stroke_ring=RED, shadow_support_ring=CYAN, free_region=GREEN, exclusion=MAG),
                layout="머리글(장면·그림자 기하·C 이동) → 256×160 A|B|C 3배 → 384×240 A|B|C 2배. C 없는 장면은 C 자리에 자유 영역·제외 구역 표시",
                all_checks_ok=bool(man) and all(r["checks"]["png_roundtrip_identical"] and r["checks"]["tiles_pixel_identical_outside_overlay"] and r["checks"]["tile_shapes_equal"] for r in man),
                hash_bindings=dict(script_sha256=sha(Path(__file__)), pairs77_json=sha(ROOT77 / "pairs77.json"), pairs77_npz=sha(ROOT77 / "pairs77.npz"), prereg77_seal=sha(ROOT77 / "prereg77_seal.json"),
                                   shadow_pairs75=sha(HERE / "shadow_pairs75.py"), shadow_profile76=sha(HERE / "shadow_profile76.py")),
                seconds=round(time.perf_counter() - T0, 1))
    (pan / "manifest.json").write_text(json.dumps(mres, ensure_ascii=False, indent=2), encoding="utf-8")
    print("판", len(man), "장 · 자동 검사 전부", mres["all_checks_ok"], "| manifest", sha(pan / "manifest.json")[:16], f"{mres['seconds']}s | 선정", [(c_, i) for c_, i in sel])
    raise SystemExit(0 if mres["all_checks_ok"] else 3)


def ck_name(sn):
    return "B20K 256" if sn == "256" else "R20K 384"


if __name__ == "__main__":
    main()
