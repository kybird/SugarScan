"""76차 검수판 (카드 AC#2·AC#4 — n<60 분기: 판독 없음. 정량 자동 선정 최대 6장, GLM 은 열지 않는다).
선정(prereg76_seal.json panels_n_lt_60): ①194 실제 입력 대 표합성 A/B/C 3장 — 적격 장면 중 밝은 배경(비반전)·3자리 가운데 A 입력 밴드 행의 95백분위수가
194 의 147 에 가장 가까운 순 ②제외 근거(E7 C 자리 없음) 3장 — 75차 판에 올랐던 장면 순서.
판 구성(한 판 = 1540px 폭, 두 타일씩): 머리글 → [194 저장 입력 256 3배 | 합성 B 256 3배] → [합성 A 256 | 합성 C 또는 제외 구역 표시]
→ [194 저장 입력 384 2배 | 합성 B 384 2배] → [합성 A 384 | 합성 C 또는 제외 구역 표시]. 194 타일은 75차 real194_211/*_input*.png 를 비트 그대로 올린 것이다.
빨강 테두리 = 혈당 획, 청록 테두리 = 그림자 지지집합, 마젠타 = C 가 닿으면 안 되는 제외 구역(획 ∪ 요소 사각형).
산출: _diag/shadow_profile76_20261129/panels/ — {k}_{category}_{i}.png·manifest.json
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u make_panels76.py
"""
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
ROOT76 = HERE / "_diag" / "shadow_profile76_20261129"
ROOT75 = HERE / "_diag" / "shadow_effect75_20261129"
RED, CYAN, MAG = (0, 0, 255), (255, 255, 0), (255, 0, 255)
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
    t[big] = (t[big] + np.array(color, np.int16)) // 2
    tile[:] = np.clip(t, 0, 255).astype(np.uint8)
    return int(big.sum())


def header(lines, w, h=26):
    img = np.full((h * len(lines) + 8, w, 3), 30, np.uint8)
    for n, s in enumerate(lines):
        cv2.putText(img, s, (8, 20 + n * h), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def band_p95(u8, m_in):
    ys, xs = np.nonzero(m_in)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    x0, x1 = int(round(x0 + 0.08 * (x1 - x0))), int(round(x1 - 0.08 * (x1 - x0)))
    return float(np.percentile(u8[y0:y1, x0:x1], 95))


def main():
    pan = ROOT76 / "panels"
    if pan.exists() and any(pan.iterdir()):
        raise SystemExit("panels/ 에 파일이 이미 있다 — 덮어쓰지 않는다.")
    pj = J(ROOT76 / "pairs76.json")
    seal = J(ROOT76 / "prereg76_seal.json")
    assert seal["branch"]["decision"].startswith("n<60") and not (ROOT76 / "eval76.json").exists(), "n<60 분기가 아니다"
    assert sha(ROOT76 / "pairs76.json") == seal["hashes"]["pairs76_json"], "pairs76.json 이 봉인 뒤 바뀌었다"
    cs = {int(r["i"]): r for r in J(ROOT76 / "cspace76.json")["rows"]}
    real = next(r for r in J(ROOT75 / "real194_211" / "real_cases75.json")["rows"] if r["gt"] == "194")
    v256, v384 = (ROOT75 / "real194_211" / real["reader_inputs"][k]["png"] for k in ("256", "384"))
    assert sha(v256) == real["reader_inputs"]["256"]["png_sha256"] and sha(v384) == real["reader_inputs"]["384"]["png_sha256"], "194 뷰 PNG 이 75차 기록과 다르다"
    r194_256, r194_384 = cv2.imread(str(v256), cv2.IMREAD_UNCHANGED), cv2.imread(str(v384), cv2.IMREAD_UNCHANGED)
    prow = {int(r["i"]): r for r in pj["rows"]}
    el = [x for x in pj["rows"] if x.get("eligible")]
    z = np.load(ROOT76 / "pairs76.npz")
    arrs = {k: z[k] for k in ("a256", "b256", "c256", "a384", "b384", "c384")}
    pos = {int(v): j for j, v in enumerate(z["idx"])}
    cgm.SCENE = "device"
    pool = {r["i"]: r for r in J(D72 / "pool" / "wide_pool.json")["rows"]}
    # ── ④ 194 와 비슷한 적격 장면: 밝은 배경·3자리, A 입력 밴드 행 95백분위수 ≈ 147 ──
    sim = []
    for x in el:
        if x["inverted"] or x["digit_n"] != 3:
            continue
        o = cgm.render_cert(x["seed"])
        gm = sp.glucose_stroke_mask(o).astype(np.uint8)
        r4 = [int(v) for v in x["range"][:4]]
        m_in = cv2.resize(gm[r4[1]:r4[3], r4[0]:r4[2]], (wp.W_IN, wp.H_IN), interpolation=cv2.INTER_NEAREST)
        p95 = band_p95(to_u8(arrs["a256"][pos[x["i"]]]), m_in)
        sim.append((abs(p95 - real["numeric_profile"]["256"]["background_p95_median"]), x["i"], round(p95, 1)))
    sim.sort()
    sel_sim = [("real194_vs_synthetic", i, dict(band_p95=p, abs_diff=round(d, 1))) for d, i, p in sim[:3]]
    # ── 제외 근거: 75차 판에 올랐던 장면 가운데 E7 … 순서 ──
    pan75 = [r["i"] for r in J(ROOT75 / "panels" / "manifest.json")["rows"]]
    sel_ev = []
    for i in pan75:
        x = prow[i]
        if "E7_no_control_position" in x["reasons"] and len(sel_ev) < 3:
            sel_ev.append(("excluded_no_control_position", i, dict(in75_panel=True, reasons=x["reasons"], has_space=cs[i]["has_space"] if i in cs else None)))
    for x in sorted((r for r in pj["rows"] if "E7_no_control_position" in r["reasons"] and r["in75_eligible"]), key=lambda r: -r["b"]["support_stroke_px"]):
        if len(sel_ev) >= 3:
            break
        if x["i"] not in [s[1] for s in sel_ev]:
            sel_ev.append(("excluded_no_control_position", x["i"], dict(in75_panel=False, reasons=x["reasons"], has_space=cs[x["i"]]["has_space"] if x["i"] in cs else None)))
    sel = sel_sim + sel_ev
    assert 0 < len(sel) <= 6 and len(sel_sim) == min(3, len(sim))
    pan.mkdir(parents=True, exist_ok=True)
    man = []
    W = 768 * 2 + 8
    for n, (cat, i, extra) in enumerate(sel, 1):
        pr, row = prow[i], pool[i]
        o = cgm.render_cert(row["seed"])
        geo = sp.b_geometry(o)
        rng = pr["range"]
        r4 = [int(v) for v in rng[:4]]
        soft_b = s76.rect_soft(o["panel"].shape, geo["cx"], geo["cy"], geo["L"], geo["wdt"], geo["t"], ang=geo["angle"])
        glass = sp.glass_mask(o["panel"].shape, o["glass_quad"])
        rects = sp.element_rects_frame(o)
        excl = sp.exclusion_mask(o, rects).astype(np.uint8)
        gm = sp.glucose_stroke_mask(o).astype(np.uint8)
        if pr.get("eligible"):
            soft_c = sp.shift_soft(soft_b, pr["c"]["dx"], pr["c"]["dy"])
            crops = {k: arrs[k][pos[i]] for k in arrs}
        else:
            base = np.ascontiguousarray(o["panel"])
            crops = dict(a256=wp.wide_crop(base, rng), b256=wp.wide_crop(sp.apply_soft(base, soft_b), rng), a384=w74.crop74(base, rng), b384=w74.crop74(sp.apply_soft(base, soft_b), rng))
            soft_c = None
        checks = dict(png_roundtrip_identical=None, tiles_pixel_identical_outside_overlay=True, real194_tiles_identical_to_75_view=True, tile_shapes_equal=True, overlay_counts={})
        parts, rows_out = [], []
        for sn, size, kf, real_img in (("256", (wp.H_IN, wp.W_IN), 3, r194_256), ("384", (w74.H74, w74.W74), 2, r194_384)):
            m_in = cv2.resize(gm[r4[1]:r4[3], r4[0]:r4[2]], size, interpolation=cv2.INTER_NEAREST)
            tiles = {}
            rt = up(real_img, kf)
            tiles["real194"] = rt
            for arm in ("a", "b"):
                t = up(to_u8(crops[f"{arm}{sn}"]), kf)
                checks["overlay_counts"][f"{sn}_{arm}_stroke"] = ring(t, m_in, RED)
                if arm == "b":
                    s_in = cv2.resize((soft_b[r4[1]:r4[3], r4[0]:r4[2]] > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
                    checks["overlay_counts"][f"{sn}_b_shadow"] = ring(t, s_in, CYAN)
                tiles[arm] = t
            if soft_c is not None:
                t = up(to_u8(crops[f"c{sn}"]), kf)
                checks["overlay_counts"][f"{sn}_c_stroke"] = ring(t, m_in, RED)
                s_in = cv2.resize((soft_c[r4[1]:r4[3], r4[0]:r4[2]] > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
                checks["overlay_counts"][f"{sn}_c_shadow"] = ring(t, s_in, CYAN)
            else:                                                        # 제외 근거: C 자리 없음 — 제외 구역을 A 위에 표시
                t = up(to_u8(crops[f"a{sn}"]), kf)
                e_in = cv2.resize(excl[r4[1]:r4[3], r4[0]:r4[2]], size, interpolation=cv2.INTER_NEAREST)
                checks["overlay_counts"][f"{sn}_exclusion_tint"] = tint(t, e_in, MAG)
            tiles["c"] = t
            for key, t in tiles.items():
                if key == "real194":
                    src = real_img
                else:
                    src = to_u8(crops[{"a": f"a{sn}", "b": f"b{sn}", "c": (f"c{sn}" if soft_c is not None else f"a{sn}")}[key]])
                pure = up(src, kf)
                marked = np.zeros(t.shape[:2], bool)
                for col in (RED, CYAN):
                    marked |= (t == np.array(col, np.uint8)).all(axis=2)
                if soft_c is None and key == "c":
                    marked |= (t != pure).any(axis=2)
                same = bool(np.array_equal(t[~marked], pure[~marked]) and np.array_equal(cv2.cvtColor(pure, cv2.COLOR_BGR2GRAY)[::kf, ::kf], src))
                checks["tiles_pixel_identical_outside_overlay"] = checks["tiles_pixel_identical_outside_overlay"] and same
            checks["tile_shapes_equal"] = checks["tile_shapes_equal"] and len({t.shape for t in tiles.values()}) == 1
            gap = np.full((tiles["real194"].shape[0], 8, 3), 60, np.uint8)
            parts += [np.hstack([tiles["real194"], gap, tiles["b"]]), np.hstack([tiles["a"], gap, tiles["c"]])]
            rows_out.append(sn)
        cinfo = pr.get("c")
        cline = (f"control C: {cinfo['zone']} dx={cinfo['dx']} dy={cinfo['dy']} (stroke-free, inside crop+LCD)" if cinfo else
                 f"control C: NONE (E7) - 4-direction search found no stroke-free position" + ("" if extra.get("has_space") is None else (" | any-position search: space EXISTS (search gap)" if extra["has_space"] else " | any-position search: no space anywhere")))
        parts.insert(0, header([f"{n}/{len(sel)} [{cat}] synthetic scene i={i} seed={pr['seed']} value={pr['value']} profile={pr['profile']} inverted={pr['inverted']} | LEFT of each pair = REAL 194 stored input (75 sealed view)",
                                f"shadow B: depth<=8% width={pr['geo']['wdt']:.1f}px (36% band) kernel={pr['geo']['t']} length={pr['geo']['L']:.1f}px | contact={pr.get('contact')} | {cline} | readings: none (n<60)"], W))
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
        man.append(dict(k=n, i=i, category=cat, seed=pr["seed"], value=pr["value"], profile=pr["profile"], inverted=pr["inverted"], digit_n=pr["digit_n"], in75_eligible=pr["in75_eligible"],
                        eligible76=bool(pr.get("eligible")), reasons=pr["reasons"], contact=pr.get("contact"), contact_px=pr.get("contact_px"), geo=pr["geo"], b=pr.get("b"), c=cinfo,
                        extra=extra, readings=None, real194_view=dict(sha256_256=sha(v256), sha256_384=sha(v384), source="75차 real194_211 (비트 그대로)"),
                        file=png.name, width=int(img.shape[1]), height=int(img.shape[0]), sha256=sha(png), checks=checks))
        print(f"  {n}/{len(sel)} [{cat}] i={i} value={pr['value']} eligible={bool(pr.get('eligible'))} | {img.shape[1]}x{img.shape[0]} | 검사 {checks['png_roundtrip_identical']} "
              f"{checks['tiles_pixel_identical_outside_overlay']} {checks['tile_shapes_equal']} 표시 {checks['overlay_counts']}", flush=True)
    mres = dict(rule=seal["panels_n_lt_60"], branch="n<60 — 판독 없음", n=len(man), rows=man,
                similarity_ranking=[dict(i=i, band_p95=p, abs_diff=round(d, 1)) for d, i, p in sim],
                colors=dict(stroke_ring=RED, shadow_support_ring=CYAN, exclusion_tint=MAG),
                layout="머리글 → [194 저장 입력 256 3배 | 합성 B 256 3배] → [합성 A | 합성 C 또는 제외 구역 표시] → 같은 쌍 384 2배",
                all_checks_ok=bool(man) and all(r["checks"]["png_roundtrip_identical"] and r["checks"]["tiles_pixel_identical_outside_overlay"] and r["checks"]["tile_shapes_equal"] for r in man),
                hash_bindings=dict(script_sha256=sha(Path(__file__)), pairs76_json=sha(ROOT76 / "pairs76.json"), pairs76_npz=sha(ROOT76 / "pairs76.npz"),
                                   prereg76_seal=sha(ROOT76 / "prereg76_seal.json"), cspace76_json=sha(ROOT76 / "cspace76.json"), real_cases75_json=sha(ROOT75 / "real194_211" / "real_cases75.json"),
                                   real194_view_256=sha(v256), real194_view_384=sha(v384), shadow_pairs75=sha(HERE / "shadow_pairs75.py"), shadow_profile76=sha(HERE / "shadow_profile76.py")),
                seconds=round(time.perf_counter() - T0, 1))
    (pan / "manifest.json").write_text(json.dumps(mres, ensure_ascii=False, indent=2), encoding="utf-8")
    print("판", len(man), "장 · 자동 검사 전부", mres["all_checks_ok"], "| manifest", sha(pan / "manifest.json")[:16], f"{mres['seconds']}s", "| 유사도 순위", mres["similarity_ranking"][:5])
    raise SystemExit(0 if mres["all_checks_ok"] else 3)


if __name__ == "__main__":
    main()
