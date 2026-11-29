"""75차 검수판 (카드 AC#3 — 정량 선정 최대 6장, GLM 은 열지 않는다: 파일·크기·픽셀 왕복·붙임·표시 픽셀 자동 검사만).
선정(prereg75_settings panels 규칙 그대로): ①B 특이 상실(A 정답·B 오답·C 정답 — 어느 체크포인트) ②C 특이 상실(A 정답·C 오답·B 정답)
③B 새 오답 확신·빈 출력 ④없으면 혈당 획 접촉 픽셀이 큰 순. 같은 층 안은 i 오름차순.
판 구성: 머리글(장면·정답·층·두 체크포인트 판독문·확신도) → 256×160 A|B|C 3배(획 빨강·그림자 지지집합 청록 표시) → 384×240 A|B|C 2배.
산출: _diag/shadow_effect75_20261129/panels/ — {k}_{category}_{i}.png·manifest.json
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u make_panels75.py [--smoke-name smoke2]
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
import wide_lcd_pool_72 as wp
import wide_lcd_pool_74 as w74
import eval_wide_glyph_72 as e72

ROOT75 = HERE / "_diag" / "shadow_effect75_20261129"
RED, CYAN = (0, 0, 255), (255, 255, 0)
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
sha = e72.sha_file


def to_u8(c):
    return np.clip(np.round((np.asarray(c, np.float32) + 0.5) * 255.0), 0, 255).astype(np.uint8)


def up(u8, k):
    return cv2.resize(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR), (u8.shape[1] * k, u8.shape[0] * k), interpolation=cv2.INTER_NEAREST)


def overlay(tile, mask_u8, k, color):
    """mask(입력 해상도) 의 테두리(3×3 팽창 − 3×3 침식)를 k배 타일에 순색으로 얹는다. 반환 표시 픽셀 수."""
    big = cv2.resize(mask_u8, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_NEAREST)
    ring = (cv2.dilate(big, np.ones((3, 3), np.uint8)) - cv2.erode(big, np.ones((3, 3), np.uint8))) > 0
    tile[ring] = color
    return int(ring.sum())


def header(lines, w, h=26):
    img = np.full((h * len(lines) + 8, w, 3), 30, np.uint8)
    for n, s in enumerate(lines):
        cv2.putText(img, s, (8, 20 + n * h), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke-name", default="", help="연기 — 스모크 폴더 이름(정본 아님)")
    args = ap.parse_args()
    src = ROOT75 / args.smoke_name if args.smoke_name else ROOT75
    sfx = "_smoke" if args.smoke_name else ""
    pan = src / f"panels{sfx}"
    if pan.exists():
        raise SystemExit(f"{pan.name}/ 가 이미 있다 — 덮어쓰지 않는다.")
    e = J(src / f"eval75{sfx}.json")
    assert e["gate"]["passed"] is True and e["smoke"] is bool(args.smoke_name), "평가 관문 미통과 또는 연기 표시 불일치"
    pj = J(src / f"pairs75{sfx}.json")
    prow = {int(r["i"]): r for r in pj["rows"] if r.get("eligible")}
    rows = jsonl(src / f"rows75{sfx}.jsonl")
    by = {}
    for r in rows:
        by.setdefault(r["k"], {}).setdefault(r["ckpt"], {})[r["arm"]] = r
    z = np.load(src / f"pairs75{sfx}.npz")
    arrs = {k: z[k] for k in ("a256", "b256", "c256", "a384", "b384", "c384")}
    pos = {int(v): j for j, v in enumerate(z["idx"])}
    cats = {}
    for k, c in by.items():
        b_loss = any(c[ck]["A"]["exact"] and not c[ck]["B"]["exact"] and c[ck]["C"]["exact"] for ck in c)
        c_loss = any(c[ck]["A"]["exact"] and not c[ck]["C"]["exact"] and c[ck]["B"]["exact"] for ck in c)
        b_bad = any(not (c[ck]["A"]["wrong_confident"] or c[ck]["A"]["kind"] == "blank") and (c[ck]["B"]["wrong_confident"] or c[ck]["B"]["kind"] == "blank") for ck in c)
        cat = "B_specific_loss" if b_loss else "C_specific_loss" if c_loss else "B_new_wrong_confident_or_blank" if b_bad else "no_divergence"
        cats.setdefault(cat, []).append(k)
    sel = []
    for cat in ("B_specific_loss", "C_specific_loss", "B_new_wrong_confident_or_blank"):
        sel += [(cat, k) for k in sorted(cats.get(cat, []))]
    sel = sel[:6]
    if len(sel) < 6:
        rest = sorted(cats.get("no_divergence", []), key=lambda k: (-(prow[k]["contact_px"]["mid"] + prow[k]["contact_px"]["last"]), k))
        sel += [("no_divergence", k) for k in rest[: 6 - len(sel)]]
    assert 0 < len(sel) <= 6
    pan.mkdir(parents=True)
    man = []
    cgm.SCENE = "device"
    W = 768 * 3 + 8
    for n, (cat, k) in enumerate(sel, 1):
        pr = prow[k]
        o = cgm.render_cert(pr["seed"])
        geo = sp.b_geometry(o)
        rng = pr["range"]
        soft_b = sp.rect_soft(o["panel"].shape, geo["cx"], geo["cy"], geo["L"], geo["wdt"], geo["t"], ang=geo["angle"])
        r76 = [int(v) for v in rng[:4]]
        inbox = np.zeros(o["panel"].shape, bool)
        inbox[r76[1]:r76[3], r76[0]:r76[2]] = True
        cpos = sp.place_c(soft_b, sp.glass_mask(o["panel"].shape, o["glass_quad"]), sp.exclusion_mask(o, sp.element_rects_frame(o)), geo["e"], geo["n"], inbox)
        assert cpos is not None and (cpos[0], cpos[1], cpos[2]) == (pr["c"]["dx"], pr["c"]["dy"], pr["c"]["zone"]), "C 위치가 짝 기록과 다르다"
        soft_c = sp.shift_soft(soft_b, cpos[0], cpos[1])
        gm = sp.glucose_stroke_mask(o).astype(np.uint8)
        tiles, checks = [], dict(png_roundtrip_identical=None, tiles_pixel_identical_outside_overlay=True, overlay_counts={}, tile_shapes_equal=True)
        cks = (("B20K_256", "256", (wp.H_IN, wp.W_IN), 3), ("R20K_384", "384", (w74.H74, w74.W74), 2))
        parts = []
        txt = {}
        for ck, sn, size, kf in cks:
            c = by[k][ck]
            txt[ck] = {arm: (c[arm]["text"], c[arm]["conf"], c[arm]["kind"], c[arm]["wrong_confident"]) for arm in "ABC"}
            line = "  ".join(f"{arm} '{txt[ck][arm][0]}' {txt[ck][arm][1]:.3f}" + ("*" if txt[ck][arm][3] else "") for arm in "ABC") + "   (* = wrong-confident)"
            parts.append(header([f"{ck} input {sn}: A original | B shadow over digits | C same shadow, control ({pr['c']['zone']})", line], W))
            row = []
            for arm, soft in (("A", None), ("B", soft_b), ("C", soft_c)):
                u8 = to_u8(arrs[f"{arm.lower()}{sn}"][pos[k]])
                tile = up(u8, kf)
                m_in = cv2.resize(gm[r76[1]:r76[3], r76[0]:r76[2]], size, interpolation=cv2.INTER_NEAREST)
                n_red = overlay(tile, m_in, kf, RED)
                n_cyan = 0
                if soft is not None:
                    s_in = cv2.resize((soft[r76[1]:r76[3], r76[0]:r76[2]] > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
                    n_cyan = overlay(tile, s_in, kf, CYAN)
                # 붙임 검사: 표시 픽셀 밖은 입력 텐서의 8비트 왕복과 픽셀 단위 동치
                pure = up(u8, kf)
                marked = (tile == np.array(RED, np.uint8)).all(axis=2) | (tile == np.array(CYAN, np.uint8)).all(axis=2)
                same = bool(np.array_equal(tile[~marked], pure[~marked]) and np.array_equal(cv2.cvtColor(pure, cv2.COLOR_BGR2GRAY)[::kf, ::kf], u8))
                checks["tiles_pixel_identical_outside_overlay"] = checks["tiles_pixel_identical_outside_overlay"] and same
                checks["overlay_counts"][f"{ck}_{arm}"] = dict(stroke_ring_px=n_red, shadow_ring_px=n_cyan)
                row.append(tile)
            checks["tile_shapes_equal"] = checks["tile_shapes_equal"] and len({t.shape for t in row}) == 1
            gap = np.full((row[0].shape[0], 4, 3), 60, np.uint8)
            parts.append(np.hstack([row[0], gap, row[1], gap, row[2]]))
        b, cinfo = pr["b"], pr["c"]
        parts.insert(0, header([f"{n}/{len(sel)} [{cat}] scene i={k} seed={pr['seed']} value={pr['value']} contact={pr['contact']} core-stroke-px mid={pr['contact_px']['mid']} last={pr['contact_px']['last']}",
                                f"shadow: depth<=15% width={pr['geo']['wdt']:.1f}px(18% band) kernel={pr['geo']['t']} length={pr['geo']['L']:.1f}px | control C: {cinfo['zone']} dx={cinfo['dx']} dy={cinfo['dy']} | A/B/C identical crop+resize"], W))
        h = sum(p.shape[0] for p in parts) + 6 * (len(parts) - 1)
        img = np.full((h, W, 3), 60, np.uint8)
        y = 0
        for p in parts:
            img[y:y + p.shape[0]] = p
            y += p.shape[0] + 6
        png = pan / f"{n}_{cat}_i{k}.png"
        assert cv2.imwrite(str(png), img), png
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        checks["png_roundtrip_identical"] = bool(np.array_equal(back, img))
        man.append(dict(k=n, i=k, category=cat, seed=pr["seed"], value=pr["value"], profile=pr["profile"], inverted=pr["inverted"], digit_n=pr["digit_n"],
                        contact=pr["contact"], contact_px=pr["contact_px"], c_zone=cinfo["zone"], c_shift=[cinfo["dx"], cinfo["dy"]],
                        geo=pr["geo"], b=b, c=cinfo, equivalence=pr["equivalence"], readings=txt,
                        crops_sha256={arm: pr[f"sha_{arm}"] for arm in ("a256", "b256", "c256", "a384", "b384", "c384")},
                        file=png.name, width=int(img.shape[1]), height=int(img.shape[0]), sha256=sha(png), checks=dict(checks)))
        print(f"  {n}/{len(sel)} [{cat}] i={k} value={pr['value']} | B20K A'{txt['B20K_256']['A'][0]}' B'{txt['B20K_256']['B'][0]}' C'{txt['B20K_256']['C'][0]}' | "
              f"R20K A'{txt['R20K_384']['A'][0]}' B'{txt['R20K_384']['B'][0]}' C'{txt['R20K_384']['C'][0]}' | {img.shape[1]}x{img.shape[0]} | 검사 {checks['png_roundtrip_identical']} "
              f"{checks['tiles_pixel_identical_outside_overlay']} {checks['tile_shapes_equal']} 표시 {checks['overlay_counts']}", flush=True)
    mres = dict(rule="prereg75_settings panels 규칙 — ①B 특이 상실 ②C 특이 상실 ③B 새 오답 확신·빈 출력 ④획 접촉 픽셀 큰 순, 층 안 i 오름차순, 최대 6장",
                category_counts={c_: len(v) for c_, v in cats.items()}, selected=[dict(category=c_, i=k) for c_, k in sel], n=len(man), rows=man,
                colors=dict(stroke_ring=RED, shadow_support_ring=CYAN),
                layout="머리글(장면·정답·층·그림자 기하·C 위치) → 72차 B20K 256×160 A|B|C 3배 → 74차 R20K 384×240 A|B|C 2배. 획 테두리 빨강·그림자 지지집합 테두리 청록. 캡션 판독문은 저장 행",
                all_checks_ok=bool(man) and all(r["checks"]["png_roundtrip_identical"] and r["checks"]["tiles_pixel_identical_outside_overlay"] and r["checks"]["tile_shapes_equal"] for r in man),
                smoke=bool(args.smoke_name), hash_bindings=dict(script_sha256=sha(Path(__file__)), eval75_json=sha(src / f"eval75{sfx}.json"), pairs75_json=sha(src / f"pairs75{sfx}.json"),
                                   pairs75_npz=sha(src / f"pairs75{sfx}.npz"), rows75=sha(src / f"rows75{sfx}.jsonl"), shadow_pairs75=sha(HERE / "shadow_pairs75.py")),
                seconds=round(time.perf_counter() - T0, 1))
    (pan / "manifest.json").write_text(json.dumps(mres, ensure_ascii=False, indent=2), encoding="utf-8")
    print("판", len(man), "장 · 자동 검사 전부", mres["all_checks_ok"], "| manifest", sha(pan / "manifest.json")[:16], f"{mres['seconds']}s", "| 층", mres["category_counts"])
    raise SystemExit(0 if mres["all_checks_ok"] else 3)


if __name__ == "__main__":
    main()
