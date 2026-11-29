"""75차 기하 조사 — 봉인 전, 보호 280 장면의 유리·밴드·글리프·주변 요소 기하와 B/C 배치 가능성을 재본다(모델 추론 0·판독값 0).
봉인 설정(커널·길이·접촉 규칙)의 근거 자료. 판독값은 쓰지 않으므로 적격 선택에 팔의 판독이 들어가지 않는다.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_survey75.py [--name survey_v2]
출력 _diag/shadow_effect75_20261129/<name>/survey75.json
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import certify_glyph_masks as cgm
import shadow_pairs75 as sp75
import synth_lcd
import wide_lcd_pool_72 as wp

D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
ROOT75 = HERE / "_diag" / "shadow_effect75_20261129"
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()
q = lambda v: ({k: round(float(x), 2) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))} if len(v) else None)
# 봉인 후보 기하 — (이름, 커널 비율, 길이 계수) 격자 (판독 없이 기하만 본다)
CONFIGS = [("L10", 0.12, 1.0), ("L08", 0.12, 0.8), ("L06", 0.12, 0.6), ("L05", 0.12, 0.5), ("L04", 0.12, 0.4), ("L10_t08", 0.08, 1.0)]   # --config 로 하나만 고를 수 있다


def streak_asis_evidence():
    """기존 add_shadow_streak 을 고정 rng 로 불러 본 증거(각도별 면적·최대 감쇠) — 합성기 결함 기록용."""
    class R:
        def __init__(s, v):
            s.v, s.n = list(v), 0

        def uniform(s, a, b):
            s.n += 1
            return s.v[s.n - 1]
    out = []
    for ang in (0.0, 45.0, 90.0, 135.0):
        img = np.full((600, 600), 200, np.uint8)
        L, wdt, k, t = 120.0, 36.0, 0.15, 23.0
        d = 280.0 * 2 ** 0.5
        r = R([L / d, wdt / 280.0, ang, 300.0, 300.0, k, t])
        o, soft = synth_lcd.add_shadow_streak(img, r, (160, 160, 440, 440), ink=None, return_field=True)
        out.append(dict(ang=ang, calls=r.n, max_atten=round(float(soft.max()), 6), support_px=int((soft > 0).sum()), changed_px=int((o != img).sum())))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="survey_v2")
    ap.add_argument("--config", default="", help="이름이 같은 기하 하나만(빈 문자열이면 전부)")
    args = ap.parse_args()
    out_dir = ROOT75 / args.name
    if out_dir.exists():
        raise SystemExit(f"{out_dir} 이 이미 있다 — 덮어쓰지 않는다.")
    cv2.setNumThreads(1)
    cgm.SCENE = "device"
    rows = [r for r in json.loads((D72 / "pool" / "wide_pool.json").read_text(encoding="utf-8"))["rows"] if r["split"] == "val"]
    meta_rows = {m["i"]: m for m in json.loads((wp.POOL_DIR / "pool.json").read_text(encoding="utf-8"))["rows"]}   # 25차 스케일 풀 — gt_box_orig·값
    if args.config:
        CONFIGS[:] = [c_ for c_ in CONFIGS if c_[0] == args.config]
        assert CONFIGS, args.config
    t_frac0, l_frac0 = sp75.T_FRAC, sp75.L_FRAC
    out = []
    for r in rows:
        o = cgm.render_cert(r["seed"])
        gray = np.ascontiguousarray(o["panel"])
        box = sp75.quad_bbox(o["quad"])
        gb = sp75.quad_bbox(o["glass_quad"])
        gl = sp75.glyph_boxes(o)
        rects = sp75.element_rects_frame(o)
        glass = sp75.glass_mask(gray.shape, o["glass_quad"])
        excl = sp75.exclusion_mask(o, rects)
        gx = np.array([g["xc"] for g in gl]); gy = np.array([(g["ymin"] + g["ymax"]) / 2 for g in gl])
        tilt = float(np.polyfit(gx, gy, 1)[0]) if len(gl) >= 2 else None
        rec = dict(i=r["i"], seed=r["seed"], value=o["label"], value_eq=bool(o["label"] == r["value"] == str(meta_rows[r["i"]]["value"])), profile=o["profile"],
                   inverted=bool(o["inverted"]), c_deg=o["c_deg"], W=o["W"], H=o["H"], gray_eq=bool(sha_bytes(gray.tobytes()) == r["gray_sha256"]),
                   band_eq=bool(np.allclose(box, meta_rows[r["i"]]["gt_box_orig"], atol=1e-6)), range_eq=bool(list(wp.wide_range(gray.shape, box)[:4]) == list(r["range"])),
                   band_box=[round(v, 2) for v in box], glass_bbox=[round(v, 2) for v in gb], band_w=round(box[2] - box[0], 2), band_h=round(box[3] - box[1], 2),
                   margin=dict(left=round(box[0] - gb[0], 2), right=round(gb[2] - box[2], 2), top=round(box[1] - gb[1], 2), bottom=round(gb[3] - box[3], 2)),
                   n_glyphs=len(gl), tilt_dx_dy=round(tilt, 4) if tilt is not None else None,
                   glyphs=[dict(ch=g["ch"], xmin=g["xmin"], xmax=g["xmax"], ymin=g["ymin"], ymax=g["ymax"], npx=g["npx"], feat=g["feat"]) for g in gl],
                   rects=[dict(kind=x["kind"], bbox=[round(v, 1) for v in x["bbox"]]) for x in rects],
                   band_shadow=int(o["band_shadow"]), band_reflect=int(o["band_reflect"]), glare_n=len(o["glare"] or []), configs={})
        gm = sp75.glucose_stroke_mask(o)
        for name, tf, lf in CONFIGS:
            sp75.T_FRAC, sp75.L_FRAC = tf, lf
            geo = sp75.b_geometry(o)
            if geo is None:
                rec["configs"][name] = None
                continue
            b_img, soft_b = sp75.make_b(gray, o, geo)
            sup = soft_b > 0
            core = soft_b >= sp75.CORE_FRAC * sp75.K_DEPTH
            ys, xs = np.nonzero(sup)
            a, b2 = gl[-2], gl[-1]
            ma, mb = sp75.glyph_mask(o, a), sp75.glyph_mask(o, b2)
            inbox = np.zeros(gray.shape, bool)
            inbox[r["range"][1]:r["range"][3], r["range"][0]:r["range"][2]] = True
            c = sp75.place_c(soft_b, glass, excl, geo["e"], geo["n"], inbox)
            cc = dict(dx=c[0], dy=c[1], zone=c[2]) if c else None
            if c:
                soft_c = sp75.shift_soft(soft_b, c[0], c[1])
                supc = soft_c > 0
                cc.update(area_rel_diff=float(abs(soft_c.sum() - soft_b.sum()) / soft_b.sum()), max_abs_diff=float(abs(soft_c.max() - soft_b.max())),
                          in_glass=bool(not (supc & ~glass).any()), touch_excl=bool((supc & excl).any()))
            rec["configs"][name] = dict(
                angle=round(geo["angle"], 2), cx=round(geo["cx"], 2), cy=round(geo["cy"], 2), L=round(geo["L"], 2), wdt=round(geo["wdt"], 2), t=int(geo["t"]), gap_px=geo["gap_px"],
                b=dict(max_atten=round(float(soft_b.max()), 6), area=round(float(soft_b.sum()), 4), support_px=int(sup.sum()),
                       support_bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
                       in_glass=bool(not (sup & ~glass).any()), changed_px=int((b_img != gray).sum()), changed_outside_support=int(((b_img != gray) & ~sup).sum()),
                       core_px_mid=int((core & ma).sum()), core_px_last=int((core & mb).sum()), support_px_mid=int((sup & ma).sum()), support_px_last=int((sup & mb).sum()),
                       overlap_rect_kinds=sorted({x["kind"] for x in rects if (sup & sp75.rects_mask(gray.shape, [x])).any()}),
                       overlap_other_glyph_px=int((sup & gm & ~ma & ~mb).sum())), c=cc)
        sp75.T_FRAC, sp75.L_FRAC = t_frac0, l_frac0
        out.append(rec)
        if len(out) % 40 == 0:
            print(f"survey {len(out)}/{len(rows)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    ok = [x for x in out if x["configs"][CONFIGS[0][0]] is not None]
    summ = dict(
        n=len(out), gray_eq=sum(x["gray_eq"] for x in out), band_eq=sum(x["band_eq"] for x in out), range_eq=sum(x["range_eq"] for x in out), value_eq=sum(x["value_eq"] for x in out),
        inverted=sum(x["inverted"] for x in out), profile=dict(Counter(x["profile"] for x in out)), digit_n=dict(Counter(len(x["value"]) for x in out)),
        n_glyphs=dict(Counter(x["n_glyphs"] for x in out)),
        band_w=q([x["band_w"] for x in ok]), band_h=q([x["band_h"] for x in ok]),
        margin={k: q([x["margin"][k] for x in ok]) for k in ("left", "right", "top", "bottom")},
        tilt=q([abs(x["tilt_dx_dy"]) for x in ok if x["tilt_dx_dy"] is not None]),
        existing_effects=dict(band_shadow=sum(x["band_shadow"] for x in ok), band_reflect=sum(x["band_reflect"] for x in ok), glare_any=sum(1 for x in ok if x["glare_n"])),
        rect_kinds=dict(Counter(r["kind"] for x in ok for r in x["rects"])), per_config={})
    for name, tf, lf in CONFIGS:
        cs = [x["configs"][name] for x in out if x["configs"][name] is not None]
        summ["per_config"][name] = dict(
            t_frac=tf, l_frac=lf, n=len(cs), t=dict(Counter(c["t"] for c in cs)),
            b_max_atten=dict(Counter(c["b"]["max_atten"] for c in cs)),
            b_in_glass=sum(c["b"]["in_glass"] for c in cs), b_changed_outside_support=sum(c["b"]["changed_outside_support"] for c in cs),
            b_contact_both=sum(1 for c in cs if c["b"]["core_px_mid"] >= sp75.CONTACT_MIN and c["b"]["core_px_last"] >= sp75.CONTACT_MIN),
            b_contact_any=sum(1 for c in cs if max(c["b"]["core_px_mid"], c["b"]["core_px_last"]) >= sp75.CONTACT_MIN),
            b_support_contact_both=sum(1 for c in cs if c["b"]["support_px_mid"] > 0 and c["b"]["support_px_last"] > 0),
            eligible_any=sum(1 for c in cs if c["b"]["in_glass"] and c["c"] and max(c["b"]["core_px_mid"], c["b"]["core_px_last"]) >= sp75.CONTACT_MIN and not c["b"]["overlap_rect_kinds"]),
            eligible_any_zone=dict(Counter(c["c"]["zone"] for c in cs if c["b"]["in_glass"] and c["c"] and max(c["b"]["core_px_mid"], c["b"]["core_px_last"]) >= sp75.CONTACT_MIN and not c["b"]["overlap_rect_kinds"])),
            b_overlap_rect_scenes=sum(1 for c in cs if c["b"]["overlap_rect_kinds"]), b_overlap_rect_kinds=dict(Counter(k for c in cs for k in c["b"]["overlap_rect_kinds"])),
            b_overlap_other_glyph_scenes=sum(1 for c in cs if c["b"]["overlap_other_glyph_px"] > 0),
            c_found=sum(1 for c in cs if c["c"]), c_zone=dict(Counter(c["c"]["zone"] for c in cs if c["c"])),
            c_area_eq_all=all(c["c"]["area_rel_diff"] <= sp75.AREA_REL_TOL and c["c"]["max_abs_diff"] <= sp75.MAX_ABS_TOL for c in cs if c["c"]),
            c_in_glass_all=all(c["c"]["in_glass"] for c in cs if c["c"]), c_touch_excl=sum(1 for c in cs if c["c"] and c["c"]["touch_excl"]),
            eligible=sum(1 for c in cs if c["b"]["in_glass"] and c["c"] and c["b"]["core_px_mid"] >= sp75.CONTACT_MIN and c["b"]["core_px_last"] >= sp75.CONTACT_MIN),
            eligible_zone=dict(Counter(c["c"]["zone"] for c in cs if c["b"]["in_glass"] and c["c"] and c["b"]["core_px_mid"] >= sp75.CONTACT_MIN and c["b"]["core_px_last"] >= sp75.CONTACT_MIN)),
            c_shift_px=q([float(np.hypot(c["c"]["dx"], c["c"]["dy"])) for c in cs if c["c"]]),
            core_px_mid=q([c["b"]["core_px_mid"] for c in cs]), core_px_last=q([c["b"]["core_px_last"] for c in cs]),
            gap_frac=q([c["gap_px"] / x["band_w"] for x, c in zip(out, [x["configs"][name] for x in out]) if c is not None]))
    summ["streak_asis_evidence"] = streak_asis_evidence()
    summ["seconds"] = round(time.perf_counter() - T0, 1)
    out_dir.mkdir(parents=True)
    (out_dir / "survey75.json").write_text(json.dumps(dict(scope="75차 기하 조사(봉인 전, 추론 0)", configs=CONFIGS, summary=summ, rows=out), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, default=str), flush=True)


T0 = time.perf_counter()

if __name__ == "__main__":
    main()
