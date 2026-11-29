"""77차 짝 생성 (카드 AC#1·AC#2, 2026-11-29) — 76차 shadow_build76.build_one 의 검사를 그대로 두고 C 위치 탐색만 바꾼다.
76차 적격 22장은 76차 의 4방향 탐색으로 다시 계산해 기록(위치·크롭 해시)과 같은지 확인하고, 76차 E7(C 자리 없음) 254장은 정수 이동 전체(FFT 상관)에서
고정 순서 (dx²+dy², dy, dx) 로 최초 적격 C 를 고른 뒤 직접 픽셀 검사를 거친다. 대표 장면 6장은 FFT 없는 독립 전수 탐색과 집합이 같은지 본다(관문).
나머지 장면(76차 E7b 3·E6 단독 1)은 대상 밖 — 76차 기록을 그대로 싣는다. 판독값은 쓰지 않는다(기하·픽셀만).
설정·규칙은 prereg77_settings.json (봉인) 그대로. 사용(assets_dev/train, melotts):
C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_build77.py [--smoke --limit N --name smoke]
출력 _diag/shadow_fullplacement77_20261129/ — pairs77.npz·pairs77.json(gate 포함). 관문 실패는 기록만 남기고 종료 코드 3.
"""
import argparse
import hashlib
import json
import platform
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
import shadow_pairs75 as sp
import shadow_profile76 as s76
import shadow_fullplacement77 as f
import wide_lcd_pool_72 as wp
import wide_lcd_pool_74 as w74
import eval_wide_glyph_72 as e72
import compare_scale_2k as cs

SETTINGS = f.SETTINGS
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D74 = HERE / "_diag" / "wide_lcd_resolution74_20261128"
SCALE = HERE / "_diag" / "scale_pool_20261123"
ROOT77 = HERE / "_diag" / "shadow_fullplacement77_20261129"
ROOT76 = HERE / "_diag" / "shadow_profile76_20261129"
ROOT75 = HERE / "_diag" / "shadow_effect75_20261129"
SIZES = dict(s256=(wp.H_IN, wp.W_IN), s384=(w74.H74, w74.W74))     # (H, W)
MIN_N = 60
N_REP = 3
T0 = time.perf_counter()
sha_file = e72.sha_file
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
q = lambda v: ({k: round(float(x), 4) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))} if len(v) else None)
CODE_FILES = ("shadow_pairs75.py", "shadow_profile76.py", "shadow_fullplacement77.py", "shadow_build77.py", "shadow_eval77.py", "recount77.py", "make_panels77.py")


def code_bindings(prereg):
    files = {k: sha_file(HERE / v["path"]) for k, v in prereg["inputs"].items()}
    live = dict(SETTINGS, C_ORDER=list(SETTINGS["C_ORDER"]))
    return dict(settings_eq_live=bool(live == prereg["settings"]), inputs_eq=bool(files == {k: v["sha256"] for k, v in prereg["inputs"].items()}),
                engine_eq_75=bool(sha_file(HERE / "shadow_pairs75.py") == J(ROOT75 / "pairs75.json")["hash_bindings"]["code"]["shadow_pairs75.py"]),
                prereg77_settings_sha256=sha_file(ROOT77 / "prereg77_settings.json"), prereg_inputs=prereg["inputs"],
                code={k: sha_file(HERE / k) for k in CODE_FILES if (HERE / k).is_file()})


def build_one77(row, meta, pool, sx, sy, so, c72, c74, pos72, pos74, r76):
    i = row["i"]
    mode = "kept_76" if r76.get("eligible") else ("full_search" if "E7_no_control_position" in r76["reasons"] else "unchanged_76_out_of_scope")
    o = cgm.render_cert(row["seed"])
    gray = np.ascontiguousarray(o["panel"])
    reasons = []
    box = sp.quad_bbox(o["quad"])
    rng = wp.wide_range(gray.shape, box)
    original = np.ascontiguousarray(pool.gray(i))
    orig_eq = bool(original.shape == gray.shape and np.array_equal(original, gray))
    e1 = bool(sha_bytes(gray.tobytes()) == row["gray_sha256"] and np.allclose(box, meta["gt_box_orig"], atol=1e-6)
              and rng is not None and list(rng[:4]) == list(row["range"]) and o["label"] == row["value"] == str(meta["value"]))
    if not e1:
        reasons.append("E1_repro")
    if not orig_eq:
        reasons.append("E1_stored_original_not_equal")
    PX0, PY0, PX1, PY1 = rng[:4]
    gm = sp.glucose_stroke_mask(o)
    ys, xs = np.nonzero(gm)
    o0, o1 = so[i], so[i + 1]
    e2 = bool(sorted(zip(xs.tolist(), ys.tolist())) == sorted(zip(sx[o0:o1].tolist(), sy[o0:o1].tolist())) and row["label_valid"] and row["last_digit_ok"])
    if not e2:
        reasons.append("E2_strokes")
    base = original if orig_eq else gray
    a256, a384 = wp.wide_crop(base, rng), w74.crop74(base, rng)
    a256_eq = bool(np.array_equal(a256, c72[pos72[i]]))
    a384_eq = bool(np.array_equal(a384, c74[pos74[i]]))
    rec = dict(i=i, seed=row["seed"], value=row["value"], profile=o["profile"], inverted=bool(o["inverted"]), digit_n=len(str(row["value"])),
               time_or_date_included=bool(e72.td_of(row)), range=list(rng[:4]), rot=row["rot"], source=mode,
               flags=dict(E1=e1, stored_original_eq=orig_eq, E2=e2, a256_eq=a256_eq, a384_eq=a384_eq), reasons=reasons)
    geo = sp.b_geometry(o)
    if geo is None:
        rec.update(eligible=False, reasons=reasons + ["E3_no_geometry"])
        return rec, None
    glass = sp.glass_mask(gray.shape, o["glass_quad"])
    rects = sp.element_rects_frame(o)
    excl = sp.exclusion_mask(o, rects)
    inbox = np.zeros(gray.shape, bool)
    inbox[PY0:PY1, PX0:PX1] = True
    soft_b = s76.rect_soft(gray.shape, geo["cx"], geo["cy"], geo["L"], geo["wdt"], geo["t"], ang=geo["angle"])
    b_img = sp.apply_soft(base, soft_b)
    sup_b = soft_b > 0
    core = soft_b >= sp.CORE_FRAC * sp.K_DEPTH
    ga, gb = geo["glyphs"][-2], geo["glyphs"][-1]
    ma, mb = sp.glyph_mask(o, ga), sp.glyph_mask(o, gb)
    mid_px, last_px = int((core & ma).sum()), int((core & mb).sum())
    contact = "both" if (mid_px >= sp.CONTACT_MIN and last_px >= sp.CONTACT_MIN) else ("one" if max(mid_px, last_px) >= sp.CONTACT_MIN else None)
    e4 = bool(not (sup_b & ~glass).any())
    ovl = sorted({r["kind"] for r in rects if (sup_b & sp.rects_mask(gray.shape, [r])).any()})
    e6 = not ovl
    if not e4:
        reasons.append("E4_b_support_outside_glass")
    if contact is None:
        reasons.append("E5_no_stroke_contact")
    if not e6:
        reasons.append("E6_b_support_overlaps_element")
    g = dict(angle=round(geo["angle"], 3), cx=round(geo["cx"], 2), cy=round(geo["cy"], 2), L=round(geo["L"], 2), wdt=round(geo["wdt"], 2), t=int(geo["t"]),
             band_w=round(geo["band_w"], 2), band_h=round(geo["band_h"], 2), gap_px=geo["gap_px"], target=[ga["ch"], gb["ch"]], target_xc=[round(ga["xc"], 1), round(gb["xc"], 1)])
    binfo = dict(E4_in_glass=e4, overlap_rect_kinds=ovl, max_atten=round(float(soft_b.max()), 6), area=round(float(soft_b.sum()), 4),
                 support_px=int(sup_b.sum()), support_stroke_px=int((sup_b & gm).sum()), changed_px=int((b_img != base).sum()),
                 changed_outside_support=int(((b_img != base) & ~sup_b).sum()))
    if mode == "unchanged_76_out_of_scope":                      # 76차 E7b·E6 단독 — 대상 밖, 76차 기록 그대로
        rec.update(eligible=False, reasons=list(r76["reasons"]), geo=g, contact=contact, contact_px=dict(mid=mid_px, last=last_px), b=binfo, c=r76.get("c"))
        return rec, None
    n_adm, exh = None, None
    if mode == "kept_76":                                        # 76차 의 4방향 탐색 그대로 — 기록과 같아야 한다
        c = sp.place_c(soft_b, glass, excl, geo["e"], geo["n"], inbox)
    else:                                                        # 정수 이동 전체(FFT 상관) → 고정 순서 선택
        free = f.free_region(glass, inbox, excl)
        shifts = f.admissible_shifts(soft_b, free)
        n_adm = len(shifts)
        sel = f.select_shift(shifts)
        c = (sel[0], sel[1], "full_search") if sel else None
    if c is None:
        reasons.append("E7_no_control_position_full_search" if mode == "full_search" else "E7_no_control_position")
        rec.update(eligible=False, reasons=reasons, geo=g, contact=contact, contact_px=dict(mid=mid_px, last=last_px), b=binfo, n_admissible_shifts=n_adm)
        return rec, (soft_b, free) if mode == "full_search" else None
    dx, dy, zone = c
    soft_c = sp.shift_soft(soft_b, dx, dy)
    c_img = sp.apply_soft(base, soft_c)
    sup_c = soft_c > 0
    core_c = soft_c >= sp.CORE_FRAC * sp.K_DEPTH
    c_core_in = float((core_c & inbox).sum() / core_c.sum())
    c_sup_in = float((sup_c & inbox).sum() / sup_c.sum())
    c_in = bool(c_sup_in == 1.0 and not (sup_c & ~glass).any())
    v = f.verify_shift(soft_b, dx, dy, glass, inbox, excl)
    vp = f.passed(v)
    if c_sup_in < 1.0:
        reasons.append("E7b_c_support_outside_crop")
    if not vp:
        reasons.append("E7c_direct_check_failed")
    chg_b, chg_c = (b_img != base), (c_img != base)
    conf = dict(orig_b=int((chg_b & ~sup_b).sum()) == 0, orig_c=int((chg_c & ~sup_c).sum()) == 0)
    crops = dict(a256=a256, a384=a384)
    for name, (img, chg, sup) in (("b", (b_img, chg_b, sup_b)), ("c", (c_img, chg_c, sup_c))):
        for sn, size in SIZES.items():
            cr = wp.wide_crop(img, rng) if sn == "s256" else w74.crop74(img, rng)
            ok, n_chg, n_out = sp.changed_confined(chg, sup.astype(np.uint8), rng, size)
            conf[f"{name}_{sn}"] = bool(ok and n_chg > 0)
            crops[f"{name}{sn[1:]}"] = cr
            rec[f"{name}_{sn}_changed_px"] = n_chg
    area_rel = float(abs(soft_c.sum() - soft_b.sum()) / soft_b.sum())
    max_abs = abs(float(soft_c.max() - soft_b.max()))
    e8 = bool(area_rel <= sp.AREA_REL_TOL and max_abs <= sp.MAX_ABS_TOL and all(conf.values()))
    kb, kc = float(soft_b.max()), float(soft_c.max())
    e9 = bool(sp.K_DEPTH - sp.K_TOL <= kb <= sp.K_DEPTH + sp.K_HI_TOL and sp.K_DEPTH - sp.K_TOL <= kc <= sp.K_DEPTH + sp.K_HI_TOL)
    if not e8:
        reasons.append("E8_mask_or_change_region")
    if not e9:
        reasons.append("E9_max_attenuation")
    eligible = bool(e4 and contact is not None and e6 and c_in and e8 and e9 and e1 and orig_eq and e2 and (vp if mode == "full_search" else True))
    for key, arr in crops.items():
        rec[f"sha_{key}"] = sha_bytes(np.ascontiguousarray(arr, np.float32).tobytes())
    rec.update(eligible=eligible, reasons=reasons, geo=g, contact=contact, contact_px=dict(mid=mid_px, last=last_px), b=binfo,
               n_admissible_shifts=n_adm, direct_check=v, exhaustive_check=None,
               c=dict(dx=dx, dy=dy, zone=zone, shift_px=round(float(np.hypot(dx, dy)), 2), core_in_crop=round(c_core_in, 6), support_in_crop=round(c_sup_in, 6),
                      max_atten=round(kc, 6), area=round(float(soft_c.sum()), 4), support_px=int(sup_c.sum()), support_stroke_px=int((sup_c & gm).sum()),
                      in_glass=bool(not (sup_c & ~glass).any()), touch_exclusion=bool((sup_c & excl).any()), changed_px=int(chg_c.sum()),
                      changed_outside_support=int((chg_c & ~sup_c).sum())),
               equivalence=dict(area_rel_diff=area_rel, max_abs_diff=max_abs, confinement=conf), crops=crops)
    return rec, (soft_b, f.free_region(glass, inbox, excl)) if mode == "full_search" else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--name", default="smoke")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cgm.SCENE = "device"
    out = ROOT77 / (args.name if args.smoke else "")
    stem = "pairs77_smoke" if args.smoke else "pairs77"
    if (out / f"{stem}.json").exists():
        raise SystemExit("출력이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    prereg = J(ROOT77 / "prereg77_settings.json")
    cb = code_bindings(prereg)
    p76 = {int(r["i"]): r for r in J(ROOT76 / "pairs76.json")["rows"]}
    rows = [r for r in J(D72 / "pool" / "wide_pool.json")["rows"] if r["split"] == "val"]
    rows = rows[: args.limit] if args.smoke else rows
    meta = {m["i"]: m for m in J(SCALE / "pool.json")["rows"]}
    pool = cs.Pool(SCALE)
    zi = np.load(SCALE / "pool_inputs.npz")
    sx, sy, so = zi["stroke_xs"], zi["stroke_ys"], zi["stroke_offsets"]
    z72, z74 = np.load(D72 / "pool" / "wide_inputs.npz"), np.load(D74 / "pool" / "wide_inputs74.npz")
    c72, c74 = z72["crops"], z74["crops"]                                    # NpzFile 멤버는 1회만 읽는다
    pos72 = {int(v): k for k, v in enumerate(z72["idx"])}
    pos74 = {int(v): k for k, v in enumerate(z74["idx"])}
    recs, keep = [], {}
    for n, r in enumerate(rows, 1):
        rec, arrays = build_one77(r, meta[r["i"]], pool, sx, sy, so, c72, c74, pos72, pos74, p76[r["i"]])
        if arrays is not None:
            keep[rec["i"]] = arrays
        recs.append(rec)
        if n % 40 == 0 or n == len(rows):
            print(f"built {n}/{len(rows)} eligible {sum(1 for x in recs if x.get('eligible'))} {round(time.perf_counter() - T0, 1)}s", flush=True)
    # ── 대표 장면 독립 전수 검산: 적격 이동 있는 장면 i 오름차순 3 · 없는 장면 i 오름차순 3 ──
    fs = [x for x in recs if x.get("source") == "full_search" and "n_admissible_shifts" in x]
    has = sorted((x for x in fs if x["n_admissible_shifts"] > 0), key=lambda x: x["i"])[:N_REP]
    non = sorted((x for x in fs if x["n_admissible_shifts"] == 0), key=lambda x: x["i"])[:N_REP]
    exh_rows = []
    for x in has + non:
        soft_b, free = keep[x["i"]]
        ex = f.exhaustive_shifts(soft_b, free)                     # FFT 없는 독립 전수 탐색
        ff = f.admissible_shifts(soft_b, free)                      # FFT 후보 (다시 계산)
        equal = bool(ex == ff and len(ex) == x["n_admissible_shifts"] and ((f.select_shift(ex) == (x["c"]["dx"], x["c"]["dy"])) if x.get("c") else True))
        x["exhaustive_check"] = dict(exhaustive_n=len(ex), fft_n=len(ff), recorded_n=x["n_admissible_shifts"], equal=equal, is_representative=True)
        exh_rows.append(dict(i=x["i"], has_admissible=bool(x.get("c")), exhaustive_n=len(ex), fft_n=len(ff), equal=equal))
        print(f"  전수 검산 i={x['i']} fft {x['n_admissible_shifts']} exhaustive {len(ex)} equal {equal}", flush=True)
    el = [x for x in recs if x.get("eligible")]
    kept = [x for x in el if x["source"] == "kept_76"]
    new = [x for x in el if x["source"] == "full_search"]
    # ── 76차 유지 장면: 위치·크롭 해시 = 76차 기록 ──
    kept_eq = all((x["c"]["dx"], x["c"]["dy"], x["c"]["zone"]) == (p76[x["i"]]["c"]["dx"], p76[x["i"]]["c"]["dy"], p76[x["i"]]["c"]["zone"])
                  and all(x[f"sha_{k}"] == p76[x["i"]][f"sha_{k}"] for k in ("a256", "b256", "c256", "a384", "b384", "c384")) for x in kept)
    arrays = {}
    if el:
        cr = [x.pop("crops") for x in el]
        arrays = {k: np.stack([c[k] for c in cr]).astype(np.float32) for k in ("a256", "b256", "c256", "a384", "b384", "c384")}
        arrays["idx"] = np.array([x["i"] for x in el], np.int64)
    for x in recs:
        x.pop("crops", None)
    np.savez_compressed(out / f"{stem}.npz", **arrays)
    fl = lambda key: sum(1 for x in recs if x["flags"].get(key) is True)
    with_c = [x for x in fs if x.get("c")]
    gate = dict(settings_eq_live=cb["settings_eq_live"], inputs_eq_prereg=cb["inputs_eq"], engine_eq_75=cb["engine_eq_75"], n_scenes=len(recs),
                n_eligible=len(el), n_kept_76=len(kept), n_new_full_search=len(new), min_eligible_60=bool(len(el) >= MIN_N) if not args.smoke else None,
                kept_76_positions_and_crops_equal=bool(kept) and kept_eq, exhaustive_all_equal=all(r["equal"] for r in exh_rows) and len(exh_rows) > 0,
                direct_check_pass_all=all(f.passed(x["direct_check"]) for x in new),
                E1_all=fl("E1") == len(recs), stored_original_eq_all=fl("stored_original_eq") == len(recs), E2_all=fl("E2") == len(recs),
                a256_eq_stored_all=fl("a256_eq") == len(recs), a384_eq_stored_all=fl("a384_eq") == len(recs))
    gate["passed"] = bool(gate["settings_eq_live"] and gate["inputs_eq_prereg"] and gate["engine_eq_75"] and gate["E1_all"] and gate["stored_original_eq_all"]
                          and gate["E2_all"] and gate["a256_eq_stored_all"] and gate["a384_eq_stored_all"] and gate["exhaustive_all_equal"] and gate["direct_check_pass_all"]
                          and (not kept or kept_eq))
    summ = dict(
        n_scenes=len(recs), n_eligible=len(el), n_kept_76=len(kept), n_new_full_search=len(new), n_full_search_scenes=len(fs),
        full_search_has_admissible_shift=sum(1 for x in fs if x["n_admissible_shifts"] > 0),
        full_search_no_shift=sum(1 for x in fs if x["n_admissible_shifts"] == 0),
        new_eligible_with_c_but_excluded=[dict(i=x["i"], reasons=x["reasons"]) for x in with_c if not x.get("eligible")],
        exclusion_reasons=dict(Counter(k for x in recs for k in x["reasons"])), reasons_overlap_note="한 장면에 둘 이상 이유가 될 수 있다",
        source_counts=dict(Counter(x["source"] for x in recs)),
        n_admissible_shifts=q([x["n_admissible_shifts"] for x in fs if x["n_admissible_shifts"] > 0]),
        new_shift_px=q([x["c"]["shift_px"] for x in new]), new_zone=dict(Counter(x["c"]["zone"] for x in new)),
        exhaustive_representatives=exh_rows,
        contact=dict(Counter(x["contact"] for x in el)), contact_new=dict(Counter(x["contact"] for x in new)),
        c_zone_new=dict(Counter(x["c"]["zone"] for x in new)), inverted_eligible=sum(1 for x in el if x["inverted"]), digit_n_eligible=dict(Counter(x["digit_n"] for x in el)),
        b_max_atten=dict(Counter(x["b"]["max_atten"] for x in el)), c_max_atten=dict(Counter(x["c"]["max_atten"] for x in el)),
        c_support_stroke_px_max=max((x["c"]["support_stroke_px"] for x in el), default=None),
        new_bc_equivalence=dict(area_rel_diff_max=max((x["equivalence"]["area_rel_diff"] for x in new), default=None), max_abs_diff_max=max((x["equivalence"]["max_abs_diff"] for x in new), default=None)),
        changed_px=dict(b256=q([x["b_s256_changed_px"] for x in el]), b384=q([x["b_s384_changed_px"] for x in el]), c256=q([x["c_s256_changed_px"] for x in el]), c384=q([x["c_s384_changed_px"] for x in el])),
        wdt_over_crop_w_256=q([x["geo"]["wdt"] * wp.W_IN / (x["range"][2] - x["range"][0]) for x in el]),
        cspace76_comparison=dict(note="cspace76 의 has_space 40장은 기하 후보 수 — 그중 전 위치 탐색으로 C 가 생기고 적격이 된 수",
                                 cspace_has_space=[int(r["i"]) for r in J(ROOT76 / "cspace76.json")["rows"] if r["has_space"]],
                                 has_space_now_with_C=sum(1 for x in fs if x["n_admissible_shifts"] > 0 and x["i"] in {int(r["i"]) for r in J(ROOT76 / "cspace76.json")["rows"] if r["has_space"]}),
                                 has_space_now_eligible=sum(1 for x in new if x["i"] in {int(r["i"]) for r in J(ROOT76 / "cspace76.json")["rows"] if r["has_space"]})),
        with_76=dict(n_eligible_76=sum(1 for x in p76.values() if x.get("eligible")), kept=len(kept), new=len(new), new_ids=sorted(x["i"] for x in new)))
    rec = dict(scope="77차 짝 생성 — 76차 프로파일 고정, C 위치 탐색 누락만 해소(정수 이동 전체)", smoke=bool(args.smoke), settings=SETTINGS,
               created=time.strftime("%Y-%m-%d %H:%M:%S"), gate=gate, summary=summ, hash_bindings=cb, rows=recs, seconds=round(time.perf_counter() - T0, 1),
               environment=dict(python=platform.python_version(), cv2=cv2.__version__, numpy=np.__version__),
               outputs=dict(pairs_npz=sha_file(out / f"{stem}.npz") if arrays else None))
    e72.write_json(out / f"{stem}.json", rec)
    print(json.dumps(dict(gate=gate, n_eligible=len(el), kept=len(kept), new=len(new), full_search=len(fs), has_shift=summ["full_search_has_admissible_shift"],
                          no_shift=summ["full_search_no_shift"], new_with_c_excluded=summ["new_eligible_with_c_but_excluded"], new_shift_px=summ["new_shift_px"],
                          exhaustive=exh_rows, cspace=summ["cspace76_comparison"], seconds=rec["seconds"]), ensure_ascii=False), flush=True)
    if not args.smoke and not gate["passed"]:
        print("GATE FAILED", json.dumps({k: v for k, v in gate.items() if v is False}), flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
