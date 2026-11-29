"""76차 A/B/C 짝 생성 (카드 AC#1, 2026-11-29) — 75차 shadow_build75.py 의 로직 그대로, 바뀐 것은 출력 폴더·그림자 프로파일(최대 감쇠 8%·폭 밴드 너비 36%,
한 프로파일)·prereg 이름·E7b(C 지지집합 전체가 크롭 안 — 카드 문구 '전체 효과가 같은 넓은 크롭과 LCD 안')·75차 적격군과의 교집합 기록뿐이다.
설정은 prereg76_settings.json (봉인) 그대로 — 여기서 바꾸지 않는다. 엔진은 shadow_pairs75.py(해시 불변) + shadow_profile76.bind().
72차 합성 보호 280(val) 장면을 72차 와 같은 인증 렌더(certify_glyph_masks.render_cert)로 다시 굽고 저장된 것과 맞춘 뒤(E1·E2),
기존 원본(25차 스케일 풀 저장 회색 프레임, 재렌더와 비트 동치 확인) 에
  A = 원본, B = 숫자 줄에 수직·가운데~끝자리 숫자 사이의 넓고 옅은 그림자(최대 감쇠 8%·폭 밴드 너비 36%·75차 와 같은 커널·길이),
  C = 같은 마스크를 숫자 획·주변 문자에 닿지 않는 유리 안·크롭 안 위치로 평행 이동
을 만들어 72차 저장 범위로 256×160·74차 와 같은 범위로 384×240 크롭한다. 판독값은 쓰지 않는다(기하·픽셀만).
적격 규칙 E1~E9(+E7b) 는 prereg76_settings.json eligibility. A 의 256·384 입력은 72·74차 저장 크롭과 비트 동치여야 한다(관문).
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u shadow_build76.py [--smoke --limit N --name smoke]
출력 _diag/shadow_profile76_20261129/ — pairs76.npz·pairs76.json(gate 포함) (연기는 <name>/). 관문 실패는 기록만 남기고 종료 코드 3.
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
import wide_lcd_pool_72 as wp
import wide_lcd_pool_74 as w74
import eval_wide_glyph_72 as e72
import compare_scale_2k as cs

SETTINGS = s76.bind()                                   # 엔진 전역 K_DEPTH·W_FRAC 을 76 프로파일로(다른 상수는 75차 봉인값과 같아야 한다)
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
D74 = HERE / "_diag" / "wide_lcd_resolution74_20261128"
SCALE = HERE / "_diag" / "scale_pool_20261123"
ROOT76 = HERE / "_diag" / "shadow_profile76_20261129"
ROOT75 = HERE / "_diag" / "shadow_effect75_20261129"    # 75차 정본 — 읽기만(교집합·엔진 해시 대조)
SIZES = dict(s256=(wp.H_IN, wp.W_IN), s384=(w74.H74, w74.W74))     # (H, W)
MIN_N = 60
T0 = time.perf_counter()
sha_file = e72.sha_file
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
q = lambda v: ({k: round(float(x), 4) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))} if len(v) else None)
CODE_FILES = ("shadow_pairs75.py", "shadow_profile76.py", "shadow_build76.py", "shadow_eval76.py", "recount76.py", "make_panels76.py")


def code_bindings(prereg):
    """정본 실행 직전의 코드·입력 해시 — 봉인 설정·입력 해시가 지금 파일과 같은지, 엔진이 75차 기록과 같은 파일인지도 본다."""
    files = {k: sha_file(HERE / v["path"]) for k, v in prereg["inputs"].items()}
    p75 = J(ROOT75 / "pairs75.json")
    live = dict(SETTINGS, C_ORDER=list(SETTINGS["C_ORDER"]))          # JSON 은 리스트 — 튜플과 비교하지 않는다(첫 실행의 검사 결함)
    return dict(settings_eq_live=bool(live == prereg["settings"]),
                inputs_eq=bool(files == {k: v["sha256"] for k, v in prereg["inputs"].items()}),
                engine_eq_75=bool(sha_file(HERE / "shadow_pairs75.py") == p75["hash_bindings"]["code"]["shadow_pairs75.py"]),
                prereg76_settings_sha256=sha_file(ROOT76 / "prereg76_settings.json"), prereg_inputs=prereg["inputs"],
                code={k: sha_file(HERE / k) for k in CODE_FILES if (HERE / k).is_file()})


def build_one(row, meta, pool, sx, sy, so, c72, c74, pos72, pos74):
    i = row["i"]
    o = cgm.render_cert(row["seed"])
    gray = np.ascontiguousarray(o["panel"])
    reasons = []
    # ── E1 재현·E2 획 온전성 ──
    box = sp.quad_bbox(o["quad"])
    rng = wp.wide_range(gray.shape, box)
    original = np.ascontiguousarray(pool.gray(i))                     # 기존 원본(저장)
    orig_eq = bool(original.shape == gray.shape and np.array_equal(original, gray))
    e1 = bool(sha_bytes(gray.tobytes()) == row["gray_sha256"] and np.allclose(box, meta["gt_box_orig"], atol=1e-6)
              and rng is not None and list(rng[:4]) == list(row["range"]) and o["label"] == row["value"] == str(meta["value"]))
    if not e1:
        reasons.append("E1_repro")
    if not orig_eq:
        reasons.append("E1_stored_original_not_equal")
    if rng is None:
        return dict(i=i, seed=row["seed"], eligible=False, reasons=reasons + ["E3_no_range"],
                    flags=dict(E1=e1, stored_original_eq=orig_eq, E2=False, a256_eq=False, a384_eq=False))
    PX0, PY0, PX1, PY1 = rng[:4]
    gm = sp.glucose_stroke_mask(o)
    ys, xs = np.nonzero(gm)
    o0, o1 = so[i], so[i + 1]
    e2 = bool(sorted(zip(xs.tolist(), ys.tolist())) == sorted(zip(sx[o0:o1].tolist(), sy[o0:o1].tolist())) and row["label_valid"] and row["last_digit_ok"])
    if not e2:
        reasons.append("E2_strokes")
    # ── A 크롭 = 기존 저장 입력(비트) ──
    base = original if orig_eq else gray
    a256, a384 = wp.wide_crop(base, rng), w74.crop74(base, rng)
    a256_eq = bool(np.array_equal(a256, c72[pos72[i]]))
    a384_eq = bool(np.array_equal(a384, c74[pos74[i]]))
    rec = dict(i=i, seed=row["seed"], value=row["value"], profile=o["profile"], inverted=bool(o["inverted"]), digit_n=len(str(row["value"])),
               time_or_date_included=bool(e72.td_of(row)), range=list(rng[:4]), rot=row["rot"],
               flags=dict(E1=e1, stored_original_eq=orig_eq, E2=e2, a256_eq=a256_eq, a384_eq=a384_eq), reasons=reasons)
    # ── E3 B 기하(75차 와 같은 규칙 — 폭만 36%) ──
    geo = sp.b_geometry(o)
    if geo is None:
        rec.update(eligible=False, reasons=reasons + ["E3_no_geometry"])
        return rec
    glass = sp.glass_mask(gray.shape, o["glass_quad"])
    rects = sp.element_rects_frame(o)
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
    # ── E7 C 평행 이동(75차 수정록 1 의 탐색 그대로: 유리 안·제외 구역 비접촉·핵이 크롭 안) ──
    inbox = np.zeros(gray.shape, bool)
    inbox[PY0:PY1, PX0:PX1] = True
    c = sp.place_c(soft_b, glass, sp.exclusion_mask(o, rects), geo["e"], geo["n"], inbox)
    if c is None:
        reasons.append("E7_no_control_position")
        g = dict(angle=round(geo["angle"], 3), cx=round(geo["cx"], 2), cy=round(geo["cy"], 2), L=round(geo["L"], 2),
                 wdt=round(geo["wdt"], 2), t=int(geo["t"]), band_w=round(geo["band_w"], 2), band_h=round(geo["band_h"], 2), gap_px=geo["gap_px"])
        binfo = dict(E4_in_glass=e4, overlap_rect_kinds=ovl, max_atten=round(float(soft_b.max()), 6), area=round(float(soft_b.sum()), 4),
                     support_px=int(sup_b.sum()), support_stroke_px=int((sup_b & gm).sum()),
                     changed_outside_support=int(((b_img != base) & ~sup_b).sum()))
        rec.update(eligible=False, reasons=reasons, geo=g, contact=contact, contact_px=dict(mid=mid_px, last=last_px), b=binfo)
        return rec
    dx, dy, zone = c
    soft_c = sp.shift_soft(soft_b, dx, dy)
    c_img = sp.apply_soft(base, soft_c)
    sup_c = soft_c > 0
    core_c = soft_c >= sp.CORE_FRAC * sp.K_DEPTH
    c_core_in = float((core_c & inbox).sum() / core_c.sum())
    c_sup_in = float((sup_c & inbox).sum() / sup_c.sum())
    c_in = bool(c_sup_in == 1.0 and not (sup_c & ~glass).any())     # E7b: 카드 문구 그대로 — 전체 효과가 크롭·LCD 안
    if c_sup_in < 1.0:
        reasons.append("E7b_c_support_outside_crop")
    # ── E8 면적·강도 동치·변화 봉인 영역 ──
    area_rel = float(abs(soft_c.sum() - soft_b.sum()) / soft_b.sum())
    max_abs = abs(float(soft_c.max() - soft_b.max()))
    chg_b, chg_c = (b_img != base), (c_img != base)
    conf = dict(orig_b=int((chg_b & ~sup_b).sum()) == 0, orig_c=int((chg_c & ~sup_c).sum()) == 0)
    crops = dict(a256=a256, a384=a384)
    for name, (img, sup) in (("b", (b_img, sup_b)), ("c", (c_img, sup_c))):
        for sn, size in SIZES.items():
            cr = wp.wide_crop(img, rng) if sn == "s256" else w74.crop74(img, rng)
            ok, n_chg, n_out = sp.changed_confined(chg_b if name == "b" else chg_c, sup.astype(np.uint8), rng, size)
            conf[f"{name}_{sn}"] = bool(ok and n_chg > 0)
            crops[f"{name}{sn[1:]}"] = cr
            rec[f"{name}_{sn}_changed_px"] = n_chg
            if n_out:
                rec[f"{name}_{sn}_outside_px"] = n_out
    e8 = bool(area_rel <= sp.AREA_REL_TOL and max_abs <= sp.MAX_ABS_TOL and all(conf.values()))
    # ── E9 최대 감쇠(8%) ──
    kb, kc = float(soft_b.max()), float(soft_c.max())
    e9 = bool(sp.K_DEPTH - sp.K_TOL <= kb <= sp.K_DEPTH + sp.K_HI_TOL and sp.K_DEPTH - sp.K_TOL <= kc <= sp.K_DEPTH + sp.K_HI_TOL)
    if not e8:
        reasons.append("E8_mask_or_change_region")
    if not e9:
        reasons.append("E9_max_attenuation")
    # 적격 = E3~E9·E7b (E1·E2 는 관문 — 전 장면 참이어야 한다)
    eligible = bool(e4 and contact is not None and e6 and c_in and e8 and e9 and e1 and orig_eq and e2)
    rec.update(
        eligible=eligible, eligible_75_rule=bool(eligible or (e4 and contact is not None and e6 and e8 and e9 and e1 and orig_eq and e2 and c_core_in == 1.0
                                                               and not (sup_c & ~glass).any())),
        reasons=reasons,
        geo=dict(angle=round(geo["angle"], 3), cx=round(geo["cx"], 2), cy=round(geo["cy"], 2), L=round(geo["L"], 2), wdt=round(geo["wdt"], 2), t=int(geo["t"]),
                 band_w=round(geo["band_w"], 2), band_h=round(geo["band_h"], 2), gap_px=geo["gap_px"],
                 target=[ga["ch"], gb["ch"]], target_xc=[round(ga["xc"], 1), round(gb["xc"], 1)]),
        contact=contact, contact_px=dict(mid=mid_px, last=last_px),
        b=dict(E4_in_glass=e4, overlap_rect_kinds=ovl, max_atten=round(kb, 6), area=round(float(soft_b.sum()), 4), support_px=int(sup_b.sum()),
               support_stroke_px=int((sup_b & gm).sum()), changed_px=int(chg_b.sum()), changed_outside_support=int((chg_b & ~sup_b).sum())),
        c=dict(dx=dx, dy=dy, zone=zone, shift_px=round(float(np.hypot(dx, dy)), 2), core_in_crop=round(c_core_in, 6), support_in_crop=round(c_sup_in, 6),
               max_atten=round(kc, 6), area=round(float(soft_c.sum()), 4), support_px=int(sup_c.sum()),
               support_stroke_px=int((sup_c & gm).sum()), in_glass=bool(not (sup_c & ~glass).any()),
               touch_exclusion=bool((sup_c & sp.exclusion_mask(o, rects)).any()), changed_px=int(chg_c.sum()), changed_outside_support=int((chg_c & ~sup_c).sum())),
        equivalence=dict(area_rel_diff=area_rel, max_abs_diff=max_abs, confinement=conf), crops=crops)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="연기 — val 앞 N장만(<name>/ 에 쓴다, 정본 아님)")
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--name", default="smoke", help="연기 폴더 이름 — 정본에서는 쓰지 않는다")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cgm.SCENE = "device"
    out = ROOT76 / (args.name if args.smoke else "")
    stem = "pairs76_smoke" if args.smoke else "pairs76"
    if (out / f"{stem}.npz").exists():
        raise SystemExit("출력이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    prereg = J(ROOT76 / "prereg76_settings.json")
    cb = code_bindings(prereg)
    rows = [r for r in J(D72 / "pool" / "wide_pool.json")["rows"] if r["split"] == "val"]
    rows = rows[: args.limit] if args.smoke else rows
    el75 = {int(r["i"]) for r in J(ROOT75 / "pairs75.json")["rows"] if r.get("eligible")}
    meta = {m["i"]: m for m in J(SCALE / "pool.json")["rows"]}
    pool = cs.Pool(SCALE)
    zi = np.load(SCALE / "pool_inputs.npz")                                  # 작은 멤버만(획 좌표)
    sx, sy, so = zi["stroke_xs"], zi["stroke_ys"], zi["stroke_offsets"]
    z72, z74 = np.load(D72 / "pool" / "wide_inputs.npz"), np.load(D74 / "pool" / "wide_inputs74.npz")
    c72, c74 = z72["crops"], z74["crops"]                                    # NpzFile 멤버는 1회만 읽는다
    pos72 = {int(v): k for k, v in enumerate(z72["idx"])}
    pos74 = {int(v): k for k, v in enumerate(z74["idx"])}
    recs = []
    for n, r in enumerate(rows, 1):
        rec = build_one(r, meta[r["i"]], pool, sx, sy, so, c72, c74, pos72, pos74)
        rec["in75_eligible"] = bool(rec["i"] in el75)
        crops = rec.pop("crops", None)
        if rec.get("eligible"):
            for key, arr in crops.items():
                rec[f"sha_{key}"] = sha_bytes(np.ascontiguousarray(arr, np.float32).tobytes())
            rec["_crops"] = crops
        recs.append(rec)
        if n % 40 == 0 or n == len(rows):
            print(f"built {n}/{len(rows)} eligible {sum(1 for x in recs if x.get('eligible'))} {round(time.perf_counter() - T0, 1)}s", flush=True)
    el = [x for x in recs if x.get("eligible")]
    el75rule = [x for x in recs if x.get("eligible_75_rule")]
    allf = Counter(k for x in recs for k in x["reasons"])
    fl = lambda key: sum(1 for x in recs if x["flags"].get(key) is True)
    gate = dict(
        settings_eq_live=cb["settings_eq_live"], inputs_eq_prereg=cb["inputs_eq"], engine_eq_75=cb["engine_eq_75"],
        n_scenes=len(recs), n_eligible=len(el), n_eligible_75_rule=len(el75rule), min_eligible_60=bool(len(el) >= MIN_N) if not args.smoke else None)
    gate["passed"] = bool(gate["settings_eq_live"] and gate["inputs_eq_prereg"] and gate["engine_eq_75"]
                          and fl("E1") == len(recs) and fl("stored_original_eq") == len(recs) and fl("E2") == len(recs)
                          and fl("a256_eq") == len(recs) and fl("a384_eq") == len(recs))
    gate["note"] = "min_eligible_60 이 참이어야 판독한다 — 60장 미만이면 판독·학습·수치 결론 없이 제외 사유와 근거 판으로 handoff 한다(카드 AC#2)"
    arrays = {}
    if el:
        arrays = {k: np.stack([x["_crops"][k] for x in el]).astype(np.float32) for k in ("a256", "b256", "c256", "a384", "b384", "c384")}
        arrays["idx"] = np.array([x["i"] for x in el], np.int64)
    for x in recs:
        x.pop("_crops", None)
    np.savez_compressed(out / f"{stem}.npz", **arrays)
    summ = dict(
        n_scenes=len(recs), n_eligible=len(el), n_eligible_75_rule=len(el75rule), exclusion_reasons=dict(allf), reasons_overlap_note="한 장면에 둘 이상 이유가 될 수 있다",
        contact=dict(Counter(x["contact"] for x in el)), c_zone=dict(Counter(x["c"]["zone"] for x in el)),
        c_support_in_crop_min=min((x["c"]["support_in_crop"] for x in recs if "c" in x), default=None),
        c_found=sum(1 for x in recs if "c" in x), c_found_support_fully_in_crop=sum(1 for x in recs if "c" in x and x["c"]["support_in_crop"] == 1.0),
        inverted_eligible=sum(1 for x in el if x["inverted"]), digit_n_eligible=dict(Counter(x["digit_n"] for x in el)),
        time_or_date_included_eligible=sum(1 for x in el if x["time_or_date_included"]),
        profile_eligible=dict(Counter(x["profile"] for x in el)), rot_eligible=dict(Counter(x["rot"] for x in el)),
        contact_px_mid=q([x["contact_px"]["mid"] for x in el]), contact_px_last=q([x["contact_px"]["last"] for x in el]),
        b_support_stroke_px=q([x["b"]["support_stroke_px"] for x in el]), c_support_stroke_px_max=max((x["c"]["support_stroke_px"] for x in el), default=None),
        b_max_atten=dict(Counter(x["b"]["max_atten"] for x in el)), c_max_atten=dict(Counter(x["c"]["max_atten"] for x in el)),
        wdt_px=q([x["geo"]["wdt"] for x in el]), L_px=q([x["geo"]["L"] for x in el]), t=dict(Counter(x["geo"]["t"] for x in el)), angle_deg=q([x["geo"]["angle"] for x in el]),
        c_shift_px=q([x["c"]["shift_px"] for x in el]),
        changed_px=dict(b256=q([x["b_s256_changed_px"] for x in el]), b384=q([x["b_s384_changed_px"] for x in el]), c256=q([x["c_s256_changed_px"] for x in el]), c384=q([x["c_s384_changed_px"] for x in el])),
        wdt_over_crop_w_256=q([x["geo"]["wdt"] * wp.W_IN / (x["range"][2] - x["range"][0]) for x in el]),
        wdt_over_crop_w_384=q([x["geo"]["wdt"] * w74.W74 / (x["range"][2] - x["range"][0]) for x in el]),
        with_75=dict(n_eligible_75=len(el75), intersection=sorted(x["i"] for x in el if x["in75_eligible"]), only_76=sorted(x["i"] for x in el if not x["in75_eligible"]),
                     n_intersection=sum(1 for x in el if x["in75_eligible"]), n_only_76=sum(1 for x in el if not x["in75_eligible"]),
                     n_only_75=len(el75 - {x["i"] for x in el}),
                     reason_75_only=dict(Counter(k for x in recs if x["in75_eligible"] and not x.get("eligible") for k in x["reasons"]))))
    rec = dict(scope="76차 A/B/C 짝 생성 — 보호 280 합성, 넓고 옅은 그림자(8%·36%) 숫자 통과(B) 대 평행 이동 대조(C)", smoke=bool(args.smoke), settings=SETTINGS,
               created=time.strftime("%Y-%m-%d %H:%M:%S"), gate=gate, summary=summ, hash_bindings=cb, rows=recs, seconds=round(time.perf_counter() - T0, 1),
               environment=dict(python=platform.python_version(), cv2=cv2.__version__, numpy=np.__version__),
               outputs=dict(pairs_npz=sha_file(out / f"{stem}.npz") if arrays else None))
    e72.write_json(out / f"{stem}.json", rec)
    print(json.dumps(dict(gate=gate, n_eligible=len(el), n_eligible_75_rule=len(el75rule), c_found=summ["c_found"], c_support_fully_in_crop=summ["c_found_support_fully_in_crop"],
                          reasons=dict(allf), contact=summ["contact"], c_zone=summ["c_zone"], with_75={k: v for k, v in summ["with_75"].items() if not isinstance(v, list)},
                          changed_px=summ["changed_px"], wdt256=summ["wdt_over_crop_w_256"], seconds=rec["seconds"]), ensure_ascii=False), flush=True)
    if not args.smoke and not gate["passed"]:
        print("GATE FAILED", json.dumps({k: v for k, v in gate.items() if v is False}), flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
