"""78차 짝 생성 (카드 AC#1·AC#2, 2026-11-29) — 판독 없음. 보호 280 장면을 A(원래 날짜·시간 숫자)·B(시간·날짜 줄만 같은 잉크 상자의 빗금)로 그려
적격을 가린다. 실험 구현은 aux_rows78.py(생성기의 _lcd_text·compose 두 함수만 감싼다 — 생성기 파일 변경 0, 난수 소비 불변).
관문·적격(전 장면): E1 A 회색 SHA = 72차 저장·A 256 입력 = 저장 크롭(비트) · E2 A/B 불변(밴드 쿼드·값·획 평면·요소 사각형·유리·캔버스 크기) ·
E0 시간·날짜 줄 있음 · E3 LCD 캔버스에서 A/B 차이가 줄 잉크 상자+3px(광학 블러 5×5 반경 2+반올림 1) 안 · E4 프레임에서 차이가
'상자→프레임 다각형+3px(INTER_AREA 반올림+선형 워프 2회)' 안 · E5 256 입력에서 차이가 그 영역의 리사이즈+1px 안 · E6 줄이 입력에 보인다
(영역의 50% 이상이 크롭 안·입력 변화 20px 이상) · E7 영역(+2px)이 혈당 획·밴드·다른 요소 사각형·다른 보조 글자와 겹치지 않음.
설정·규칙은 prereg78_settings.json (봉인). 사용(assets_dev/train, melotts):
C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u aux_rows78_build.py [--smoke --limit N --name smoke]
출력 _diag/wide_aux_rows78_20261129/ — pairs78.npz·pairs78.json(gate 포함). 관문 실패는 기록만 남기고 종료 코드 3.
"""
import argparse
import hashlib
import json
import platform
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import aux_rows78 as ax
import certify_glyph_masks as cgm
import confuse_axis_38 as c38
import wide_lcd_pool_72 as wp
import eval_wide_glyph_72 as e72

ROOT78 = HERE / "_diag" / "wide_aux_rows78_20261129"
D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
SPREAD_LCD, SPREAD_FRAME, SPREAD_CROP = 3, 3, 1
VIS_MIN_FRAC, VIS_MIN_PX, OVERLAP_MARGIN = 0.5, 20, 2
T0 = time.perf_counter()
sha_file, write_json = e72.sha_file, e72.write_json
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
q = lambda v: ({k: round(float(x), 3) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))} if len(v) else None)
CODE_FILES = ("aux_rows78.py", "aux_rows78_build.py", "aux_rows78_eval.py", "recount78.py", "make_panels78.py",
              "synth_panel.py", "synth_lcd.py", "confuse_axis_38.py", "device_scene.py", "certify_glyph_masks.py")


def dil(m, r):
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)


def digits(s):
    return "".join(ch for ch in str(s) if ch.isdigit())


def build_one(row, stored_crop):
    seed = row["seed"]
    A, oA, auxA, _, compA = ax.render(seed, False)
    B, oB, auxB, rowsB, compB = ax.render(seed, True)
    rng = row["range"]
    PX0, PY0, PX1, PY1 = rng[:4]
    reasons = []
    rec = dict(i=row["i"], seed=seed, value=oA["label"], profile=oA["profile"], inverted=bool(oA["inverted"]), digit_n=len(str(row["value"])), range=list(rng[:4]), rot=row["rot"])
    a256, b256 = wp.wide_crop(A, rng), wp.wide_crop(B, rng)
    rec["flags"] = dict(E1_gray_sha=bool(sha_bytes(A.tobytes()) == row["gray_sha256"]), E1_a256=bool(np.array_equal(a256, stored_crop)),
                        inv_quad=bool(np.array_equal(oA["quad"], oB["quad"])), inv_label=bool(oA["label"] == oB["label"] == row["value"]),
                        inv_stroke_plane=bool(np.array_equal(oA["stroke_plane"], oB["stroke_plane"])), inv_rects=bool(oA["rects"] == oB["rects"]),
                        inv_glass=bool(np.array_equal(oA["glass_quad"], oB["glass_quad"])), inv_size=bool(oA["W"] == oB["W"] and oA["H"] == oB["H"]))
    if not (rec["flags"]["E1_gray_sha"] and rec["flags"]["E1_a256"]):
        reasons.append("E1_A_not_equal_stored")
    if not all(v for k, v in rec["flags"].items() if k.startswith("inv_")):
        reasons.append("E2_invariant_broken")
    rows = [r for r, p in zip(auxA, auxB) if r.get("box") and p["pattern"]]
    rec["aux_log"] = [dict(kind=str(r["kind"]), text=str(r["text"]), h=int(r["h"]), ink_px=r.get("ink_px"), box=r.get("box"), pattern=bool(p["pattern"])) for r, p in zip(auxA, auxB)]
    rec["rows"] = [dict(kind=r["kind"], text=r["text"], h=r["h"], rect_panel=r["rect_panel"], ink_px=r["ink_px"], drawn_px=r["drawn_px"], matched=bool(r["matched"])) for r in rowsB]
    rec["row_digits"] = "".join(digits(r["text"]) for r in rows)
    rec["row_kinds"] = sorted({str(r["kind"]) for r in rows})
    if not rows:
        reasons.append("E0_no_datetime_row")
        rec.update(eligible=False, reasons=reasons)
        return rec, None
    if compA is None or compB is None:
        reasons.append("E2_no_body_compose")
        rec.update(eligible=False, reasons=reasons)
        return rec, None
    lcdA, lcdB = compA["lcd"], compB["lcd"]
    dl = lcdA != lcdB
    mkl = np.zeros(dl.shape, bool)
    for r in rows:
        b = r["rect_body"]
        mkl[max(0, b[1] - SPREAD_LCD):b[3] + SPREAD_LCD, max(0, b[0] - SPREAD_LCD):b[2] + SPREAD_LCD] = True
    rec["lcd"] = dict(changed_px=int(dl.sum()), outside_px=int((dl & ~mkl).sum()), compose_same=bool(compA["offset"] == compB["offset"] and compA["composed_shape"] == compB["composed_shape"]))
    if rec["lcd"]["outside_px"] > 0:
        reasons.append("E3_lcd_change_outside_row")
    M = ax.pre_to_frame(oA) @ ax.lcd_to_pre(oA, compA)
    polys = [ax.box_to_frame(r["rect_body"], M) for r in rows]
    rm = np.zeros(A.shape, bool)
    for p in polys:
        rm |= dil(ax.poly_mask(A.shape, p), SPREAD_FRAME)
    df = A != B
    rec["frame"] = dict(changed_px=int(df.sum()), outside_px=int((df & ~rm).sum()), region_px=int(rm.sum()),
                        region_bbox=[int(v) for v in (np.nonzero(rm.any(axis=0))[0][0], np.nonzero(rm.any(axis=1))[0][0], np.nonzero(rm.any(axis=0))[0][-1], np.nonzero(rm.any(axis=1))[0][-1])],
                        rows_poly=[[[round(float(v), 2) for v in pt] for pt in p] for p in polys], glare_n=len(oA["glare"] or []))
    if rec["frame"]["outside_px"] > 0:
        reasons.append("E4_frame_change_outside_region")
    inbox = np.zeros(A.shape, bool)
    inbox[PY0:PY1, PX0:PX1] = True
    rm_c = cv2.resize(rm[PY0:PY1, PX0:PX1].astype(np.uint8), (wp.W_IN, wp.H_IN), interpolation=cv2.INTER_NEAREST) > 0
    dc = a256 != b256
    rec["crop256"] = dict(changed_px=int(dc.sum()), outside_px=int((dc & ~dil(rm_c, SPREAD_CROP)).sum()), region_px=int(rm_c.sum()))
    if rec["crop256"]["outside_px"] > 0:
        reasons.append("E5_input_change_outside_region")
    frac = float((rm & inbox).sum() / max(1, rm.sum()))
    rec["visibility"] = dict(region_in_crop=round(frac, 4), input_changed_px=int(dc.sum()))
    if frac < VIS_MIN_FRAC or int(dc.sum()) < VIS_MIN_PX:
        reasons.append("E6_row_not_visible_in_input")
    rm2 = dil(rm, OVERLAP_MARGIN)
    Hm = ax.pre_to_frame(oA)
    row_names = {str(r["kind"]) for r in rows}                   # 교체한 줄의 자기 배치 사각형은 '다른 요소'가 아니다(첫 빌드 결함 — 텍스트 규칙 줄 21장을 잘모 제외)
    ovl_elems = sorted({r_[4] for r_ in oA["rects"] if r_[4] != "band" and r_[4] not in row_names and not ax.is_row(r_[4]) and (rm2 & ax.poly_mask(A.shape, ax.box_to_frame([r_[0], r_[1], r_[2], r_[3]], Hm))).any()})
    ovl_aux = sorted({str(r["kind"]) for r, p in zip(auxA, auxB) if r.get("box") and not p["pattern"] and (rm2 & ax.poly_mask(A.shape, ax.box_to_frame(r["rect_body"], M))).any()})
    stroke_px = int((rm2 & (oA["stroke_plane"] > 0)).sum())
    band_hit = bool((rm2 & ax.poly_mask(A.shape, np.asarray(oA["quad"], np.float32))).any())
    rec["overlap"] = dict(stroke_px=stroke_px, band=band_hit, elements=ovl_elems, other_text=ovl_aux)
    if stroke_px > 0:
        reasons.append("E7_overlap_glucose_strokes")
    if band_hit:
        reasons.append("E7_overlap_band")
    if ovl_elems:
        reasons.append("E7_overlap_elements")
    if ovl_aux:
        reasons.append("E7_overlap_other_text")
    # ── 잉크·명암(프레임 영역 안): 원문(A) 과 빗금(B) ──
    Au8, Bu8 = A.astype(int), B.astype(int)
    chg = df & rm
    rec["ink_lum"] = dict(region_mean_A=round(float(Au8[rm].mean()), 2), region_mean_B=round(float(Bu8[rm].mean()), 2),
                          changed_mean_A=round(float(Au8[chg].mean()), 2) if chg.any() else None, changed_mean_B=round(float(Bu8[chg].mean()), 2) if chg.any() else None,
                          changed_min_A=int(Au8[chg].min()) if chg.any() else None, changed_min_B=int(Bu8[chg].min()) if chg.any() else None,
                          changed_max_A=int(Au8[chg].max()) if chg.any() else None, changed_max_B=int(Bu8[chg].max()) if chg.any() else None,
                          ink_px_digits=int(sum(r["ink_px"] for r in rowsB)), ink_px_stripes=int(sum(r["drawn_px"] for r in rowsB)),
                          stripes_matched=bool(all(r["matched"] for r in rowsB)), ink_value=int(rowsB[0]["ink"]))
    # ── 위치·글자 높이 비율(256 입력 좌표) ──
    rys, rxs = np.nonzero(rm_c)
    sp_in = cv2.resize((oA["stroke_plane"] > 0)[PY0:PY1, PX0:PX1].astype(np.uint8), (wp.W_IN, wp.H_IN), interpolation=cv2.INTER_NEAREST) > 0
    gys, gxs = np.nonzero(sp_in)
    if len(rys) and len(gys):
        rw, rh = float(rxs.max() - rxs.min() + 1), float(rys.max() - rys.min() + 1)
        gw, gh = float(gxs.max() - gxs.min() + 1), float(gys.max() - gys.min() + 1)
        rcx, rcy, gcx, gcy = float((rxs.min() + rxs.max()) / 2), float((rys.min() + rys.max()) / 2), float((gxs.min() + gxs.max()) / 2), float((gys.min() + gys.max()) / 2)
        rec["geometry_in"] = dict(row_w=rw, row_h=rh, glu_w=gw, glu_h=gh, h_ratio=round(rh / gh, 3),
                                  dx_band_w=round((rcx - gcx) / gw, 3), dy_glu_h=round((rcy - gcy) / gh, 3),
                                  side=("above" if rcy < gcy else "below") + ("_left" if rcx < gcx - gw / 2 else "_right" if rcx > gcx + gw / 2 else ""))     # row_h = 영향 영역의 입력 세로 폭(px)
    eligible = not reasons
    rec.update(eligible=bool(eligible), reasons=reasons)
    if eligible:
        for k, arr in (("a256", a256), ("b256", b256)):
            rec[f"sha_{k}"] = sha_bytes(np.ascontiguousarray(arr, np.float32).tobytes())
        return rec, dict(a256=a256, b256=b256)
    return rec, None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--name", default="smoke")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cgm.SCENE = "device"
    out = ROOT78 / (args.name if args.smoke else "")
    stem = "pairs78_smoke" if args.smoke else "pairs78"
    if (out / f"{stem}.json").exists():
        raise SystemExit("출력이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    pre = J(ROOT78 / "prereg78_settings.json")
    live = dict(SPREAD_LCD=SPREAD_LCD, SPREAD_FRAME=SPREAD_FRAME, SPREAD_CROP=SPREAD_CROP, VIS_MIN_FRAC=VIS_MIN_FRAC, VIS_MIN_PX=VIS_MIN_PX, OVERLAP_MARGIN=OVERLAP_MARGIN,
                row_keys=list(ax.ROW_KEYS), row_text_patterns=[p.pattern for p in ax.ROW_TEXT_RES])
    rows = [r for r in J(D72 / "pool" / "wide_pool.json")["rows"] if r["split"] == "val"]
    rows = rows[: args.limit] if args.smoke else rows
    z = np.load(D72 / "pool" / "wide_inputs.npz")
    crops, idx = z["crops"], z["idx"]                                      # NpzFile 멤버는 1회만 읽는다
    pos = {int(v): k for k, v in enumerate(idx)}
    recs, crs = [], []
    for n, r in enumerate(rows, 1):
        rec, c = build_one(r, crops[pos[r["i"]]])
        recs.append(rec)
        if c is not None:
            crs.append(c)
        if n % 40 == 0 or n == len(rows):
            print(f"built {n}/{len(rows)} eligible {sum(1 for x in recs if x['eligible'])} {round(time.perf_counter() - T0, 1)}s", flush=True)
    el = [x for x in recs if x["eligible"]]
    allf = Counter(k for x in recs for k in x["reasons"])
    gen_ok = all(sha_file(HERE / k) == v for k, v in pre["generator_hashes"].items())
    fl = lambda key: sum(1 for x in recs if x["flags"][key] is True)
    gate = dict(settings_eq_live=bool(live == pre["live_settings"]), generator_unchanged=bool(gen_ok), n_scenes=len(recs), n_eligible=len(el),
                min_eligible_60=bool(len(el) >= 60) if not args.smoke else None,
                E1_gray_all=fl("E1_gray_sha") == len(recs), E1_a256_all=fl("E1_a256") == len(recs),
                invariants_all=all(all(v for k, v in x["flags"].items() if k.startswith("inv_")) for x in recs),
                eligible_clean=all(not x["reasons"] and x["lcd"]["outside_px"] == 0 and x["frame"]["outside_px"] == 0 and x["crop256"]["outside_px"] == 0 for x in el))
    gate["passed"] = bool(gate["settings_eq_live"] and gate["generator_unchanged"] and gate["E1_gray_all"] and gate["E1_a256_all"] and gate["invariants_all"] and gate["eligible_clean"])
    arrays = {}
    if crs:
        arrays = {k: np.stack([c[k] for c in crs]).astype(np.float32) for k in ("a256", "b256")}
        arrays["idx"] = np.array([x["i"] for x in el], np.int64)
    np.savez_compressed(out / f"{stem}.npz", **arrays)
    with_rows = [x for x in recs if x["rows"]]
    summ = dict(
        n_scenes=len(recs), n_eligible=len(el), exclusion_reasons=dict(allf), reasons_overlap_note="한 장면에 둘 이상 이유가 될 수 있다",
        scenes_with_rows=len(with_rows), rows_per_scene=dict(Counter(len(x["rows"]) for x in recs)), row_kinds=dict(Counter(k for x in recs for k in x["row_kinds"])),
        row_texts=dict(Counter(r["text"] for x in recs for r in x["rows"]).most_common(40)),
        nonrow_texts=dict(Counter(f"{a['kind']}:{a['text']}" for x in recs for a in x["aux_log"] if not a["pattern"]).most_common(60)),
        row_kinds_eligible=dict(Counter(k for x in el for k in x["row_kinds"])), n_rows_eligible=dict(Counter(len(x["rows"]) for x in el)),
        profile_eligible=dict(Counter(x["profile"] for x in el)), inverted_eligible=sum(1 for x in el if x["inverted"]), digit_n_eligible=dict(Counter(x["digit_n"] for x in el)),
        ink_px_digits=q([x["ink_lum"]["ink_px_digits"] for x in el]), ink_px_stripes=q([x["ink_lum"]["ink_px_stripes"] for x in el]),
        stripes_over_digits=q([x["ink_lum"]["ink_px_stripes"] / max(1, x["ink_lum"]["ink_px_digits"]) for x in el]), stripes_matched=sum(x["ink_lum"]["stripes_matched"] for x in el),
        lum_changed_mean_A=q([x["ink_lum"]["changed_mean_A"] for x in el if x["ink_lum"]["changed_mean_A"] is not None]),
        lum_changed_mean_B=q([x["ink_lum"]["changed_mean_B"] for x in el if x["ink_lum"]["changed_mean_B"] is not None]),
        lum_changed_min_A=q([x["ink_lum"]["changed_min_A"] for x in el if x["ink_lum"]["changed_min_A"] is not None]),
        lum_changed_min_B=q([x["ink_lum"]["changed_min_B"] for x in el if x["ink_lum"]["changed_min_B"] is not None]),
        region_mean_A=q([x["ink_lum"]["region_mean_A"] for x in el]), region_mean_B=q([x["ink_lum"]["region_mean_B"] for x in el]),
        h_ratio=q([x["geometry_in"]["h_ratio"] for x in el if "geometry_in" in x]), row_h_in=q([x["geometry_in"]["row_h"] for x in el if "geometry_in" in x]), glu_h_in=q([x["geometry_in"]["glu_h"] for x in el if "geometry_in" in x]),
        dy_glu_h=q([x["geometry_in"]["dy_glu_h"] for x in el if "geometry_in" in x]), dx_band_w=q([x["geometry_in"]["dx_band_w"] for x in el if "geometry_in" in x]),
        side=dict(Counter(x["geometry_in"]["side"] for x in el if "geometry_in" in x)),
        visibility=q([x["visibility"]["region_in_crop"] for x in el]), input_changed_px=q([x["visibility"]["input_changed_px"] for x in el]),
        frame_changed_px=q([x["frame"]["changed_px"] for x in el]), spread_ok=dict(lcd_outside=sum(x["lcd"]["outside_px"] for x in el), frame_outside=sum(x["frame"]["outside_px"] for x in el), crop_outside=sum(x["crop256"]["outside_px"] for x in el)),
        glare_scenes_eligible=sum(1 for x in el if x["frame"]["glare_n"] > 0), seconds=None)
    rec = dict(scope="78차 짝 생성 — 넓은 LCD 입력, 시간·날짜 줄 숫자(A) 대 같은 상자 빗금(B), 판독 없음", smoke=bool(args.smoke), created=time.strftime("%Y-%m-%d %H:%M:%S"),
               gate=gate, summary=summ, hash_bindings=dict(code={k: sha_file(HERE / k) for k in CODE_FILES if (HERE / k).is_file()}, prereg78_settings=sha_file(ROOT78 / "prereg78_settings.json")),
               rows=recs, seconds=round(time.perf_counter() - T0, 1), environment=dict(python=platform.python_version(), cv2=cv2.__version__, numpy=np.__version__),
               outputs=dict(pairs_npz=sha_file(out / f"{stem}.npz") if arrays else None))
    write_json(out / f"{stem}.json", rec)
    print(json.dumps(dict(gate=gate, n_eligible=len(el), scenes_with_rows=len(with_rows), reasons=dict(allf), row_kinds=summ["row_kinds"], row_kinds_eligible=summ["row_kinds_eligible"],
                          side=summ["side"], h_ratio=summ["h_ratio"], stripes_over_digits=summ["stripes_over_digits"], matched=summ["stripes_matched"],
                          lum_A=summ["lum_changed_mean_A"], lum_B=summ["lum_changed_mean_B"], seconds=rec["seconds"]), ensure_ascii=False), flush=True)
    if not args.smoke and not gate["passed"]:
        print("GATE FAILED", json.dumps({k: v for k, v in gate.items() if v is False}), flush=True)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
