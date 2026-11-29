"""78차 기하 조사 — 보호 280 장면을 A(원래)·B(시간·날짜 줄만 빗금)로 그려 보고 판독 없이 기하를 재본다(봉인 전 자료).
보는 것: A 가 저장 회색 SHA·저장 256 크롭과 비트 동치인지(훅이 A 를 바꾸지 않는다), 보조 글자의 이름·글자·높이 분포, 어느 것이
시간·날짜 줄인지, LCD 캔버스·프레임·256 크롭에서 A/B 차이가 줄 잉크 상자(번호짐 포함) 안에만 있는지, 줄 영역이 혈당 획·다른 문자와
겹치는지, 줄이 입력에 보이는지.
사용(assets_dev/train, melotts): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u aux_rows78_survey.py [--limit N]
출력 _diag/wide_aux_rows78_20261129/survey/survey78.json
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
import aux_rows78 as ax
import shadow_pairs75 as sp
import wide_lcd_pool_72 as wp

D72 = HERE / "_diag" / "wide_lcd_glyph72_20261128"
ROOT78 = HERE / "_diag" / "wide_aux_rows78_20261129"
OUT = ROOT78 / "survey"
T0 = time.perf_counter()
sha_bytes = lambda b: hashlib.sha256(b).hexdigest()
q = lambda v: ({k: round(float(x), 2) for k, x in zip(("min", "p5", "p50", "p95", "max"), np.quantile(v, [0, .05, .5, .95, 1]))} if len(v) else None)
SPREAD_LCD, SPREAD_FRAME, SPREAD_CROP = 3, 3, 1     # 번짐 여유(px): LCD 광학 블러 5x5(반경 2)+반올림 1 = 3 · INTER_AREA 반올림+선형 워프 2회 3 · 입력 리사이즈 1


def dil(m, r):
    return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool) if r > 0 else m.astype(bool)


def one(row, meta, stored_crop):
    seed = row["seed"]
    A, oA, auxA, _, compA = ax.render(seed, False)
    B, oB, auxB, rowsB, compB = ax.render(seed, True)
    rec = dict(i=row["i"], seed=seed, value=oA["label"], profile=oA["profile"], inverted=bool(oA["inverted"]),
               a_gray_sha_eq=bool(sha_bytes(A.tobytes()) == row["gray_sha256"]), lcd=None, frame=None,
               aux=[dict(kind=str(r["kind"]), text=str(r["text"]), h=int(r["h"]), ink_px=r.get("ink_px"), box=r.get("box"), empty=r.get("empty", False)) for r in auxA],
               aux_names=dict(Counter(str(r["kind"]) for r in auxA)),
               rows_pattern=[dict(kind=r["kind"], text=r["text"], h=r["h"], rect_panel=r["rect_panel"], ink_px=r["ink_px"], drawn_px=r["drawn_px"], matched=r["matched"]) for r in rowsB])
    # A 는 저장과 같아야 한다
    rng = row["range"]
    a256 = wp.wide_crop(A, rng)
    rec["a256_eq_stored"] = bool(np.array_equal(a256, stored_crop))
    # 불변: 밴드 쿼드·값·획 평면·요소 사각형·카메라
    rec["invariants"] = dict(quad=bool(np.array_equal(oA["quad"], oB["quad"])), label=bool(oA["label"] == oB["label"]),
                             stroke_plane=bool(np.array_equal(oA["stroke_plane"], oB["stroke_plane"])), rects=bool(oA["rects"] == oB["rects"]),
                             glass_quad=bool(np.array_equal(oA["glass_quad"], oB["glass_quad"])), wh=bool(oA["W"] == oB["W"] and oA["H"] == oB["H"]))
    rowA = [r for r in auxA if ax.is_row(r["kind"]) and r.get("box")]
    if compA is not None and compB is not None:
        lcdA, lcdB = compA["lcd"], compB["lcd"]
        dl = lcdA != lcdB
        mk = np.zeros(lcdA.shape, bool)
        for r in rowA:
            b = r["rect_body"]
            mk[b[1] - SPREAD_LCD:b[3] + SPREAD_LCD, b[0] - SPREAD_LCD:b[2] + SPREAD_LCD] = True
        rec["lcd"] = dict(changed_px=int(dl.sum()), outside_px=int((dl & ~mk).sum()), compose_same=bool(compA["offset"] == compB["offset"] and compA["lcd_shape"] == compB["lcd_shape"]),
                          shape=[int(lcdA.shape[0]), int(lcdA.shape[1])], offset=list(compA["offset"]))
    # 프레임 좌표: 줄 잉크 상자 → 프레임 다각형 + 번짐
    if compA is not None and rowA:
        M = ax.pre_to_frame(oA) @ ax.lcd_to_pre(oA, compA)
        polys = [ax.box_to_frame(r["rect_body"], M) for r in rowA]
        rm = np.zeros(A.shape, bool)
        for p in polys:
            rm |= dil(ax.poly_mask(A.shape, p), SPREAD_FRAME)
        df = A != B
        rec["frame"] = dict(changed_px=int(df.sum()), outside_px=int((df & ~rm).sum()), region_px=int(rm.sum()),
                            region_bbox=[int(v) for v in np.nonzero(rm.any(axis=0))[0][[0, -1]]] + [int(v) for v in np.nonzero(rm.any(axis=1))[0][[0, -1]]] if rm.any() else None)
        PX0, PY0, PX1, PY1 = rng[:4]
        inbox = np.zeros(A.shape, bool)
        inbox[PY0:PY1, PX0:PX1] = True
        rec["visibility"] = dict(region_in_crop=float((rm & inbox).sum() / max(1, rm.sum())), changed_in_crop_frame=int((df & inbox).sum()))
        # 입력(256) 안: 영역을 크롭·리사이즈해 번짐 1px
        rm_c = cv2.resize(rm[PY0:PY1, PX0:PX1].astype(np.uint8), (wp.W_IN, wp.H_IN), interpolation=cv2.INTER_NEAREST) > 0
        rm_c = dil(rm_c, SPREAD_CROP)
        b256 = wp.wide_crop(B, rng)
        dc = a256 != b256
        rec["crop256"] = dict(changed_px=int(dc.sum()), outside_px=int((dc & ~rm_c).sum()), region_px=int(rm_c.sum()))
        # 겹침(프레임): 줄 영역(+2px) vs 혈당 획 평면, 다른 요소 사각형(pre→프레임)
        spm = oA["stroke_plane"] > 0
        other = []
        Hm = ax.pre_to_frame(oA)
        for r_ in oA["rects"]:
            if r_[4] == "band" or ax.is_row(r_[4]):
                continue
            other.append((r_[4], ax.box_to_frame([r_[0], r_[1], r_[2], r_[3]], Hm)))
        rm2 = dil(rm, 2)
        other_aux = [(r["kind"], ax.box_to_frame(r["rect_body"], M)) for r in auxA if r.get("box") and not r["pattern"]]
        rec["overlap"] = dict(stroke_px=int((rm2 & spm).sum()),
                              other_kinds=sorted({k for k, p in other if (rm2 & ax.poly_mask(A.shape, p)).any()}),
                              other_aux_kinds=sorted({k for k, p in other_aux if (rm2 & ax.poly_mask(A.shape, p)).any()}),
                              band_quad=bool((rm2 & ax.poly_mask(A.shape, np.asarray(oA["quad"], np.float32))).any()),
                              n_other=len(other), n_other_aux=len(other_aux), glare_n=len(oA["glare"] or []))
        rec["rows_frame"] = [dict(kind=r["kind"], text=r["text"], h=r["h"], poly=[[round(float(v), 1) for v in pt] for pt in p]) for r, p in zip(rowA, polys)]
    else:
        rec["frame"] = None
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} 이 이미 있다 — 덮어쓰지 않는다.")
    cv2.setNumThreads(1)
    cgm.SCENE = "device"                                       # 72차 인증 렌더와 같은 장면 합성(몸체 포함)
    rows = [r for r in json.loads((D72 / "pool" / "wide_pool.json").read_text(encoding="utf-8"))["rows"] if r["split"] == "val"]
    meta = {m["i"]: m for m in json.loads((wp.POOL_DIR / "pool.json").read_text(encoding="utf-8"))["rows"]}
    z = np.load(D72 / "pool" / "wide_inputs.npz")
    crops, idx = z["crops"], z["idx"]
    pos = {int(v): k for k, v in enumerate(idx)}
    rows = rows[: args.limit] if args.limit else rows
    out = []
    for n, r in enumerate(rows, 1):
        out.append(one(r, meta[r["i"]], crops[pos[r["i"]]]))
        if n % 40 == 0 or n == len(rows):
            print(f"survey {n}/{len(rows)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    names = Counter()
    for x in out:
        names.update(x["aux_names"])
    with_rows = [x for x in out if x["rows_pattern"]]
    summ = dict(
        n=len(out), a_gray_sha_eq=sum(x["a_gray_sha_eq"] for x in out), a256_eq_stored=sum(x["a256_eq_stored"] for x in out),
        invariants_all=all(all(x["invariants"].values()) for x in out),
        aux_names=dict(names), aux_row_texts=dict(Counter(r["text"] for x in out for r in x["aux"] if ax.is_row(r["kind"]))),
        aux_nonrow_texts=dict(Counter(f"{r['kind']}:{r['text']}" for x in out for r in x["aux"] if not ax.is_row(r["kind"])).most_common(25)),
        scenes_with_rows=len(with_rows), rows_per_scene=dict(Counter(len(x["rows_pattern"]) for x in out)),
        row_kinds=dict(Counter(r["kind"] for x in out for r in x["rows_pattern"])),
        row_h=q([r["h"] for x in out for r in x["rows_pattern"]]),
        stripes_matched=sum(r["matched"] for x in out for r in x["rows_pattern"]), stripes_total=sum(1 for x in out for r in x["rows_pattern"]),
        ink_px_rows=q([r["ink_px"] for x in out for r in x["rows_pattern"]]), drawn_over_ink=q([r["drawn_px"] / max(1, r["ink_px"]) for x in out for r in x["rows_pattern"]]),
        lcd_changed_px=q([x["lcd"]["changed_px"] for x in with_rows if x["lcd"]]), lcd_outside_total=sum(x["lcd"]["outside_px"] for x in with_rows if x["lcd"]),
        frame_changed_px=q([x["frame"]["changed_px"] for x in with_rows if x["frame"]]), frame_outside_total=sum(x["frame"]["outside_px"] for x in with_rows if x["frame"]),
        crop256_changed_px=q([x["crop256"]["changed_px"] for x in with_rows if x["frame"]]), crop256_outside_total=sum(x["crop256"]["outside_px"] for x in with_rows if x["frame"]),
        visibility=q([x["visibility"]["region_in_crop"] for x in with_rows if x["frame"]]),
        fully_visible=sum(1 for x in with_rows if x["frame"] and x["visibility"]["region_in_crop"] == 1.0),
        overlap_stroke_scenes=sum(1 for x in with_rows if x["frame"] and x["overlap"]["stroke_px"] > 0),
        overlap_band_scenes=sum(1 for x in with_rows if x["frame"] and x["overlap"]["band_quad"]),
        overlap_other_scenes=sum(1 for x in with_rows if x["frame"] and x["overlap"]["other_kinds"]),
        overlap_other_kinds=dict(Counter(k for x in with_rows if x["frame"] for k in x["overlap"]["other_kinds"])),
        overlap_other_aux_scenes=sum(1 for x in with_rows if x["frame"] and x["overlap"]["other_aux_kinds"]),
        overlap_other_aux_kinds=dict(Counter(k for x in with_rows if x["frame"] for k in x["overlap"]["other_aux_kinds"])),
        leak_lcd_scenes=sum(1 for x in with_rows if x["lcd"] and x["lcd"]["outside_px"] > 0),
        leak_frame_scenes=sum(1 for x in with_rows if x["frame"] and x["frame"]["outside_px"] > 0),
        leak_crop_scenes=sum(1 for x in with_rows if x["frame"] and x["crop256"]["outside_px"] > 0),
        candidates_clean=sum(1 for x in with_rows if x["frame"] and x["visibility"]["region_in_crop"] >= 0.5 and not x["overlap"]["stroke_px"] and not x["overlap"]["band_quad"]
                             and not x["overlap"]["other_kinds"] and not x["overlap"]["other_aux_kinds"] and x["frame"]["outside_px"] == 0 and x["lcd"]["outside_px"] == 0),
        nonrow_texts_all=dict(Counter(f"{r['kind']}:{r['text']}" for x in out for r in x["aux"] if not ax.is_row(r["kind"])).most_common(60)),
        compose_missing=sum(1 for x in out if x["lcd"] is None),
        seconds=round(time.perf_counter() - T0, 1))
    OUT.mkdir(parents=True)
    (OUT / "survey78.json").write_text(json.dumps(dict(scope="78차 기하 조사(봉인 전, 판독 0)", summary=summ, rows=out), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
