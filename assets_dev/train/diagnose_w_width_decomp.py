"""W 선택자의 폭별 병목 분리 — 다섯 상자를 폭 구간에서 (2026-11-24, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 14차. Codex 2026-11-23 23:39 판정:
"다음 순서는 W 의 무학습 폭별 병목 분리 후 같은 레시피에서 5K 까지 학습량 하나만 비교.
280(277 별도)과 train slice 의 <110/≥110/≥130 에서 11차 와 같은 top1/실제 중심+GT 크기/
GT 셀+예측 크기/GT crop, 각각 paired 획 전체·raw exact·예측 대비 정답 폭/높이와 잘린
방향·무획·GT 셀 순위. 문자 폭과 종횡비별 분모, 배경 및 기기 및 위치의 교란도 읽을 수
있게 표를 남겨라."

11차(diagnose_selector_geometry)의 다섯 상자·단일 입력 추론을 그대로 쓰고, 대상을 W
체크포인트로 바꾸며 폭·문자 폭·종횡비·교란(가족·프로파일·가로 위치·대비) 분해를 더한다.
잘린 방향: 크롭 픽셀 범위 대비 획 픽셀의 최소·최대가 범위를 벗어난 픽셀 수를 네 변별로.

사용(assets_dev/train, melotts):
  python -B -u diagnose_w_width_decomp.py --pool _diag/scale_pool_20261123 \\
      --run _diag/scale_2k_20261123 --wide _diag/sel_wide_ab_20261124 --out _diag/w_width_decomp_20261124
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_geometry as dgeo
import diagnose_selector_wide_ab as dw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import (
    CandidateBReader, CandidateBSelector, crop_pixel_range, set_deterministic, IN_SIZE, READ_CONF,
)

HERE = Path(__file__).resolve().parent
DEVICE = cs.DEVICE
V = dgeo.VARIANTS
WIDTH_KEYS = ("lt110", "ge110_lt130", "ge130")
ASPECT_BINS = (0, 1.4, 1.8, 2.4, 99.0)          # GT 폭/높이 비
DIGITW_BINS = (0, 28, 34, 40, 999)              # 문자당 폭 = GT 폭 / 자릿수 px


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def med(vals):
    return float(np.median(vals)) if len(vals) else None


def q(vals, p):
    return float(np.percentile(vals, p)) if len(vals) else None


def cut_sides(pool, i, rng4):
    """크롭 범위 대비 획 픽셀이 네 변 밖으로 나간 픽셀 수 (left/right/top/bottom)."""
    if rng4 is None:
        return None
    xs, ys = pool.strokes(i)
    PX0, PY0, PX1, PY1 = rng4
    return dict(left=int((xs < PX0).sum()), right=int((xs >= PX1).sum()),
                top=int((ys < PY0).sum()), bottom=int((ys >= PY1).sum()))


def analyze(sel, rdr, pool, idxs):
    rows = []
    with torch.no_grad():
        for i in idxs:
            g = pool.rows[i]["gt_box_letterbox"]
            obj, sz = sel(cs.frame_x(pool.frames_u8, [i]))
            boxes, ref = dgeo.scene_boxes(obj, sz, g)
            row = dict(i=i, variants={}, cut_sides={}, run_b_check=None)
            for name, _d, _o in V:
                crop, orig = dgeo.crop_for(pool, i, boxes[name])
                text, conf = dgeo.read_one(rdr, crop)
                full, cover, state = cs.stroke_state(pool, i, orig)
                row["variants"][name] = dict(
                    oracle=_o, text=text, confidence=conf, raw_exact=text == pool.rows[i]["value"],
                    raw_highconf_wrong=bool(text and text != pool.rows[i]["value"] and conf >= READ_CONF),
                    stroke_full=full, stroke_cover=cover, stroke_state=state,
                    iou=vpc.box_iou(boxes[name], g),
                    size_ratio_w=(boxes[name][2] - boxes[name][0]) / (g[2] - g[0]),
                    size_ratio_h=(boxes[name][3] - boxes[name][1]) / (g[3] - g[1]),
                    crop_sha256=dgeo.tensor_sha(crop) if crop is not None else None)
                row["cut_sides"][name] = cut_sides(pool, i, crop_pixel_range(pool.gray(i).shape, orig) if crop is not None else None)
            rb = car.run_b(sel, rdr, pool.gray(i), cs.frame_x(pool.frames_u8, [i])[0], *pool.lb(i))
            row["run_b_check"] = dgeo.tensor_sha(rb["crop"]) == row["variants"]["1_actual"]["crop_sha256"]
            row["gt_cell_rank"] = ref["gt_cell_rank"]
            row["top1_frac"] = ref["top1_frac"]
            gw, gh = g[2] - g[0], g[3] - g[1]
            row["width_px"], row["aspect"], row["digit_w"] = gw, gw / gh, gw / pool.rows[i]["digit_n"]
            rows.append(row)
    return rows


def sum_side_totals(sides):
    t = {}
    for c in sides:
        for side, n in c.items():
            t[side] = t.get(side, 0) + int(n)
    return t


def agg(rows):
    vs = {name: [r["variants"][name] for r in rows] for name, _d, _o in V}
    out = dict(n=len(rows))
    for name, _d, _o in V:
        v = vs[name]
        sides = [r["cut_sides"][name] or {} for r in rows]
        out[name] = dict(raw_exact=sum(x["raw_exact"] for x in v), stroke_full=sum(x["stroke_full"] for x in v),
                         iou50=sum(x["iou"] >= .5 for x in v),
                         median_size_ratio=[med([x["size_ratio_w"] for x in v]), med([x["size_ratio_h"] for x in v])],
                         p10_size_ratio=[q([x["size_ratio_w"] for x in v], 10), q([x["size_ratio_h"] for x in v], 10)],
                         p90_size_ratio=[q([x["size_ratio_w"] for x in v], 90), q([x["size_ratio_h"] for x in v], 90)],
                         cut_side_scenes=dict(Counter(
                             next((side for side, n in c.items() if n > 0), "none") for c in sides)),
                         cut_px_total=dict(sum_side_totals(sides)))
    # 잘린 방향은 ① 실제 크롭만 세분화 — paired 표에 쓴다
    cs1 = [r["cut_sides"]["1_actual"] for r in rows if r["cut_sides"]["1_actual"]]
    out["actual_cut_side_scenes"] = dict(Counter(next(iter([s for s, n in c.items() if n > 0]), "none")
                                                 for c in cs1))
    out["gt_cell_rank_median"] = med([r["gt_cell_rank"] for r in rows])
    out["gt_cell_rank_p75"] = q([r["gt_cell_rank"] for r in rows], 75)
    return out


def pairs(rows, a="3_gt_cell_pred_size", b="4_gt_cell_gt_size", keys=("stroke_full", "raw_exact", "iou50")):
    def f(r, name, k):
        if k == "iou50":
            return r["variants"][name]["iou"] >= .5
        return r["variants"][name][k]
    out = {}
    for k in keys:
        fa, fb = [f(r, a, k) for r in rows], [f(r, b, k) for r in rows]
        out[f"{b}_vs_{a}:{k}"] = dict(both=sum(x and y for x, y in zip(fa, fb)),
                                      only_b=sum(y and not x for x, y in zip(fa, fb)),
                                      only_a=sum(x and not y for x, y in zip(fa, fb)),
                                      neither=sum(not x and not y for x, y in zip(fa, fb)))
    return out


def wkey(r):
    w = r["width_px"]
    return "lt110" if w < 110 else ("ge110_lt130" if w < 130 else "ge130")


def main():
    global DEVICE
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--wide", type=Path, required=True, help="13차 실행(SEL_ctrl_4_4_2000.pt = W 와 텐서 동일)")
    ap.add_argument("--ckpt", default="SEL_ctrl_4_4_2000.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    DEVICE = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()

    pool = cs.Pool(args.pool.resolve())
    run, wide = args.run.resolve(), args.wide.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    wj = json.loads((wide / "sel_wide_ab.json").read_text(encoding="utf-8"))
    prev_last = prev["design"]["checkpoints"][-1]
    sel_ck = wide / "ckpt" / args.ckpt
    reader_ck = run / "ckpt" / f"RDR_j50_{prev_last}.pt"
    gate = dict(w_sha_ok=wj["arms"]["ctrl_4_4"]["checkpoint_sha256"][str(prev_last)] == sha_file(sel_ck),
                ctrl_identical_to_12th=wj["ctrl_identical_to_12th_W"],
                reader_sha_ok=prev["reader"]["j50"]["checkpoint_sha256"][str(prev_last)] == sha_file(reader_ck))
    gate["passed"] = bool(gate["w_sha_ok"] and gate["ctrl_identical_to_12th"] and gate["reader_sha_ok"])
    print(f"gate passed={gate['passed']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — W 체크포인트가 12차 와 동일하다는 증명이 없다")

    sel = dw.SelectorWide(CandidateBSelector().to(DEVICE).eval(), (4, 4), (4, 4)).to(DEVICE)
    sel.load_state_dict(torch.load(sel_ck, map_location=DEVICE)["state"])
    sel = sel.eval()
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(torch.load(reader_ck, map_location=DEVICE)["state"])

    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    sets = dict(val280=va_idx, val277_unexposed=[i for i in va_idx if pool.rows[i]["seed"] not in exposed],
                train_slice=tr_idx[:cs.READOUT_N])
    res = dict(scope="W 선택자 폭별 병목 분리(무학습) — 다섯 상자·폭·문자 폭·종횡비·교란", device=DEVICE, gate=gate,
               design=dict(selector=dict(file=args.ckpt, sha256=sha_file(sel_ck), note="13차 대조군 = 12차 W 와 텐서 동일"),
                           reader=dict(file=reader_ck.name, sha256=sha_file(reader_ck)),
                           variants={k: dict(desc=d, oracle=o) for k, d, o in V},
                           width_bins=dict(lt110="<110px", ge110_lt130="[110,130)", ge130="≥130"),
                           aspect_bins=list(ASPECT_BINS), digit_w_bins=list(DIGITW_BINS),
                           inference="단일 입력"),
               sets={}, run_b_check={}, overall={}, by_width={}, by_aspect={}, by_digit_w={}, pairs_3_vs_4={},
               confounders={})
    for name, idxs in sets.items():
        rows = analyze(sel, rdr, pool, idxs)
        res["sets"][name] = len(rows)
        res["run_b_check"][name] = f"{sum(r['run_b_check'] for r in rows)}/{len(rows)}"
        res["overall"][name] = agg(rows)
        res["by_width"][name] = {k: agg([r for r in rows if wkey(r) == k]) for k in WIDTH_KEYS}
        res["by_aspect"][name] = {f"[{lo},{hi})": agg([r for r in rows if lo <= r["aspect"] < hi])
                                  for lo, hi in zip(ASPECT_BINS[:-1], ASPECT_BINS[1:])}
        res["by_digit_w"][name] = {f"[{lo},{hi})": agg([r for r in rows if lo <= r["digit_w"] < hi])
                                   for lo, hi in zip(DIGITW_BINS[:-1], DIGITW_BINS[1:])}
        res["pairs_3_vs_4"][name] = dict(overall=pairs(rows),
                                         **{k: pairs([r for r in rows if wkey(r) == k]) for k in WIDTH_KEYS})
        # 교란 표 — 가족·프로파일·가로 위치·대비 (폭 구간 안에서 읽을 수 있게)
        conf = {}
        for field, get in (("family", lambda r: pool.rows[r["i"]]["family"]),
                           ("profile", lambda r: pool.rows[r["i"]]["profile"]),
                           ("c_deg_band", lambda r: "lt0.6" if (pool.rows[r["i"]]["c_deg"] or 1) < 0.6 else "ge0.6"),
                           ("x_band", lambda r: "left" if (pool.rows[r["i"]]["gt_box_letterbox"][0] + pool.rows[r["i"]]["gt_box_letterbox"][2]) / 2 / IN_SIZE < 1 / 3 else "mid")):
            conf[field] = {}
            for k in WIDTH_KEYS:
                sub = [r for r in rows if wkey(r) == k]
                conf[field][k] = {str(vv): dict(n=sum(1 for r in sub if get(r) == vv),
                                                actual_full=sum(r["variants"]["1_actual"]["stroke_full"] for r in sub if get(r) == vv),
                                                gtcell_pred_full=sum(r["variants"]["3_gt_cell_pred_size"]["stroke_full"] for r in sub if get(r) == vv))
                                  for vv in sorted({get(r) for r in sub}, key=str)}
        res["confounders"][name] = conf
        v = res["overall"][name]
        print(f"[{name}] n={len(rows)} run_b {res['run_b_check'][name]} | " + " | ".join(
            f"{nm}: ex {v[nm]['raw_exact']} full {v[nm]['stroke_full']}" for nm, _d, _o in V)
            + f" | rank med {v['gt_cell_rank_median']}", flush=True)
        for k in WIDTH_KEYS:
            b = res["by_width"][name][k]
            print(f"   {k}: n={b['n']} ①ex {b['1_actual']['raw_exact']} full {b['1_actual']['stroke_full']} "
                  f"③ex {b['3_gt_cell_pred_size']['raw_exact']} full {b['3_gt_cell_pred_size']['stroke_full']} "
                  f"⑤ex {b['5_gt_true']['raw_exact']} size① {[round(x, 2) for x in b['1_actual']['median_size_ratio']]} "
                  f"size③ {[round(x, 2) for x in b['3_gt_cell_pred_size']['median_size_ratio']]} cut {b['actual_cut_side_scenes']}", flush=True)
        json.dump(vpc.jsonable(res), open(out / "w_width_decomp.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=DEVICE,
                              gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), diagnose_selector_geometry_sha256=sha_file(HERE / "diagnose_selector_geometry.py"),
                                diagnose_selector_wide_ab_sha256=sha_file(HERE / "diagnose_selector_wide_ab.py"),
                                compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                                sel_wide_ab_json_sha256=sha_file(wide / "sel_wide_ab.json"))
    res["not_claimed"] = ["폭 ≥110 원인 확정(판정)", "채택", "실촬 성적"]
    json.dump(vpc.jsonable(res), open(out / "w_width_decomp.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), sha256=sha_file(out / "w_width_decomp.json")),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
