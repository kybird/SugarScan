"""선택자 기하의 한계 분리 — 위치·크기·셀 양자화를 다섯 상자로 가른다 (2026-11-24, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 11차. Codex 2026-11-23 22:17 판정:
"다음 작업은 무학습: 10차 두 2K 체크포인트와 고정 j50 reader, 같은 280 seed·277 미노출
보조 열. 한 표에 각 팔 (1) 실제 top1 중심+그 셀의 예측 크기 (2) 같은 실제 중심+정답 폭·
높이 (3) GT 중심 셀 중심+해당 셀의 예측 폭·높이 (4) GT 중심 셀 중심+정답 폭·높이 (5) GT
실수 중심+정답 크기를 동일 좌표 역변환·클립·crop_loader_path 로 줄 것. … 모든 GT 사용
열에는 oracle 을 표기하고 채택 판단과 확정 지표에서 제외. … 원래 heatmap 의 GT 셀 순위,
GT 중심에서 한 셀 이내 최고 순위, top1/3/5 에 든 후보 중 최고 획 커버리지 상한을 참고 열로
보고. 후보별 크기는 해당 셀에서 읽고 중복 인접 최대점은 3x3 국소 최대점의 tie 규칙을
명시한다. Top-k 는 오라클 진단이며 실제 후보 선택에 GT 또는 판독기 confidence 를 쓸 수
없다. 기존 게이트 평가는 1 의 실제 경로에서만 그대로 유지. 1 의 tensor SHA 가 10차 와
같은지 여러 짝 검증. 2·3 중 어느 것이 기하를 주로 복구하는지 pair 표와 익명 예시를
handoff. 정답 크롭 판독 자체가 낮아 보이면 고정 리더 280/277 oracle exact 를 함께
보고해 검출과 판독의 별도 상한으로 기록."

다섯 상자(letterbox 좌표) — 셀 중심 = ((xi+0.5)/G·S, (yi+0.5)/G·S), 크기는 size 머리의
sigmoid·S (predict_box 와 같은 식):
  1 actual        top1 셀 중심 + 그 셀의 예측 크기                     (실제 경로, oracle 아님)
  2 actual+GTsize top1 셀 중심 + 정답 폭·높이                          (oracle: 크기)
  3 GTcell+pred    GT 셀 중심 + GT 셀에서 읽은 예측 폭·높이             (oracle: 위치를 셀 단위로)
  4 GTcell+GTsize  GT 셀 중심 + 정답 폭·높이                           (oracle: 셀 양자화만 남음)
  5 GTtrue         GT 실수 중심 + 정답 폭·높이 = GT 상자                 (oracle: 전부 — 리더의 상한)
GT 셀 = make_target/gt_cell 과 같은 식(int(gx/G·S)). tie 규칙 — top1 은 열람도를 행 우선으로
펼쳤을 때 첫 최댓값. top-k 후보는 열람도 내림차순(같은 값은 행 우선 먼저 셀)으로 돌며
이미 고른 후보와의 체비쇼프 거리가 1 이하면 건너뛴다(3×3 국소 최대점).

사용(assets_dev/train, melotts):
  python -B -u diagnose_selector_geometry.py --pool _diag/scale_pool_20261123 \\
      --run _diag/scale_2k_20261123 --ab _diag/sel_loss_ab_20261123 --out _diag/sel_geometry_20261124
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import verify_path_contract_32 as vpc
from candidate_paths_smoke import (
    CandidateBReader, CandidateBSelector, classify_v2, crop_loader_path, set_deterministic,
    GATE_SCORE, GATE_AREA, IN_SIZE, READ_CONF,
)

HERE = Path(__file__).resolve().parent
DEVICE = cs.DEVICE
ARMS = ("grid_mean", "pos_neg_half")
VARIANTS = (("1_actual", "top1 셀 중심 + 그 셀의 예측 크기", False),
            ("2_actual_center_gt_size", "top1 셀 중심 + 정답 폭·높이", True),
            ("3_gt_cell_pred_size", "GT 셀 중심 + GT 셀의 예측 폭·높이", True),
            ("4_gt_cell_gt_size", "GT 셀 중심 + 정답 폭·높이", True),
            ("5_gt_true", "GT 실수 중심 + 정답 폭·높이", True))
TOPK = (1, 3, 5)
QUEUE_PER_KIND = 8
QUEUE_SEED = 20261130


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(t):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()


def med(vals):
    return float(np.median(vals)) if len(vals) else None


def gt_cell_center(gcx, gcy, G):
    xi, yi = int(gcx / IN_SIZE * G), int(gcy / IN_SIZE * G)          # make_target/gt_cell 과 같은 식
    return min(max(xi, 0), G - 1), min(max(yi, 0), G - 1)


def scene_boxes(obj, sz, g):
    """한 장면의 다섯 상자·참고 열. 전부 letterbox 좌표."""
    heat = torch.sigmoid(obj[0, 0]).cpu().numpy()
    size = (torch.sigmoid(sz[0]).cpu().numpy() * IN_SIZE)              # (2,G,G) px — [0]=폭, [1]=높이
    G = heat.shape[0]
    gw, gh = g[2] - g[0], g[3] - g[1]
    gcx, gcy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
    gxi, gyi = gt_cell_center(gcx, gcy, G)
    cc = lambda xi, yi: ((xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE)
    box = lambda cx, cy, w, h: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    # 1 상자는 predict_box 그대로(실제 경로와 틀림없이 같게). torch 0차원 텐서는 float32 로
    # 계산하므로 여기서 numpy(float64)로 다시 만들면 정수 경계에서 크롭 범위가 1px 어긋날 수 있다.
    pb = car.predict_box(obj, sz)
    txi, tyi = pb["cell"]
    tcx, tcy = cc(txi, tyi)
    gcx_c, gcy_c = cc(gxi, gyi)
    boxes = {
        "1_actual": pb["lbx"],
        "2_actual_center_gt_size": box(tcx, tcy, gw, gh),
        "3_gt_cell_pred_size": box(gcx_c, gcy_c, size[0, gyi, gxi], size[1, gyi, gxi]),
        "4_gt_cell_gt_size": box(gcx_c, gcy_c, gw, gh),
        "5_gt_true": box(gcx, gcy, gw, gh),
    }
    order = np.argsort(-heat.ravel(), kind="stable")                  # 행 우선 tie
    rank = np.empty(G * G, int)
    rank[order] = np.arange(1, G * G + 1)
    nb = [(gyi + dy) * G + (gxi + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
          if 0 <= gyi + dy < G and 0 <= gxi + dx < G]
    cands = []
    for c in order:
        yi, xi = divmod(int(c), G)
        if all(max(abs(xi - cx), abs(yi - cy)) > 1 for _, cx, cy in cands):
            cands.append((int(c), xi, yi))
            if len(cands) >= max(TOPK):
                break
    ref = dict(gt_cell_rank=int(rank[gyi * G + gxi]), best_rank_within_1cell=int(min(rank[c] for c in nb)),
               top1_cell=(txi, tyi), gt_cell=(gxi, gyi), top1_score=float(heat[tyi, txi]),
               top1_frac=float((size[0, tyi, txi] * size[1, tyi, txi]) / (IN_SIZE * IN_SIZE)),
               candidates=[dict(cell=(xi, yi), score=float(heat[yi, xi]), rank=int(rank[yi * G + xi]),
                                box=box(*cc(xi, yi), size[0, yi, xi], size[1, yi, xi])) for _, xi, yi in cands])
    return boxes, ref


def crop_for(pool, i, lb):
    """letterbox 상자 → 원본 좌표 역변환 → crop_loader_path (run_b 와 같은 경로)."""
    orig = car.letterbox_to_original(lb, *pool.lb(i))
    return crop_loader_path(pool.gray(i), orig), orig


def read_one(rdr, crop):
    """크롭 하나를 단일 입력으로 읽는다(run_b 와 같은 추론 형태) — (text, confidence)."""
    if crop is None:
        return "", 0.0
    with torch.no_grad():
        seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(1).to(DEVICE))
    s_ = seq[0].cpu().numpy()
    return car.greedy(s_), dbn.ctc_conf(s_)


def analyze(arm, sel, rdr, pool, idxs, run_b_check, batch_sens):
    """장면마다 선택자를 **단일 입력**으로 순전파한다(실제 경로와 같은 추론 형태). 배치(32)
    추론은 민감도 기록용으로만 함께 돌린다 — 거의 동점인 셀에서 argmax 가 뒤집히는 장면을 센다."""
    rows, objB, szB = [], {}, {}
    with torch.no_grad():
        for s in range(0, len(idxs), 32):
            part = idxs[s:s + 32]
            o, z = sel(cs.frame_x(pool.frames_u8, part))
            for j, i in enumerate(part):
                objB[i], szB[i] = o[j:j + 1], z[j:j + 1]
        for i in idxs:
            g = pool.rows[i]["gt_box_letterbox"]
            obj, sz = sel(cs.frame_x(pool.frames_u8, [i]))
            boxes, ref = scene_boxes(obj, sz, g)
            boxesB, refB = scene_boxes(objB[i], szB[i], g)
            crops = [crop_for(pool, i, boxes[k]) for k, _n, _o in VARIANTS]
            texts = [read_one(rdr, c) for c, _ in crops]
            gw, gh = g[2] - g[0], g[3] - g[1]
            gcx, gcy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
            value = pool.rows[i]["value"]
            row = dict(i=i, variants={})
            for (name, _desc, oracle), (crop, orig), (text, conf) in zip(VARIANTS, crops, texts):
                full, cover, state = cs.stroke_state(pool, i, orig)
                lb = boxes[name]
                cx, cy = (lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2
                row["variants"][name] = dict(
                    oracle=oracle, crop_ok=crop is not None, text=text, confidence=conf,
                    raw_exact=text == value, raw_highconf_wrong=bool(text and text != value and conf >= READ_CONF),
                    stroke_full=full, stroke_cover=cover, stroke_state=state,
                    center_dx=cx - gcx, center_dy=cy - gcy,
                    size_ratio_w=(lb[2] - lb[0]) / gw, size_ratio_h=(lb[3] - lb[1]) / gh,
                    iou=vpc.box_iou(lb, g), crop_sha256=tensor_sha(crop) if crop is not None else None)
            # 실제 경로(run_b, 단일 입력)와 1 상자의 크롭 텐서가 같은가
            rb = car.run_b(sel, rdr, pool.gray(i), cs.frame_x(pool.frames_u8, [i])[0], *pool.lb(i))
            run_b_check.append(tensor_sha(rb["crop"]) == row["variants"]["1_actual"]["crop_sha256"])
            # 배치(32) 추론 — 단일 추론과 top1 셀·크롭이 같은가 (민감도 기록)
            cB, _ = crop_for(pool, i, boxesB["1_actual"])
            batch_sens.append(dict(
                i=i, cell_same=list(ref["top1_cell"]) == list(refB["top1_cell"]),
                crop_same=bool(cB is not None and crops[0][0] is not None
                               and tensor_sha(cB) == row["variants"]["1_actual"]["crop_sha256"]),
                top1_score=float(ref["top1_score"]), top1_gap=float(ref["top1_score"] - ref["candidates"][1]["score"])))
            # top-k 참고 열 — 후보(단일 추론) 중 최고 획 커버리지·전체 포함 (오라클 진단, 리더 미사용)
            cov, full = [], []
            for c in ref["candidates"]:
                _crop, orig = crop_for(pool, i, c["box"])
                f, cover, _s = cs.stroke_state(pool, i, orig)
                cov.append(cover)
                full.append(f)
            row["ref"] = dict(gt_cell_rank=ref["gt_cell_rank"], best_rank_within_1cell=ref["best_rank_within_1cell"],
                              top1_cell_hit=(list(ref["top1_cell"]) == list(ref["gt_cell"])),
                              top1_score=ref["top1_score"], top1_frac=ref["top1_frac"], top1_gap=row_gap(ref),
                              topk_best_stroke_cover={str(k): max(cov[:k]) for k in TOPK},
                              topk_any_full={str(k): any(full[:k]) for k in TOPK},        # 인증 경계 규칙 기준
                              n_candidates=len(cov))
            # 게이트 평가는 실제 경로(1)에만
            v = classify_v2(ref["top1_score"], ref["top1_frac"], row["variants"]["1_actual"]["text"],
                            row["variants"]["1_actual"]["confidence"], dict(source="human", value=int(value)))
            row["actual_gate"] = dict(stage=v["stage"], outcome=v["outcome"],
                                      gate_pass=bool(ref["top1_score"] >= GATE_SCORE and ref["top1_frac"] >= GATE_AREA))
            rows.append(row)
    return rows


def row_gap(ref):
    """top1 점수 − 다음 후보(3×3 국소 최대점) 점수. 후보가 하나뿐이면 None."""
    return float(ref["top1_score"] - ref["candidates"][1]["score"]) if len(ref["candidates"]) > 1 else None


def variant_metrics(rows, name):
    vs = [r["variants"][name] for r in rows]
    return dict(
        n=len(vs), oracle=vs[0]["oracle"], raw_exact=sum(v["raw_exact"] for v in vs),
        raw_highconf_wrong=sum(v["raw_highconf_wrong"] for v in vs),
        raw_lowconf_exact=sum(v["raw_exact"] and v["confidence"] < READ_CONF for v in vs),
        stroke_state=dict(Counter(v["stroke_state"] for v in vs)),
        median_stroke_cover=med([v["stroke_cover"] for v in vs]),
        iou50=sum(v["iou"] >= .5 for v in vs), median_iou=med([v["iou"] for v in vs]),
        median_abs_center_err_px=[med([abs(v["center_dx"]) for v in vs]), med([abs(v["center_dy"]) for v in vs])],
        median_center_err_cells=med([np.hypot(v["center_dx"], v["center_dy"]) / (IN_SIZE / 52) for v in vs]),
        median_size_ratio=[med([v["size_ratio_w"] for v in vs]), med([v["size_ratio_h"] for v in vs])])


def pair_table(rows, a="2_actual_center_gt_size", b="3_gt_cell_pred_size"):
    """두 oracle 열 중 무엇이 기하(IoU≥.5·획 전체)를 복구하는가."""
    out = {}
    for key, fn in (("iou50", lambda v: v["iou"] >= .5), ("stroke_full", lambda v: v["stroke_full"]),
                    ("raw_exact", lambda v: v["raw_exact"])):
        ca = [fn(r["variants"][a]) for r in rows]
        cb = [fn(r["variants"][b]) for r in rows]
        out[key] = dict(both=sum(x and y for x, y in zip(ca, cb)), only_2_actual_center_gt_size=sum(x and not y for x, y in zip(ca, cb)),
                        only_3_gt_cell_pred_size=sum(y and not x for x, y in zip(ca, cb)), neither=sum(not x and not y for x, y in zip(ca, cb)))
    return out


def panel(u8):
    big_wh = (int(round(u8.shape[1] * IN_SIZE / u8.shape[0])), IN_SIZE)
    return cv2.cvtColor(cv2.resize(u8, big_wh, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def to_u8(t):
    return np.clip(np.round((np.asarray(t) + 0.5) * 255), 0, 255).astype(np.uint8)


def main():
    global DEVICE
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ab", type=Path, required=True)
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
    run, ab = args.run.resolve(), args.ab.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    abj = json.loads((ab / "sel_loss_ab.json").read_text(encoding="utf-8"))
    last = str(prev["design"]["checkpoints"][-1])
    reader_ck = run / "ckpt" / f"RDR_j50_{last}.pt"
    sel_paths = {arm: ab / "ckpt" / f"SEL_{arm}_{last}.pt" for arm in ARMS}
    gate = dict(reader_sha_ok=prev["reader"]["j50"]["checkpoint_sha256"][last] == sha_file(reader_ck),
                selector_sha_ok={arm: abj["arms"][arm]["checkpoint_sha256"][last] == sha_file(sel_paths[arm]) for arm in ARMS},
                pool_json_sha_ok=prev["hash_bindings"]["pool_json_sha256"] == sha_file(pool.dir / "pool.json"))
    gate["passed"] = bool(gate["reader_sha_ok"] and gate["pool_json_sha_ok"] and all(gate["selector_sha_ok"].values()))
    print(f"gate passed={gate['passed']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 체크포인트 해시가 기록과 다르다")

    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    sets = dict(val280=va_idx, val277_unexposed=[i for i in va_idx if pool.rows[i]["seed"] not in exposed],
                train_slice=tr_idx[:cs.READOUT_N])
    assert len(sets["val280"]) == 280 and len(sets["val277_unexposed"]) == 277
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(torch.load(reader_ck, map_location=DEVICE)["state"])
    res = dict(scope="선택자 기하 한계 분리(무학습) — 다섯 상자·top-k 참고 열", device=DEVICE, gate=gate,
               design=dict(reader=dict(file=reader_ck.name, sha256=sha_file(reader_ck)),
                           selectors={arm: dict(file=sel_paths[arm].name, sha256=sha_file(sel_paths[arm])) for arm in ARMS},
                           variants={k: dict(desc=d, oracle=o) for k, d, o in VARIANTS},
                           tie_rule="top1 = 열람도를 행 우선으로 펼쳤을 때 첫 최댓값. top-k 후보 = 열람도 내림차순(같은 값은 행 우선), 이미 고른 후보와 체비쇼프 거리 ≤1 인 셀은 건너뜀(3×3 국소 최대점).",
                           gt_width_height_units="letterbox 좌표 px — GT 상자 = 원본*r+pad (train_band.letterbox), size 머리 = sigmoid·S(px)",
                           topk_note="top-k 는 오라클 진단 — 실제 후보 선택에 GT 나 판독기 확신도를 쓰지 않는다",
                           sets={k: len(v) for k, v in sets.items()}),
               arms={})
    for arm in ARMS:
        sel = CandidateBSelector().to(DEVICE).eval()
        sel.load_state_dict(torch.load(sel_paths[arm], map_location=DEVICE)["state"])
        res["arms"][arm] = {}
        for name, idxs in sets.items():
            chk, sens = [], []
            rows = analyze(arm, sel, rdr, pool, idxs, chk, sens)
            agg = dict(variants={k: variant_metrics(rows, k) for k, _d, _o in VARIANTS},
                       run_b_crop_identical_to_variant1=f"{sum(chk)}/{len(chk)}",
                       batch32_vs_single=dict(
                           crop_identical=f"{sum(x['crop_same'] for x in sens)}/{len(sens)}",
                           cell_identical=f"{sum(x['cell_same'] for x in sens)}/{len(sens)}",
                           crop_differs_ids=[x["i"] for x in sens if not x["crop_same"]],
                           median_top1_gap=med([x["top1_gap"] for x in sens if x["top1_gap"] is not None]),
                           median_top1_gap_where_differs=med([x["top1_gap"] for x in sens if not x["crop_same"] and x["top1_gap"] is not None])),
                       pairs_2_vs_3=pair_table(rows),
                       ref=dict(gt_cell_rank_median=med([r["ref"]["gt_cell_rank"] for r in rows]),
                                gt_cell_rank_p75=float(np.percentile([r["ref"]["gt_cell_rank"] for r in rows], 75)),
                                gt_cell_in_top1=sum(r["ref"]["gt_cell_rank"] == 1 for r in rows),
                                gt_cell_in_top3=sum(r["ref"]["gt_cell_rank"] <= 3 for r in rows),
                                gt_cell_in_top5=sum(r["ref"]["gt_cell_rank"] <= 5 for r in rows),
                                best_rank_within_1cell_in_top1=sum(r["ref"]["best_rank_within_1cell"] == 1 for r in rows),
                                best_rank_within_1cell_in_top3=sum(r["ref"]["best_rank_within_1cell"] <= 3 for r in rows),
                                best_rank_within_1cell_in_top5=sum(r["ref"]["best_rank_within_1cell"] <= 5 for r in rows),
                                topk_best_stroke_cover_median={k: med([r["ref"]["topk_best_stroke_cover"][k] for r in rows]) for k in ("1", "3", "5")},
                                topk_any_full={k: sum(r["ref"]["topk_any_full"][k] for r in rows) for k in ("1", "3", "5")}),
                       actual_gate=dict(gate_pass=sum(r["actual_gate"]["gate_pass"] for r in rows),
                                        stage=dict(Counter(r["actual_gate"]["stage"] for r in rows)),
                                        final_exact=sum(r["actual_gate"]["outcome"] == "correct" for r in rows),
                                        final_wrong=sum(r["actual_gate"]["outcome"] == "wrong" for r in rows)),
                       strata_n={str(k): v for k, v in sorted(Counter(f"d{pool.rows[r['i']]['digit_n']}/{pool.rows[r['i']]['family']}" for r in rows).items())},
                       strata_raw_exact_by_digit={
                           f"d{dn}": dict(n=sum(1 for r in rows if pool.rows[r["i"]]["digit_n"] == dn),
                                          raw_exact={vn: sum(r["variants"][vn]["raw_exact"] for r in rows
                                                             if pool.rows[r["i"]]["digit_n"] == dn)
                                                     for vn, _d, _o in VARIANTS})
                           for dn in (2, 3)},
                       rows=rows)
            res["arms"][arm][name] = agg
            v1, v5 = agg["variants"]["1_actual"], agg["variants"]["5_gt_true"]
            print(f"[{arm} {name}] " + " | ".join(
                f"{k}: exact {agg['variants'][k]['raw_exact']} strokes {agg['variants'][k]['stroke_state']} "
                f"IoU≥.5 {agg['variants'][k]['iou50']} err {[round(x, 1) for x in agg['variants'][k]['median_abs_center_err_px']]} "
                f"size {[round(x, 2) for x in agg['variants'][k]['median_size_ratio']]}" for k, _d, _o in VARIANTS)
                + f" | run_b≡v1 {agg['run_b_crop_identical_to_variant1']} | ref rank med {agg['ref']['gt_cell_rank_median']} "
                  f"top1/3/5 {agg['ref']['gt_cell_in_top1']}/{agg['ref']['gt_cell_in_top3']}/{agg['ref']['gt_cell_in_top5']} "
                  f"±1cell top1/3/5 {agg['ref']['best_rank_within_1cell_in_top1']}/{agg['ref']['best_rank_within_1cell_in_top3']}/"
                  f"{agg['ref']['best_rank_within_1cell_in_top5']} topk full {agg['ref']['topk_any_full']} | gate "
                  f"{agg['actual_gate']} | batch32 vs single {agg['batch32_vs_single']['crop_identical']} "
                  f"(cell {agg['batch32_vs_single']['cell_identical']})", flush=True)
            json.dump(vpc.jsonable(res), open(out / "sel_geometry.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 익명 예시 — 2 만 기하 복구(IoU≥.5) / 3 만 복구 / 둘 다 못 복구, val 280 에서 팔별로
    rng = random.Random(QUEUE_SEED)
    picks = []
    for arm in ARMS:
        rows = res["arms"][arm]["val280"]["rows"]
        only2 = [r["i"] for r in rows if r["variants"]["2_actual_center_gt_size"]["iou"] >= .5 and r["variants"]["3_gt_cell_pred_size"]["iou"] < .5]
        only3 = [r["i"] for r in rows if r["variants"]["3_gt_cell_pred_size"]["iou"] >= .5 and r["variants"]["2_actual_center_gt_size"]["iou"] < .5]
        neither = [r["i"] for r in rows if r["variants"]["2_actual_center_gt_size"]["iou"] < .5 and r["variants"]["3_gt_cell_pred_size"]["iou"] < .5]
        for kind, cand in (("only_2_recovers", only2), ("only_3_recovers", only3), ("neither", neither)):
            picks += [(arm, kind, i) for i in rng.sample(sorted(cand), min(QUEUE_PER_KIND, len(cand)))]
    sels = {}
    for arm in ARMS:
        sels[arm] = CandidateBSelector().to(DEVICE).eval()
        sels[arm].load_state_dict(torch.load(sel_paths[arm], map_location=DEVICE)["state"])
    q = out / "queue"
    q.mkdir()
    public, sealed = [], []
    items = []
    with torch.no_grad():
        for arm, kind, i in picks:
            obj, sz = sels[arm](cs.frame_x(pool.frames_u8, [i]))
            boxes, _ref = scene_boxes(obj, sz, pool.rows[i]["gt_box_letterbox"])
            crops = [crop_for(pool, i, boxes[k]) for k, _d, _o in VARIANTS]
            texts = [read_one(rdr, c) for c, _ in crops]
            tiles = [cv2.cvtColor(pool.frames_u8[i], cv2.COLOR_GRAY2BGR), panel(to_u8(pool.crops[i]))]
            info = {}
            for (k, _d, _o), (c, orig), (t, cf) in zip(VARIANTS, crops, texts):
                full, cover, state = cs.stroke_state(pool, i, orig)
                tiles.append(panel(to_u8(c)) if c is not None else np.zeros((IN_SIZE, 624, 3), np.uint8))
                info[k] = dict(text=t, confidence=cf, stroke_state=state, stroke_cover=cover)
            items.append(dict(arm=arm, kind=kind, img=np.hstack(tiles), scene=i,
                              sealed=dict(arm=arm, kind=kind, scene=i, seed=pool.rows[i]["seed"], value=pool.rows[i]["value"], **info)))
    order = list(range(len(items)))
    random.Random(QUEUE_SEED + 1).shuffle(order)
    for n, j in enumerate(order, 1):
        anon = f"g{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, png_roundtrip_identical=bool(np.array_equal(back, items[j]["img"])), **items[j]["sealed"]))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    res["queue"] = dict(public_rows=len(public), by_kind=dict(Counter(f"{a}:{k}" for a, k, _ in picks)),
                        public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                        all_png_roundtrip_identical=all(s["png_roundtrip_identical"] for s in sealed))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=DEVICE,
                              gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                                compare_ab_real_path_sha256=sha_file(HERE / "compare_ab_real_path.py"),
                                sel_loss_ab_json_sha256=sha_file(ab / "sel_loss_ab.json"),
                                run_scale_2k_json_sha256=sha_file(run / "scale_2k.json"))
    res["not_claimed"] = ["채택 판단(oracle 열은 제외)", "실제 후보 선택에 GT·판독기 확신도 사용", "실촬 성적"]
    json.dump(vpc.jsonable(res), open(out / "sel_geometry.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), queue=res["queue"],
                          sha256=sha_file(out / "sel_geometry.json")), ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
