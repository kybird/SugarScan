"""40차 — 선택자 감독의 빈틈 확인 (2026-11-25, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 22:36 지시(원문):
"40차는 새 학습 전에 선택자 감독의 빈틈을 확인하는 작은 무학습 작업만 승인한다. 질문은 합성에 추가한 보조 숫자가 기존 rank B의
보조 손실에서 배경으로 실제 선택될 수 있었는가이다. 39차 학습 manifest에서 변경 rows 876 중 장면 ID 앞순 등 사전 고정한 결정적
표본 최대 64쌍만 사용한다. 계획에 각 보조 숫자 rect가 없으면 그 표본만 기존 seed로 재현해 39차 캐시 SHA와 먼저 대조한다.
정확한 416 변환과 기존 52×52 그리드로 실제 보조 숫자 다각형·GT 밴드·GT 중심 셀·1셀 여유 띠를 같은 좌표에 놓는다. crop과
좌표를 섞지 않는다. 각 보조 줄의 셀 중심 표본 수, GT 양성/여유 띠/유효 배경별 분포, 후보 셀이 하나도 없는 장면을 기록한다.
25차 rank B와 39차 양팔을 고정해서 같은 숫자 장면의 raw logit(혈당 GT 중심, 보조 줄 최대, 기존 bg_cell_mask 최댓값 및
좌표)을 비교한다. aux_loss_batch가 실제로 고른 배경 최고 셀이 보조 줄에 속하는 비율과 일반 BCE에서는 보조 셀에 어떤
라벨이 부여되는지를 분리한다. … 좌표가 겹치는 반례와 절단·회전 포함 최대 8판을 올린다. 비혈당 줄이 주된 오류라는 결론을
내리지 않는다. 39차 보존 큐 기반으로 시간날짜 7장과 혈당 영역 16장을 분리하고, 후보 위치를 대략 맞춘 장면에서 앞자리
잘림과 전획 포함 판독 실패를 따로 적되 판단 애매한 판만 눈검 handoff."

A(감독 기하): 표본 = bake39.json changed_indices 앞에서 --n 개(장면 ID 오름차순 — 사전 고정 규칙). 각 장면을 같은 시드로
  다시 렌더해 두 팔의 416 프레임이 39차 캐시와 바이트 동치인지 먼저 본다. 숫자 팔(B) 프레임의 416 좌표에
  보조 숫자 다각형(훅 좌표 → 캔버스 동차변환 → letterbox 정방향 v*r+pad), GT 밴드 쿼드, GT 상자, GT 중심 셀, 1셀 여유 띠
  (train_rank_ab.bg_cell_mask)를 놓는다. 셀 중심이 보조 다각형 안에 드는 셀을 모아 그 셀들의 감독 범주(BCE 양성·GT 상자 안·
  여유 띠·유효 배경)를 센다. 고정 모델(REF = 24차 rank B, A39, B39)의 raw logit 로 GT 중심·보조 줄 최대·배경 최대와
  좌표, aux_loss_batch 의 배경 최고 셀이 보조 줄에 속하는지를 적는다.
B(39차 큐 재분류): 39차 새 오확정 24건을 원본 해상도 눈검 라벨(--labels, 시간·날짜 줄/혈당 숫자 위)로 가르고, 혈당 숫자 위
  장면은 사람 밴드 상자 또는 정답 전체를 읽은 팔의 상자(대리)를 기준으로 잘림 방향과 판독 관계를 적는다. 기준이 없는
  장면만 애매한 판으로 남긴다. 학습·대량 생성·전량 재평가·게이트 변경 0.

사용(assets_dev/train, melotts python -B -u): diag_supervision_gap_40.py --pool _diag/scale_pool_20261123
    --bake _diag/confuse_39_bake_20261125 --rank _diag/rank_ab_20261125 --train39 _diag/confuse_39_train_20261125
    --eval _diag/confuse_39_eval_b_20261125 --labels <visual_labels.json> --out <새 폴더> [--n 64] [--panels 8]
"""
import argparse
import hashlib
import json
import platform
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

import compare_ab_real_path as car
import confuse_pairs_38 as c38
import diagnose_bn_stats as dbn
import diagnose_w_3seed as d3
import score_w_real as sw
import train_rank_ab as tra
import verify_path_contract_32 as vpc
from candidate_paths_smoke import IN_SIZE, make_target
from train_band import letterbox

HERE = Path(__file__).resolve().parent
G = 52
ROWS_FRAC = 0.30
ARMS = ("REF", "A39", "B39")
ROWS_SPEC = dict(region="rows", aux_h_frac=ROWS_FRAC)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def cat_grid(gt_box, gcell, bg):
    """셀 하나의 감독 범주 — pos(BCE 양성 = GT 중심 셀)·gt_box(GT 상자 안, 양성 아님)·margin(여유 띠: 배경 마스크가 거짓이고
    GT 상자 밖)·bg(유효 배경)."""
    xs = (torch.arange(G, dtype=torch.float32) + 0.5) / G * IN_SIZE
    cx, cy = torch.meshgrid(xs, xs, indexing="xy")
    in_box = (cx >= gt_box[0]) & (cx <= gt_box[2]) & (cy >= gt_box[1]) & (cy <= gt_box[3])
    cat = np.full((G, G), "bg", dtype=object)
    cat[~bg.numpy()] = "margin"
    cat[in_box.numpy()] = "gt_box"
    if gcell is not None:
        cat[gcell[1], gcell[0]] = "pos"
    return cat, cx.numpy(), cy.numpy()


def tilt(o):
    q = np.asarray(o["quad"], np.float64)
    return float(np.degrees(np.arctan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])))


def logits(sel, lb, dev):
    """cs.frame_x 와 같은 입력(u8 → float/255, (1,1,S,S))으로 선택자 objectness raw logit 격자."""
    x = torch.from_numpy(np.ascontiguousarray(lb)[None]).float().div(255).unsqueeze(1).to(dev)
    with torch.no_grad():
        obj, _sz = sel(x)
    return obj[0, 0].float().cpu().numpy()


def gap_scene(i, row, models, frames_a, frames_b, dev):
    seed = row["seed"]
    A, _ra = c38.render(seed, dict(ROWS_SPEC, arm="pattern"))
    B, rb = c38.render(seed, dict(ROWS_SPEC, arm="digits"))
    lb_a = np.ascontiguousarray(c38.letterbox(A["panel"], IN_SIZE)[0])
    lb_b, r, dx, dy = c38.letterbox(B["panel"], IN_SIZE)
    lb_b = np.ascontiguousarray(lb_b)
    H, W = B["panel"].shape
    Hm = c38.p33.panel_to_image(B)[0]
    polys = c38.region_of(None, Hm, H, W, c38.rects_of(rb, B["glass_rect_panel"]))[0]
    to416 = lambda x, y: (float(x) * r + dx, float(y) * r + dy)
    aux416 = [np.array([to416(x, y) for x, y in p], np.float32) for p in polys]
    gt416 = np.array([to416(x, y) for x, y in np.asarray(B["quad"], np.float64)], np.float32)
    gt_box = row["gt_box_letterbox"]
    gcell = car.gt_cell(gt_box, G)
    bg = tra.bg_cell_mask(gt_box, G, torch.device("cpu"), margin_cells=1)
    cat, cx, cy = cat_grid(gt_box, gcell, bg)
    target = make_target(dict(positive=True, box=gt_box), G).numpy()
    inside = np.zeros((G, G), bool)
    per_row = []
    for p in aux416:
        m = np.array([[cv2.pointPolygonTest(p, (float(cx[y, x]), float(cy[y, x])), False) >= 0 for x in range(G)] for y in range(G)])
        inside |= m
        per_row.append(dict(n_cells=int(m.sum()), by_cat=dict(Counter(cat[m].tolist())),
                            bce_label_counts={str(k): v for k, v in Counter(target[m].ravel().tolist()).items()}))
    bgm = bg.numpy()
    rec = dict(i=i, seed=seed, profile=row["profile"], value=row["value"], tilt_deg=round(tilt(B), 1), letterbox=[r, dx, dy],
               aux_cell_list=[[int(x), int(y), str(cat[y, x])] for y, x in zip(*np.nonzero(inside))],
               cache_match=dict(A=bool(np.array_equal(lb_a, frames_a[i])), B=bool(np.array_equal(lb_b, frames_b[i]))),
               rows_text=[x["text"] for x in rb["rows"]], gt_box=gt_box, gt_cell=gcell, gt_poly_416=gt416.tolist(),
               aux_polys_416=[p.tolist() for p in aux416],
               aux_poly_outside_frame=bool(any(p[:, 0].min() < 0 or p[:, 1].min() < 0 or p[:, 0].max() > IN_SIZE or p[:, 1].max() > IN_SIZE
                                                for p in aux416)),
               aux_rows=per_row, aux_cells=int(inside.sum()), aux_by_cat=dict(Counter(cat[inside].tolist())),
               aux_bce_labels={str(k): v for k, v in Counter(target[inside].ravel().tolist()).items()},
               aux_overlaps_gt_cats={k: int(v) for k, v in Counter(cat[inside].tolist()).items() if k in ("pos", "gt_box", "margin")},
               bg_cells=int(bgm.sum()), models={})
    for name, sel in models.items():
        rec["models"][name] = {}
        for inp, lb in (("digits", lb_b), ("hatch", lb_a)):
            log = logits(sel, lb, dev)
            m = dict(gt_centre_logit=(float(log[gcell[1], gcell[0]]) if gcell else None),
                     gt_centre_sigmoid=(float(torch.sigmoid(torch.tensor(log[gcell[1], gcell[0]]))) if gcell else None))
            if bgm.any():
                flat = np.where(bgm, log, -np.inf).ravel()
                order = np.argsort(flat)[::-1][:5]
                k = int(order[0])
                by, bx = divmod(k, G)
                m.update(bg_max_logit=float(log[by, bx]), bg_max_sigmoid=float(torch.sigmoid(torch.tensor(log[by, bx]))),
                         bg_max_cell=[int(bx), int(by)], bg_max_in_aux=bool(inside[by, bx]), bg_max_cat=str(cat[by, bx]),
                         top5_bg_in_aux=int(sum(inside[int(kk) // G, int(kk) % G] for kk in order)))
                if gcell is not None:
                    m["aux_loss"] = float(torch.nn.functional.softplus(torch.tensor(log[by, bx] - log[gcell[1], gcell[0]])))
            if inside.any():
                k = int(np.argmax(np.where(inside, log, -np.inf).ravel()))
                by, bx = divmod(k, G)
                m.update(aux_max_logit=float(log[by, bx]), aux_max_sigmoid=float(torch.sigmoid(torch.tensor(log[by, bx]))),
                         aux_max_cell=[int(bx), int(by)], aux_max_cat=str(cat[by, bx]))
                if gcell is not None:
                    m["aux_max_minus_gt"] = float(log[by, bx] - log[gcell[1], gcell[0]])
            rec["models"][name][inp] = m
    return rec, lb_b, lb_a, (gcell, bgm, inside, cat)


def trace(args, recs, geo, keep, dev):
    """양팔 각각의 학습 시점 체크포인트를 자기 학습 입력(B39 = 숫자 프레임, A39 = 빗금 프레임)에 돌려, 그 시점 모델에서
    aux_loss_batch 가 고를 배경 최고 셀이 보조 줄에 속하는지 본다(추론만 — 학습 중 매 스텝의 선택은 아니고 체크포인트 시점의 근사)."""
    tdir = args.train39.resolve() / "ckpt"
    out = {}
    for arm, inp in (("B39", 0), ("A39", 1)):
        for step in args.trace_steps:
            p = tdir / f"SEL_rank_C39{arm[0]}_{step}.pt"
            if not p.exists():
                continue
            sel = d3.load_sel(p)
            flags, top5, above, losses, ids = [], [], [], [], []
            for r in recs:
                gcell, bgm, inside, _cat = geo[r["i"]]
                log = logits(sel, keep[r["i"]][inp], dev)
                if bgm.any() and gcell is not None:
                    flat = np.where(bgm, log, -np.inf).ravel()
                    order = np.argsort(flat)[::-1][:5]
                    by, bx = divmod(int(order[0]), G)
                    flags.append(bool(inside[by, bx]))
                    top5.append(int(sum(inside[int(kk) // G, int(kk) % G] for kk in order)))
                    losses.append(float(torch.nn.functional.softplus(torch.tensor(log[by, bx] - log[gcell[1], gcell[0]]))))
                    if inside[by, bx]:
                        ids.append(r["i"])
                if inside.any() and gcell is not None:
                    k = int(np.argmax(np.where(inside, log, -np.inf).ravel()))
                    above.append(bool(log[divmod(k, G)] > log[gcell[1], gcell[0]]))
            out[f"{arm}:{step}"] = dict(ckpt_sha256=sha_file(p), n=len(recs), bg_max_in_aux=f"{sum(flags)}/{len(flags)}", top5_bg_in_aux=int(sum(top5)),
                                        scenes_top5_has_aux=int(sum(t > 0 for t in top5)),
                                        aux_max_above_gt=f"{sum(above)}/{len(above)}", aux_loss_mean=(float(np.mean(losses)) if losses else None),
                                        scenes_bg_in_aux=ids)
    return out


DOT = dict(bg=(0, 220, 255), margin=(0, 140, 255), gt_box=(255, 0, 255), pos=(0, 255, 0))


def draw_cells(im, s, m):
    """셀 중심 점(보조 줄을 가리는 셀 — 범주별 색: 배경 노랑·여유 띠 주황·GT 상자 안 자주·양성 초록), GT 셀, 배경 최고 셀(빨강),
    보조 줄 최고 셀(파랑)."""
    for x, y, c in s["aux_cell_list"]:
        cv2.circle(im, (x * 8 + 4, y * 8 + 4), 2, DOT.get(c, (255, 255, 255)), -1)
    if s["gt_cell"]:
        cv2.rectangle(im, (s["gt_cell"][0] * 8, s["gt_cell"][1] * 8), (s["gt_cell"][0] * 8 + 7, s["gt_cell"][1] * 8 + 7), (0, 255, 0), 1)
    for key, col in (("bg_max_cell", (0, 0, 255)), ("aux_max_cell", (255, 128, 0))):
        if m.get(key):
            cv2.rectangle(im, (m[key][0] * 8, m[key][1] * 8), (m[key][0] * 8 + 7, m[key][1] * 8 + 7), col, 1)


def heat(sel, lb, dev):
    """raw logit 을 −12..0 척도로(0 에 가까울수록 밝게) 416 으로 확대."""
    log = logits(sel, lb, dev)
    h = (np.clip((log + 12.0) / 12.0, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(cv2.resize(h, (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)


def strip(text, w, h=18):
    s = np.full((h, int(w), 3), 40, np.uint8)
    cv2.putText(s, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return s


def make_panel(path, s, lb_b, lb_a, models, dev):
    """한 장면 판 — 1행·2행: [숫자 입력 + 모델 표시 | 그 모델의 logit 격자] × (REF, A39, B39), 3행: 빗금 입력에 대한 세 모델의 logit.
    숫자 입력 위: GT 쿼드·상자 시안, 보조 숫자 다각형 노랑, 셀 중심 점은 범주별 색(노랑 배경·주황 여유 띠·자주 GT 상자 안)."""
    tiles, labels = [], []
    stat = lambda m: f"gt {m['gt_centre_logit']:.2f} aux {m.get('aux_max_logit', float('nan')):.2f} bg {m.get('bg_max_logit', float('nan')):.2f} bg-in-aux {m.get('bg_max_in_aux')}"
    c = s["aux_by_cat"]
    for name in ARMS:
        m = s["models"][name]["digits"]
        im = cv2.cvtColor(lb_b, cv2.COLOR_GRAY2BGR)
        cv2.polylines(im, [np.round(np.asarray(s["gt_poly_416"], np.float32)).astype(np.int32)], True, (230, 230, 0), 1)
        cv2.rectangle(im, (int(s["gt_box"][0]), int(s["gt_box"][1])), (int(s["gt_box"][2]), int(s["gt_box"][3])), (230, 230, 0), 1)
        for p in s["aux_polys_416"]:
            cv2.polylines(im, [np.round(np.asarray(p, np.float32)).astype(np.int32)], True, (0, 220, 255), 1)
        draw_cells(im, s, m)
        tiles.append(im)
        labels.append(f"{s['i']} {s['profile']} gt={s['value']} row={s['rows_text']} | digit input, {name} marks | aux cells {s['aux_cells']} bg {c.get('bg', 0)} margin {c.get('margin', 0)} gtbox {c.get('gt_box', 0)}")
        hm = heat(models[name], lb_b, dev)
        draw_cells(hm, s, m)
        tiles.append(hm)
        labels.append(f"{name} logits(digit) {stat(m)} | scale -12..0 | dots=aux cells yellow bg/orange margin/magenta gt-box, green GT cell, red bg-max, blue aux-max")
    for name in ARMS:
        m = s["models"][name]["hatch"]
        hm = heat(models[name], lb_a, dev)
        draw_cells(hm, s, m)
        tiles.append(hm)
        labels.append(f"{name} logits(hatch) {stat(m)}")
    gap = np.full((IN_SIZE + 18, 6, 3), 40, np.uint8)
    tagged = [np.vstack([strip(labels[k], IN_SIZE), tiles[k]]) for k in range(len(tiles))]
    rows = [np.hstack([tagged[k], gap, tagged[k + 1], gap, tagged[k + 2], gap, tagged[k + 3]]) for k in range(0, 8, 4)]
    pad = np.full((IN_SIZE + 18, rows[0].shape[1] - tagged[8].shape[1], 3), 40, np.uint8)
    img = np.vstack([rows[0], np.full((6, rows[0].shape[1], 3), 40, np.uint8), rows[1], np.full((6, rows[0].shape[1], 3), 40, np.uint8),
                     np.hstack([tagged[8], pad])])
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f"imwrite failed: {path}")
    return img.shape


def part_a(args, out, dev):
    pool = json.loads((args.pool.resolve() / "pool.json").read_text(encoding="utf-8"))
    bake = json.loads((args.bake.resolve() / "bake39.json").read_text(encoding="utf-8"))
    t39 = json.loads((args.train39.resolve() / "train39.json").read_text(encoding="utf-8"))
    rank = json.loads((args.rank.resolve() / "rank_ab.json").read_text(encoding="utf-8"))
    paths = {"REF": args.rank.resolve() / "ckpt" / "SEL_rank_B_4000.pt", "A39": args.train39.resolve() / "ckpt" / "SEL_rank_C39A_4000.pt",
             "B39": args.train39.resolve() / "ckpt" / "SEL_rank_C39B_4000.pt"}
    shas = {k: sha_file(p) for k, p in paths.items()}
    gate = dict(ref_sha_ok=shas["REF"] == rank["arms"]["B"]["checkpoint_sha256"]["4000"],
                a39_sha_ok=shas["A39"] == t39["arms"]["C39A"]["checkpoint_sha256"]["4000"],
                b39_sha_ok=shas["B39"] == t39["arms"]["C39B"]["checkpoint_sha256"]["4000"], bake_passed=bool(bake["passed"]))
    gate["passed"] = bool(all(gate.values()))
    models = {k: d3.load_sel(p) for k, p in paths.items()}
    za, zb = np.load(args.bake.resolve() / "A" / "pool_inputs.npz"), np.load(args.bake.resolve() / "B" / "pool_inputs.npz")
    fa, fb = za["frames_u8"], zb["frames_u8"]
    changed = [int(x) for x in bake["changed_indices"]]
    sample = changed[:args.n]                                   # 사전 고정 규칙 — 장면 ID 오름차순 앞에서 n 개
    recs, t0, keep, geo = [], time.perf_counter(), {}, {}
    for k, i in enumerate(sample, 1):
        rec, lb_b, lb_a, geo_i = gap_scene(i, pool["rows"][i], models, fa, fb, dev)
        recs.append(rec)
        keep[i] = (lb_b, lb_a)
        geo[i] = geo_i
        if k % 8 == 0 or k == len(sample):
            print(f"  gap {k}/{len(sample)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    n = len(recs)
    tot = Counter()
    for r in recs:
        tot.update(r["aux_by_cat"])
    sum_ = dict(
        n=n, rule="changed_indices 오름차순 앞 n 개(장면 ID)", cache_match=dict(A=sum(r["cache_match"]["A"] for r in recs), B=sum(r["cache_match"]["B"] for r in recs)),
        scenes_with_rows=sum(bool(r["aux_rows"]) for r in recs), rows_total=sum(len(r["aux_rows"]) for r in recs),
        aux_cells=dict(min=min(r["aux_cells"] for r in recs), median=float(np.median([r["aux_cells"] for r in recs])), max=max(r["aux_cells"] for r in recs),
                       total=sum(r["aux_cells"] for r in recs)),
        aux_cells_by_cat=dict(tot), aux_bce_labels={k: sum(r["aux_bce_labels"].get(k, 0) for r in recs) for k in ("1.0", "0.0")},
        scenes_no_aux_cell=sum(r["aux_cells"] == 0 for r in recs), rows_no_cell=sum(x["n_cells"] == 0 for r in recs for x in r["aux_rows"]),
        scenes_aux_overlaps_gt=sum(bool(r["aux_overlaps_gt_cats"]) for r in recs),
        scenes_aux_overlaps_by_cat={k: sum(r["aux_overlaps_gt_cats"].get(k, 0) > 0 for r in recs) for k in ("pos", "gt_box", "margin")},
        scenes_aux_cells_all_excluded_from_bg=sum(r["aux_cells"] > 0 and r["aux_by_cat"].get("bg", 0) == 0 for r in recs),
        scenes_aux_poly_outside_frame=sum(r["aux_poly_outside_frame"] for r in recs), scenes_tilt_ge25=sum(abs(r["tilt_deg"]) >= 25 for r in recs),
        bg_cells_median=float(np.median([r["bg_cells"] for r in recs])), models={})
    for inp in ("digits", "hatch"):
        for name in ARMS:
            ms = [r["models"][name][inp] for r in recs]
            has_aux = [m for m in ms if "aux_max_logit" in m]
            sum_["models"][f"{name}:{inp}"] = dict(
                bg_max_in_aux=f"{sum(bool(m.get('bg_max_in_aux')) for m in ms)}/{sum('bg_max_cell' in m for m in ms)}",
                top5_bg_in_aux=int(sum(m.get("top5_bg_in_aux", 0) for m in ms)),
                bg_max_cat=dict(Counter(m.get("bg_max_cat", "none") for m in ms)),
                aux_loss_mean=float(np.mean([m.get("aux_loss", 0.0) for m in ms])),
                gt_centre_logit_median=float(np.median([m["gt_centre_logit"] for m in ms if m["gt_centre_logit"] is not None])),
                bg_max_logit_median=float(np.median([m["bg_max_logit"] for m in ms if "bg_max_logit" in m])),
                aux_max_logit_median=(float(np.median([m["aux_max_logit"] for m in has_aux])) if has_aux else None),
                aux_max_above_gt_centre=f"{sum(m.get('aux_max_minus_gt', -1e9) > 0 for m in has_aux)}/{len(has_aux)}")
    q = out / "queue"
    q.mkdir()
    picks, seen = [], set()
    for tag, pred in (("overlap_gt", lambda r: bool(r["aux_overlaps_gt_cats"])), ("truncated", lambda r: r["aux_poly_outside_frame"]),
                      ("rotated", lambda r: abs(r["tilt_deg"]) >= 25), ("no_aux_cell", lambda r: r["aux_cells"] == 0), ("plain", lambda r: True)):
        got = 0
        for r in recs:
            if got >= 2 or len(picks) >= args.panels:
                break
            if r["i"] in seen or not pred(r):
                continue
            seen.add(r["i"])
            picks.append((tag, r))
            got += 1
        if len(picks) >= args.panels:
            break
    public, sealed = [], []
    for k, (tag, r) in enumerate(picks[:args.panels], 1):
        png = q / f"q{k:02d}.png"
        shape = make_panel(png, r, *keep[r["i"]], models, dev)
        public.append(dict(png=png.name, sha256=sha_file(png), shape=list(shape)))
        sealed.append(dict(png=png.name, tag=tag, i=r["i"], seed=r["seed"], profile=r["profile"], value=r["value"], tilt_deg=r["tilt_deg"], rows_text=r["rows_text"],
                           aux_cells=r["aux_cells"], aux_by_cat=r["aux_by_cat"], aux_overlaps_gt_cats=r["aux_overlaps_gt_cats"], aux_poly_outside_frame=r["aux_poly_outside_frame"]))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    doc = dict(gate=gate, model_sha256=shas, summary=sum_,
               by_scene={str(r["i"]): dict(seed=r["seed"], profile=r["profile"], value=r["value"], tilt_deg=r["tilt_deg"], rows_text=r["rows_text"],
                                           aux_cells=r["aux_cells"], aux_by_cat=r["aux_by_cat"], aux_overlaps_gt_cats=r["aux_overlaps_gt_cats"],
                                           cache_match=r["cache_match"], gt_box=r["gt_box"], gt_cell=r["gt_cell"],
                                           models={k: {inp: {kk: vv for kk, vv in m.items()} for inp, m in v.items()} for k, v in r["models"].items()})
                           for r in recs},
               queue=dict(n=len(picks[:args.panels]), by_tag=dict(Counter(t for t, _ in picks[:args.panels])), public_sha256=sha_file(q / "manifest_public.json"),
                          sealed_sha256=sha_file(q / "manifest_sealed.json")),
               training_trace=trace(args, recs, geo, keep, dev))
    return doc


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def text_relation(gt, txt):
    if txt == gt:
        return "same"
    if txt and gt.endswith(txt):
        return "suffix_of_gt(앞자리 누락)"
    if txt and gt.startswith(txt):
        return "prefix_of_gt(뒷자리 누락)"
    return "other"


def judge_box(b, ref, tol_frac=0.03):
    """B39 상자가 기준 상자(사람 밴드 또는 정답 전체를 읽은 팔의 상자)를 덮는가, 어느 쪽을 자르는가."""
    tw, th = (ref[2] - ref[0]) * tol_frac, (ref[3] - ref[1]) * tol_frac
    cuts = []
    if b[0] - ref[0] > tw:
        cuts.append("left")
    if ref[2] - b[2] > tw:
        cuts.append("right")
    if b[1] - ref[1] > th:
        cuts.append("top")
    if ref[3] - b[3] > th:
        cuts.append("bottom")
    return cuts, dict(left=round(b[0] - ref[0], 1), right=round(ref[2] - b[2], 1), top=round(b[1] - ref[1], 1), bottom=round(ref[3] - b[3], 1))


def cut_name(sides, ref_name):
    """잘림 판정 이름 — 좌우 잘림(앞자리·뒷자리)과 상하 잘림을 구분한다. 좌우가 온전하면 숫자는 가로로 다 들어 있는 것이다."""
    h = [s for s in sides if s in ("left", "right")]
    v = [s for s in sides if s in ("top", "bottom")]
    if h:
        return "좌우 잘림(" + "+".join(h) + ")" + ("+상하" if v else "")
    if v:
        return "가로는 다 담음·상하 잘림 — 판독 실패"
    return f"잘림 없음(기준: {ref_name}) — 판독 실패"


def part_b(args, out):
    """39차 새 오확정 24건 재분류 — 원본 해상도 눈검 라벨로 시간·날짜 줄/혈당 숫자 위를 가르고, 혈당 숫자 위 장면은
    사람 밴드 상자(있으면) 또는 정답 전체를 읽은 팔의 상자(대리)로 잘림 방향을 적는다. 기준이 없는 장면만 애매한 판으로 남긴다."""
    evd = args.eval.resolve()
    sealed = json.loads((evd / "queue/manifest_sealed.json").read_text(encoding="utf-8"))["rows"]
    rows = {a: {r["id"]: r for r in jsonl(evd / f"rows_datumo_{a}.jsonl")} for a in ("A39", "B39", "REF")}
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    photos, _l, mism, missing = sw.build_lists(json.loads(sw.FREEZE.read_text(encoding="utf-8")), None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    recs = []
    for k, s in enumerate(sealed, 1):
        i = s["id"]
        lab = labels["rows"][str(k)]
        assert lab["id"] == i, (k, lab["id"], i)
        b, a, f = rows["B39"][i], rows["A39"][i], rows["REF"][i]
        gt = str(b["gt_value"])
        rec = dict(k=k, id=i, gt_value=gt, b39_text=b["reader_text"], a39_text=a["reader_text"], ref_text=f["reader_text"], visual_class=lab["class"],
                   text_relation=text_relation(gt, b["reader_text"]), b39_box=b["pred_box_display"], band_diag=b.get("band_diag"))
        if lab["class"] == "time_date":
            rec.update(judgement="비혈당 줄(시간·날짜) 선택", reference=None)
        else:
            ref, src = None, None
            for name, r in (("A39", a), ("REF", f)):
                if r["reader_text"] == gt and r.get("pred_box_display"):
                    ref, src = r["pred_box_display"], f"{name} 박스(정답 전체를 읽음 — 대리)"
                    break
            if b.get("band_diag"):
                rec["band_box_outside_crop_px"] = b["band_diag"]["band_px_outside_crop"]
                rec["band_box_iou"] = b["band_diag"]["iou"]
                bw, bh = b["pred_box_display"][2] - b["pred_box_display"][0], b["pred_box_display"][3] - b["pred_box_display"][1]
                sides = [sd for sd, v in b["band_diag"]["band_px_outside_crop"].items() if v and v > (bw if sd in ("left", "right") else bh) * 0.03]
                rec.update(reference="사람 밴드 상자", cut_sides=sides, judgement=cut_name(sides, "사람 밴드 상자"))
            elif ref:
                cuts, gaps = judge_box(b["pred_box_display"], ref)
                rec.update(reference=src, gaps_px=gaps, cut_sides=cuts, reference_box=ref, judgement=cut_name(cuts, "대리 상자"))
            else:
                rec.update(reference=None, judgement="애매 — 기준 상자 없음(사람 밴드·정답 전체를 읽은 팔 모두 없음)")
        recs.append(rec)
    amb = [r for r in recs if r["judgement"].startswith("애매")]
    q = out / "queue_ambiguous"
    q.mkdir()
    public, sealed_out = [], []
    COL = {"B39": (0, 220, 0), "A39": (0, 0, 255), "REF": (255, 160, 0)}
    tiles = []
    for r in amb[:args.panels]:
        p = by_id[r["id"]]
        arr, _m = sw.load_display(p["path"])
        lb, rr, dx, dy = letterbox(arr, IN_SIZE)
        im = cv2.cvtColor(lb, cv2.COLOR_GRAY2BGR)
        for name in ("B39", "A39", "REF"):
            bx = rows[name][r["id"]]["pred_box_display"]
            if bx:
                cv2.rectangle(im, (max(0, int(bx[0] * rr + dx)), max(0, int(bx[1] * rr + dy))), (min(IN_SIZE - 1, int(bx[2] * rr + dx)), min(IN_SIZE - 1, int(bx[3] * rr + dy))), COL[name], 1)
        im = np.vstack([strip(f"{r['k']:02d} gt={r['gt_value']} B39 '{r['b39_text']}' green | A39 '{r['a39_text']}' red | REF '{r['ref_text']}' orange", IN_SIZE), im])
        tiles.append(im)
    if tiles:
        line = lambda ts: np.hstack(sum([[t, np.full((t.shape[0], 6, 3), 40, np.uint8)] for t in ts[:-1]], []) + [ts[-1]])
        rows_ = [line(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]
        wmax = max(r.shape[1] for r in rows_)
        pad = lambda r: np.hstack([r, np.full((r.shape[0], wmax - r.shape[1], 3), 40, np.uint8)])
        img = np.vstack(sum([[pad(r), np.full((6, wmax, 3), 40, np.uint8)] for r in rows_[:-1]], []) + [pad(rows_[-1])])
        png = q / "ambiguous.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(png=png.name, sha256=sha_file(png), shape=list(img.shape)))
    sealed_out = [dict(k=r["k"], id=r["id"], gt_value=r["gt_value"], b39_text=r["b39_text"], a39_text=r["a39_text"], ref_text=r["ref_text"], visual_class=r["visual_class"]) for r in amb[:args.panels]]
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed_out), ensure_ascii=False, indent=2), encoding="utf-8")
    summ = dict(n=len(recs), visual_class=dict(Counter(r["visual_class"] for r in recs)), judgement=dict(Counter(r["judgement"] for r in recs)),
                glucose_text_relation=dict(Counter(r["text_relation"] for r in recs if r["visual_class"] == "glucose")),
                glucose_reference=dict(Counter(str(r.get("reference")) for r in recs if r["visual_class"] == "glucose")),
                glucose_cut_groups=dict(Counter(("애매" if r["judgement"].startswith("애매") else r["judgement"]) for r in recs if r["visual_class"] == "glucose")),
                ambiguous=[dict(k=r["k"], id=r["id"], gt_value=r["gt_value"], b39_text=r["b39_text"], a39_text=r["a39_text"], ref_text=r["ref_text"]) for r in amb],
                labels_note=labels.get("note"), queue=dict(n=len(amb[:args.panels]), public_sha256=(sha_file(q / "manifest_public.json") if public else None),
                                                           sealed_sha256=sha_file(q / "manifest_sealed.json")))
    return dict(summary=summ, rows=recs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--bake", type=Path, required=True, help="39차 굽기 폴더(bake39.json, A/, B/)")
    ap.add_argument("--rank", type=Path, required=True, help="24차 rank A/B 폴더(SEL_rank_B_4000.pt = REF)")
    ap.add_argument("--train39", type=Path, required=True, help="39차 학습 폴더")
    ap.add_argument("--eval", type=Path, required=True, help="39차 평가 폴더(새 오확정 큐 재분류)")
    ap.add_argument("--labels", type=Path, help="새 오확정 24건 원본 해상도 눈검 라벨 JSON")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=64, help="표본 쌍 수(장면 ID 오름차순 앞 n 개)")
    ap.add_argument("--panels", type=int, default=8)
    ap.add_argument("--trace-steps", default="250,1000,2000,4000", help="양팔 학습 시점 체크포인트 스텝(쉼표 구분)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    args.trace_steps = [int(x) for x in args.trace_steps.split(",") if x]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    import compare_scale_2k as cs
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    from candidate_paths_smoke import set_deterministic
    set_deterministic()
    t0 = time.perf_counter()
    res = dict(scope="40차 — 선택자 감독의 빈틈 확인(무학습): 보조 숫자가 aux 손실에서 배경으로 실제 선택될 수 있었는가", device=dev,
               part_a=None, part_b=None, not_claimed=["학습", "대량 생성", "전량 재평가", "게이트·앱 변경", "비혈당 줄이 주된 오류라는 결론"])
    res["part_a"] = part_a(args, out, dev)
    if args.labels:
        res["part_b"] = part_b(args, out)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), bake39_json_sha256=sha_file(args.bake / "bake39.json"),
                                train39_json_sha256=sha_file(args.train39 / "train39.json"), rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"),
                                eval39_json_sha256=sha_file(args.eval / "eval39.json"), pool_json_sha256=sha_file(args.pool / "pool.json"),
                                labels_json_sha256=(sha_file(args.labels) if args.labels else None), train_rank_ab_sha256=sha_file(HERE / "train_rank_ab.py"),
                                confuse_pairs_38_sha256=sha_file(HERE / "confuse_pairs_38.py"), synth_panel_sha256=sha_file(HERE / "synth_panel.py"))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    dump(out / "gap40.json", res)
    sa, sb = res["part_a"]["summary"], res["part_b"]["summary"] if res["part_b"] else None
    print(json.dumps(dict(gate=res["part_a"]["gate"], cache_match=sa["cache_match"], aux_cells=sa["aux_cells"], aux_by_cat=sa["aux_cells_by_cat"],
                          bce=sa["aux_bce_labels"], no_aux_cell=sa["scenes_no_aux_cell"], rows_no_cell=sa["rows_no_cell"], overlaps=sa["scenes_aux_overlaps_by_cat"],
                          all_excluded=sa["scenes_aux_cells_all_excluded_from_bg"], truncated=sa["scenes_aux_poly_outside_frame"], tilt25=sa["scenes_tilt_ge25"],
                          models={k: dict(bg_in_aux=v["bg_max_in_aux"], top5=v["top5_bg_in_aux"], aux_above_gt=v["aux_max_above_gt_centre"], aux_loss=round(v["aux_loss_mean"], 4))
                                  for k, v in sa["models"].items()},
                          part_b=({k: v for k, v in sb.items() if k not in ("ambiguous", "labels_note")} if sb else None), queue=res["part_a"]["queue"]["by_tag"],
                          trace=res["part_a"]["training_trace"],
                          seconds=res["seconds"], sha256=sha_file(out / "gap40.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
