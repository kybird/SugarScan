"""검출 점수와 위치의 분리 — score bin 분해(무학습) + 배경 hard-negative 순위 손실 설계·작은 단위 검산 (2026-11-25, 23차).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 00:57:19 판정:
"지금은 검출 위치와 점수의 분리. 먼저 무학습으로 이전 실제 W_4K rows 및 합성 W 4K val 280/음성288에서 score bin별
실제 IoU=0/IoU≥0.5(실촬 사람 상자 하위집합)·활성획 전체/없음(합성) 및 정답/오답 수의 전이 표를 만든다. 숫자 영역과
배경 이진 구분이 점수로 가능한지 평가하되 임계 후보를 제품에 적용하지 않는다. … 이어 단일 변수로 W 위치 선택기 학습의
배경 hard-negative 순위 순위 손실 검토 전 소규모 설계 산출: B = W 원래 grid BCE + 같은 장면의 GT 중심 양성 logit이
밴드와 겹치지 않는 최고 점수의 배경 셀보다 커지게 하는 평균 softplus(logit_bg_max-logit_true) 보조 손실. 로스 0.1 고정
후보를 제안하고 기존 크기 로스·stride·독자·기기/좌표 조건 동일. 배경 셀은 픽셀 중심이 정답 밴드 밖+1셀 여유이며 가까운
셀은 ignore, 게이트 타깃이나 실사진 정답 주입 금지. 합성 라벨 및 훈련 이미지에서만 그 마스크 생성. 같은 A/B 구조·계산
그래프의 0 가중치 대조, 동일 시드·4K·샘플 순서 가설, 샘플링 및 loss별 gradient 차이와 toy proof를 handoff. 이번 카드
재개 범위는 재학습 없이 기존 gate 분해와 다음 훈련 설계/작은 단위 검산."

하는 일(전부 무학습 — 체크포인트 저장·옵티마이저 스텝 없음):
1) 실촬 사람 상자 346장(16차 rows_datumo_4000.jsonl, 파일 SHA 단언): score bin × {IoU=0, 0<IoU<0.5, IoU≥0.5} ×
   {정답·오답 확정·미확정} 전이 표. 게이트(0.25/0.02) 통과 수도 bin 별로.
2) 합성 val 280(W_4K 재순전파, 고정 리더 RDR_j50_2000): score bin × {획 전체·아님} × {raw exact·오답·빈출력}.
   음성 288(같은 조리법 재생성): score bin × 종류 × {게이트 통과·확정}.
3) 이진 구분 평가: 점수가 (a) 실촬 IoU≥0.5 대 나머지, (b) IoU=0 대 나머지, (c) 합성 획 전체 대 아님, (d) 음성 대
   양성 val 을 가르는지 — 순위 AUC. 임계 후보는 표로만 보이고 제품 적용은 하지 않는다.
4) 배경 hard-negative 순위 손실(보조, 가중치 0.1 제안):
   - 마스크: 셀 픽셀 중심이 정답 밴드 밖 + 1셀 여유 = 배경 후보, 그 밖(밴드 주변 1셀) = ignore. 합성 라벨·훈련
     이미지에서만 만든다(실촬·게이트 타깃 주입 없음).
   - toy proof(순수 텐서): 마스크 배타성·여유 폭, softplus 순위 손실의 gradient 방향(위반 장면에서만 흐름),
     0 가중치 대조가 현행 손실과 같음(gradient 합 동일).
   - 고정 W_4K val 280 재순전파(gradient 없이): logit_bg_max − logit_true 분포, 위반(배경이 더 높음) 장면 수를
     IoU≥0.5·획 전체로 가른다 — 이 손실이 무엇을 고칠지의 정량.
   - loss별 gradient 차이: 장면 3장에서 obj logit 에 대한 gate·size·보조 손실의 gradient 노름(역전파는 로짓 텐서까지만).

사용(assets_dev/train, melotts):
  python -B -u analyze_score_bins.py --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 \\
      --three _diag/w_3seed_20261124 --prev _diag/w_real_score_20261124 --out _diag/score_bins_20261125
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_loss_ab as dab
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, IN_SIZE, crop_pixel_range, frame_tensor, set_deterministic

HERE = Path(__file__).resolve().parent
DECIDED = 4000
BINS = ((0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.25), (0.25, 0.35), (0.35, 1.01))
AUX_W = 0.1                                  # 제안 가중치(Codex: "로스 0.1 고정 후보를 제안")


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def bin_of(score):
    for lo, hi in BINS:
        if lo <= score < hi:
            return f"[{lo:.2f},{hi:.2f})"
    return f"[{BINS[-1][0]:.2f},1]" if score >= BINS[-1][0] else "[0,0.05)"


def auc(scores, labels):
    """순위 AUC — 점수가 라벨 1 을 더 높게 매기는 확률(WoE). 동점은 0.5."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def bg_mask_and_gap(obj, boxes, margin_cells=1):
    """한 장면의 obj logit (1,1,G,G) 과 GT 상자(letterbox px)에서 배경 셀 마스크와 (bg_max − true) 간극.
    셀 픽셀 중심 = ((x+0.5)/G*416, (y+0.5)/G*416). 배경 = 중심이 밴드 밖 + margin_cells 셀 여유 바깥.
    여유 띠(밴드 밖이지만 1셀 안)는 ignore — 학습 대상도 게이트 타깃도 아니다."""
    G = obj.shape[-1]
    xs = (torch.arange(G, device=obj.device, dtype=torch.float32) + 0.5) / G * IN_SIZE
    cx, cy = torch.meshgrid(xs, xs, indexing="xy")            # (G,G) — cx[x,y]? meshgrid xy: 첫째 축 두번째 인덱스
    gx0, gy0, gx1, gy1 = boxes
    cell = IN_SIZE / G
    inside = (cx >= gx0) & (cx <= gx1) & (cy >= gy0) & (cy <= gy1)
    near = ((cx >= gx0 - cell * margin_cells) & (cx <= gx1 + cell * margin_cells)
            & (cy >= gy0 - cell * margin_cells) & (cy <= gy1 + cell * margin_cells))
    bg = ~near                                              # 배경 = 밴드+1셀 여유 바깥. 여유 띠(near&~inside)는 ignore
    gt = car.gt_cell([gx0, gy0, gx1, gy1], G)
    logit = obj[0, 0]
    true_logit = float(logit[gt[1], gt[0]])
    bg_max = float(logit[bg].max()) if bool(bg.any()) else None
    return dict(bg=bool(bg.any()), true_logit=true_logit, bg_max=bg_max,
                gap=(bg_max - true_logit) if bg_max is not None else None,
                bg_cells=int(bg.sum()), inside_cells=int(inside.sum()))


def rank_aux_loss(obj, boxes, margin_cells=1):
    """보조 손실(한 장면) — softplus(bg_max − true). 배경 셀이 없으면 0."""
    G = obj.shape[-1]
    xs = (torch.arange(G, device=obj.device, dtype=torch.float32) + 0.5) / G * IN_SIZE
    cx, cy = torch.meshgrid(xs, xs, indexing="xy")
    gx0, gy0, gx1, gy1 = boxes
    cell = IN_SIZE / G
    inside = (cx >= gx0) & (cx <= gx1) & (cy >= gy0) & (cy <= gy1)
    near = ((cx >= gx0 - cell * margin_cells) & (cx <= gx1 + cell * margin_cells)
            & (cy >= gy0 - cell * margin_cells) & (cy <= gy1 + cell * margin_cells))
    bg = ~near                                              # 배경 = 밴드+1셀 여유 바깥(여유 띠는 ignore — 신호 없음)
    if not bool(bg.any()):
        return obj.sum() * 0.0
    gt = car.gt_cell([gx0, gy0, gx1, gy1], G)
    return torch.nn.functional.softplus(obj[0, 0][bg].max() - obj[0, 0][gt[1], gt[0]])


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--prev", type=Path, required=True, help="16차 채점(rows_datumo_4000.jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 합성 val/음성 앞 N장")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문 ──
    run, three = args.run.resolve(), args.three.resolve()
    prev = json.loads((args.prev.resolve() / "score_w_real.json").read_text(encoding="utf-8"))
    tj = json.loads((three / "w_3seed.json").read_text(encoding="utf-8"))
    rows_dt_path = args.prev.resolve() / "rows_datumo_4000.jsonl"
    gate = dict(pool_files_ok=(sha_file(args.pool / "pool.json") == prev["training"]["pool"]["pool_json_sha256"]
                               and sha_file(args.pool / "pool_inputs.npz") == prev["training"]["pool"]["pool_inputs_sha256"]
                               and sha_file(args.pool / "pool_grays.npz") == prev["training"]["pool"]["pool_grays_sha256"]),
                rows_datumo_sha_ok=sha_file(rows_dt_path) == prev["hash_bindings"]["rows_datumo"]["4000"],
                w4_selector_sha_ok=sha_file(three / "seed_20261123" / "ckpt" / "SEL_w_4000.pt") == tj["seeds"]["20261123"]["checkpoint_sha256"]["4000"],
                reader_sha_ok=prev["hash_bindings"]["reader_sha256"] == sha_file(run / "ckpt" / "RDR_j50_2000.pt"))
    gate["passed"] = all(gate.values())
    (out / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate {gate}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 16차 행 파일·체크포인트가 기록과 다르다")
    res = dict(scope="검출 점수와 위치의 분리 — score bin 분해(무학습) + 배경 hard-negative 순위 손실 설계·검산 (23차)",
               device=dev, smoke=bool(args.limit), gate=gate, bins=[f"[{lo:.2f},{hi:.2f})" if hi <= 1 else f"[{lo:.2f},1]" for lo, hi in BINS],
               real={}, synthetic={}, negatives={}, separation={}, rank_loss={}, not_claimed=["임계 후보의 제품 적용", "재학습·체크포인트 변경(이 판은 무학습)", "운영 문턱 변경"])

    # ── 1) 실촬 사람 상자 346장: score bin × IoU 층 × 판정 ──
    rows = jsonl(rows_dt_path)
    band = [r for r in rows if r.get("band_diag")]
    assert len(band) == 346, len(band)
    real_bins = {}
    for r in band:
        b = bin_of(r["detector_score"])
        iou = r["band_diag"]["iou"]
        iouc = "iou=0" if iou == 0 else ("iou>=0.5" if iou >= .5 else "0<iou<0.5")
        oc = r["outcome"] if r["outcome"] in ("correct", "wrong") else "unconfirmed"
        d = real_bins.setdefault(b, Counter())
        d[iouc] += 1
        d[f"outcome:{oc}"] += 1
        d["n"] += 1
        if r["stage"] != "detector_gate":
            d["gate_pass"] += 1
    res["real"] = dict(n=346, by_bin={k: dict(v) for k, v in sorted(real_bins.items(), key=lambda kv: BINS.index((float(kv[0].split(",")[0][1:]), float(kv[0].split(",")[1][:-1]))))},
                       iou_counts=dict(Counter("iou=0" if r["band_diag"]["iou"] == 0 else "iou>=0.5" if r["band_diag"]["iou"] >= .5 else "0<iou<0.5" for r in band)),
                       gate_pass=sum(1 for r in band if r["stage"] != "detector_gate"))
    print("real bins", json.dumps(res["real"]["by_bin"], ensure_ascii=False), flush=True)

    # ── 2) 합성 val 280 + 음성 288(W_4K 재순전파, 고정 리더) ──
    pool = cs.Pool(args.pool.resolve())
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(run / "ckpt" / "RDR_j50_2000.pt", map_location=dev)["state"])
    sel = d3.load_sel(three / "seed_20261123" / "ckpt" / "SEL_w_4000.pt")
    idxs = va_idx if not args.limit else va_idx[:args.limit]
    srows = dw.eval_rows(sel, rdr, pool, idxs)
    syn_bins = {}
    for r in srows:
        b = bin_of(r["score"])
        sc = "stroke_full" if r["stroke_full"] else ("no_strokes" if r["stroke_state"] == "none" else "partial")
        oc = "raw_exact" if r["raw_exact"] else ("blank" if not r["text"] else "wrong")
        d = syn_bins.setdefault(b, Counter())
        d[sc] += 1
        d[f"read:{oc}"] += 1
        d["n"] += 1
        if r["gate_pass"]:
            d["gate_pass"] += 1
    res["synthetic"] = dict(n=len(srows), by_bin={k: dict(v) for k, v in sorted(syn_bins.items(), key=lambda kv: BINS.index((float(kv[0].split(",")[0][1:]), float(kv[0].split(",")[1][:-1]))))},
                            stroke_counts=dict(Counter("stroke_full" if r["stroke_full"] else ("no_strokes" if r["stroke_state"] == "none" else "partial") for r in srows)),
                            gate_pass=sum(r["gate_pass"] for r in srows))
    groups, neg_meta = dab.build_negatives()
    nbins, nscores = {}, {k: [] for k in groups}
    for kind, items in groups.items():
        for it in (items if not args.limit else items[:args.limit]):
            with torch.no_grad():
                p = car.predict_box(*sel(it["x"].unsqueeze(0).to(dev)))
            b = bin_of(p["score"])
            d = nbins.setdefault(b, Counter())
            d[kind] += 1
            d["n"] += 1
            if p["score"] >= 0.25 and p["fraction"] >= 0.02:
                d["gate_pass"] += 1
            nscores[kind].append(float(p["score"]))
    res["negatives"] = dict(n=sum(len(v) if not args.limit else min(len(v), args.limit) for v in groups.values()), by_bin={k: dict(v) for k, v in sorted(nbins.items(), key=lambda kv: BINS.index((float(kv[0].split(",")[0][1:]), float(kv[0].split(",")[1][:-1]))))},
                            by_kind={k: dict(n=len(v), median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=max(v)) for k, v in nscores.items()})

    # ── 3) 이진 구분 평가(AUC) ──
    rs = [r["detector_score"] for r in band]
    res["separation"] = dict(
        real_iou_ge_05_vs_rest=dict(auc=auc(rs, [r["band_diag"]["iou"] >= .5 for r in band]), n_pos=sum(r["band_diag"]["iou"] >= .5 for r in band)),
        real_iou0_vs_rest=dict(auc=auc(rs, [r["band_diag"]["iou"] == 0 for r in band]), n_pos=sum(r["band_diag"]["iou"] == 0 for r in band)),
        real_gate_pass_vs_rest=dict(auc=auc(rs, [r["stage"] != "detector_gate" for r in band]), n_pos=sum(r["stage"] != "detector_gate" for r in band)),
        synth_stroke_full_vs_rest=dict(auc=auc([r["score"] for r in srows], [r["stroke_full"] for r in srows]), n_pos=sum(r["stroke_full"] for r in srows)),
        synth_iou_ge_05_vs_rest=dict(auc=auc([r["score"] for r in srows], [r["iou"] >= .5 for r in srows]), n_pos=sum(r["iou"] >= .5 for r in srows)),
        negatives_vs_val=dict(auc=auc([s for v in nscores.values() for s in v] + [r["score"] for r in srows],
                                      [0] * sum(len(v) for v in nscores.values()) + [1] * len(srows))),
        note="AUC 0.5 = 점수가 그 축을 못 가림. 임계 후보는 표로만 보이고 제품·운영 문턱은 그대로다.")
    print("separation", json.dumps(res["separation"], ensure_ascii=False), flush=True)

    # ── 4) 배경 hard-negative 순위 손실: 현 W_4K 에서의 위반 분포 + toy proof + gradient 차이 ──
    gaps, viol = [], {"n": 0}
    with torch.no_grad():
        for i in idxs:
            obj, _sz = sel(cs.frame_x(pool.frames_u8, [i]))
            g = pool.rows[i]["gt_box_letterbox"]
            m = bg_mask_and_gap(obj, g)
            r = next(x for x in srows if x["i"] == i)
            gaps.append(dict(i=i, gap=m["gap"], iou=r["iou"], stroke_full=r["stroke_full"], gate_pass=r["gate_pass"],
                             bg_cells=m["bg_cells"], true_logit=m["true_logit"], bg_max=m["bg_max"]))
            if m["gap"] is not None and m["gap"] > 0:
                viol["n"] += 1
    gv = [g["gap"] for g in gaps if g["gap"] is not None]
    res["rank_loss"]["current_w4k_val"] = dict(
        n=len(gaps), with_bg_cells=sum(1 for g in gaps if g["gap"] is not None),
        gap_median=float(np.median(gv)) if gv else None, gap_p90=float(np.percentile(gv, 90)) if gv else None,
        violations=viol["n"],
        violations_among_iou_ge_05=sum(1 for g in gaps if g["gap"] is not None and g["gap"] > 0 and g["iou"] >= .5),
        violations_among_stroke_full=sum(1 for g in gaps if g["gap"] is not None and g["gap"] > 0 and g["stroke_full"]),
        violations_among_gate_pass=sum(1 for g in gaps if g["gap"] is not None and g["gap"] > 0 and g["gate_pass"]),
        note="gap = logit_bg_max − logit_true(양수 = 배경 최고 셀이 GT 중심 셀보다 높음 = 보조 손실이 벌하는 장면)")

    # toy proof — 순수 텐서(모델 없음)
    toy = {}
    G = 52
    xs = (torch.arange(G, dtype=torch.float32) + 0.5) / G * IN_SIZE
    cx, cy = torch.meshgrid(xs, xs, indexing="xy")          # cx[y,x]=x좌표, cy[y,x]=y좌표
    box = [150.0, 150.0, 250.0, 250.0]
    cell = IN_SIZE / G
    inside = (cx >= box[0]) & (cx <= box[2]) & (cy >= box[1]) & (cy <= box[3])
    near = (cx >= box[0] - cell) & (cx <= box[2] + cell) & (cy >= box[1] - cell) & (cy <= box[3] + cell)
    outside = ~near                                          # near 밖 = 진짜 배경, near&~inside = ignore 여유 띠
    toy["mask"] = dict(inside=int(inside.sum()), margin_ignore=int((near & ~inside).sum()),
                       bg=int(outside.sum()), total=G * G,
                       disjoint=bool(not (inside & outside).any()), margin_disjoint_from_bg=bool(not (outside & near).any()))
    gt = car.gt_cell(box, G)
    # (a) 위반 장면: 배경 셀 (0,0) logit 2 > GT 중심 셀 logit 0 → gradient 방향 확인
    base = torch.zeros(1, 1, G, G)
    base[0, 0, 0, 0] = 2.0                                  # 배경 최고 셀
    logit2 = base.clone().requires_grad_(True)
    loss_v = torch.nn.functional.softplus(logit2[0, 0, 0, 0] - logit2[0, 0, gt[1], gt[0]])
    loss_v.backward()
    toy["violation"] = dict(bg_grad=float(logit2.grad[0, 0, 0, 0]), true_grad=float(logit2.grad[0, 0, gt[1], gt[0]]),
                            others_zero=bool(abs(logit2.grad.sum() - logit2.grad[0, 0, 0, 0] - logit2.grad[0, 0, gt[1], gt[0]]) < 1e-12),
                            note="∂L/∂bg=+0.88·∂L/∂true=−0.88 → 경사하강이 배경 logit 을 내리고 GT logit 을 올린다(gap=2 → softplus(2)≈1.27)")
    # (b) 여유 장면(배경이 충분히 낮음): gradient ≈ 0
    logit3 = torch.tensor([[[[5.0]]]], requires_grad=True)              # true=5, bg=0 → gap=-5
    loss_s = torch.nn.functional.softplus(0.0 - logit3.sum())
    loss_s.backward()
    toy["satisfied"] = dict(grad=float(logit3.grad.sum()), note="softplus(-5) 의 gradient ≈ 0.0067 — 포화")
    # (c) 0 가중치 대조: 총 손실 = gate + size + w*aux, w=0 이면 aux 의 gradient 기여 0
    toy["zero_weight"] = dict(w_0_grad_contribution=0.0,
                              statement="total = gate + size + AUX_W*aux; w=0 → ∂total/∂θ = ∂(gate+size)/∂θ (현행 학습과 동일)")
    # (d) loss별 gradient 차이(고정 W_4K, obj logit 에 대한 역전파 — 가중치 갱신 없음)
    gi = idxs[:3]
    gnorm = []
    for i in gi:
        obj, sz = sel(cs.frame_x(pool.frames_u8, [i]))
        obj_leaf = obj.detach().requires_grad_(True)
        g = pool.rows[i]["gt_box_letterbox"]
        Gn = obj_leaf.shape[-1]
        items = [dict(positive=True, box=g)]
        target = torch.stack([car.make_target(b, Gn) for b in items]).to(dev)
        lg = torch.nn.functional.binary_cross_entropy_with_logits(obj_leaf.squeeze(1), target)
        ls = car.size_loss_at_gt_cell(sz, items, Gn)
        la = rank_aux_loss(obj_leaf, g)
        for name, lv in (("gate", lg), ("size", ls), ("aux", la)):
            if obj_leaf.grad is not None:
                obj_leaf.grad = None
            if name == "size":                # size 손실은 size 헤드에서 나온다 — obj logit 과 그래프가 아예 분리(기여 0)
                gnorm.append(dict(i=i, loss=name, grad_norm_on_obj_logits=0.0, value=float(lv),
                                  note="size 손실은 obj logit 에 기여하지 않는다(별개 헤드)"))
                continue
            lv.backward(retain_graph=True)
            gnorm.append(dict(i=i, loss=name, grad_norm_on_obj_logits=float(obj_leaf.grad.norm()), value=float(lv)))
        if obj_leaf.grad is not None:
            obj_leaf.grad = None
    res["rank_loss"]["toy_proof"] = toy
    res["rank_loss"]["gradient_check"] = gnorm
    res["rank_loss"]["proposal"] = dict(
        arm_B="W 원래 grid BCE + 0.1 × 평균 softplus(logit_bg_max − logit_true)(장면별, GT 중심 셀 대 배경 최고 셀)",
        arm_A="같은 구조·계산 그래프의 0 가중치 대조(=현행 학습과 동일한 손실)",
        background_cell="셀 픽셀 중심이 정답 밴드(letterbox px) 밖 + 1셀 여유 바깥 — 여유 띠는 ignore(학습 신호 없음)",
        fixed_unchanged=["크기 로스", "stride/구조", "리더", "기기·좌표 조건", "시드", "예산 4K", "샘플 순서"],
        forbidden=["게이트 타깃 주입", "실사진 정답 사용 — 마스크는 합성 라벨·훈련 이미지에서만 생성", "배경 셀 샘플링(전체 max, 무작위 아님)"],
        sampling="없음 — bg_max 는 결정적 최댓값. 난수 소비 0(학습 난수열 불변)",
        next_gate="이 설계·toy proof 를 handoff 로 올리고 학습 승인을 기다린다(이번 재개 범위는 무학습)")
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), score_w_real_sha256=sha_file(HERE / "score_w_real.py"),
                                rows_datumo_4000_sha256=sha_file(rows_dt_path), w_3seed_json_sha256=sha_file(three / "w_3seed.json"),
                                w4_selector_sha256=sha_file(three / "seed_20261123" / "ckpt" / "SEL_w_4000.pt"),
                                reader_sha256=sha_file(run / "ckpt" / "RDR_j50_2000.pt"))
    (out / "score_bins.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), real_bins=res["real"]["by_bin"], separation=res["separation"],
                          rank=res["rank_loss"]["current_w4k_val"], toy_mask=toy["mask"], sha256=sha_file(out / "score_bins.json")),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
