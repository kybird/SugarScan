"""배경 hard-negative 순위 손실 A/B — W 4K, 가중치 0.01 한 팔 (2026-11-25, 24차-B).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 02:39:20 판정:
"고정 +보조 순위 손실 실험을 승인하되 가중치 0.01 한 팔로 선등록. … 학습 시드 20261123 동일 A/B W 4K. A = 동일
코드 aux×0.00, B = aux×0.01. 다른 로스/임계/기기·구성/학습 풀/초기 텐서·배치 순서/size·stride/기존 고정 RDR_j50_2000
유지. 5K 독자는 운영 기준으로 쓰지 말고 이번 1차 비교에 혼합하지 않는다. 배경 마스크: 합성 훈련 라벨만 사용, 1셀
여유는 aux에서만 제외되며 기존 grid BCE 마스크를 바꾸지 않는다. GT 셀 제외 및 유효 배경 셀이 없는 극단은 aux 0
처리 단위 확인. 최초 A 2K/4K를 이전 tensor SHA/tensor state와 대조하고 어긋나면 B 해석 전 handoff. 250/1000/2000/4000의
실제 파라미터 gradient와 점수 분포를 합성 훈련 프로브에서 남겨 스케일 사실만 기록."

계약(전부 관문·단언):
- 입력: 합성 풀 _diag/scale_pool_20261123(해시 3종 = 9차 기록). 리더 RDR_j50_2000(f9ce1e12…) 고정 — 학습에 안 쓰지만
  평가 계약의 일부.
- 학습: diagnose_w_3seed.train_seed 의 루프를 그대로(초기화 순서·optimizer·손실·배치 계획 cs.make_plan 동일) — 유일한
  차이는 손실에 w × softplus(logit_bg_max − logit_true) 를 더한다. A(w=0.0)·B(w=0.01) 같은 코드.
- 배경 마스크: 합성 훈련 라벨(gt_box_letterbox)만으로 생성. 배경 = 셀 중심이 밴드 밖 + 1셀 여유 바깥(여유 띠는 aux 에서
  제외). **기존 grid BCE 타깃은 그대로**(BCE 마스크를 바꾸지 않는다). GT 셀은 배경에서 제외(정의상 밴드 안이라 자동).
  유효 배경 셀이 없는 극단은 aux=0(단위 확인).
- 동치 증명: A 의 2K/3K/4K 체크포인트가 15차 _diag/w_3seed_20261124 seed_20261123 의 SEL_w_{2000,3000,4000}.pt 와
  텐서·파일 SHA 동일해야 한다. 어긋나면 B 해석 없이 handoff.
- 프로브(스케일 사실만 기록): 고정 훈련 배치 8장(계획의 첫 배치)에서 250/1000/2000/4000 체크포인트로 gate/size/aux
  파라미터 gradient 노름과 selector 점수 분포를 재고(무갱신).
- 평가(같은 팔 내 2K/4K, 고정 리더): val 280/277 — top1 IoU=0/≥.5·획 전체·score/area 게이트 단계·raw exact.
  음성 288(특히 CODE) 게이트 통과·확정. 실촬 전량 채점은 eval_rank_ab.py(별도).

사용(assets_dev/train, melotts):
  python -B -u train_rank_ab.py --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 \\
      --three _diag/w_3seed_20261124 --prereg _diag/rank_ab_prereg_20261125.json --out _diag/rank_ab_20261125
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_loss_ab as dab
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, IN_SIZE, make_target, set_deterministic

HERE = Path(__file__).resolve().parent
SEED = 20261123
CKPTS = (250, 500, 1000, 1500, 2000, 3000, 4000)
DECIDED = 4000
W_AUX = 0.01                                     # Codex 02:39 선등록 — 0.1 은 보류
W_A = 0.0                                        # A = 동일 코드 aux×0.00
PREREG_SHA = "beb00d4698efef6175e16a3da28af3cd295f95c46ced061573bcf2f7e6ae513c"        # 선등록 파일을 만든 뒤 실제 SHA 로 바꾼다


def sha_file(path):
    return d3.sha_file(path)


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def bg_cell_mask(boxes, G, device, margin_cells=1):
    """배경 셀 마스크 — 셀 중심이 밴드(letterbox px) 밖 + margin_cells 셀 여유 바깥. 합성 라벨만 쓴다.
    BCE 타깃에는 손대지 않는다(이 함수는 보조 손실 전용)."""
    xs = (torch.arange(G, device=device, dtype=torch.float32) + 0.5) / G * IN_SIZE
    cx, cy = torch.meshgrid(xs, xs, indexing="xy")            # cx[y,x]=x좌표, cy[y,x]=y좌표
    gx0, gy0, gx1, gy1 = boxes
    cell = IN_SIZE / G
    near = ((cx >= gx0 - cell * margin_cells) & (cx <= gx1 + cell * margin_cells)
            & (cy >= gy0 - cell * margin_cells) & (cy <= gy1 + cell * margin_cells))
    return ~near                                              # 여유 띠(near&~inside)도 제외 — 배경은 near 밖


def aux_loss_batch(obj, batch, G):
    """배치 평균 softplus(logit_bg_max − logit_true). GT 셀이 격자 밖이거나 배경 셀이 없으면 그 장면 aux=0.
    난수를 쓰지 않는다 — w=0 팔은 값·그래프가 있어도 gradient 기여가 0 이다(0.0 곱)."""
    losses, kept = [], 0
    for i, b in enumerate(batch):
        gt = car.gt_cell(b["box"], G)
        if gt is None:
            losses.append(obj[i, 0].sum() * 0.0)
            continue
        bg = bg_cell_mask(b["box"], G, obj.device)
        if not bool(bg.any()):
            losses.append(obj[i, 0].sum() * 0.0)
            continue
        kept += 1
        losses.append(F.softplus(obj[i, 0][bg].max() - obj[i, 0][gt[1], gt[0]]))
    return torch.stack(losses).mean(), kept


def train_arm(name, w, pool, plan, out_dir):
    """d3.train_seed 와 같은 루프(초기화·optimizer·게이트·크기 손실·저장 규약 동일) + w×보조."""
    torch.manual_seed(SEED)
    base, _rdr = CandidateBSelector().to(d3.DEVICE), CandidateBReader().to(d3.DEVICE)
    sel = dw.SelectorWide(base, (4, 4), (4, 4)).to(d3.DEVICE)
    init_sha = dw.dctx.params_sha(sel)
    opt = torch.optim.Adam(sel.parameters(), lr=cs.LR)
    shas, updates, gate_l, size_l, aux_l = {}, 0, [], [], []
    for step, idx in enumerate(plan, 1):
        sel.train()
        obj, sz = sel(cs.frame_x(pool.frames_u8, idx))
        G = obj.shape[-1]
        items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]
        target = torch.stack([make_target(b, G) for b in items]).to(d3.DEVICE)
        loss_gate = F.binary_cross_entropy_with_logits(obj.squeeze(1), target)
        loss_size = car.size_loss_at_gt_cell(sz, items, G)
        aux, _kept = aux_loss_batch(obj, items, G)
        opt.zero_grad()
        (loss_gate + loss_size + w * aux).backward()
        opt.step()
        updates += 1
        gate_l.append(float(loss_gate))
        size_l.append(float(loss_size))
        aux_l.append(float(aux))
        if step in CKPTS:
            shas[step] = cs.save_ckpt(out_dir / f"SEL_rank_{name}_{step}.pt", sel,
                                      dict(arm=f"rank_{name}", aux_weight=w, step=step, updates=updates))
    return shas, dict(updates=updates, init_params_sha256=init_sha, aux_weight=w,
                      gate_loss_window_means=dw.dctx.window_means(gate_l),
                      size_loss_window_means=dw.dctx.window_means(size_l),
                      aux_loss_window_means=dw.dctx.window_means(aux_l))


def load_sel(path):
    m = dw.SelectorWide(CandidateBSelector().to(d3.DEVICE).eval(), (4, 4), (4, 4)).to(d3.DEVICE)
    m.load_state_dict(torch.load(path, map_location=d3.DEVICE)["state"])
    return m.eval()


def probe(sel_paths, pool, plan, rdr, dev):
    """스케일 사실만 기록 — 고정 훈련 배치(계획 첫 배치)에서 loss별 파라미터 gradient 노름과 점수 분포."""
    idx = plan[0]
    x = cs.frame_x(pool.frames_u8, idx)
    items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]
    rows = []
    for step, path in sorted(sel_paths.items()):
        sel = load_sel(path)
        for name, w in (("gate", None), ("size", None), ("aux", None)):
            sel.train()
            obj, sz = sel(x)
            G = obj.shape[-1]
            if name == "gate":
                target = torch.stack([make_target(b, G) for b in items]).to(dev)
                loss = F.binary_cross_entropy_with_logits(obj.squeeze(1), target)
            elif name == "size":
                loss = car.size_loss_at_gt_cell(sz, items, G)
            else:
                loss, _k = aux_loss_batch(obj, items, G)
            sel.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(sum((p.grad.norm() ** 2).item() for p in sel.parameters() if p.grad is not None) ** 0.5)
            rows.append(dict(step=step, loss=name, value=float(loss), param_grad_norm=gn))
        with torch.no_grad():                                  # 점수 분포(같은 배치)
            obj, _sz = sel(x)
            heat = torch.sigmoid(obj[:, 0]).flatten(1)
            rows.append(dict(step=step, loss="score_dist", value=None, param_grad_norm=None,
                             score_max_per_scene=[round(float(v), 4) for v in heat.max(1).values],
                             score_mean=round(float(heat.mean()), 5)))
        sel.eval()
    return rows


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="9차 2K 실행(리더·기록)")
    ap.add_argument("--three", type=Path, required=True, help="15차 실행(A 동치 대상 SEL_w)")
    ap.add_argument("--prereg", type=Path, required=True, help="선등록 JSON(실행 전)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=DECIDED, help="연기 검사용 — 기본 4,000")
    ap.add_argument("--skip-a", action="store_true", help="연기 검사용 — A 팔을 건너뛴다(동치 검사도 생략)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    dev = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    steps = args.steps
    ckpts = [c for c in CKPTS if c <= steps]

    # ── 0) 관문: 선등록·기존 체크포인트·풀 ──
    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    tj = json.loads((args.three / "w_3seed.json").read_text(encoding="utf-8"))
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    ck_dir = args.three / f"seed_{SEED}" / "ckpt"
    gate = dict(prereg_sha_ok=sha_file(args.prereg) == PREREG_SHA,
                prereg_weights=dict(A=prereg["arms"]["A"]["aux_weight"], B=prereg["arms"]["B"]["aux_weight"]),
                pool_files_ok=(sha_file(args.pool / "pool.json") == prev["hash_bindings"]["pool_json_sha256"]
                               and sha_file(args.pool / "pool_inputs.npz") == prev["hash_bindings"]["pool_inputs_sha256"]
                               and sha_file(args.pool / "pool_grays.npz") == prev["hash_bindings"]["pool_grays_sha256"]),
                a_ckpt_sha_ok=all(sha_file(ck_dir / f"SEL_w_{b}.pt") == tj["seeds"][str(SEED)]["checkpoint_sha256"][str(b)]
                                  for b in (2000, 3000, 4000) if b <= steps),
                reader_sha_ok=sha_file(args.run / "ckpt" / "RDR_j50_2000.pt") == prev["reader"]["j50"]["checkpoint_sha256"]["2000"],
                diagnose_w_3seed_sha256=sha_file(HERE / "diagnose_w_3seed.py"))
    gate["passed"] = bool(gate["prereg_sha_ok"] and gate["pool_files_ok"] and gate["a_ckpt_sha_ok"] and gate["reader_sha_ok"]
                          and prereg["arms"]["B"]["aux_weight"] == W_AUX and prereg["arms"]["A"]["aux_weight"] == W_A)
    write_json(out / "gate.json", gate)
    print(f"gate {json.dumps(gate, ensure_ascii=False)}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 선등록·체크포인트·풀이 기록과 다르다")

    pool = cs.Pool(args.pool.resolve())
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    plan = d3.make_plan_seeded(tr_idx, steps, SEED)
    if steps == DECIDED:
        assert plan == cs.make_plan(tr_idx, DECIDED), "배치 계획이 cs.make_plan 과 다르다"
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(args.run / "ckpt" / "RDR_j50_2000.pt", map_location=dev)["state"])
    res = dict(scope="배경 hard-negative 순위 손실 A/B — W 4K, aux 가중치 0(대조) 대 0.01(선등록)", device=dev,
               smoke=(steps != DECIDED or args.skip_a), gate=gate,
               design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, steps=steps, ckpts=ckpts, decided=DECIDED,
                           aux="softplus(logit_bg_max − logit_true) 배치 평균, w×aux 를 총손실에 가산",
                           background_mask="셀 중심이 gt_box_letterbox 밖 + 1셀 여유 바깥(합성 훈련 라벨만) — BCE 타깃 불변",
                           reader="RDR_j50_2000 고정(학습 미사용·평가 계약)", prereg=str(args.prereg)),
               parity={}, arms={}, probe={}, eval={})

    # ── 1) A 팔(aux×0) + 동치 증명 ──
    if not args.skip_a:
        shas_a, info_a = train_arm("A", W_A, pool, plan, out / "ckpt")
        res["arms"]["A"] = dict(training=info_a, checkpoint_sha256={str(c): v for c, v in shas_a.items()})
        write_json(out / "rank_ab.json", res)
        print(f"[A] aux_w {W_A} init {info_a['init_params_sha256'][:12]} gate {info_a['gate_loss_window_means']}", flush=True)
        if steps >= 2000:
            ident = {str(b): d3.same_state(torch.load(out / "ckpt" / f"SEL_rank_A_{b}.pt", map_location=dev)["state"],
                                           torch.load(ck_dir / f"SEL_w_{b}.pt", map_location=dev)["state"])
                     for b in (2000, 3000, 4000) if b <= steps}
            res["parity"] = dict(identical_to_15th_w=ident,
                                 sha_match={str(b): sha_file(out / "ckpt" / f"SEL_rank_A_{b}.pt") == tj["seeds"][str(SEED)]["checkpoint_sha256"][str(b)]
                                            for b in (2000, 3000, 4000) if b <= steps})
            write_json(out / "rank_ab.json", res)
            print(f"[parity] A tensor identity {ident}", flush=True)
            if not all(ident.values()):
                write_json(out / "parity_failed.json", res["parity"])
                raise SystemExit("A(aux×0) 가 15차 W 와 텐서 단위로 같지 않다 — B 해석 전 handoff (parity_failed.json)")
    else:
        res["parity"] = dict(identical_to_15th_w="skipped(smoke)")

    # ── 2) B 팔(aux×0.01) ──
    shas_b, info_b = train_arm("B", W_AUX, pool, plan, out / "ckpt")
    res["arms"]["B"] = dict(training=info_b, checkpoint_sha256={str(c): v for c, v in shas_b.items()})
    write_json(out / "rank_ab.json", res)
    print(f"[B] aux_w {W_AUX} gate {info_b['gate_loss_window_means']} aux {info_b['aux_loss_window_means']}", flush=True)

    # ── 3) 프로브 — 파라미터 gradient·점수 분포(스케일 사실만) ──
    sel_paths_b = {c: out / "ckpt" / f"SEL_rank_B_{c}.pt" for c in (250, 1000, 2000, 4000) if c <= steps}
    res["probe"] = dict(rows=probe(sel_paths_b, pool, plan, rdr, dev),
                        note="고정 훈련 배치(계획 첫 배치 8장)에서의 손실값·전 파라미터 gradient 노름·selector 점수 분포 — 스케일 기록만")
    write_json(out / "rank_ab.json", res)

    # ── 4) 평가(같은 팔 내 2K/4K, 고정 리더) — val280·음성 288 ──
    groups, _meta = dab.build_negatives()
    arms_eval = ([("A", "SEL_rank_A_")] if not args.skip_a else []) + [("B", "SEL_rank_B_")]
    for arm, pre in arms_eval:
        for b in [c for c in (2000, 4000) if c <= steps]:
            sel = load_sel(out / "ckpt" / f"{pre}{b}.pt")
            entry = {}
            for name, idxs in (("val280", va_idx),):
                rows_ = dw.eval_rows(sel, rdr, pool, idxs)
                entry[name] = dw.summarize(rows_)
                entry[name]["iou0"] = sum(r["iou"] == 0 for r in rows_)
                entry[name]["iou_ge_05"] = sum(r["iou"] >= .5 for r in rows_)
                entry[name]["gate_pass_iou0"] = sum(r["gate_pass"] and r["iou"] == 0 for r in rows_)
                entry[name]["gate_pass_iou_ge_05"] = sum(r["gate_pass"] and r["iou"] >= .5 for r in rows_)
                entry["rows_val280"] = {r["i"]: dict(iou=r["iou"], stroke_full=r["stroke_full"], score=r["score"],
                                                     gate_pass=r["gate_pass"], raw_exact=r["raw_exact"],
                                                     outcome=r["outcome"]) for r in rows_}
            entry["negatives"] = dab.eval_negatives(sel, rdr, groups)
            res["eval"][f"{arm}_{b}"] = entry
            v = entry["val280"]
            print(f"[{arm} {b}] val280 exact {v['raw_exact']} full {v['stroke_full']} IoU0 {v['iou0']} IoU≥.5 {v['iou_ge_05']} "
                  f"gate {v['gate_pass']} gateIoU0 {v['gate_pass_iou0']} gateIoU≥.5 {v['gate_pass_iou_ge_05']} | neg pass "
                  f"{sum(k['gate_pass'] for k in entry['negatives'].values())} code conf "
                  f"{len(entry['negatives']['code']['confirmed'])}", flush=True)
            write_json(out / "rank_ab.json", res)

    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev,
                              gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), prereg_sha256=sha_file(args.prereg),
                                diagnose_w_3seed_sha256=sha_file(HERE / "diagnose_w_3seed.py"),
                                compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                diagnose_selector_wide_ab_sha256=sha_file(HERE / "diagnose_selector_wide_ab.py"),
                                w_3seed_json_sha256=sha_file(args.three / "w_3seed.json"),
                                reader_sha256=sha_file(args.run / "ckpt" / "RDR_j50_2000.pt"),
                                a15_sha256={str(b): sha_file(ck_dir / f"SEL_w_{b}.pt") for b in (2000, 3000, 4000)})
    res["not_claimed"] = ["가중치 0.1·후속 시드·5K/10K", "운영 문턱·임계 변경", "앱 채택", "실촬 학습", "실촬 전량 채점(별도 스크립트)"]
    write_json(out / "rank_ab.json", res)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), sha256=sha_file(out / "rank_ab.json"),
                          b_shas={str(c): v[:12] for c, v in shas_b.items()},
                          parity=res["parity"].get("identical_to_15th_w")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
