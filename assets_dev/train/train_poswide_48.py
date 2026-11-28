"""48차 — object BCE 양성 감독 확대 한 축 (2026-11-26, 새 팔 하나만 학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 12:56 RESUMED(원문):
"48차는 제안 ②의 점수 머리 감독 한 축을 실행한다. 새로운 합성기/데이터나 임계 변경 없이 기존 25차 REF 설정·원본 훈련 캐시 1,585장·4K·
시드 20261123·동일 초기 텐서·배치 순서·aux=.01·size loss·optimizer를 유지한다. A=기존 25차 REF를 재사용. B만 새로 학습. 현재 object BCE의
단일 정답 중심 셀을, 그 중심과 체비쇼프 거리 1 이내이면서 셀 중심이 GT 상자 안에 드는 셀들로 넓힌다. 중심은 항상 포함. 양성 target은 전부 1,
양성 BCE 총 가중치는 장면당 기존 1로 유지(이웃이 m>0이면 중심 .5, 이웃 각 .5/m, m=0이면 중심 1). 남은 음성 셀에 균등 가중해 음성 총
가중치를 기존 G²−1로 유지하고 마지막 G²로 나눈다. 양성/음성 비중을 0.5/0.5로 바꾼 10차와 다르게 공간적 감독만 바꾸는 가설이다. 기존
배경 순위 손실과 크기 감독은 중심 셀 기준 그대로. 반경 0 스모크에서 원래 BCE·경사·짧은 체크포인트를 대조하고, 경계/셀 1개 fixture 및
유효 양성 셀 수 분포를 확인한다. 동일 축이 이미 실행된 근거가 있거나 관문이 안 맞으면 새 훈련 전에 handoff."

A = 25차 REF(_diag/rank_ab_20261125 의 B 팔, aux 0.01) 재사용. 새 팔 P48 은 train_rank_ab.train_arm 의 루프(초기화 순서·optimizer·
배치 계획·크기 손실·배경 순위 손실·저장 규약)를 그대로 두고 object BCE 하나만 바꾼다:
  양성 셀 = 중심 셀 + 반경 1(체비쇼프 거리 ≤ 1) 안이면서 셀 중심이 GT 상자 안(x0 ≤ cx ≤ x1, y0 ≤ cy ≤ y1)에 드는 이웃. target 은 전부 1.
  가중치 — 이웃이 m>0 개면 중심 .5·이웃 각 .5/m, m=0 이면 중심 1(양성 합계 1). 남은 음성 셀은 균등 가중으로 합계가 G²−1
  (이웃이 없으면 각 1). 마지막에 G² 로 나눈다. 반경 0 이면 가중치가 전부 1 이라 기존 손실(전 셀 평균 BCE)과 수학적으로 같다 —
  스모크가 이것을 확인한다.

학습 전 관문(전부 통과해야 본 학습):
  --selftest   fixture(셀 1개·경계 포함·격자 가장자리·이웃 8개·가중치 합계·반경 0 동치·손실·경사 동치)
  --smoke      반경 0 잠금장치 스모크: 기존 손실 모델과 새 손실(반경 0) 모델을 같은 초기값·같은 배치로 나란히 학습해 매 스텝
               손실·전 파라미터 경사를 대조하고, 체크포인트를 25차 B 저장본과 텐서·파일 SHA 로 대조한다.
  분포          훈련 장면별 유효 양성 셀 수(이웃 수 m)와 4K 배치 계획 안의 노출 분포.
사용(assets_dev/train, melotts python -B -u):
  train_poswide_48.py --selftest --out <새 폴더>
  train_poswide_48.py --smoke --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 --rank _diag/rank_ab_20261125 --out <새 폴더> [--smoke-steps 250]
  train_poswide_48.py --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 --rank _diag/rank_ab_20261125 --smoke-json <통과한 스모크 폴더>/smoke.json --out <새 폴더>
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import train_rank_ab as tra
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, IN_SIZE, make_target, set_deterministic
from zoom_train_43 import tensor_state_sha

HERE = Path(__file__).resolve().parent
SEED, DECIDED, W_AUX, NAME, RADIUS = tra.SEED, tra.DECIDED, tra.W_AUX, "P48", 1
CKPTS = tra.CKPTS
CKPT_META = dict(arm="rank_B", aux_weight=W_AUX)                 # 스모크 비교용 — 25차 저장본과 같은 메타데이터(파일 SHA 비교)


def sha_file(path):
    return d3.sha_file(path)


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


# ── 감독 정의 ─────────────────────────────────────────────────────────────────────────────────────────────────
def pos_cells(b, G, radius):
    """양성 셀 — (중심 셀, 이웃들). 이웃 = 중심과 체비쇼프 거리 ≤ radius 이면서 셀 중심이 GT 상자 안(경계 포함)에 드는 셀(중심 제외)."""
    cell = car.gt_cell(b["box"], G) if b.get("positive") else None
    if cell is None:
        return None, []
    xi, yi = cell
    xs = (np.arange(G) + 0.5) / G * IN_SIZE
    nb = [(x, y) for y in range(max(0, yi - radius), min(G, yi + radius + 1))
          for x in range(max(0, xi - radius), min(G, xi + radius + 1))
          if (x, y) != (xi, yi) and b["box"][0] <= xs[x] <= b["box"][2] and b["box"][1] <= xs[y] <= b["box"][3]]
    return (xi, yi), nb


def target_weight(b, G, radius):
    """한 장면의 BCE target·셀별 가중치. 양성 합계 1(이웃 m>0: 중심 .5·이웃 각 .5/m, m=0: 중심 1).
    음성(나머지 셀)은 균등 가중으로 합계가 G²−1 — 이웃이 없으면 가중치는 정확히 1(기존 손실과 같다). 전체 합계 G²."""
    t = torch.zeros(G, G)
    cell, nb = pos_cells(b, G, radius)
    if cell is None:
        return t, torch.ones(G, G)
    xi, yi = cell
    t[yi, xi] = 1.0
    for x, y in nb:
        t[y, x] = 1.0
    w = torch.full((G, G), (G * G - 1) / (G * G - 1 - len(nb)))
    if nb:
        w[yi, xi] = 0.5
        for x, y in nb:
            w[y, x] = 0.5 / len(nb)
    return t, w


def gate_loss(obj, items, G, radius, device):
    """셀별 BCE 에 가중치를 곱해 전체 평균 — Σ 가중치×BCE ÷ (B·G²). 반경 0 이면 가중치가 전부 1 이라 기존 loss_gate(전 셀 평균 BCE)와
    같은 연산이 된다(손실·경사 비트 단위 동치 — 스모크가 확인한다)."""
    tw = [target_weight(b, G, radius) for b in items]
    target = torch.stack([t for t, _ in tw]).to(device)
    weight = torch.stack([w for _, w in tw]).to(device)
    return (F.binary_cross_entropy_with_logits(obj.squeeze(1), target, reduction="none") * weight).mean()


def items_of(pool, idx):
    return [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]


def new_sel(dev):
    """train_rank_ab.train_arm 의 초기화 순서 그대로 — manual_seed → base·reader → SelectorWide."""
    torch.manual_seed(SEED)
    base, _rdr = CandidateBSelector().to(dev), CandidateBReader().to(dev)
    return dw.SelectorWide(base, (4, 4), (4, 4)).to(dev)


# ── 자가검사(fixture) ─────────────────────────────────────────────────────────────────────────────────────────
def selftest(dev=None):
    """fixture 점검. 손실·경사 동치는 학습 디바이스(기본 CUDA)에서 본다 — CPU 커널은 mean 감축과 none→mean 의
    backward 경로가 달라 최대 7e-12 가 어긋나지만, CUDA 에서는 여섯 형태가 전부 비트 단위로 같았다(2026-11-26 probe)."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    G = 52
    c = 8.0                                                                   # 셀 한 변(px) = 416/52
    box = lambda x0, y0, x1, y1: dict(positive=True, box=[x0, y0, x1, y1])
    res = {}

    def check(name, b, radius, exp_center, exp_nb):
        cell, nb = pos_cells(b, G, radius)
        t, w = target_weight(b, G, radius)
        pos = sorted(zip(*[v.tolist() for v in torch.nonzero(t, as_tuple=True)]))       # [(y, x)]
        exp_pos = sorted([(exp_center[1], exp_center[0])] + [(y, x) for x, y in exp_nb])
        assert cell == exp_center and sorted(nb) == sorted(exp_nb), (name, cell, sorted(nb))
        assert pos == exp_pos, (name, pos, exp_pos)
        assert abs(float(t.sum()) - (1 + len(exp_nb))) < 1e-6
        assert abs(float(w[t > 0].sum()) - 1.0) < 1e-6 and abs(float(w.sum()) - G * G) < 1e-2, (name, float(w.sum()))
        if exp_nb:
            neg = (G * G - 1) / (G * G - 1 - len(exp_nb))
            assert float(w[t > 0].max()) == 0.5 and abs(float(w[t > 0].min()) - 0.5 / len(exp_nb)) < 1e-6      # 가중치 텐서는 float32
            assert bool((w[t == 0] == neg).all()) and abs(float(w[t == 0].sum()) - (G * G - 1)) < 1e-2
        else:
            assert bool((w == 1).all())
        res[name] = dict(center=cell, neighbors=sorted(nb), n_positive=1 + len(exp_nb),
                         weights="center .5, each neighbor .5/%d" % len(exp_nb) if exp_nb else "center 1")

    check("cell_one_center_only", box(1, 1, 3, 3), 1, (0, 0), [])                       # 상자가 한 셀 안 — 중심 셀 중심(4,4)은 상자 밖이어도 중심은 포함
    check("cell_one_exact", box(0, 0, c, c), 1, (0, 0), [])                              # 상자 = 셀 (0,0) 그대로 — 이웃 셀 중심 12 는 밖
    check("boundary_inclusive", box(0, 0, 1.5 * c, 1.5 * c), 1, (0, 0), [(0, 1), (1, 0), (1, 1)])   # 이웃 셀 중심(12)이 상자 변에 닿는다 — 포함
    check("boundary_just_outside", box(0, 0, 1.5 * c - 0.1, 1.5 * c - 0.1), 1, (0, 0), [])         # 상자 변이 11.9 — 같은 이웃은 밖
    check("grid_edge_clip", box(0, 0, 14, 2.5 * c), 1, (0, 1), [(0, 0), (1, 0), (1, 1), (0, 2), (1, 2)])   # 격자 가장자리(x<0)는 범위 밖
    check("eight_neighbors", box(7 * c, 9 * c, 13 * c, 15 * c), 1, (10, 12), [(9, 11), (9, 12), (9, 13), (10, 11), (10, 13), (11, 11), (11, 12), (11, 13)])
    check("eight_neighbors_around_2x", box(0, 0, 3 * c, 3 * c), 1, (1, 1), [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)])
    check("radius0_no_neighbors", box(7 * c, 9 * c, 13 * c, 15 * c), 0, (10, 12), [])
    wide = box(7 * c, 9 * c, 13 * c, 15 * c)
    assert [torch.equal(target_weight(wide, G, 0)[0], make_target(wide, G))] and bool((target_weight(wide, G, 0)[1] == 1).all())
    for b in (box(3.0, 5.0, 61.0, 29.0), box(100.5, 40.25, 190.0, 80.0), box(200, 200, 210, 208)):
        assert torch.equal(target_weight(b, G, 0)[0], make_target(b, G))
    res["radius0_target_equals_make_target"] = True
    # 손실·경사 동치(반경 0) — 임의의 로짓·상자
    g = torch.Generator().manual_seed(7)
    items = [box(3.0, 5.0, 61.0, 29.0), box(100.5, 40.25, 190.0, 80.0), box(200, 200, 210, 208), box(7 * c, 9 * c, 13 * c, 15 * c)]
    z = torch.randn(len(items), 1, G, G, generator=g).to(dev).requires_grad_(True)
    tgt = torch.stack([make_target(b, G) for b in items]).to(dev)
    ref = F.binary_cross_entropy_with_logits(z.squeeze(1), tgt)
    new = gate_loss(z, items, G, 0, dev)
    gr = torch.autograd.grad(ref, z, retain_graph=True)[0]
    gn = torch.autograd.grad(new, z)[0]
    res["radius0_loss"] = dict(device=dev, ref=float(ref), new=float(new), abs_diff=float((ref - new).abs()),
                               grad_max_abs_diff=float((gr - gn).abs().max()), grad_bitwise_equal=bool(torch.equal(gr, gn)))
    assert float((ref - new).abs()) == 0.0 and float((gr - gn).abs().max()) == 0.0, res["radius0_loss"]
    # 반경 1 — 가중 손실은 양성 평균(가중)과 음성 평균의 합으로 쓸 수 있다(합계 확인)
    z1 = z.clone().requires_grad_(True)
    l1 = gate_loss(z1, items, G, 1, dev)
    tw = [target_weight(b, G, 1) for b in items]
    manual = sum(float((F.binary_cross_entropy_with_logits(z1[i, 0], t.to(z1.device).detach(), weight=w.to(z1.device), reduction="sum")) / (len(items) * G * G))
                 for i, (t, w) in enumerate(tw))
    assert abs(float(l1) - manual) < 1e-6 * float(l1), (float(l1), manual)
    res["radius1_loss_matches_manual_sum"] = True
    return res


def smoke(pool, plan, steps, rank_dir, rank, dev, out):
    """반경 0 잠금장치 스모크 — 기존 손실(전 셀 평균 BCE) 모델 O 와 새 손실(반경 0) 모델 N 을 같은 초기값·같은 배치로 나란히 학습해
    매 스텝 손실·전 파라미터 경사를 대조하고, 체크포인트를 25차 B 저장본과 텐서·파일 SHA 로 대조한다."""
    sd = out / "smoke"
    sd.mkdir()
    sel_n, sel_o = new_sel(dev), new_sel(dev)                    # 같은 초기화 순서 — 두 번 부르면 같은 초기 텐서
    init_n, init_o = dw.dctx.params_sha(sel_n), dw.dctx.params_sha(sel_o)
    opt_n, opt_o = torch.optim.Adam(sel_n.parameters(), lr=cs.LR), torch.optim.Adam(sel_o.parameters(), lr=cs.LR)
    rows, cmp_ck, upd = [], {}, 0
    for step, idx in enumerate(plan, 1):
        x = cs.frame_x(pool.frames_u8, idx)
        items = items_of(pool, idx)
        sel_n.train()
        sel_o.train()
        obj_n, sz_n = sel_n(x)
        obj_o, sz_o = sel_o(x)
        G = obj_n.shape[-1]
        target = torch.stack([make_target(b, G) for b in items]).to(dev)
        loss_o = F.binary_cross_entropy_with_logits(obj_o.squeeze(1), target)       # train_rank_ab.train_arm 의 식 그대로
        loss_n = gate_loss(obj_n, items, G, 0, dev)
        size_n, size_o = car.size_loss_at_gt_cell(sz_n, items, G), car.size_loss_at_gt_cell(sz_o, items, G)
        aux_n, _ = tra.aux_loss_batch(obj_n, items, G)
        aux_o, _ = tra.aux_loss_batch(obj_o, items, G)
        opt_n.zero_grad()
        opt_o.zero_grad()
        (loss_n + size_n + W_AUX * aux_n).backward()
        (loss_o + size_o + W_AUX * aux_o).backward()
        pairs = [(pa.grad, pb.grad) for pa, pb in zip(sel_n.parameters(), sel_o.parameters()) if pa.grad is not None]
        gd = max(float((a - b).abs().max()) for a, b in pairs)
        ge = all(torch.equal(a, b) for a, b in pairs)
        opt_n.step()
        opt_o.step()
        upd += 1
        rows.append(dict(step=step, loss_orig=float(loss_o), loss_new=float(loss_n), loss_abs_diff=float((loss_o - loss_n).abs()),
                         grad_max_abs_diff=gd, grad_bitwise_equal=ge))
        if step in CKPTS:
            meta = dict(CKPT_META, step=step, updates=upd)                           # 25차 저장본과 같은 메타데이터(파일 SHA 비교용)
            pn, po = sd / f"smoke_new_r0_{step}.pt", sd / f"smoke_orig_{step}.pt"
            shn, sho = cs.save_ckpt(pn, sel_n, dict(meta)), cs.save_ckpt(po, sel_o, dict(meta))
            stored = rank_dir / "ckpt" / f"SEL_rank_B_{step}.pt"
            st = torch.load(stored, map_location=dev)["state"]
            cmp_ck[str(step)] = dict(stored_sha256=sha_file(stored), stored_sha_ok=sha_file(stored) == rank["arms"]["B"]["checkpoint_sha256"][str(step)],
                                     orig_tensor_identical=d3.same_state(torch.load(po, map_location=dev)["state"], st), orig_file_sha_equal=sho == sha_file(stored),
                                     new_tensor_identical=d3.same_state(torch.load(pn, map_location=dev)["state"], st), new_file_sha_equal=shn == sha_file(stored))
    # 통과 기준은 텄서 동치다 — 이 환경에서 torch.save 의 파일 바이트는 재현되지 않는다(24차 A 팔 동치 기록도 sha_match 전부 False·텐서 동치 True).
    keys = ("stored_sha_ok", "orig_tensor_identical", "new_tensor_identical")
    res = dict(steps=steps, radius=0, w_aux=W_AUX, checkpoints=sorted(c for c in CKPTS if c <= steps),
               init_params_sha256=dict(new=init_n, orig=init_o, identical=init_n == init_o,
                                      equal_to_25th_B=(init_n == rank["arms"]["B"]["training"]["init_params_sha256"])),
               loss_max_abs_diff=max(r["loss_abs_diff"] for r in rows),
               loss_max_rel_diff=max(r["loss_abs_diff"] / max(1e-12, r["loss_orig"]) for r in rows),
               grad_bitwise_equal_steps=sum(r["grad_bitwise_equal"] for r in rows), grad_max_abs_diff=max(r["grad_max_abs_diff"] for r in rows),
               checkpoints_detail=cmp_ck, per_step=rows,
               note="통과 기준 = 초기 텄서·매 스텝 경사 비트 동치·체크포인트 텄서 동치(기존 손실 복제·새 손실 반경 0 둘 다 25차 B 저장본 대비). 파일 SHA 동치는 기록용이다.")
    res["passed"] = bool(res["init_params_sha256"]["identical"] and res["init_params_sha256"]["equal_to_25th_B"]
                         and res["grad_bitwise_equal_steps"] == steps and res["loss_max_rel_diff"] < 1e-5
                         and all(all(v[k] for k in keys) for v in cmp_ck.values()))
    write_json(out / "smoke.json", res)
    return res


def distribution(pool, tr_idx, plan):
    """훈련 장면별 유효 양성 셀 수(= 이웃 수 m + 1)와 4K 배치 계획 안의 노출 분포, 밴드 크기(셀 단위)."""
    G, csp = 52, IN_SIZE / 52
    per = []
    for i in tr_idx:
        b = pool.rows[i]["gt_box_letterbox"]
        _, nb = pos_cells(dict(positive=True, box=b), G, RADIUS)
        per.append(dict(i=i, m=len(nb), w_cells=(b[2] - b[0]) / csp, h_cells=(b[3] - b[1]) / csp))
    m_tr, m_plan = Counter(p["m"] for p in per), Counter(len(pos_cells(b, G, RADIUS)[1]) for batch in plan for b in items_of(pool, batch))
    q = lambda v: (lambda s: dict(n=len(s), min=round(s[0], 2), p10=round(s[int(round(0.1 * (len(s) - 1)))], 2), p50=round(s[len(s) // 2], 2),
                                  p90=round(s[int(round(0.9 * (len(s) - 1)))], 2), max=round(s[-1], 2)))(sorted(v))
    return dict(n_train=len(per), neighbors_m_by_scene={str(k): m_tr[k] for k in range(9)},
                n_positive_by_scene={str(k + 1): m_tr[k] for k in range(9)},
                scenes_with_neighbors=sum(p["m"] > 0 for p in per), scenes_single_cell=m_tr[0],
                plan_items=sum(len(b) for b in plan), neighbors_m_in_plan={str(k): m_plan[k] for k in range(9)},
                positive_cell_exposures_in_plan=sum((k + 1) * n for k, n in m_plan.items()),
                band_cells=dict(w=q([p["w_cells"] for p in per]), h=q([p["h_cells"] for p in per])), per_scene=per)


def gate(args, prev, rank):
    g = dict(pool_files_ok=(sha_file(args.pool / "pool.json") == prev["hash_bindings"]["pool_json_sha256"]
                            and sha_file(args.pool / "pool_inputs.npz") == prev["hash_bindings"]["pool_inputs_sha256"]
                            and sha_file(args.pool / "pool_grays.npz") == prev["hash_bindings"]["pool_grays_sha256"]),
             ref_ckpt_sha_ok=all(sha_file(args.rank / "ckpt" / f"SEL_rank_B_{b}.pt") == rank["arms"]["B"]["checkpoint_sha256"][str(b)] for b in CKPTS),
             ref_aux_weight_ok=rank["arms"]["B"]["training"]["aux_weight"] == W_AUX, ref_updates_ok=rank["arms"]["B"]["training"]["updates"] == DECIDED,
             ref_init_params_sha256=rank["arms"]["B"]["training"]["init_params_sha256"],
             code_sha256={n: sha_file(HERE / n) for n in ("train_rank_ab.py", "diagnose_w_3seed.py", "compare_scale_2k.py", "diagnose_selector_wide_ab.py",
                                                          "compare_ab_real_path.py", "candidate_paths_smoke.py")})
    g["passed"] = bool(g["pool_files_ok"] and g["ref_ckpt_sha_ok"] and g["ref_aux_weight_ok"] and g["ref_updates_ok"])
    return g


def train(pool, plan, rank, dev, out):
    """train_rank_ab.train_arm('B', 0.01) 과 같은 루프 — 초기화·optimizer·배치 계획·크기 손실·배경 순위 손실·저장 규약 동일.
    바뀌는 것은 loss_gate 하나(gate_loss, 반경 RADIUS)."""
    sel = new_sel(dev)
    init_sha = dw.dctx.params_sha(sel)
    assert init_sha == rank["arms"]["B"]["training"]["init_params_sha256"], "초기 텐서가 25차 B 와 다르다"
    opt = torch.optim.Adam(sel.parameters(), lr=cs.LR)
    shas, tshas, updates, gate_l, size_l, aux_l, mcnt = {}, {}, 0, [], [], [], Counter()
    for step, idx in enumerate(plan, 1):
        sel.train()
        obj, sz = sel(cs.frame_x(pool.frames_u8, idx))
        G = obj.shape[-1]
        items = items_of(pool, idx)
        loss_gate = gate_loss(obj, items, G, RADIUS, dev)
        loss_size = car.size_loss_at_gt_cell(sz, items, G)
        aux, _kept = tra.aux_loss_batch(obj, items, G)
        opt.zero_grad()
        (loss_gate + loss_size + W_AUX * aux).backward()
        opt.step()
        updates += 1
        gate_l.append(float(loss_gate))
        size_l.append(float(loss_size))
        aux_l.append(float(aux))
        mcnt.update(len(pos_cells(b, G, RADIUS)[1]) for b in items)
        if step in CKPTS:
            p = out / "ckpt" / f"SEL_rank_{NAME}_{step}.pt"
            shas[step] = cs.save_ckpt(p, sel, dict(arm=f"poswide_{NAME}", radius=RADIUS, aux_weight=W_AUX, step=step, updates=updates))
            tshas[step] = tensor_state_sha(p)
            print(f"  step {step} gate {sum(gate_l[-100:]) / len(gate_l[-100:]):.5f} size {sum(size_l[-100:]) / len(size_l[-100:]):.5f} "
                  f"aux {sum(aux_l[-100:]) / len(aux_l[-100:]):.5f} {round(time.perf_counter() - T0, 1)}s", flush=True)
    return shas, tshas, dict(updates=updates, init_params_sha256=init_sha, aux_weight=W_AUX, radius=RADIUS,
                             neighbors_m_in_plan={str(k): mcnt[k] for k in range(9)},
                             gate_loss_window_means=dw.dctx.window_means(gate_l), size_loss_window_means=dw.dctx.window_means(size_l),
                             aux_loss_window_means=dw.dctx.window_means(aux_l))


T0 = time.perf_counter()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, help="합성 풀 _diag/scale_pool_20261123")
    ap.add_argument("--run", type=Path, help="9차 2K 실행 _diag/scale_2k_20261123")
    ap.add_argument("--rank", type=Path, help="24·25차 실행 _diag/rank_ab_20261125(A = 25차 B 팔 재사용)")
    ap.add_argument("--smoke-json", type=Path, help="예비 스모크(다른 폴더)의 smoke.json — 통과했고 체크포인트가 본 실행의 스모크와 같은지 대조")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--selftest", action="store_true", help="fixture 자가검사만")
    ap.add_argument("--smoke-only", action="store_true", help="관문·자가검사·분포·반경 0 스모크까지만(본 학습 없음)")
    ap.add_argument("--smoke-steps", type=int, default=250, help="반경 0 스모크 스텝 수(기본 250 = 체크포인트 하나까지)")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    st = selftest(dev)
    write_json(out / "selftest.json", st)
    print("selftest", json.dumps({k: v for k, v in st.items() if k in ("radius0_loss", "radius0_target_equals_make_target", "radius1_loss_matches_manual_sum")},
                                 ensure_ascii=False), flush=True)
    if args.selftest:
        return
    for a in ("pool", "run", "rank"):
        if getattr(args, a) is None:
            ap.error(f"--{a} 이 필요하다")
        setattr(args, a, getattr(args, a).resolve())
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    g = gate(args, prev, rank)
    write_json(out / "gate.json", g)
    print(f"gate {json.dumps({k: v for k, v in g.items() if k.endswith('_ok') or k == 'passed'}, ensure_ascii=False)}", flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 풀·25차 REF 체크포인트가 기록과 다르다 (gate.json 참조)")
    pool = cs.Pool(args.pool)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    assert len(tr_idx) == 1585, len(tr_idx)
    plan = d3.make_plan_seeded(tr_idx, DECIDED, SEED)
    assert plan == cs.make_plan(tr_idx, DECIDED), "배치 계획이 cs.make_plan 과 다르다"
    dist = distribution(pool, tr_idx, plan)
    write_json(out / "dist.json", dist)
    print("dist", json.dumps({k: v for k, v in dist.items() if k != "per_scene"}, ensure_ascii=False), flush=True)
    sm = smoke(pool, plan[:args.smoke_steps], args.smoke_steps, args.rank, rank, dev, out)
    print("smoke", json.dumps({k: v for k, v in sm.items() if k not in ("per_step", "checkpoints_detail")}, ensure_ascii=False), flush=True)
    print("smoke checkpoints", json.dumps(sm["checkpoints_detail"], ensure_ascii=False), flush=True)
    if not sm["passed"]:
        raise SystemExit(2)
    prev_smoke = None
    if args.smoke_json is not None:
        ps = json.loads(args.smoke_json.read_text(encoding="utf-8"))
        same_ck = {k: bool(v["new_tensor_identical"]) for k, v in ps["checkpoints_detail"].items()} == {k: True for k in sm["checkpoints_detail"]}
        prev_smoke = dict(path=str(args.smoke_json), sha256=sha_file(args.smoke_json), passed_prev=bool(ps["passed"]),
                          loss_max_abs_diff_prev=ps["loss_max_abs_diff"], grad_bitwise_equal_steps_prev=ps["grad_bitwise_equal_steps"], checkpoints_equal=same_ck)
        assert prev_smoke["passed_prev"] and same_ck, "예비 스모크와 본 실행의 스모크가 다르다"
        print("prev smoke", json.dumps(prev_smoke, ensure_ascii=False), flush=True)
    if args.smoke_only:
        return
    (out / "ckpt").mkdir()
    shas, tshas, info = train(pool, plan, rank, dev, out)
    res = dict(scope="48차 — object BCE 양성 감독 확대(중심 셀 → 중심+반경 1 안 GT 상자 내 이웃) 한 팔 P48, 4K", device=dev, gate=g,
               selftest=st, dist={k: v for k, v in dist.items() if k != "per_scene"},
               smoke=dict({k: v for k, v in sm.items() if k not in ("per_step", "checkpoints_detail")}, checkpoints=sm["checkpoints_detail"]),
               prev_smoke=prev_smoke,
               design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, steps=DECIDED, ckpts=list(CKPTS), radius=RADIUS, w_aux=W_AUX, n_train=len(tr_idx),
                           positives="중심 셀 + 체비쇼프 거리 ≤ 1 이고 셀 중심이 GT 상자 안(경계 포함)인 이웃, target 1",
                           weights="양성 합계 1(m>0: 중심 .5·이웃 각 .5/m, m=0: 중심 1), 음성 각 1(합계 G²−1), ÷ G²",
                           unchanged="초기화 순서·배치 계획·Adam·크기 손실(중심 셀)·배경 순위 손실 w=.01(중심 셀·1셀 여유)·저장 규약",
                           reuse="A = 25차 REF(_diag/rank_ab_20261125 B 팔, SEL_rank_B_4000.pt) — 새로 학습하지 않는다", pool=str(args.pool)),
               arms={NAME: dict(training=info, checkpoint_sha256={str(k): v for k, v in shas.items()}, checkpoint_tensor_sha256={str(k): v for k, v in tshas.items()})},
               environment=dict(python=platform.python_version(), torch=torch.__version__, device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None)),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), pool_json_sha256=sha_file(args.pool / "pool.json"), rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"),
                                  ref_sel_B_4000_sha256=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt"), smoke_json_sha256=sha_file(out / "smoke.json")),
               not_claimed=["다른 반경·손실 가중치", "실촬 학습", "앱·게이트·리더 변경", "채택(판정은 평가 뒤 리뷰어·사람)"],
               seconds=round(time.perf_counter() - T0, 1))
    write_json(out / "train48.json", res)
    print(json.dumps(dict(seconds=res["seconds"], init=info["init_params_sha256"][:12], gate=info["gate_loss_window_means"],
                          shas={str(k): v[:12] for k, v in shas.items()}, sha256=sha_file(out / "train48.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
