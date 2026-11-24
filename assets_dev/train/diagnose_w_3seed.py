"""W 선택자 4K 예산 3시드 재현 (2026-11-24).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 15차. Codex 2026-11-24 00:41 판정:
"개발 비교 예산 4K 고정, W 구조 유지. 지금 결과는 한 시드이며 5K 회귀를 일반화하거나
과적합으로 확정하지 말 것. 5K 이상 및 size 변경은 보류하고 3시드 재현 먼저. 기존 20261123
살리고 두 학습 시드를 실행 전에 20261124·20261125 로 등록. 이 값들은 샘플 순서/초기화의
RNG일 뿐 렌더 입력 seed 가 아님. 같은 train/val IDs·비교 지표·독자·gate·architecture·LR,
별도 디렉토리. 2K/3K/4K 를 모두 저장·점수표 나란히. 시드 평균·범위, 획 전체(280/277,
폭≥110/130), raw exact, 최종 exact/wrong/reject 와 음성 288, 시드별 얻음/잃음. … 유효 크기
보정은 후속 단일변수로 기획하고 현재 자료에서 예측 confidence 가 높아도 좌우 절단이나 CODE
확정이 남음을 명시."

시드 등록은 실행 전에 카드 note 와 _diag/w_3seed_20261124_prereg.json 으로 마쳤다 — 이
스크립트는 등록 파일의 해시와 시드 목록을 확인하고 다르면 멈춘다.

유효성: 학습 시드 20261123 의 2K/3K/4K 체크포인트가 14차 _diag/w_5k_20261124 의 같은 지점과
텐서 단위로 같아야 한다(학습 루프 복사가 원본과 같다는 증명이자 이전 결과의 재현). 다르면
전 결과를 보고하지 않는다.

사용(assets_dev/train, melotts):
  python -B -u diagnose_w_3seed.py --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 \\
      --fivek _diag/w_5k_20261124 --prereg _diag/w_3seed_20261124_prereg.json --out _diag/w_3seed_20261124
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_loss_ab as dab
import diagnose_selector_wide_ab as dw
import diagnose_w_width_decomp as dwde
import verify_path_contract_32 as vpc
from candidate_paths_smoke import (
    CandidateBReader, CandidateBSelector, crop_pixel_range, make_target, set_deterministic,
)

HERE = Path(__file__).resolve().parent
DEVICE = cs.DEVICE
LR, BATCH = cs.LR, cs.BATCH
PREREG_SHA = "66aea6596b5293cd13e2cc824d027f786907c3dd5ee7d1bd075773b693a14fa9"
BUDGETS = (2000, 3000, 4000)
DECIDED = 4000                    # 판정 예산 — 2K·3K 는 나란히 기록만
CONF_LEVELS = (0.5, 0.9, 0.99)    # "confidence 가 높아도 잘리는" 장면을 세는 점수 문턱


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_state(a, b):
    return set(a) == set(b) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def make_plan_seeded(train_idx, steps, seed):
    """cs.make_plan 과 같은 식 — 계획 시드만 인자로. 기본 시드에서는 cs.make_plan 과 같음을 단언한다."""
    rng = random.Random(seed + 1)
    plan = []
    while len(plan) < steps:
        p = list(train_idx)
        rng.shuffle(p)
        for s in range(0, len(p) - len(p) % BATCH, BATCH):
            plan.append(p[s:s + BATCH])
            if len(plan) >= steps:
                break
    return plan


def train_seed(seed, pool, plan, ckpts, ckpt_dir):
    """dw.train_arm 과 같은 루프(초기화 순서·optimizer·손실 동일) — 시드만 인자.
    복사가 맞다는 증명은 기본 시드의 체크포인트가 14차 와 텐서 단위로 같은지이다."""
    torch.manual_seed(seed)
    base, _rdr = CandidateBSelector().to(DEVICE), CandidateBReader().to(DEVICE)
    sel = dw.SelectorWide(base, (4, 4), (4, 4)).to(DEVICE)
    init_sha = dw.dctx.params_sha(sel)
    opt = torch.optim.Adam(sel.parameters(), lr=LR)
    shas, updates, gate = {}, 0, []
    for step, idx in enumerate(plan, 1):
        sel.train()
        obj, sz = sel(cs.frame_x(pool.frames_u8, idx))
        G = obj.shape[-1]
        items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]
        target = torch.stack([make_target(b, G) for b in items]).to(DEVICE)
        loss_gate = F.binary_cross_entropy_with_logits(obj.squeeze(1), target)
        loss_size = car.size_loss_at_gt_cell(sz, items, G)
        opt.zero_grad()
        (loss_gate + loss_size).backward()
        opt.step()
        updates += 1
        gate.append(float(loss_gate))
        if step in ckpts:
            shas[step] = cs.save_ckpt(ckpt_dir / f"SEL_w_{step}.pt", sel,
                                      dict(arm="selector_W", training_seed=seed, step=step, updates=updates))
    return shas, dict(seed=seed, updates=updates, init_params_sha256=init_sha,
                      gate_loss_window_means=dw.dctx.window_means(gate))


def load_sel(path):
    m = dw.SelectorWide(CandidateBSelector().to(DEVICE).eval(), (4, 4), (4, 4)).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE)["state"])
    return m.eval()


def width_subsets(pool, rows):
    """폭 ≥110·≥130 (letterbox px) — 획 전체·raw exact·IoU≥.5."""
    out = {}
    for tag, lo in (("ge110", 110), ("ge130", 130)):
        s = [r for r in rows if pool.rows[r["i"]]["gt_box_letterbox"][2] - pool.rows[r["i"]]["gt_box_letterbox"][0] >= lo]
        out[tag] = dict(n=len(s), stroke_full=sum(x["stroke_full"] for x in s),
                        raw_exact=sum(x["raw_exact"] for x in s), iou50=sum(x["iou"] >= .5 for x in s))
    return out


def conf_cut(sel, pool, idxs):
    """실제 top1 크롭의 점수와 잘린 방향(네 변별 획 픽셀 수) — confidence 가 높아도 잘리는 장면을 세는용."""
    rows = []
    with torch.no_grad():
        for i in idxs:
            obj, sz = sel(cs.frame_x(pool.frames_u8, [i]))
            p = car.predict_box(obj, sz)
            orig = car.letterbox_to_original(p["lbx"], *pool.lb(i))
            sides = dwde.cut_sides(pool, i, crop_pixel_range(pool.gray(i).shape, orig))
            rows.append(dict(i=i, score=p["score"], sides=sides or {}))
    return rows


def conf_cut_summary(rows):
    out = {}
    for t in CONF_LEVELS:
        hi = [r for r in rows if r["score"] >= t]
        out[str(t)] = dict(
            n=len(hi),
            lr_cut=sum(1 for r in hi if r["sides"].get("left", 0) + r["sides"].get("right", 0) > 0),
            tb_cut=sum(1 for r in hi if r["sides"].get("top", 0) + r["sides"].get("bottom", 0) > 0),
            any_cut=sum(1 for r in hi if any(v > 0 for v in r["sides"].values())))
    return out


def flags(rows):
    return {r["i"]: dict(stroke_full=r["stroke_full"], raw_exact=r["raw_exact"],
                         final_correct=r["outcome"] == "correct") for r in rows}


def gained_lost(fa, fb, key):
    return dict(gained=sorted(i for i in fb if fb[i][key] and not fa[i][key]),
                lost=sorted(i for i in fb if fa[i][key] and not fb[i][key]))


def stat(values):
    v = [x for x in values if x is not None]
    return dict(seeds={str(s): x for s, x in zip(SEEDS, values)}, mean=(round(float(np.mean(v)), 3) if v else None),
                min=(min(v) if v else None), max=(max(v) if v else None))


METRICS = {
    "val280.raw_exact": lambda s: s["val280"]["raw_exact"],
    "val280.stroke_full": lambda s: s["val280"]["stroke_full"],
    "val280.iou50": lambda s: s["val280"]["iou50"],
    "val280.iou75": lambda s: s["val280"]["iou75"],
    "val280.err_x_px": lambda s: s["val280"]["median_abs_center_err_px"][0],
    "val280.err_y_px": lambda s: s["val280"]["median_abs_center_err_px"][1],
    "val280.highconf_wrong": lambda s: s["val280"]["raw_highconf_wrong"],
    "val280.gate_pass": lambda s: s["val280"]["gate_pass"],
    "val280.final_exact": lambda s: s["val280"]["final_exact"],
    "val280.final_wrong": lambda s: s["val280"]["final_wrong"],
    "val280.final_reject": lambda s: s["val280"]["final_gate_rejected"],
    "val277.raw_exact": lambda s: s["val277"]["raw_exact"],
    "val277.stroke_full": lambda s: s["val277"]["stroke_full"],
    "val277.final_exact": lambda s: s["val277"]["final_exact"],
    "val277.final_wrong": lambda s: s["val277"]["final_wrong"],
    "train.raw_exact": lambda s: s["train_slice"]["raw_exact"],
    "train.stroke_full": lambda s: s["train_slice"]["stroke_full"],
    "train.iou50": lambda s: s["train_slice"]["iou50"],
    "train.final_exact": lambda s: s["train_slice"]["final_exact"],
    "train.final_wrong": lambda s: s["train_slice"]["final_wrong"],
    "w110.stroke_full": lambda s: s["width_val280"]["ge110"]["stroke_full"],
    "w110.raw_exact": lambda s: s["width_val280"]["ge110"]["raw_exact"],
    "w130.stroke_full": lambda s: s["width_val280"]["ge130"]["stroke_full"],
    "w130.raw_exact": lambda s: s["width_val280"]["ge130"]["raw_exact"],
    "neg.pass": lambda s: sum(k["gate_pass"] for k in s["negatives"].values()),
    "neg.confirmed": lambda s: sum(len(k["confirmed"]) for k in s["negatives"].values()),
    "neg.code_confirmed": lambda s: len(s["negatives"]["code"]["confirmed"]),
}


def main():
    global DEVICE, SEEDS
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--fivek", type=Path, required=True, help="14차 실행(SEED_w5k_{2000,3000,4000}.pt 와 동치 검사)")
    ap.add_argument("--prereg", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000, help="연기 검사용 — 기본 4,000(판정 예산)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    DEVICE = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()
    full = args.steps == DECIDED
    budgets = list(BUDGETS) if full else cs.ckpts_for(args.steps)

    # ── 0) 관문: 시드 등록(실행 전)·체크포인트 해시 ──
    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    SEEDS = tuple(prereg["training_seeds"])
    pool = cs.Pool(args.pool.resolve())
    run, fivek = args.run.resolve(), args.fivek.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    fk = json.loads((fivek / "w_5k.json").read_text(encoding="utf-8"))
    prev_last = prev["design"]["checkpoints"][-1]
    reader_ck = run / "ckpt" / f"RDR_j50_{prev_last}.pt"
    gate = dict(
        prereg_sha_ok=sha_file(args.prereg) == PREREG_SHA,
        prereg_seeds=list(SEEDS), prereg_registered_at=prereg["registered_at"],
        reader_sha_ok=prev["reader"]["j50"]["checkpoint_sha256"][str(prev_last)] == sha_file(reader_ck),
        pool_json_sha_ok=prev["hash_bindings"]["pool_json_sha256"] == sha_file(pool.dir / "pool.json"),
        fivek_ckpt_sha_ok=(all(fk["checkpoint_sha256"][str(b)] == sha_file(fivek / "ckpt" / f"SEL_w5k_{b}.pt")
                               for b in BUDGETS) if full else "skipped(smoke)"))
    gate["passed"] = bool(gate["prereg_sha_ok"] and gate["reader_sha_ok"] and gate["pool_json_sha_ok"]
                          and (gate["fivek_ckpt_sha_ok"] is True or not full))
    print(f"gate passed={gate['passed']} seeds={list(SEEDS)}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 등록 파일·체크포인트 해시가 기록과 다르다")

    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    sets = dict(val280=va_idx, val277=[i for i in va_idx if pool.rows[i]["seed"] not in exposed],
                train_slice=tr_idx[:cs.READOUT_N])
    assert len(sets["val280"]) == 280 and len(sets["val277"]) == 277
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(torch.load(reader_ck, map_location=DEVICE)["state"])
    groups, neg_meta = dab.build_negatives()
    res = dict(scope="W 선택자 4K 예산 3시드 재현", device=DEVICE, gate=gate,
               design=dict(training_seeds=list(SEEDS), seed_meaning=prereg["seed_meaning"], budgets=budgets,
                           decided_budget=DECIDED, batch=BATCH, lr=LR, fixed=prereg["fixed"],
                           reader=dict(file=reader_ck.name, sha256=sha_file(reader_ck)),
                           prereg=dict(file=args.prereg.name, sha256=sha_file(args.prereg)),
                           sets={k: len(v) for k, v in sets.items()},
                           conf_levels=list(CONF_LEVELS),
                           note="280 은 8~14차에서 반복 사용한 개발 검증셋 — 최종 판정 분모 아님"),
               seeds={}, table={}, within_seed={}, cross_seed={})

    # ── 1) 시드별 학습 + 유효성(기본 시드 = 14차 와 텐서 동치) ──
    for seed in SEEDS:
        sdir = out / f"seed_{seed}"
        (sdir / "ckpt").mkdir(parents=True)
        plan = make_plan_seeded(tr_idx, args.steps, seed)
        if full and seed == cs.SEED:
            assert plan == cs.make_plan(tr_idx, DECIDED), "기본 시드 계획이 cs.make_plan 과 다르다"
        shas, info = train_seed(seed, pool, plan, budgets, sdir / "ckpt")
        res["seeds"][str(seed)] = dict(training=info, checkpoint_sha256={str(b): v for b, v in shas.items()}, eval={},
                                       rows_val280={})
        if full and seed == cs.SEED:
            ident = {str(b): same_state(torch.load(sdir / "ckpt" / f"SEL_w_{b}.pt", map_location=DEVICE)["state"],
                                        torch.load(fivek / "ckpt" / f"SEL_w5k_{b}.pt", map_location=DEVICE)["state"])
                     for b in BUDGETS}
            res["seeds"][str(seed)]["identical_to_14th_w5k"] = ident
            print(f"[seed {seed}] tensor identity to 14th (2K/3K/4K): {ident}", flush=True)
            if not all(ident.values()):
                json.dump(vpc.jsonable(res), open(out / "w_3seed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
                raise SystemExit("기본 시드의 2K/3K/4K 가 14차 와 텐서 단위로 같지 않다 — 결과를 보고하지 않는다")
        print(f"[seed {seed}] init {info['init_params_sha256'][:12]} gate loss {info['gate_loss_window_means']}", flush=True)

        # ── 2) 점수: 2K/3K/4K 나란히 ──
        for b in budgets:
            m = load_sel(sdir / "ckpt" / f"SEL_w_{b}.pt")
            rows = {name: dw.eval_rows(m, rdr, pool, idxs) for name, idxs in sets.items()}
            ev = {name: dw.summarize(r) for name, r in rows.items()}
            ev = {**{k: ev[k] for k in sets}, "width_val280": width_subsets(pool, rows["val280"]),
                  "width_val277": width_subsets(pool, rows["val277"]),
                  "negatives": dab.eval_negatives(m, rdr, groups),
                  "conf_cut_val280": conf_cut_summary(conf_cut(m, pool, sets["val280"]))}
            res["seeds"][str(seed)]["eval"][str(b)] = ev
            res["seeds"][str(seed)]["rows_val280"][str(b)] = flags(rows["val280"])
            v = ev["val280"]
            print(f"[seed {seed} {b}] val280 exact {v['raw_exact']} full {v['stroke_full']} IoU≥.5 {v['iou50']} "
                  f"err {[round(x, 1) for x in v['median_abs_center_err_px']]} hcw {v['raw_highconf_wrong']} gate "
                  f"{v['gate_pass']} final {v['final_exact']}/{v['final_wrong']}/{v['final_gate_rejected']} | w≥110 "
                  f"{ev['width_val280']['ge110']['stroke_full']}/{ev['width_val280']['ge110']['raw_exact']} w≥130 "
                  f"{ev['width_val280']['ge130']['stroke_full']}/{ev['width_val280']['ge130']['raw_exact']} | neg pass "
                  f"{sum(k['gate_pass'] for k in ev['negatives'].values())} conf "
                  f"{sum(len(k['confirmed']) for k in ev['negatives'].values())}", flush=True)
            json.dump(vpc.jsonable(res), open(out / "w_3seed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ── 3) 시드 평균·범위 표 ──
    for b in budgets:
        res["table"][str(b)] = {name: stat([f(res["seeds"][str(s)]["eval"][str(b)]) for s in SEEDS])
                                for name, f in METRICS.items()}
    # 시드 간 일치 — 한 장면을 몇 시드가 맞히는가 (전부/2/1/0)
    for b in budgets:
        fl = {s: res["seeds"][str(s)]["rows_val280"][str(b)] for s in SEEDS}
        cs_ = {}
        for key in ("raw_exact", "stroke_full", "final_correct"):
            k = {i: sum(1 for s in SEEDS if fl[s][i][key]) for i in fl[SEEDS[0]]}
            cs_[key] = {f"{n}_seeds": sum(1 for v in k.values() if v == n) for n in range(len(SEEDS), -1, -1)}
        pairs = {}
        for a in range(len(SEEDS)):
            for c in range(a + 1, len(SEEDS)):
                for key in ("raw_exact", "stroke_full", "final_correct"):
                    g = gained_lost(fl[SEEDS[a]], fl[SEEDS[c]], key)
                    pairs[f"{SEEDS[c]}_vs_{SEEDS[a]}:{key}"] = dict(gained=len(g["gained"]), lost=len(g["lost"]))
        res["cross_seed"][str(b)] = dict(scenes_by_n_seeds=cs_, pairwise=pairs)
    # 시드 안에서 예산 간 얻음/잃음 (val 280) — 모든 예산 쌍
    for s in SEEDS:
        fl = res["seeds"][str(s)]["rows_val280"]
        res["within_seed"][str(s)] = {
            f"{a}->{c}": {k: gained_lost(fl[str(a)], fl[str(c)], k) for k in ("stroke_full", "raw_exact", "final_correct")}
            for ai, a in enumerate(budgets) for c in budgets[ai + 1:]}
    res["within_seed_counts"] = {s: {p: {k: {kk: len(vv) for kk, vv in d.items()} for k, d in c.items()}
                                     for p, c in w.items()} for s, w in res["within_seed"].items()}

    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=DEVICE,
                              gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), diagnose_selector_wide_ab_sha256=sha_file(HERE / "diagnose_selector_wide_ab.py"),
                                diagnose_selector_context_ab_sha256=sha_file(HERE / "diagnose_selector_context_ab.py"),
                                compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                                prereg_sha256=sha_file(args.prereg), w_5k_json_sha256=sha_file(fivek / "w_5k.json"))
    res["not_claimed"] = ["4K 배포 승인 아님", "5K 회귀의 과적합 확정", "size·score·음성 학습(보류)", "실촬 성적"]
    json.dump(vpc.jsonable(res), open(out / "w_3seed.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for b in budgets:
        t = res["table"][str(b)]
        print(f"[table {b}] " + " | ".join(
            f"{k} {t[k]['mean']}[{t[k]['min']}~{t[k]['max']}]" for k in (
                "val280.raw_exact", "val280.stroke_full", "val280.iou50", "val280.gate_pass", "val280.final_exact",
                "val280.final_wrong", "val280.final_reject", "val280.highconf_wrong", "val277.raw_exact",
                "train.raw_exact", "w110.stroke_full", "w130.stroke_full", "neg.pass", "neg.confirmed")), flush=True)
        print(f"[cross {b}] {json.dumps(vpc.jsonable(res['cross_seed'][str(b)]['scenes_by_n_seeds']), ensure_ascii=False)}", flush=True)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), sha256=sha_file(out / "w_3seed.json")),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
