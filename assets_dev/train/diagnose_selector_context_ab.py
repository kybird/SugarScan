"""선택자 object 분기 문맥 A/B — 3×3 dilation 1 대 4 (2026-11-24).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 12차. Codex 2026-11-23 22:34 판정:
"위치 선택이 현재 1순위. … 다음은 위치 헤드가 보는 문맥 검증. CandidateBSelector 는 3×3
conv + 2×2 stride-2 pooling 3회, object head 1×1 이어서 feature 한 셀의 이론 receptive field 가
22×22 입력 px 에 불과하다. … object 분기에만 Conv2d(64,64,3,bias=False) + ReLU + 기존 1×1 을
적용한다. 팔 L padding=1, dilation=1, 팔 W padding=4, dilation=4. 양팔 추가층과 전부 파라미터
shape 및 초기 텐서 해시를 동일하게. … 이번 A/B 의 유일한 차이는 object context dilation 이며
변경 없는 10차 grid_mean 은 참조. … 5K/10K, 변경된 임계, 음성 학습, focal, 앱 적용은 보류.
213/280 GT crop exact 는 현 고정 리더의 해당 입력 결과로 별도 병목이며 … 수학적 상한으로
쓰지 말 것."

수용영역(공칭): 기본 3(conv)→4(pool)→8(conv)→10(pool)→18(conv)→22(pool), jump 8.
추가 3×3 층은 +16·dilation → L 38 px, W 86 px.

고정: 2K update·52×52·데이터·배치 계획·초기 가중치(인코더·size·1×1 은 기존 실험과 같은
시드 순서)·고정 리더 RDR_j50_2000·size 분기·단일 양성 셀 grid_mean BCE·게이트 0.25/0.02.
선택자·리더는 단일 입력으로만 추론한다(11차: 배치 추론은 크기 머리 수치가 달라 크롭이
1px 어긋나는 장면이 있다).

사용(assets_dev/train, melotts):
  python -B -u diagnose_selector_context_ab.py --pool _diag/scale_pool_20261123 \\
      --run _diag/scale_2k_20261123 --ab _diag/sel_loss_ab_20261123 --out _diag/sel_context_ab_20261124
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
import torch.nn.functional as F

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_loss_ab as dab
import verify_path_contract_32 as vpc
from candidate_paths_smoke import (
    CandidateBReader, CandidateBSelector, classify_v2, make_target, set_deterministic,
    GATE_SCORE, GATE_AREA, IN_SIZE, READ_CONF,
)

HERE = Path(__file__).resolve().parent
DEVICE = cs.DEVICE
SEED, LR, BATCH = cs.SEED, cs.LR, cs.BATCH
ARMS = (("L_dil1", 1, 1), ("W_dil4", 4, 4))
REF = "grid_mean"
TILT_BINS = (0.0, 0.6, 0.8, 1.01)                 # 렌더 기록 c_deg(0~1) 구간
WIDTH_BINS = (0, 90, 110, 130, 9999)              # 숫자줄 GT letterbox 폭 px 구간
QUEUE_PER_KIND = 8
QUEUE_SEED = 20261201


class SelectorContext(torch.nn.Module):
    """object 분기에 3×3 conv(bias 없음)+ReLU 한 층을 더해 기존 1×1 로 내보낸다.
    인코더·size 분기·1×1 은 base 의 것을 그대로 쓴다(초기 가중치 동일)."""

    def __init__(self, base, pad, dil):
        super().__init__()
        self.enc, self.obj, self.size = base.enc, base.obj, base.size
        self.ctx = torch.nn.Conv2d(64, 64, 3, padding=pad, dilation=dil, bias=False)

    def forward(self, x):
        f = self.enc(x)
        return self.obj(F.relu(self.ctx(f))), self.size(f)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(t):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()


def params_sha(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def window_means(losses, w=250):
    return [round(float(np.mean(losses[s:s + w])), 5) for s in range(0, len(losses), w)]


def med(vals):
    return float(np.median(vals)) if len(vals) else None


def train_arm(name, pad, dil, pool, plan, ckpts, out):
    """cs.train_selector 와 같은 순서·배치·optimizer·손실(grid_mean BCE + size MSE).
    object 분기의 추가 층만 다르다."""
    torch.manual_seed(SEED)
    base, rdr = CandidateBSelector().to(DEVICE), CandidateBReader().to(DEVICE)    # 생성 순서 = 기존 실험
    sel = SelectorContext(base, pad, dil).to(DEVICE)                               # 추가 conv 초기치는 그 뒤에 뽑힌다
    init_sha = params_sha(sel)
    opt = torch.optim.Adam(sel.parameters(), lr=LR)
    gate, size, shas, updates = [], [], {}, 0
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
        size.append(float(loss_size))
        if step in ckpts:
            shas[step] = cs.save_ckpt(out / "ckpt" / f"SEL_{name}_{step}.pt", sel,
                                      dict(arm=f"selector_{name}", step=step, updates=updates, pad=pad, dilation=dil))
    return shas, dict(updates=updates, init_params_sha256=init_sha, n_params=sum(p.numel() for p in sel.parameters()),
                      gate_loss_window_means=window_means(gate), size_loss_window_means=window_means(size))


def eval_rows(sel, rdr, pool, idxs):
    """장면마다 단일 입력 — top1 실크롭의 획 상태·중심 x/y 오차·raw exact·게이트·단계."""
    rows = []
    with torch.no_grad():
        for i in idxs:
            x = cs.frame_x(pool.frames_u8, [i])
            obj, sz = sel(x)
            p = car.predict_box(obj, sz)
            g = pool.rows[i]["gt_box_letterbox"]
            gc = car.gt_cell(g, p["grid"])
            heat = torch.sigmoid(obj[0, 0])
            gt_score = float(heat[gc[1], gc[0]]) if gc is not None else None
            mask = torch.ones_like(heat, dtype=torch.bool)
            if gc is not None:
                mask[gc[1], gc[0]] = False
            rb = car.run_b(sel, rdr, pool.gray(i), x[0], *pool.lb(i))
            full, cover, state = cs.stroke_state(pool, i, rb["orig_box"])
            gw, gh = g[2] - g[0], g[3] - g[1]
            text, conf, value = rb["text"], rb["confidence"], pool.rows[i]["value"]
            v = classify_v2(p["score"], p["fraction"], text, conf, dict(source="human", value=int(value)))
            score_ok, area_ok = p["score"] >= GATE_SCORE, p["fraction"] >= GATE_AREA
            rows.append(dict(
                i=i, text=text, confidence=conf, score=p["score"], fraction=p["fraction"],
                gt_cell_score=gt_score, bg_max_score=float(heat[mask].max()),
                iou=vpc.box_iou(p["lbx"], g), cell_hit=gc == p["cell"],
                center_dx=((p["lbx"][0] + p["lbx"][2]) - (g[0] + g[2])) / 2,
                center_dy=((p["lbx"][1] + p["lbx"][3]) - (g[1] + g[3])) / 2,
                stroke_full=full, stroke_cover=cover, stroke_state=state,
                size_ratio_w=(p["lbx"][2] - p["lbx"][0]) / gw, size_ratio_h=(p["lbx"][3] - p["lbx"][1]) / gh,
                raw_exact=text == value, raw_highconf_wrong=bool(text and text != value and conf >= READ_CONF),
                gate_pass=bool(score_ok and area_ok),
                gate_reason=("pass" if score_ok and area_ok else
                             "score_fail" if (not score_ok and area_ok) else
                             "area_fail" if score_ok else "both_fail"),
                stage=v["stage"], outcome=v["outcome"], crop=rb["crop"]))
    return rows


def summarize(rows):
    return dict(
        n=len(rows),
        raw_exact=sum(r["raw_exact"] for r in rows),
        raw_lowconf_exact=sum(r["raw_exact"] and r["confidence"] < READ_CONF for r in rows),
        raw_highconf_wrong=sum(r["raw_highconf_wrong"] for r in rows),
        stroke_state=dict(Counter(r["stroke_state"] for r in rows)),
        stroke_full=sum(r["stroke_full"] for r in rows),
        median_stroke_cover=med([r["stroke_cover"] for r in rows]),
        iou50=sum(r["iou"] >= .5 for r in rows), iou75=sum(r["iou"] >= .75 for r in rows),
        median_iou=med([r["iou"] for r in rows]), cell_hit=sum(r["cell_hit"] for r in rows),
        median_abs_center_err_px=[med([abs(r["center_dx"]) for r in rows]), med([abs(r["center_dy"]) for r in rows])],
        median_center_err_cells=med([float(np.hypot(r["center_dx"], r["center_dy"])) / (IN_SIZE / 52) for r in rows]),
        median_size_ratio=[med([r["size_ratio_w"] for r in rows]), med([r["size_ratio_h"] for r in rows])],
        score=dict(top1_median=med([r["score"] for r in rows]), gt_cell_median=med([r["gt_cell_score"] for r in rows if r["gt_cell_score"] is not None]),
                   bg_max_median=med([r["bg_max_score"] for r in rows]), bg_max_p90=float(np.percentile([r["bg_max_score"] for r in rows], 90))),
        gate_pass=sum(r["gate_pass"] for r in rows), gate_reason=dict(Counter(r["gate_reason"] for r in rows)),
        final_exact=sum(r["outcome"] == "correct" for r in rows),
        final_wrong=sum(r["outcome"] == "wrong" for r in rows),
        final_gate_rejected=sum(r["stage"] == "detector_gate" for r in rows),
        final_unconfirmed_after_gate=sum(r["outcome"] == "unconfirmed" and r["stage"] != "detector_gate" for r in rows),
        stage=dict(Counter(r["stage"] for r in rows)))


def pairs(a, b, key):
    """b 가 a 대비 — 장면별 짝: 얻음·잃음·그대로."""
    fa = {r["i"]: key(r) for r in a}
    fb = {r["i"]: key(r) for r in b}
    ids = sorted(fa)
    gained = [i for i in ids if fb[i] and not fa[i]]
    lost = [i for i in ids if fa[i] and not fb[i]]
    return dict(both=sum(fa[i] and fb[i] for i in ids), gained=len(gained), lost=len(lost),
                neither=sum(not fa[i] and not fb[i] for i in ids), gained_ids=gained, lost_ids=lost)


def buckets(pool, rows, field, bins):
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = []
        for r in rows:
            v = (pool.rows[r["i"]]["gt_box_letterbox"][2] - pool.rows[r["i"]]["gt_box_letterbox"][0]
                 if field == "width" else abs(pool.rows[r["i"]]["c_deg"] or 0.0))
            if lo <= v < hi:
                sel.append(r)
        out[f"[{lo},{hi})"] = dict(n=len(sel), stroke_full=sum(x["stroke_full"] for x in sel),
                                   raw_exact=sum(x["raw_exact"] for x in sel))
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
    ap.add_argument("--ab", type=Path, required=True, help="10차 실행(SEL_grid_mean_*.pt 참조·sel_loss_ab.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=None, help="연기 검사용 — 기본은 9차 와 같은 예산")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    DEVICE = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()

    pool = cs.Pool(args.pool.resolve())
    run, ab = args.run.resolve(), args.ab.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    abj = json.loads((ab / "sel_loss_ab.json").read_text(encoding="utf-8"))
    ckpts = cs.ckpts_for(args.steps) if args.steps else prev["design"]["checkpoints"]
    last = ckpts[-1]
    # 연기 검사(--steps)에서는 참조를 10차 의 마지막 체크포인트로 고정해 모든 경로를 돌게 한다
    ref_step = (lambda s: prev["design"]["checkpoints"][-1]) if args.steps else (lambda s: s)
    prev_last = prev["design"]["checkpoints"][-1]            # 고정 리더·참조 선택자는 9차/10차 의 마지막 체크포인트
    reader_ck = run / "ckpt" / f"RDR_j50_{prev_last}.pt"
    gate = dict(reader_sha_ok=prev["reader"]["j50"]["checkpoint_sha256"][str(prev_last)] == sha_file(reader_ck),
                ref_selector_sha_ok=all(abj["arms"][REF]["checkpoint_sha256"][str(s)] == sha_file(ab / "ckpt" / f"SEL_{REF}_{s}.pt")
                                        for s in prev["design"]["checkpoints"]),
                pool_json_sha_ok=prev["hash_bindings"]["pool_json_sha256"] == sha_file(pool.dir / "pool.json"))
    gate["passed"] = bool(gate["reader_sha_ok"] and gate["ref_selector_sha_ok"] and gate["pool_json_sha_ok"])
    print(f"gate passed={gate['passed']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 체크포인트 해시가 기록과 다르다")

    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    sets = dict(val280=va_idx, val277_unexposed=[i for i in va_idx if pool.rows[i]["seed"] not in exposed],
                train_slice=tr_idx[:cs.READOUT_N])
    assert len(sets["val280"]) == 280 and len(sets["val277_unexposed"]) == 277
    plan = cs.make_plan(tr_idx, prev["design"]["steps"])
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(torch.load(reader_ck, map_location=DEVICE)["state"])

    # 모델이 대상으로 볼 실제 숫자줄 폭·높이(letterbox px) — 수용영역 가설 대조용
    def wh(idx):
        w = np.array([pool.rows[i]["gt_box_letterbox"][2] - pool.rows[i]["gt_box_letterbox"][0] for i in idx])
        h = np.array([pool.rows[i]["gt_box_letterbox"][3] - pool.rows[i]["gt_box_letterbox"][1] for i in idx])
        pct = lambda a: [round(float(x), 1) for x in np.percentile(a, [5, 25, 50, 75, 95])]
        return dict(n=len(idx), width_px_p5_25_50_75_95=pct(w), height_px_p5_25_50_75_95=pct(h),
                    width_gt_22px=int((w > 22).sum()), width_gt_38px=int((w > 38).sum()), width_gt_86px=int((w > 86).sum()))
    res = dict(scope="선택자 object 분기 문맥 A/B — 3×3 dilation 1 대 4 (수용영역 38 대 86 px)", device=DEVICE, gate=gate,
               design=dict(seed=SEED, steps=prev["design"]["steps"], checkpoints=ckpts, batch=BATCH, lr=LR,
                           arms={n: dict(pad=p, dilation=d, nominal_rf_px=22 + 16 * d) for n, p, d in ARMS},
                           reference=f"10차 {REF}(변경 없음) SEL_{REF}_*.pt",
                           fixed="데이터·배치 계획·초기 가중치(인코더·size·1×1)·고정 리더·size 분기·grid_mean BCE·게이트 0.25/0.02",
                           receptive_field_px=dict(base=22, **{n: 22 + 16 * d for n, _p, d in ARMS}),
                           reader=dict(file=reader_ck.name, sha256=sha_file(reader_ck)),
                           sets={k: len(v) for k, v in sets.items()},
                           digit_row_size_letterbox_px={k: wh(v) for k, v in sets.items()},
                           tilt_bins=list(TILT_BINS), width_bins=list(WIDTH_BINS),
                           inference="선택자·리더 모두 단일 입력"),
               arms={})

    # ── 1) 두 팔 학습 ──
    states = {}
    for name, pad, dil in ARMS:
        shas, info = train_arm(name, pad, dil, pool, plan, ckpts, out)
        states[name] = {s: torch.load(out / "ckpt" / f"SEL_{name}_{s}.pt", map_location=DEVICE)["state"] for s in ckpts}
        res["arms"][name] = dict(training=info, checkpoint_sha256={str(k): v for k, v in shas.items()})
        print(f"[{name}] init {info['init_params_sha256'][:12]} params {info['n_params']} gate loss "
              f"{info['gate_loss_window_means']}", flush=True)
    res["arms"]["init_params_identical"] = len({res["arms"][n]["training"]["init_params_sha256"] for n, _p, _d in ARMS}) == 1
    res["arms"]["params_shape_identical"] = len({res["arms"][n]["training"]["n_params"] for n, _p, _d in ARMS}) == 1
    if not (res["arms"]["init_params_identical"] and res["arms"]["params_shape_identical"]):
        raise SystemExit("양팔 초기 텐서 해시·파라미터 shape 이 다르다 — 단일변수가 아니다")

    def load_model(who, s):
        if who == REF:
            m = CandidateBSelector().to(DEVICE).eval()
            m.load_state_dict(torch.load(ab / "ckpt" / f"SEL_{REF}_{ref_step(s)}.pt", map_location=DEVICE)["state"])
            return m
        m = SelectorContext(CandidateBSelector().to(DEVICE).eval(),
                            *dict((n, (pd, dd)) for n, pd, dd in ARMS)[who]).to(DEVICE)     # 추가 conv 도 GPU 로
        m.load_state_dict(torch.load(out / "ckpt" / f"SEL_{who}_{s}.pt", map_location=DEVICE)["state"])
        return m.eval()

    # ── 2) 평가: 참조(10차 grid_mean) + 두 팔, 체크포인트마다 ──
    last_rows = {}
    for who in (REF,) + tuple(n for n, _p, _d in ARMS):
        res["arms"].setdefault(who, {}).setdefault("eval", {})
        for s in ckpts:
            sel = load_model(who, s)
            res["arms"][who]["eval"][str(s)] = {}
            for set_name, idxs in sets.items():
                rows = eval_rows(sel, rdr, pool, idxs)
                res["arms"][who]["eval"][str(s)][set_name] = summarize(rows)
                if set_name == "val280":
                    last_rows[(who, s)] = rows
            v = res["arms"][who]["eval"][str(s)]["val280"]
            t_ = res["arms"][who]["eval"][str(s)]["train_slice"]
            print(f"[{who} {s}] val280 exact {v['raw_exact']} strokes {v['stroke_state']} IoU≥.5 {v['iou50']} "
                  f"err {[round(x, 1) for x in v['median_abs_center_err_px']]} hcw {v['raw_highconf_wrong']} gate "
                  f"{v['gate_pass']} {v['gate_reason']} final {v['final_exact']}/{v['final_wrong']} score top1/gt/bg "
                  f"{v['score']['top1_median']:.3f}/{v['score']['gt_cell_median']:.3f}/{v['score']['bg_max_median']:.3f} "
                  f"| train IoU≥.5 {t_['iou50']} exact {t_['raw_exact']}", flush=True)
            json.dump(vpc.jsonable(res), open(out / "sel_context_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 장면별 짝 — 참조 대 팔, 팔 대 팔 (val 280)
    keymap = dict(stroke_full=lambda r: r["stroke_full"], raw_exact=lambda r: r["raw_exact"], iou50=lambda r: r["iou"] >= .5)
    cmp = {}
    for s in ckpts:
        base_rows = last_rows[(REF, s)]
        cmp[str(s)] = {f"{n}_vs_{REF}": {k: pairs(base_rows, last_rows[(n, s)], f) for k, f in keymap.items()} for n, _p, _d in ARMS}
        cmp[str(s)]["L_dil1_vs_W_dil4"] = {k: pairs(last_rows[("L_dil1", s)], last_rows[("W_dil4", s)], f) for k, f in keymap.items()}
        for a, b in ((REF, "L_dil1"), (REF, "W_dil4"), ("L_dil1", "W_dil4")):
            ra, rb = {r["i"]: r for r in last_rows[(a, s)]}, {r["i"]: r for r in last_rows[(b, s)]}
            cmp[str(s)][f"{b}_minus_{a}_median_abs_center_err_px"] = [
                round(med([abs(rb[i]["center_dx"]) for i in rb]) - med([abs(ra[i]["center_dx"]) for i in ra]), 2),
                round(med([abs(rb[i]["center_dy"]) for i in rb]) - med([abs(ra[i]["center_dy"]) for i in ra]), 2)]
    res["pairs_val280"] = cmp
    res["pairs_counts"] = {s: {k: {kk: {x: vv for x, vv in d.items() if not x.endswith("_ids")} for kk, d in v.items()}
                              for k, v in c.items() if isinstance(v, dict)} for s, c in cmp.items()}

    # 기울기·숫자 폭 구간별 분모 (마지막 체크포인트, val 280)
    res["buckets_val280_last"] = {
        who: dict(tilt=buckets(pool, last_rows[(who, last)], "tilt", TILT_BINS),
                  width=buckets(pool, last_rows[(who, last)], "width", WIDTH_BINS)) for who in (REF,) + tuple(n for n, _p, _d in ARMS)}

    # ── 3) 음성 거절 평가(마지막 체크포인트) ──
    groups, neg_meta = dab.build_negatives()
    res["negatives"] = dict(n_groups=len(neg_meta), seeds_sha256=hashlib.sha256(json.dumps(neg_meta).encode()).hexdigest(), arms={})
    for who in (REF,) + tuple(n for n, _p, _d in ARMS):
        res["negatives"]["arms"][who] = dab.eval_negatives(load_model(who, last), rdr, groups)
        print(f"[neg {who}] " + " · ".join(f"{k} pass {v['gate_pass']}/{v['n']} stage {v['stage']}" for k, v in
                                          res["negatives"]["arms"][who].items()), flush=True)
    json.dump(vpc.jsonable(res), open(out / "sel_context_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ── 4) 익명 큐: 참조가 LCD 를 잘랐는데 팔이 회복 / 팔이 새로 실패 ──
    rng = random.Random(QUEUE_SEED)
    ref_rows = {r["i"]: r for r in last_rows[(REF, last)]}
    picks = []
    for name, _p, _d in ARMS:
        rows = {r["i"]: r for r in last_rows[(name, last)]}
        rec = [i for i in rows if rows[i]["stroke_full"] and not ref_rows[i]["stroke_full"]]
        fail = [i for i in rows if not rows[i]["stroke_full"] and ref_rows[i]["stroke_full"]]
        still = [i for i in rows if not rows[i]["stroke_full"] and not ref_rows[i]["stroke_full"] and ref_rows[i]["stroke_state"] == "partial"]
        for kind, cand in ((f"{name}:recovered", rec), (f"{name}:newly_failed", fail), (f"{name}:still_cut", still)):
            picks += [(kind, i) for i in rng.sample(sorted(cand), min(QUEUE_PER_KIND, len(cand)))]
    items = []
    by = {who: {r["i"]: r for r in last_rows[(who, last)]} for who in (REF,) + tuple(n for n, _p, _d in ARMS)}
    seen = set()
    for kind, i in picks:
        if i in seen:
            continue
        seen.add(i)
        tiles = [cv2.cvtColor(pool.frames_u8[i], cv2.COLOR_GRAY2BGR), panel(to_u8(pool.crops[i]))]
        info = {}
        for who in (REF, "L_dil1", "W_dil4"):
            r = by[who][i]
            tiles.append(panel(to_u8(r["crop"])) if r["crop"] is not None else np.zeros((IN_SIZE, 624, 3), np.uint8))
            info[who] = dict(text=r["text"], confidence=r["confidence"], stroke_state=r["stroke_state"],
                             stroke_cover=r["stroke_cover"], center_dx=r["center_dx"], center_dy=r["center_dy"])
        items.append(dict(kind=kind, img=np.hstack(tiles), sealed=dict(
            kind=kind, scene=i, seed=pool.rows[i]["seed"], value=pool.rows[i]["value"], c_deg=pool.rows[i]["c_deg"],
            gt_width_px=pool.rows[i]["gt_box_letterbox"][2] - pool.rows[i]["gt_box_letterbox"][0], **info)))
    order = list(range(len(items)))
    random.Random(QUEUE_SEED + 1).shuffle(order)
    q = out / "queue"
    q.mkdir()
    public, sealed = [], []
    for n, j in enumerate(order, 1):
        anon = f"c{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        back = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, png_roundtrip_identical=bool(np.array_equal(back, items[j]["img"])), **items[j]["sealed"]))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    res["queue"] = dict(public_rows=len(public), by_kind=dict(Counter(k for k, _ in picks)), public_sha256=sha_file(q / "manifest_public.json"),
                        sealed_sha256=sha_file(q / "manifest_sealed.json"), all_png_roundtrip_identical=all(s["png_roundtrip_identical"] for s in sealed))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=DEVICE,
                              gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                diagnose_selector_loss_ab_sha256=sha_file(HERE / "diagnose_selector_loss_ab.py"),
                                candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                                compare_ab_real_path_sha256=sha_file(HERE / "compare_ab_real_path.py"),
                                synth_panel_sha256=sha_file(HERE / "synth_panel.py"),
                                sel_loss_ab_json_sha256=sha_file(ab / "sel_loss_ab.json"),
                                run_scale_2k_json_sha256=sha_file(run / "scale_2k.json"))
    res["not_claimed"] = ["채택", "수용영역 원인 확정(결과 뒤 판정)", "213/280 을 수학적 상한으로 봄", "실촬 성적"]
    json.dump(vpc.jsonable(res), open(out / "sel_context_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), queue=res["queue"], sha256=sha_file(out / "sel_context_ab.json")),
                     ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
