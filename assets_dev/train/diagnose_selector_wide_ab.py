"""가로 문맥 A/B — dilation (4,4) 대 (4,8) (2026-11-24).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 13차. Codex 2026-11-23 23:10 판정:
"W 는 위치 개발 기준선으로 채택, 앱 후보 채택은 보류. … 다음은 넓은 숫자줄을 위한 가로
문맥 실험 1개. 동일 초기 텐서/parameter shapes/size head/grid_mean loss/fixed j50 reader/
기존 2K·train ID·샘플 순서·batch·optimizer·게이트를 고정. W 대조군 dilation=(4,4),
padding=(4,4) vs 가로만 넓힌 실험군 dilation=(4,8), padding=(4,8) (PyTorch y,x 순서).
nominal RF h×w 86×86 vs 86×150. 두 팔 새 초기화(이전 W 2K 파일로 이어서 훈련 금지),
W 기존 시드 동치 확인. 패딩/feature map 엣지의 유효 문맥과 폭·화면 위치 구간별 n 을
함께 기록한다. 280/277 paired 와 256 train, 폭 ≥110/≥130, 기존 음성 288 에서 실제 크롭
기준 활성획 전체, raw exact, 게이트 뒤 오답, gain/loss 장면 표. … 게이트 보정과 5K/10K 는
이번에 섞지 않는다."

c_deg 정정: synth_panel 의 c_deg 는 각도가 아니라 **화면 대비 계수**(0.15~1.0, 숫자·보조
잉크를 패널색에 (1−c) 비율로 씻어 내는 계수)다 — 12차 표의 "기울기" 표기는 정정했다.

사용(assets_dev/train, melotts):
  python -B -u diagnose_selector_wide_ab.py --pool _diag/scale_pool_20261123 \\
      --run _diag/scale_2k_20261123 --ab _diag/sel_loss_ab_20261123 --ctx _diag/sel_context_ab_20261124 \\
      --out _diag/sel_wide_ab_20261124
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
import diagnose_selector_context_ab as dctx
import diagnose_selector_loss_ab as dab
import verify_path_contract_32 as vpc
from candidate_paths_smoke import (
    CandidateBReader, CandidateBSelector, classify_v2, make_target, set_deterministic,
    GATE_SCORE, GATE_AREA, IN_SIZE, READ_CONF,
)

HERE = Path(__file__).resolve().parent
DEVICE = cs.DEVICE
SEED, LR, BATCH = cs.SEED, cs.LR, cs.BATCH
ARMS = (("ctrl_4_4", (4, 4), (4, 4)), ("wide_4_8", (4, 8), (4, 8)))   # (이름, dilation(y,x), padding(y,x))
K, DIL_X = 3, 8                                                        # 실험군 가로: (k−1)·dil_x = 16셀
CONTRAST_BINS = (0.0, 0.4, 0.6, 0.8, 1.01)                             # c_deg = 화면 대비 계수(정정 표기)
WIDTH_BINS = (0, 90, 110, 130, 9999)
QUEUE_PER_KIND = 8
QUEUE_SEED = 20261202


class SelectorWide(torch.nn.Module):
    """object 분기 3×3 conv(bias 없음)+ReLU+기존 1×1. dilation/padding 은 (y, x) 튜플."""

    def __init__(self, base, dil, pad):
        super().__init__()
        self.enc, self.obj, self.size = base.enc, base.obj, base.size
        self.ctx = torch.nn.Conv2d(64, 64, K, padding=pad, dilation=dil, bias=False)

    def forward(self, x):
        f = self.enc(x)
        return self.obj(F.relu(self.ctx(f))), self.size(f)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def med(vals):
    return float(np.median(vals)) if len(vals) else None


def train_arm(name, dil, pad, pool, plan, ckpts, out):
    torch.manual_seed(SEED)
    base, _rdr = CandidateBSelector().to(DEVICE), CandidateBReader().to(DEVICE)
    sel = SelectorWide(base, dil, pad).to(DEVICE)
    init_sha = dctx.params_sha(sel)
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
                                      dict(arm=f"selector_{name}", step=step, updates=updates,
                                           dilation=list(dil), padding=list(pad)))
    return shas, dict(updates=updates, init_params_sha256=init_sha, n_params=sum(p.numel() for p in sel.parameters()),
                      gate_loss_window_means=dctx.window_means(gate), size_loss_window_means=dctx.window_means(size))


def eval_rows(sel, rdr, pool, idxs):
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
            # 엣지 유효 문맥 — GT 셀의 가로 커널 스팬((k−1)·dil_x = 16셀)이 격자 밖으로 나가는 칸 수
            edge_deficit = None
            if gc is not None:
                G = p["grid"]
                span = (K - 1) * DIL_X
                edge_deficit = max(0, span - gc[0]) + max(0, span - (G - 1 - gc[0]))
            rows.append(dict(
                i=i, text=text, confidence=conf, score=p["score"], fraction=p["fraction"],
                gt_cell_score=gt_score, bg_max_score=float(heat[mask].max()),
                iou=vpc.box_iou(p["lbx"], g), cell_hit=gc == p["cell"], gt_cell=gc,
                center_dx=((p["lbx"][0] + p["lbx"][2]) - (g[0] + g[2])) / 2,
                center_dy=((p["lbx"][1] + p["lbx"][3]) - (g[1] + g[3])) / 2,
                stroke_full=full, stroke_cover=cover, stroke_state=state,
                size_ratio_w=(p["lbx"][2] - p["lbx"][0]) / gw, size_ratio_h=(p["lbx"][3] - p["lbx"][1]) / gh,
                raw_exact=text == value, raw_highconf_wrong=bool(text and text != value and conf >= READ_CONF),
                gate_pass=bool(score_ok and area_ok),
                gate_reason=("pass" if score_ok and area_ok else
                             "score_fail" if (not score_ok and area_ok) else
                             "area_fail" if score_ok else "both_fail"),
                stage=v["stage"], outcome=v["outcome"],
                edge_deficit_cells=edge_deficit, crop=rb["crop"]))
    return rows


def summarize(rows):
    return dict(
        n=len(rows), raw_exact=sum(r["raw_exact"] for r in rows),
        raw_lowconf_exact=sum(r["raw_exact"] and r["confidence"] < READ_CONF for r in rows),
        raw_highconf_wrong=sum(r["raw_highconf_wrong"] for r in rows),
        stroke_full=sum(r["stroke_full"] for r in rows),
        stroke_state=dict(Counter(r["stroke_state"] for r in rows)),
        median_stroke_cover=med([r["stroke_cover"] for r in rows]),
        iou50=sum(r["iou"] >= .5 for r in rows), iou75=sum(r["iou"] >= .75 for r in rows),
        median_iou=med([r["iou"] for r in rows]), cell_hit=sum(r["cell_hit"] for r in rows),
        median_abs_center_err_px=[med([abs(r["center_dx"]) for r in rows]), med([abs(r["center_dy"]) for r in rows])],
        median_center_err_cells=med([float(np.hypot(r["center_dx"], r["center_dy"])) / (IN_SIZE / 52) for r in rows]),
        median_size_ratio=[med([r["size_ratio_w"] for r in rows]), med([r["size_ratio_h"] for r in rows])],
        score=dict(top1_median=med([r["score"] for r in rows]), gt_cell_median=med([r["gt_cell_score"] for r in rows if r["gt_cell_score"] is not None]),
                   bg_max_median=med([r["bg_max_score"] for r in rows])),
        gate_pass=sum(r["gate_pass"] for r in rows), gate_reason=dict(Counter(r["gate_reason"] for r in rows)),
        final_exact=sum(r["outcome"] == "correct" for r in rows),
        final_wrong=sum(r["outcome"] == "wrong" for r in rows),
        final_gate_rejected=sum(r["stage"] == "detector_gate" for r in rows),
        stage=dict(Counter(r["stage"] for r in rows)))


def pairs(a, b, key):
    fa, fb = {r["i"]: key(r) for r in a}, {r["i"]: key(r) for r in b}
    ids = sorted(fa)
    return dict(both=sum(fa[i] and fb[i] for i in ids),
                gained=sum(fb[i] and not fa[i] for i in ids), lost=sum(fa[i] and not fb[i] for i in ids),
                neither=sum(not fa[i] and not fb[i] for i in ids),
                gained_ids=[i for i in ids if fb[i] and not fa[i]], lost_ids=[i for i in ids if fa[i] and not fb[i]])


def subsets(pool, rows):
    """폭 ≥110·≥130 명시 · 대비 계수·폭·가로 위치·엣지 결핍 구간별 n."""
    def wpx(r):
        g = pool.rows[r["i"]]["gt_box_letterbox"]
        return g[2] - g[0]

    def sel_pred(pred):
        s = [r for r in rows if pred(r)]
        return dict(n=len(s), stroke_full=sum(x["stroke_full"] for x in s), raw_exact=sum(x["raw_exact"] for x in s),
                    iou50=sum(x["iou"] >= .5 for x in s))

    out = dict(width_ge_110=sel_pred(lambda r: wpx(r) >= 110), width_ge_130=sel_pred(lambda r: wpx(r) >= 130))
    for field, get, bins in (("c_deg", lambda r: pool.rows[r["i"]]["c_deg"], CONTRAST_BINS),
                             ("width", wpx, WIDTH_BINS)):
        for lo, hi in zip(bins[:-1], bins[1:]):
            out[f"{field}[{lo},{hi})"] = sel_pred(lambda r, lo=lo, hi=hi, get=get: lo <= get(r) < hi)
    g_cx = lambda r: (pool.rows[r["i"]]["gt_box_letterbox"][0] + pool.rows[r["i"]]["gt_box_letterbox"][2]) / 2 / IN_SIZE
    for lo, hi, tag in ((0.0, 1 / 3, "x_left"), (1 / 3, 2 / 3, "x_mid"), (2 / 3, 1.01, "x_right")):
        out[tag] = sel_pred(lambda r, lo=lo, hi=hi: lo <= g_cx(r) < hi)
    out["edge_deficit_gt0"] = sel_pred(lambda r: (r["edge_deficit_cells"] or 0) > 0)
    out["edge_deficit_0"] = sel_pred(lambda r: (r["edge_deficit_cells"] or 0) == 0)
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
    ap.add_argument("--ctx", type=Path, required=True, help="12차 실행(SEL_W_dil4_*.pt·sel_context_ab.json)")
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
    run, ab, ctx = args.run.resolve(), args.ab.resolve(), args.ctx.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    ctxj = json.loads((ctx / "sel_context_ab.json").read_text(encoding="utf-8"))
    prev_last = prev["design"]["checkpoints"][-1]
    ckpts = cs.ckpts_for(args.steps) if args.steps else prev["design"]["checkpoints"]
    last = ckpts[-1]
    reader_ck = run / "ckpt" / f"RDR_j50_{prev_last}.pt"
    gate = dict(reader_sha_ok=prev["reader"]["j50"]["checkpoint_sha256"][str(prev_last)] == sha_file(reader_ck),
                w_ref_sha_ok=ctxj["arms"]["W_dil4"]["checkpoint_sha256"][str(prev_last)] == sha_file(ctx / "ckpt" / f"SEL_W_dil4_{prev_last}.pt"),
                pool_json_sha_ok=prev["hash_bindings"]["pool_json_sha256"] == sha_file(pool.dir / "pool.json"))
    gate["passed"] = bool(gate["reader_sha_ok"] and gate["w_ref_sha_ok"] and gate["pool_json_sha_ok"])
    print(f"gate passed={gate['passed']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 12차 W 체크포인트 해시가 기록과 다르다")

    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    sets = dict(val280=va_idx, val277_unexposed=[i for i in va_idx if pool.rows[i]["seed"] not in exposed],
                train_slice=tr_idx[:cs.READOUT_N])
    plan = cs.make_plan(tr_idx, prev["design"]["steps"])
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(torch.load(reader_ck, map_location=DEVICE)["state"])

    def wh(idx):
        w = np.array([pool.rows[i]["gt_box_letterbox"][2] - pool.rows[i]["gt_box_letterbox"][0] for i in idx])
        pct = lambda a: [round(float(x), 1) for x in np.percentile(a, [5, 25, 50, 75, 95])]
        return dict(n=len(idx), width_px=pct(w), width_ge_110=int((w >= 110).sum()), width_ge_130=int((w >= 130).sum()))
    res = dict(scope="가로 문맥 A/B — object 분기 dilation (4,4) 대 (4,8)", device=DEVICE, gate=gate,
               design=dict(seed=SEED, steps=prev["design"]["steps"], checkpoints=ckpts, batch=BATCH, lr=LR,
                           arms={n: dict(dilation=list(d), padding=list(p), nominal_rf_px=dict(h=86, w=86 if d[1] == 4 else 150))
                                 for n, d, p in ARMS},
                           edge_context=(f"실험군 가로 커널 스팬 = (k−1)·dil_x = {16}셀(128px). GT 셀이 격자 가로 경계에 가까우면 "
                                         "스팬이 패딩을 벗어나 유효 문맥이 줄어든다 — edge_deficit_cells 로 장면별 기록."),
                           fixed="동일 초기 텐서·parameter shape·size head·grid_mean BCE·고정 리더 RDR_j50_2000·기존 2K·train ID·샘플 순서·batch·optimizer·게이트 0.25/0.02·단일 입력 추론",
                           fresh_init="두 팔 모두 새 초기화 — 12차 W 2K 파일을 이어 훈련하지 않는다",
                           reader=dict(file=reader_ck.name, sha256=sha_file(reader_ck)),
                           sets={k: len(v) for k, v in sets.items()}, row_width_px={k: wh(v) for k, v in sets.items()},
                           val280_note="보호 280 은 8~12차에서 반복 사용한 개발 검증셋이다 — 최종 판정 분모 아님"),
               arms={})
    states = {}
    for name, dil, pad in ARMS:
        shas, info = train_arm(name, dil, pad, pool, plan, ckpts, out)
        states[name] = {s: torch.load(out / "ckpt" / f"SEL_{name}_{s}.pt", map_location=DEVICE)["state"] for s in ckpts}
        res["arms"][name] = dict(training=info, checkpoint_sha256={str(k): v for k, v in shas.items()})
        print(f"[{name}] init {info['init_params_sha256'][:12]} params {info['n_params']} gate loss {info['gate_loss_window_means']}", flush=True)
    res["arms"]["init_params_identical"] = len({res["arms"][n]["training"]["init_params_sha256"] for n, _d, _p in ARMS}) == 1
    res["arms"]["params_shape_identical"] = len({res["arms"][n]["training"]["n_params"] for n, _d, _p in ARMS}) == 1
    same_as_12th = all(s in states["ctrl_4_4"] and torch.equal(
        states["ctrl_4_4"][s][k],
        torch.load(ctx / "ckpt" / f"SEL_W_dil4_{s}.pt", map_location=DEVICE)["state"][k])
        for s in prev["design"]["checkpoints"] for k in states["ctrl_4_4"].get(s, states["ctrl_4_4"][last]))
    res["ctrl_identical_to_12th_W"] = bool(same_as_12th)
    if not (res["arms"]["init_params_identical"] and res["arms"]["params_shape_identical"]):
        raise SystemExit("양팔 초기 텐서 해시·파라미터 shape 이 다르다 — 단일변수가 아니다")
    if not args.steps and not same_as_12th:
        raise SystemExit("대조군(4,4)이 12차 W 2K 체크포인트와 텐서 단위로 같지 않다")

    def load_model(name, s):
        m = SelectorWide(CandidateBSelector().to(DEVICE).eval(),
                         *dict((n, (d, p)) for n, d, p in ARMS)[name]).to(DEVICE)
        m.load_state_dict(torch.load(out / "ckpt" / f"SEL_{name}_{s}.pt", map_location=DEVICE)["state"])
        return m.eval()

    last_rows = {}
    for name, _d, _p in ARMS:
        res["arms"][name]["eval"] = {}
        for s in ckpts:
            sel = load_model(name, s)
            res["arms"][name]["eval"][str(s)] = {}
            for set_name, idxs in sets.items():
                rows = eval_rows(sel, rdr, pool, idxs)
                res["arms"][name]["eval"][str(s)][set_name] = summarize(rows)
                if set_name == "val280":
                    last_rows[(name, s)] = rows
            v = res["arms"][name]["eval"][str(s)]["val280"]
            t_ = res["arms"][name]["eval"][str(s)]["train_slice"]
            print(f"[{name} {s}] val280 exact {v['raw_exact']} full {v['stroke_full']} IoU≥.5 {v['iou50']} "
                  f"err {[round(x, 1) for x in v['median_abs_center_err_px']]} hcw {v['raw_highconf_wrong']} gate {v['gate_pass']} "
                  f"final {v['final_exact']}/{v['final_wrong']} | train {t_['raw_exact']}/{t_['stroke_full']}/{t_['iou50']}", flush=True)
            json.dump(vpc.jsonable(res), open(out / "sel_wide_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    keymap = dict(stroke_full=lambda r: r["stroke_full"], raw_exact=lambda r: r["raw_exact"], iou50=lambda r: r["iou"] >= .5)
    cmp = {}
    for s in ckpts:
        cmp[str(s)] = {k: pairs(last_rows[("ctrl_4_4", s)], last_rows[("wide_4_8", s)], f) for k, f in keymap.items()}
    res["pairs_val280"] = cmp
    res["pairs_counts"] = {s: {k: {x: vv for x, vv in d.items() if not x.endswith("_ids")} for k, d in c.items()} for s, c in cmp.items()}
    res["subsets_val280_last"] = {name: subsets(pool, last_rows[(name, last)]) for name, _d, _p in ARMS}

    groups, neg_meta = dab.build_negatives()
    res["negatives"] = dict(n_groups=len(neg_meta), seeds_sha256=hashlib.sha256(json.dumps(neg_meta).encode()).hexdigest(), arms={})
    for name, _d, _p in ARMS:
        res["negatives"]["arms"][name] = dab.eval_negatives(load_model(name, last), rdr, groups)
        print(f"[neg {name}] " + " · ".join(f"{k} pass {v['gate_pass']}/{v['n']} confirmed {len(v['confirmed'])}" for k, v in
                                           res["negatives"]["arms"][name].items()), flush=True)
    json.dump(vpc.jsonable(res), open(out / "sel_wide_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    rng = random.Random(QUEUE_SEED)
    ctrl = {r["i"]: r for r in last_rows[("ctrl_4_4", last)]}
    wide = {r["i"]: r for r in last_rows[("wide_4_8", last)]}
    picks = []
    for kind, cand in (("wide:recovered", [i for i in wide if wide[i]["stroke_full"] and not ctrl[i]["stroke_full"]]),
                       ("wide:newly_failed", [i for i in wide if not wide[i]["stroke_full"] and ctrl[i]["stroke_full"]]),
                       ("wide:still_cut_wide_row", [i for i in wide if not wide[i]["stroke_full"] and ctrl[i]["stroke_state"] == "partial"
                                                    and (pool.rows[i]["gt_box_letterbox"][2] - pool.rows[i]["gt_box_letterbox"][0]) >= 110])):
        picks += [(kind, i) for i in rng.sample(sorted(cand), min(QUEUE_PER_KIND, len(cand)))]
    items, seen = [], set()
    for kind, i in picks:
        if i in seen:
            continue
        seen.add(i)
        r = pool.rows[i]
        tiles = [cv2.cvtColor(pool.frames_u8[i], cv2.COLOR_GRAY2BGR), panel(to_u8(pool.crops[i])),
                 panel(to_u8(ctrl[i]["crop"])) if ctrl[i]["crop"] is not None else np.zeros((IN_SIZE, 624, 3), np.uint8),
                 panel(to_u8(wide[i]["crop"])) if wide[i]["crop"] is not None else np.zeros((IN_SIZE, 624, 3), np.uint8)]
        items.append(dict(kind=kind, img=np.hstack(tiles), sealed=dict(
            kind=kind, scene=i, seed=r["seed"], value=r["value"],
            gt_width_px=r["gt_box_letterbox"][2] - r["gt_box_letterbox"][0], edge_deficit_cells=wide[i]["edge_deficit_cells"],
            ctrl=dict(text=ctrl[i]["text"], stroke_state=ctrl[i]["stroke_state"], center_dx=ctrl[i]["center_dx"]),
            wide=dict(text=wide[i]["text"], stroke_state=wide[i]["stroke_state"], center_dx=wide[i]["center_dx"]))))
    order = list(range(len(items)))
    random.Random(QUEUE_SEED + 1).shuffle(order)
    q = out / "queue"
    q.mkdir()
    public, sealed = [], []
    for n, j in enumerate(order, 1):
        anon = f"w{n:03d}"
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
                                diagnose_selector_context_ab_sha256=sha_file(HERE / "diagnose_selector_context_ab.py"),
                                diagnose_selector_loss_ab_sha256=sha_file(HERE / "diagnose_selector_loss_ab.py"),
                                candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                                compare_ab_real_path_sha256=sha_file(HERE / "compare_ab_real_path.py"),
                                synth_panel_sha256=sha_file(HERE / "synth_panel.py"),
                                sel_context_ab_json_sha256=sha_file(ctx / "sel_context_ab.json"))
    res["not_claimed"] = ["채택(앱 후보 보류)", "폭 ≥110 개선의 원인 확정", "게이트 보정·5K/10K(섞지 않음)", "실촬 성적"]
    json.dump(vpc.jsonable(res), open(out / "sel_wide_ab.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), queue=res["queue"], sha256=sha_file(out / "sel_wide_ab.json")),
                     ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
