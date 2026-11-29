"""72차 학습 — 넓은 LCD 입력(256×160) 리더 + 보조 획 헤드, A(보조 가중치 0) 대 B(0.10) (AC#2, 2026-11-28).
카드 "넓은 LCD 입력에서 혈당 숫자 획을 구별하도록 학습한다".

모델: CandidateBReader 의 2D 인코더(enc 4블록)·proj·seq 를 그대로(가중치 이름·초기화 순서 동일 — 같은 시드로 만든
CandidateBReader 초기 텐서와 비트 동치) 쓰고, 세로 평균 풀링 전 특징(256×20×32)에 1×1 보조 획 헤드(aux, 256→1)를
두 팔 모두 동일하게 단다. 입력은 256×160(가로×세로) 회색. CTC 입력 시퀀스는 세로 평규 풀링 뒤 seq — 보조 헤드와 무관.
보조 손실: 이미지별로 획 위치 BCE 평균과 배경 위치 BCE 평균을 내고 1:1 로 평균(배치 평균). 타깃은 입력 집합의
헤드 해상도(20×32) 획 셀(8×8 max). total = CTC + w×보조 (A: w=0 — 보조 항을 더하지 않음, B: w=0.10).
타깃 마스크는 모델 입력에 들어가지 않고 예측 마스크로 crop·CTC 입력을 자르지 않는다.

두 팔 공통: 71차 A 와 같은 train plan(cs.make_plan(tr, 20000))·seed·초기화·배치 8·뒤 4슬롯 지터(같은 지터 오차 풀·같은
RNG 시드)·Adam lr 상수·CTC target. 지터 크롭은 지터된 밴드 상자를 같은 규칙으로 넓혀 자르고 획 픽셀이 하나라도
크롭 밖이면 다시 뽑는다(cs.jitter_crop 과 같은 규칙). 코드 CTC blank·임계 변경·추가 전처리·다른 학습 축은 없다.

스모크(학습 전): ① WideReader 의 enc·proj·seq 초기 텐서 = CandidateBReader 초기 텐서 ② 보조 손실 — 획 있는 타깃·
빈 타깃(획항 0·NaN 아님)·가득한 타깃 ③ 가중치 0 이면 기울기가 CTC 만과 비트 동치, 0.10 이면 인코더 기울기가 다르고
헤드 기울기가 0 아님 ④ 헤드 타깃 = 입력 마스크의 8×8 max ⑤ VRAM(배치 8 1 update) ⑥ 200 update 건조 실행(두 팔,
입력·타깃 해시가 같은지까지). 그 뒤 두 팔 20K, 5K/10K/20K 저장.

사용(assets_dev/train, melotts): python -B -u train_wide_glyph_72.py [--smoke] [--out <폴더>]
출력 _diag/wide_lcd_glyph72_20261128/ — prereg72.json(학습 전 봉인)·train72.json·train_{arm}.json·ckpt/RDR_{arm}_{step}.pt
"""
import argparse
import hashlib
import json
import math
import platform
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import certify_glyph_masks as cgm
import compare_ab_real_path as car
import compare_scale_2k as cs
import verify_path_contract_32 as vpc
import wide_lcd_pool_72 as wp
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, set_deterministic

HERE = Path(__file__).resolve().parent
D72 = wp.OUT_DIR
POOL_DIR = wp.POOL_DIR
A, B = "A", "B"
AUX_W = {A: 0.0, B: 0.10}
STEPS = 20000
CKPTS = [5000, 10000, 20000]
T0 = time.perf_counter()
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


class WideReader(nn.Module):
    """CandidateBReader 의 enc·proj·seq + 세로 평균 풀링 전 1×1 보조 획 헤드(aux). 생성 순서가 같아 같은 시드에서
    enc·proj·seq 초기 텐서가 CandidateBReader 와 비트 동치다(aux 는 그 뒤에 만들어진다)."""

    def __init__(self, chars=11):
        super().__init__()

        def block(cin, cout, pool=True):
            layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)
        self.enc = nn.Sequential(block(1, 24), block(24, 40), block(40, 64), block(64, 96, pool=False))
        self.proj = nn.Conv2d(96, 256, 1)
        self.seq = nn.Conv2d(256, chars, 1)
        self.aux = nn.Conv2d(256, 1, 1)

    def features(self, x):                                  # (B,1,160,256) → (B,256,20,32)
        return self.proj(self.enc(x))

    def forward(self, x):                                   # 배포 경로 — 보조 헤드 무관
        f = self.features(x).mean(dim=2, keepdim=True)
        return self.seq(f).squeeze(2)                       # (B,C,W)

    def forward_aux(self, x):
        f = self.features(x)
        return self.seq(f.mean(dim=2, keepdim=True)).squeeze(2), self.aux(f).squeeze(1)


def aux_loss(logits, target):
    """이미지별 (획 위치 BCE 평균 + 배경 위치 BCE 평균)/2 를 배치 평균. 획 셀이 없는 이미지는 획 항을 0 으로 둔다(빈 마스크 경계)."""
    bce = F.binary_cross_entropy_with_logits(logits.unsqueeze(1), target.to(logits.dtype).unsqueeze(1), reduction="none").squeeze(1)   # (B,H',W')
    per = []
    for k in range(logits.shape[0]):
        t = target[k] > 0
        pos = bce[k][t].mean() if bool(t.any()) else logits[k].sum() * 0.0
        neg = bce[k][~t].mean() if bool((~t).any()) else logits[k].sum() * 0.0
        per.append(0.5 * (pos + neg))
    return torch.stack(per).mean()


def make_reader(dev):
    """22차 리더 초기화와 같은 RNG 소비 순서 — 시드 → 선택자 생성(소비) → 리더 생성. 반환: 리더, 읽기 부분 초기 텐서 sha."""
    torch.manual_seed(cs.SEED)
    _sel = CandidateBSelector()
    rdr = WideReader().to(dev)
    return rdr, state_sha(rdr)


def state_sha(m, keys=("enc", "proj", "seq")):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        if k.startswith(keys):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def clone_state(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def grads_of(m):
    return {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


def raster_mask(shape, xs, ys):
    m = np.zeros(shape, np.uint8)
    m[ys, xs] = 1
    return m


def jitter_wide(rng, pool_e, i, gray, xs, ys, gt_box, gt_sha):
    """cs.jitter_crop 과 같은 규칙 — 고정 선택자의 학습 장면 오차 하나를 GT 상자에 더해 넓은 상자로 자른다.
    획 픽셀 하나라도 넓은 크롭 밖이면(라벨 잘림) 버리고 다시 뽑는다. 반환: crop, head, info."""
    g = gt_box
    gw, gh = g[2] - g[0], g[3] - g[1]
    rejected = Counter()
    mask = None
    for _ in range(cs.RESAMPLE_MAX):
        e = pool_e[rng.randrange(len(pool_e))]
        box = [g[0] + e[0] * gw, g[1] + e[1] * gh, g[2] + e[2] * gw, g[3] + e[3] * gh]
        rng_w = wp.wide_range(gray.shape, box)
        if rng_w is None:
            rejected["empty_range"] += 1
            continue
        if cgm.strokes_edge_cut(xs, ys, rng_w[:4]):
            rejected["label_cut"] += 1
            continue
        if mask is None:
            mask = raster_mask(gray.shape, xs, ys)
        crop = wp.wide_crop(gray, rng_w)
        head = wp.head_target(wp.mask_input(mask, rng_w))
        return crop, head, dict(rejected=dict(rejected), identical=sha_bytes(np.ascontiguousarray(crop, np.float32).tobytes()) == gt_sha)
    return None, None, dict(rejected=dict(rejected), fallback=True)


def window_means(v, w=1000):
    return [round(float(np.mean(v[s:s + w])), 4) for s in range(0, len(v), w)]
def setup(dev):
    """풀·계획·지터 오차 풀 — 22차/71차 A 와 같은 것. 관문: 입력 집합 관문 통과·plan sha(= 71차 봉인)·오차 풀 기록 대조."""
    wpool = J(D72 / "pool" / "wide_pool.json")
    z = np.load(D72 / "pool" / "wide_inputs.npz")
    crops, heads, idx = np.ascontiguousarray(z["crops"]).astype(np.float32), z["heads"], z["idx"]
    zi = np.load(POOL_DIR / "pool_inputs.npz")
    stroke_xs, stroke_ys, stroke_off = zi["stroke_xs"], zi["stroke_ys"], zi["stroke_offsets"]
    pool = cs.Pool(POOL_DIR)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    plan = cs.make_plan(tr_idx, STEPS)
    sha20 = hashlib.sha256(json.dumps(plan).encode()).hexdigest()
    pre71 = J(HERE / "_diag" / "reader_budget_curve71_20261128" / "prereg71.json")
    sel2k = CandidateBSelector().to(dev).eval()
    sel2k.load_state_dict(torch.load(HERE / "_diag" / "scale_2k_20261123" / "ckpt" / "SEL_2000.pt", map_location=dev)["state"])
    pool_rows = cs.selector_rows(sel2k, pool, tr_idx)
    pool_e = [r["e"] for r in pool_rows]
    prev = J(HERE / "_diag" / "scale_2k_20261123" / "scale_2k.json")["selector"]["error_pool"]
    e = np.abs(np.array(pool_e))
    wrows = {r["i"]: r for r in wpool["rows"]}
    gate = dict(
        input_set_gate_ok=bool(wpool["gate"]["passed"] is True and wpool["smoke"] is False),
        all_labels_valid=bool(all(r["label_valid"] and r["last_digit_ok"] for r in wpool["rows"])),
        pool_rows_ok=bool(len(wrows) == len(pool.rows) and all(wrows[r["i"]]["seed"] == r["seed"] and wrows[r["i"]]["value"] == r["value"]
                                                               and wrows[r["i"]]["split"] == r["split"] for r in pool.rows)),
        plan_sha_eq_71=bool(sha20 == pre71["plan"]["sha20k"]),
        train_scenes_only=bool(all(wrows[i]["split"] == "train" for idx_ in plan for i in idx_)),
        error_pool_ok=bool(len(pool_e) == prev["n"] and sum(r["iou"] >= .5 for r in pool_rows) == prev["iou50"]
                           and abs(float(np.median([r["iou"] for r in pool_rows])) - prev["median_iou"]) < 1e-12
                           and all(abs(a - b) < 1e-12 for a, b in zip(np.median(e, axis=0), prev["edge_abs_median"]))),
        no_protected_in_train=bool(not any(wrows[i]["split"] == "val" for idx_ in plan for i in idx_)),
    )
    gate["passed"] = bool(all(v is True for v in gate.values()))
    return dict(pool=pool, tr_idx=tr_idx, va_idx=va_idx, plan=plan, plan_sha=sha20, pool_e=pool_e, crops=crops, heads=heads,
                pos={int(i): k for k, i in enumerate(idx)}, wrows=wrows, wpool=wpool,
                stroke_xs=stroke_xs, stroke_ys=stroke_ys, stroke_off=stroke_off, gate=gate)


def aux_reference(logits_np, target_np):
    """보조 손실의 독립 참조값(numpy) — 이미지별 0.5×(획 셀 BCE 평균 + 배경 셀 BCE 평균) 의 배치 평균. BCE = softplus(l) − t·l."""
    per = []
    for l, t in zip(logits_np, target_np):
        bce = np.logaddexp(0.0, l) - t * l
        pos = bce[t].mean() if t.any() else 0.0
        neg = bce[~t].mean() if (~t).any() else 0.0
        per.append(0.5 * (pos + neg))
    return float(np.mean(per))


def fixtures(dev, S):
    """학습 전 스모크 — 초기 텐서 동치·보조 손실(획·빈·가득 타깃과 독립 참조값)·가중치 0 기울기·헤드 타깃·VRAM."""
    x = torch.from_numpy(np.stack([S["crops"][S["pos"][i]] for i in S["plan"][0]])).to(dev).unsqueeze(1)
    t = torch.from_numpy(np.stack([S["heads"][S["pos"][i]] for i in S["plan"][0]])).to(dev).float()
    values = S["pool"].values(S["plan"][0])
    torch.manual_seed(cs.SEED)
    _s = CandidateBSelector()
    ref = CandidateBReader().to(dev)                     # 같은 시드·같은 생성 순서 — 같은 기기에서 견준다
    rdr, init_sha = make_reader(dev)
    rdr.eval()
    with torch.no_grad():
        lg = rdr.aux(rdr.features(x)).squeeze(1)
    fx = dict(init_sha=init_sha, n_params=sum(p.numel() for p in rdr.parameters()),
              init_equal_CandidateBReader=bool(all(torch.equal(rdr.state_dict()[k], v) for k, v in ref.state_dict().items())),
              feature_hw=[int(v) for v in rdr.features(x).shape[2:]])
    l_pos, l_empty, l_full = float(aux_loss(lg, t)), float(aux_loss(lg, torch.zeros_like(t))), float(aux_loss(lg, torch.ones_like(t)))
    lg_np, t_np = lg.cpu().numpy(), (t > 0).cpu().numpy()
    r_pos, r_empty, r_full = aux_reference(lg_np, t_np), aux_reference(lg_np, np.zeros_like(t_np)), aux_reference(lg_np, np.ones_like(t_np))
    fx.update(aux_positive=dict(loss=l_pos, reference=r_pos, stroke_cells=int(t_np.sum())),
              aux_empty=dict(loss=l_empty, reference=r_empty), aux_full=dict(loss=l_full, reference=r_full),
              aux_abs_diff_max=round(max(abs(l_pos - r_pos), abs(l_empty - r_empty), abs(l_full - r_full)), 8),
              aux_matches_reference=bool(max(abs(l_pos - r_pos), abs(l_empty - r_empty), abs(l_full - r_full)) < 1e-4),
              aux_all_finite=bool(all(math.isfinite(v) for v in (l_pos, l_empty, l_full))))
    # 기울기 — 한 번의 순전파에서 autograd.grad. 가중치 0 은 '보조 항×0 의 기울기가 전부 0' 으로 가른다
    # (CTC 역전파는 CUDA 에 비결정적이라 두 번 돌린 기울기의 비트 동치를 조건으로 쓰지 않고 함께 적는다).
    m, _ = make_reader(dev)
    m.train()
    seq, lgx = m.forward_aux(x)
    ctc, al = vpc.ctc_batch(seq, values), aux_loss(lgx, t)
    named = [n for n, p in m.named_parameters() if p.requires_grad]
    params = [p for p in m.parameters() if p.requires_grad]
    idx = dict(zip(named, range(len(named))))
    g0 = torch.autograd.grad(0.0 * al, params, retain_graph=True, allow_unused=True)
    g_al = torch.autograd.grad(AUX_W[B] * al, params, retain_graph=True, allow_unused=True)
    g_ctc = torch.autograd.grad(ctc, params, retain_graph=True, allow_unused=True)
    g_sum0 = torch.autograd.grad(ctc + 0.0 * al, params, retain_graph=True, allow_unused=True)
    g_w = torch.autograd.grad(ctc + AUX_W[B] * al, params, allow_unused=True)
    enc = [idx[n] for n in named if n.startswith(("enc", "proj", "seq"))]
    aux_i = [idx[n] for n in named if n.startswith("aux")]
    # CTC 만으로는 보조 헤드의 기울기가 None 이다(헤드를 쓰지 않음) — 둘 다 있는 매개변수만 견주고,
    # 'CTC + 0×보조' 의 헤드 기울기는 0 텐서여야 한다.
    both = lambda g1, g2: [(a, b) for a, b in zip(g1, g2) if a is not None and b is not None]
    d_sum0 = max(float((a - b).abs().max()) for a, b in both(g_sum0, g_ctc))
    d_enc = max(float((g_w[k] - g_ctc[k]).abs().max()) for k in enc)
    fx.update(sum0_aux_head_grad_all_zero=bool(all(g_sum0[k] is None or bool((g_sum0[k] == 0).all()) for k in aux_i)),
              sum0_none_only_where_ctc_none=bool(all((a is None) <= (b is None) for a, b in zip(g_sum0, g_ctc))),
              zero_weight_aux_grad_all_zero=bool(all(g is None or bool((g == 0).all()) for g in g0)),
              sum0_grad_bit_equal_ctc=bool(d_sum0 == 0.0), sum0_grad_max_abs_diff_vs_ctc=d_sum0,
              weighted_encoder_grad_max_diff_vs_ctc=d_enc, weighted_encoder_grads_differ=bool(d_enc > 0),
              aux_only_encoder_grad_max=round(max(float(g_al[k].abs().max()) for k in enc if g_al[k] is not None), 10),   # seq 머리는 보조 손실이 쓰지 않는다(None)
              weighted_aux_head_grad_nonzero=bool(all(g_w[k] is not None and float(g_w[k].abs().max()) > 0 for k in aux_i)),
              weighted_grads_finite=bool(all(g is not None and bool(torch.isfinite(g).all()) for g in g_w)),
              head_target_equals_maxpool=bool(all(np.array_equal(wp.head_target(S["masks"][k]), S["heads"][k]) for k in range(min(64, len(S["heads"]))))),
              head_positive_per_scene_min=int(min(int((h > 0).sum()) for h in S["heads"])),
              input_shape=list(x.shape), target_shape=list(t.shape))
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    m, _ = make_reader(dev)
    m.train()
    seq, lgx = m.forward_aux(x)
    loss = vpc.ctc_batch(seq, values) + AUX_W[B] * aux_loss(lgx, t)
    m.zero_grad()
    loss.backward()
    fx["vram_peak_alloc_bytes_one_update"] = int(torch.cuda.max_memory_allocated()) if dev == "cuda" else None
    fx["one_update_finite"] = bool(torch.isfinite(loss).item())
    ok = bool(fx["init_equal_CandidateBReader"] and fx["feature_hw"] == list(wp.HEAD) and fx["aux_matches_reference"] and fx["aux_all_finite"]
              and fx["zero_weight_aux_grad_all_zero"] and fx["sum0_aux_head_grad_all_zero"] and fx["sum0_none_only_where_ctc_none"]
              and fx["weighted_encoder_grads_differ"] and fx["weighted_aux_head_grad_nonzero"]
              and fx["weighted_grads_finite"] and fx["head_target_equals_maxpool"] and fx["head_positive_per_scene_min"] >= 1 and fx["one_update_finite"])
    return fx, ok


def run_arm(arm, dev, S, ck_dir, steps, ckpts):
    """한 팔 학습 — 매 step 배치 입력과 CTC target 을 해시에 누적한다(두 팔이 같은지 뒤에 대조)."""
    rdr, init_sha = make_reader(dev)
    opt = torch.optim.Adam(rdr.parameters(), lr=cs.LR)
    rng = random.Random(cs.JITTER_SEED + cs.JIT_SLOTS)
    pool, pool_e = S["pool"], S["pool_e"]
    crops, heads, pos, wrows = S["crops"], S["heads"], S["pos"], S["wrows"]
    sx, sy, so = S["stroke_xs"], S["stroke_ys"], S["stroke_off"]
    h_in, h_tg = hashlib.sha256(), hashlib.sha256()
    losses, auxs, shas, stats, rec = [], [], {}, Counter(), []
    updates, t_start = 0, time.perf_counter()
    for step, idx in enumerate(S["plan"][:steps], 1):
        batch, tgt = [], []
        for slot, i in enumerate(idx):
            if slot >= cs.BATCH - cs.JIT_SLOTS:
                a, b = so[i], so[i + 1]
                crop, head, info = jitter_wide(rng, pool_e, i, pool.gray(i), sx[a:b], sy[a:b], pool.rows[i]["gt_box_orig"], wrows[i]["crop_sha256"])
                if crop is None:
                    crop, head = crops[pos[i]], heads[pos[i]]
                    stats["fallback_gt"] += 1
                else:
                    stats["jitter_kept"] += 1
                    stats["jitter_identical_to_gt"] += int(bool(info.get("identical")))
                for k, v in info["rejected"].items():
                    stats["rejected_" + k] += v
            else:
                crop, head = crops[pos[i]], heads[pos[i]]
                stats["gt"] += 1
            batch.append(crop)
            tgt.append(head)
        xb = np.stack(batch)
        h_in.update(xb.tobytes())
        h_tg.update(("|".join(pool.values(idx))).encode())
        x = torch.from_numpy(xb).to(dev).unsqueeze(1)
        t = torch.from_numpy(np.stack(tgt)).to(dev)
        rdr.train()
        seq, lg = rdr.forward_aux(x)
        ctc = vpc.ctc_batch(seq, pool.values(idx))
        if AUX_W[arm] > 0:
            al = aux_loss(lg, t)
            loss = ctc + AUX_W[arm] * al
            auxs.append(float(al))
        else:
            loss = ctc
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        losses.append(float(ctc))
        if step in ckpts:
            rdr.eval()
            path = ck_dir / f"RDR_{arm}_{step}.pt"
            torch.save(dict(state=clone_state(rdr), step=step, updates=updates, arm=arm, aux_w=AUX_W[arm], input_hw=[wp.H_IN, wp.W_IN], seed=cs.SEED), path)
            rdr.train()
            shas[step] = dict(sha256=sha_file(path), seconds_since_start=round(time.perf_counter() - t_start, 1),
                              ctc_loss_window_mean_1000=round(float(np.mean(losses[-1000:])), 6),
                              aux_loss_window_mean_1000=(round(float(np.mean(auxs[-1000:])), 6) if auxs else None))
    return dict(arm=arm, aux_weight=AUX_W[arm], updates=updates, init_sha256=init_sha, seconds=round(time.perf_counter() - t_start, 1),
                input_sha256=h_in.hexdigest(), target_sha256=h_tg.hexdigest(), checkpoints={str(k): v for k, v in shas.items()},
                ctc_loss_window_means_1000=window_means(losses), aux_loss_window_means_1000=(window_means(auxs) if auxs else None),
                exposures=dict(stats), exposures_total=sum(stats[k] for k in ("gt", "jitter_kept", "fallback_gt")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true", help="스모크·200 update 건조 실행(두 팔) — 정본 아님")
    ap.add_argument("--out", type=Path, default=D72)
    args = ap.parse_args()
    out = args.out.resolve()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cs.DEVICE = vpc.DEVICE = car.DEVICE = dev
    set_deterministic()
    sub = out / ("smoke" if args.smoke else "")
    if (sub / ("smoke72.json" if args.smoke else "train72.json")).exists():
        raise SystemExit("이미 있다 — 덮어쓰지 않는다 (새 --out 폴더를 줄 것)")
    S = setup(dev)
    print("setup gate", json.dumps(S["gate"]), flush=True)
    if args.smoke:
        sub.mkdir(parents=True, exist_ok=True)
        write_json(sub / "gate.json", S["gate"])
        if not S["gate"]["passed"]:
            raise SystemExit("설정 관문 미통과 — 스모크도 멈춘다 (smoke/gate.json)")
    elif not S["gate"]["passed"]:
        write_json(out / "gate_failed.json", S["gate"])
        raise SystemExit("설정 관문 미통과 — 학습을 시작하지 않는다 (gate_failed.json)")
    S["masks"] = np.load(D72 / "pool" / "wide_inputs.npz")["masks"]
    fx, ok = fixtures(dev, S)
    S.pop("masks")
    write_json(sub / "fixtures.json", fx)
    print("fixtures", json.dumps(dict(ok=ok, **{k: v for k, v in fx.items() if isinstance(v, bool)})), flush=True)
    if not ok:
        raise SystemExit("스모크 미통과 — 학습하지 않는다 (fixtures.json)")
    if args.smoke:
        (sub / "ckpt").mkdir()
        dry = {arm: run_arm(arm, dev, S, sub / "ckpt", 200, [100, 200]) for arm in (A, B)}
        same = bool(dry[A]["input_sha256"] == dry[B]["input_sha256"] and dry[A]["target_sha256"] == dry[B]["target_sha256"] and dry[A]["init_sha256"] == dry[B]["init_sha256"])
        write_json(sub / "smoke72.json", dict(fixtures_passed=ok, dry=dry, arms_identical_inputs=same, passed=bool(ok and same), hash_bindings=dict(script_sha256=sha_file(Path(__file__))), seconds=round(time.perf_counter() - T0, 1)))
        print("dry 200 updates — 두 팔 입력·타깃·초기화 해시 같음", same, "| A", dry[A]["ctc_loss_window_means_1000"], "| B", dry[B]["ctc_loss_window_means_1000"], dry[B]["aux_loss_window_means_1000"], flush=True)
        raise SystemExit(0 if ok and same else 3)
    # 학습 전 봉인
    wpj = S["wpool"]
    prereg = dict(
        scope="72차 학습 전 봉인 — 넓은 LCD 입력 256×160 리더 + 보조 획 헤드 A(0)/B(0.10), 각 20,000 update",
        constants=dict(steps=STEPS, ckpts=CKPTS, batch=cs.BATCH, jit_slots=cs.JIT_SLOTS, lr=cs.LR, seed=cs.SEED, plan_seed=cs.PLAN_SEED, jitter_seed=cs.JITTER_SEED,
                       input_hw=[wp.H_IN, wp.W_IN], head_hw=list(wp.HEAD), aux_weight=AUX_W, chars=11, optimizer="Adam(lr 상수) — 20K 까지 연속(같은 인스턴스)",
                       aux_loss="이미지별 (획 위치 BCE 평균 + 배경 위치 BCE 평균)/2, 배치 평균, ×가중치 — A 는 더하지 않음"),
        plan=dict(sha20k=S["plan_sha"], n_train=len(S["tr_idx"]), n_val=len(S["va_idx"]), same_as_71=S["gate"]["plan_sha_eq_71"]),
        input_set=dict(wide_pool_json=sha_file(D72 / "pool" / "wide_pool.json"), wide_inputs_npz=sha_file(D72 / "pool" / "wide_inputs.npz"),
                       rule=wpj["rule"], exposures_20k=wpj["summary"]["plan_20k_exposures"], rot_strata=wpj["summary"]["rot_strata"], elements=wpj["summary"]["elements"]),
        gate=S["gate"], fixtures=fx, hash_bindings=dict(script_sha256=sha_file(Path(__file__)), wide_lcd_pool_72=sha_file(HERE / "wide_lcd_pool_72.py"),
                                                        compare_scale_2k=sha_file(HERE / "compare_scale_2k.py"), candidate_paths_smoke=sha_file(HERE / "candidate_paths_smoke.py"),
                                                        verify_path_contract_32=sha_file(HERE / "verify_path_contract_32.py"), certify_glyph_masks=sha_file(HERE / "certify_glyph_masks.py"),
                                                        sel_2000=sha_file(HERE / "_diag" / "scale_2k_20261123" / "ckpt" / "SEL_2000.pt")),
        environment=dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None), python=platform.python_version(), torch=torch.__version__),
        created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(out / "prereg72.json", prereg)
    print("prereg", out / "prereg72.json", sha_file(out / "prereg72.json")[:16], flush=True)
    (out / "ckpt").mkdir(exist_ok=True)
    arms = {}
    for arm in (A, B):
        arms[arm] = run_arm(arm, dev, S, out / "ckpt", STEPS, CKPTS)
        write_json(out / f"train_{arm}.json", arms[arm])
        print(f"arm {arm}: {arms[arm]['updates']} updates {arms[arm]['seconds']}s | ctc {arms[arm]['ctc_loss_window_means_1000'][0]} → {arms[arm]['ctc_loss_window_means_1000'][-1]}"
              + (f" | aux {arms[arm]['aux_loss_window_means_1000'][0]} → {arms[arm]['aux_loss_window_means_1000'][-1]}" if arms[arm]["aux_loss_window_means_1000"] else ""), flush=True)
    same = dict(init=arms[A]["init_sha256"] == arms[B]["init_sha256"], inputs=arms[A]["input_sha256"] == arms[B]["input_sha256"],
                targets=arms[A]["target_sha256"] == arms[B]["target_sha256"], updates=arms[A]["updates"] == arms[B]["updates"] == STEPS,
                exposures=arms[A]["exposures"] == arms[B]["exposures"])
    gate = dict(setup=S["gate"]["passed"] is True, fixtures_ok=ok is True, arms_same=same, ckpts_saved=all(str(c) in arms[a_]["checkpoints"] and (out / "ckpt" / f"RDR_{a_}_{c}.pt").is_file() for a_ in (A, B) for c in CKPTS))
    gate["passed"] = bool(gate["setup"] and gate["fixtures_ok"] and all(same.values()) and gate["ckpts_saved"])
    res = dict(scope="72차 학습 — 넓은 LCD 입력 리더 + 보조 획 헤드, A(보조 가중치 0)·B(0.10) 각 20,000 update", device=dev, smoke=False, gate=gate, arms=arms,
               prereg_sha256=sha_file(out / "prereg72.json"), fixtures=fx, seconds=round(time.perf_counter() - T0, 1),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), wide_pool_json=sha_file(D72 / "pool" / "wide_pool.json"), wide_inputs_npz=sha_file(D72 / "pool" / "wide_inputs.npz")),
               created=time.strftime("%Y-%m-%d %H:%M:%S"))
    write_json(out / "train72.json", res)
    print("gate", json.dumps(gate), "| seconds", res["seconds"], flush=True)
    raise SystemExit(0 if gate["passed"] else 3)


if __name__ == "__main__":
    main()
