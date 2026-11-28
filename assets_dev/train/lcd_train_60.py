"""60차 — LCD 분기 추가 후보 B 학습 (2026-11-27).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-27 00:43 RESUMED(원문):
"A=25차 REF(7310365c…)×고정 r5k. B는 25차 초기화·배치·장면·순서·부정 사례·보호 split·4,000 update를 재사용하고 기존 416 인코더와 혈당
obj/size 분기를 유지한다. 인코더 뒤에 2×2 평균 풀링(stride 2), Conv 3×3 dilation 2/padding 2 + ReLU, obj 1채널/size 2채널로 LCD 분기를
하나 추가한다(별도 모델이나 새 학습 스텝 없음). LCD 분기는 25차와 동일한 중심+크기 손실 함수로 분기별 normalize하고 기존 혈당 손실에
1.0을 곱해 더한다. 양성 LCD 목표는 같은 합성 장면의 최종 좌표 glass_quad AABB를 원본→416(letterbox 포함)으로 변환한다. 화면이 있는
off/code 음성에 검증된 같은 장면 glass_quad가 있으면 LCD에는 양성·혈당에는 음성. LCD 없는 음성 두 분기 모두 음성. 라벨이 없거나 다른
워프인 장면은 LCD 손실만 마스크하고 기존 혈당 샘플·순서는 보존한다. 픽셀 불일치 장면에 복원 좌표를 주입하지 않는다. B의 화면 분기
검증 가능한 양성 커버리지가 90% 미만이면 실행 전에 차단과 누락 원인만 보고. 25차 대비 A 초기화/샘플 계획/기존 학습 픽셀을 해시로
확인하고 증빙 불가 시 추측하지 않는다."
Codex 2026-11-27 01:01 note: "기존 A/B 학습 노출을 정확히 유지한다. off/code/no_meter 규약은 보호 음성 평가에만 적용한다. 학습에 음성을 새로
넣으면 구조 효과와 데이터 효과가 섞인다."

소스 사실(2026-11-27 00:55 대조): 25차 학습(train_rank_ab.py train_arm "B")은 풀 train 양성 1,585장만(d3.make_plan_seeded, 8장×4,000 update),
음성 288은 평가 전용이다. 그래서 학습 배치는 25차와 같고(양성만), LCD 라벨은 lcd_labels_60.py 의 검증된 같은 장면 glass_quad AABB 를 쓴다.

관문(전부 단언):
- 라벨: lcd_labels.json 의 관문 통과·정본(연기 아님)·train 전 장면 검증(커버리지 ≥ 90%).
- 초기화: 혈당 분기(enc·obj·size·ctx) 텐서 해시가 25차 B 의 init_params_sha256 과 같아야 한다(모듈을 같은 순서로 만들고 LCD 분기는
  그 뒤에 초기화한다 — RNG 소비 순서가 25차와 같다).
- 샘플 계획: d3.make_plan_seeded(tr_idx, 4000, SEED) == cs.make_plan(tr_idx, 4000). 학습 픽셀: 풀 파일 3종 해시가 9차 기록과 같아야 한다.
- 동치 대조(행동 증명): 같은 코드로 LCD 손실을 끈 채(제어 A0) 250 update 를 돌린 혈당 분기 텐서가 25차 B 의 SEL_rank_B_250.pt 와
  텐서 단위로 같아야 한다. 다르면 B 를 학습하지 않고 멈춘다(추측하지 않는다). 제어 A1(LCD 손실을 0 가중치로 계산만)도 함께 기록한다.

사용(assets_dev/train, melotts python -B -u):
  lcd_train_60.py --labels _diag/lcd60_20261127/labels/lcd_labels.json --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123
      --pool _diag/scale_pool_20261123 --out _diag/lcd60_20261127/train [--smoke]
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_selector_context_ab as dctx
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import train_rank_ab as tra
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, IN_SIZE, make_target, set_deterministic
from lcd_rule_60 import G_LCD

HERE = Path(__file__).resolve().parent
SEED, CKPTS, DECIDED, W_AUX = tra.SEED, tra.CKPTS, tra.DECIDED, tra.W_AUX
W_LCD = 1.0                                             # 지시값 — 고정
CONTROL_STEPS = 250                                     # 동치 대조 길이(25차 B 체크포인트 250 이 있는 가장 짧은 지점)
DEVICE = cs.DEVICE
N_GLUCOSE = len(dw.SelectorWide(CandidateBSelector(), (4, 4), (4, 4)).state_dict())   # 25차 SelectorWide state 항목 수


class SelectorLCD(nn.Module):
    """25차 SelectorWide(enc·obj·size·ctx) 그대로 + 인코더 뒤 LCD 분기.
    LCD 분기: 2×2 평균 풀링(stride 2) → Conv 3×3 dilation 2/padding 2 → ReLU → obj 1채널·size 2채널 (52×52 → 26×26)."""

    def __init__(self, base):
        super().__init__()
        self.enc, self.obj, self.size = base.enc, base.obj, base.size
        self.ctx = nn.Conv2d(64, 64, 3, padding=(4, 4), dilation=(4, 4), bias=False)     # 25차 와 같은 순서·같은 생성자
        self.lcd_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.lcd_ctx = nn.Conv2d(64, 64, 3, padding=2, dilation=2)
        self.lcd_obj = nn.Conv2d(64, 1, 1)
        self.lcd_size = nn.Conv2d(64, 2, 1)

    def forward(self, x):
        f = self.enc(x)
        g = F.relu(self.lcd_ctx(self.lcd_pool(f)))
        return self.obj(F.relu(self.ctx(f))), self.size(f), self.lcd_obj(g), self.lcd_size(g)


def glucose_sha(sel):
    """혈당 분기(enc·obj·size·ctx) 텐서만 25차 SelectorWide state_dict 순서로 해시 — dctx.params_sha 와 같은 식."""
    h, n = hashlib.sha256(), 0
    for k, v in sel.state_dict().items():
        if k.startswith("lcd_"):
            continue
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
        n += 1
    assert n == N_GLUCOSE, (n, N_GLUCOSE)
    return h.hexdigest()


def same_glucose(state_new, state_ref):
    """혈당 분기 텐서가 참조(25차 SelectorWide state)와 텐서 단위로 같은가."""
    gk = [k for k in state_new if not k.startswith("lcd_")]
    return set(gk) == set(state_ref) and all(torch.equal(state_new[k].cpu(), state_ref[k].cpu()) for k in state_ref)


def tensor_state_sha(m):
    h = hashlib.sha256()
    for k, v in m.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def lcd_loss(lcd_obj, lcd_size, items):
    """LCD 분기 손실 — 25차 와 같은 중심+크기 손실을 분기별 normalize. 라벨 없는 장면은 마스크(기여 0, 평균 분모에서도 뺀)."""
    G = lcd_obj.shape[-1]
    assert G == G_LCD, G
    tgt, keep, preds, trues = [], [], [], []
    for i, b in enumerate(items):
        if b is None or b.get("lcd_cell") is None:
            continue
        xi, yi = b["lcd_cell"]
        t = torch.zeros(G, G)
        t[yi, xi] = 1.0
        tgt.append(t)
        keep.append(i)
        preds.append(torch.sigmoid(lcd_size[i, :, yi, xi]))
        trues.append(torch.tensor(b["lcd_size_norm"]))
    if not keep:
        return lcd_obj.sum() * 0.0, lcd_size.sum() * 0.0, 0
    idx = torch.tensor(keep, device=lcd_obj.device)
    gate = F.binary_cross_entropy_with_logits(lcd_obj.squeeze(1)[idx], torch.stack(tgt).to(lcd_obj.device))
    size = F.mse_loss(torch.stack(preds), torch.stack(trues).to(lcd_obj.device))
    return gate, size, len(keep)


def build_model():
    """25차 train_arm 과 같은 순서로 모듈을 만든다(.manual_seed 는 호출자가 직전에)."""
    base, _rdr = CandidateBSelector().to(DEVICE), CandidateBReader().to(DEVICE)
    return SelectorLCD(base).to(DEVICE)


def train_arm(name, w_lcd, use_lcd, pool, plan, lcd_of, ck_dir, steps):
    """train_rank_ab.train_arm('B') 와 같은 루프(초기화·optimizer·손실·저장 규약) + LCD 분기 손실(w_lcd)."""
    torch.manual_seed(SEED)
    sel = build_model()
    init_glucose, init_all = glucose_sha(sel), dctx.params_sha(sel)
    opt = torch.optim.Adam(sel.parameters(), lr=cs.LR)
    ckpts = [c for c in CKPTS if c <= steps]
    shas, tshas, updates = {}, {}, 0
    log = dict(gate=[], size=[], aux=[], lcd_gate=[], lcd_size=[])
    n_lcd_items = 0
    for step, idx in enumerate(plan, 1):
        sel.train()
        obj, sz, lobj, lsz = sel(cs.frame_x(pool.frames_u8, idx))
        G = obj.shape[-1]
        items = [dict(positive=True, box=pool.rows[i]["gt_box_letterbox"]) for i in idx]
        target = torch.stack([make_target(b, G) for b in items]).to(DEVICE)
        loss_gate = F.binary_cross_entropy_with_logits(obj.squeeze(1), target)
        loss_size = car.size_loss_at_gt_cell(sz, items, G)
        aux, _kept = tra.aux_loss_batch(obj, items, G)
        loss = loss_gate + loss_size + W_AUX * aux
        if use_lcd:
            l_gate, l_size, n_k = lcd_loss(lobj, lsz, [lcd_of[i] for i in idx])
            loss = loss + w_lcd * (l_gate + l_size)
            log["lcd_gate"].append(float(l_gate))
            log["lcd_size"].append(float(l_size))
            n_lcd_items += n_k
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
        log["gate"].append(float(loss_gate))
        log["size"].append(float(loss_size))
        log["aux"].append(float(aux))
        if step in ckpts:
            shas[step] = cs.save_ckpt(ck_dir / f"SEL_lcd{name}_{step}.pt", sel,
                                      dict(arm=f"lcd_{name}", aux_weight=W_AUX, lcd_weight=(w_lcd if use_lcd else None), step=step, updates=updates))
            tshas[step] = tensor_state_sha(sel)
    return shas, tshas, dict(updates=updates, init_glucose_sha256=init_glucose, init_params_sha256_all=init_all, lcd_weight=(w_lcd if use_lcd else None),
                             lcd_labelled_items=n_lcd_items, n_params=all_n(sel), n_params_lcd=lcd_n(sel),
                             loss_window_means={k: dctx.window_means(v) for k, v in log.items() if v})


def all_n(m):
    return sum(p.numel() for p in m.parameters())


def lcd_n(m):
    return sum(p.numel() for n_, p in m.named_parameters() if n_.startswith("lcd_"))


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def sha_file(path):
    return d3.sha_file(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", type=Path, required=True, help="lcd_labels_60.py 의 정본 lcd_labels.json")
    ap.add_argument("--rank", type=Path, required=True, help="25차 실행 폴더(rank_ab.json·ckpt/SEL_rank_B_*.pt)")
    ap.add_argument("--run", type=Path, required=True, help="9차 2K 실행(scale_2k.json 의 풀 해시)")
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="연기 검사 — 관문·제어·250 update 짜리 B 까지만, smoke 표시")
    args = ap.parse_args()
    for a in ("labels", "rank", "run", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("control", "ckpt"):
        (out / sub).mkdir()
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = DEVICE
    set_deterministic()
    t0 = time.perf_counter()
    steps = CONTROL_STEPS if args.smoke else DECIDED

    # ── 0) 관문: 라벨·25차 기록·초기화·계획·픽셀 ──
    lj = json.loads(args.labels.read_text(encoding="utf-8"))
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    hb25 = rank["hash_bindings"]
    gate = dict(
        labels_nonsmoke_ok=bool(not lj["summary"]["smoke"]),
        labels_gate_ok=bool(lj["summary"]["gate"]["passed"]),
        labels_sha256=sha_file(args.labels),
        rank25_json_sha256=sha_file(args.rank / "rank_ab.json"),
        ref_b_sha_ok=all(sha_file(args.rank / "ckpt" / f"SEL_rank_B_{b}.pt") == rank["arms"]["B"]["checkpoint_sha256"][str(b)]
                         for b in ((250,) if args.smoke else CKPTS)),
        ref_init_sha256=rank["arms"]["B"]["training"]["init_params_sha256"],
        pool_files_ok=(sha_file(args.pool / "pool.json") == prev["hash_bindings"]["pool_json_sha256"]
                       and sha_file(args.pool / "pool_inputs.npz") == prev["hash_bindings"]["pool_inputs_sha256"]
                       and sha_file(args.pool / "pool_grays.npz") == prev["hash_bindings"]["pool_grays_sha256"]),
        code_same_as_25th=dict(train_rank_ab=sha_file(HERE / "train_rank_ab.py") == hb25["script_sha256"],
                               diagnose_w_3seed=sha_file(HERE / "diagnose_w_3seed.py") == hb25["diagnose_w_3seed_sha256"],
                               compare_scale_2k=sha_file(HERE / "compare_scale_2k.py") == hb25["compare_scale_2k_sha256"],
                               diagnose_selector_wide_ab=sha_file(HERE / "diagnose_selector_wide_ab.py") == hb25["diagnose_selector_wide_ab_sha256"]))
    pool = cs.Pool(args.pool)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    plan_full = d3.make_plan_seeded(tr_idx, DECIDED, SEED)
    assert plan_full == cs.make_plan(tr_idx, DECIDED), "배치 계획이 cs.make_plan 과 다르다"
    plan_hash = hashlib.sha256(json.dumps(plan_full).encode()).hexdigest()
    plan = plan_full[:steps]
    lab = {r["i"]: r for r in lj["rows"]}
    lcd_of = {}
    for i in tr_idx:
        r = lab.get(i)
        assert r is not None and r["seed"] == pool.rows[i]["seed"], ("라벨 행이 풀 행과 다르다", i)
        assert r["verified"], ("학습 장면의 LCD 라벨이 검증되지 않았다", i)
        lcd_of[i] = dict(lcd_cell=r["lcd_cell"], lcd_size_norm=r["lcd_size_norm"])
    cov = lj["summary"]["coverage"]["train"]
    gate.update(n_train=len(tr_idx), n_train_labelled=len(lcd_of), train_coverage=cov["coverage"], plan_sha256=plan_hash, plan_steps=len(plan),
                plan_first_batch=plan[0])
    torch.manual_seed(SEED)
    sel0 = build_model()
    gate["init_glucose_sha256"] = glucose_sha(sel0)
    gate["init_glucose_sha_ok"] = gate["init_glucose_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"]
    gate["init_all_params_sha256"] = dctx.params_sha(sel0)
    del sel0
    gate["passed"] = bool(gate["labels_nonsmoke_ok"] and gate["labels_gate_ok"] and gate["ref_b_sha_ok"] and gate["pool_files_ok"] and gate["init_glucose_sha_ok"])
    write_json(out / "gate.json", gate)
    print("gate", json.dumps(dict(passed=gate["passed"], coverage=gate["train_coverage"], init_ok=gate["init_glucose_sha_ok"], pool_ok=gate["pool_files_ok"],
                                 ref_ok=gate["ref_b_sha_ok"], code=gate["code_same_as_25th"]), ensure_ascii=False), flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — gate.json 참조. 추측하지 않고 멈춘다.")

    # ── 1) 동치 대조(행동 증명): 제어 A0(LCD 손실 계산 안 함)·A1(0 가중치로 계산) 250 update ──
    ref250 = torch.load(args.rank / "ckpt" / "SEL_rank_B_250.pt", map_location="cpu")["state"]
    parity = {}
    for name, use in (("A0", False), ("A1", True)):
        shas_c, tshas_c, info_c = train_arm(name, 0.0, use, pool, plan, lcd_of, out / "control", CONTROL_STEPS)
        st = torch.load(out / "control" / f"SEL_lcd{name}_250.pt", map_location="cpu")["state"]
        parity[name] = dict(glucose_tensors_identical_to_25th_B_250=bool(same_glucose(st, ref250)), init_glucose_sha256=info_c["init_glucose_sha256"],
                            checkpoint_sha256=shas_c, seconds=None)
        print(f"control {name}: glucose tensors == 25th B 250 → {parity[name]['glucose_tensors_identical_to_25th_B_250']}", flush=True)
    gate["parity_control"] = parity
    gate["passed"] = gate["passed"] and parity["A0"]["glucose_tensors_identical_to_25th_B_250"]
    write_json(out / "gate.json", gate)
    if not parity["A0"]["glucose_tensors_identical_to_25th_B_250"]:
        write_json(out / "parity_failed.json", dict(gate=gate, parity=parity))
        raise SystemExit("제어 A0(LCD 손실 끔)의 혈당 분기가 25차 B 250 과 텐서 단위로 같지 않다 — B 를 학습하지 않고 handoff (parity_failed.json)")

    # ── 2) B 학습 — LCD 손실 1.0, 같은 배치·4,000 update ──
    shas_b, tshas_b, info_b = train_arm("B", W_LCD, True, pool, plan, lcd_of, out / "ckpt", steps)
    res = dict(scope="60차 LCD 분기 추가 후보 B 학습 — 25차 B 레시피(초기화·배치·순서·4,000 update·aux 0.01) + LCD 분기(중심+크기 손실, 분기별 normalize, 1.0)",
               smoke=bool(args.smoke), device=DEVICE, gate=gate, steps=steps,
               design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, ckpts=[c for c in CKPTS if c <= steps], aux_weight=W_AUX, lcd_weight=W_LCD, G_lcd=G_LCD,
                           model="SelectorLCD = SelectorWide(enc·obj·size·ctx dilation(4,4)) + lcd: AvgPool2d(2,2) → Conv3×3 d2 p2 → ReLU → obj 1ch·size 2ch",
                           lcd_label="같은 장면 glass_quad AABB(원본→416)의 중심 셀 + 정규화 w,h — lcd_labels_60.py 검증된 장면만(마스크 가능)",
                           loss="glucose BCE + glucose size MSE + 0.01·aux + 1.0·(LCD BCE + LCD size MSE)"),
               arms=dict(B=dict(training=info_b, checkpoint_sha256={str(k): v for k, v in shas_b.items()}, checkpoint_tensor_sha256={str(k): v for k, v in tshas_b.items()})),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), lcd_rule_py_sha256=sha_file(HERE / "lcd_rule_60.py"), labels_json_sha256=sha_file(args.labels),
                                  rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"), train_rank_ab_py_sha256=sha_file(HERE / "train_rank_ab.py"),
                                  pool_json_sha256=sha_file(args.pool / "pool.json"), pool_inputs_sha256=sha_file(args.pool / "pool_inputs.npz")),
               environment=dict(python=platform.python_version(), torch=torch.__version__, gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None)),
               seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "train60.json", res)
    print(json.dumps(dict(smoke=res["smoke"], updates=info_b["updates"], lcd_labelled_items=info_b["lcd_labelled_items"],
                          gate_loss=info_b["loss_window_means"]["gate"], lcd_gate_loss=info_b["loss_window_means"]["lcd_gate"],
                          lcd_size_loss=info_b["loss_window_means"]["lcd_size"], b_sha=shas_b.get(DECIDED, list(shas_b.values())[-1])[:12],
                          seconds=res["seconds"]), ensure_ascii=False), flush=True)
    print("out", out / "train60.json", sha_file(out / "train60.json")[:16], flush=True)


if __name__ == "__main__":
    main()
