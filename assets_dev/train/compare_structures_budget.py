"""동일 예산 구조 비교 + 단일 축 제거 — 다중 시드 (2026-11-23).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" AC#1·2. 선등록 조건
준수: 양 팔 같은 스텝(120)·같은 노출 rng·시드 3종·자체 초기화·마지막
체크포인트. 단일 축 제거는 관찰 근거 축만 — 경로 점검에서 B 선택자의 약점
이 위치 학습(히트맵)이었으므로 처치 = **크기 헤드 손실 제거**(B_no_size,
나머지 불변). 구조+데이터 축 동시 변경 없음(데이터는 검수 v3 동일).

판정 규칙(사전 등록): 실기기 메모리·지연 측정 전 우열 확정 금지 — 이 기록은
경로 규모 비교이며 이점 불명/기각도 결과로 남긴다.

사용:
  python -B -u assets_dev/train/compare_structures_budget.py \
      --audit assets_dev/train/_diag/fromscratch_data_20261122_v3/fromscratch_audit.json \
      --first-batch assets_dev/train/_diag/fromscratch_data_20261122_v3/first_batch_queue \
      --out assets_dev/train/_diag/structure_budget_compare_20261123
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import candidate_paths_smoke as cps

HERE = Path(__file__).resolve().parent
SEEDS = [20261122, 31337, 42424]
STEPS = cps.STEPS


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_variant(variant, seed, scenes, first_batch, out, device):
    """variant: A | B | B_no_size(크기 헤드 손실만 제거 — 단일 축)."""
    torch.manual_seed(seed)
    arm = "A" if variant == "A" else "B"
    models = {"A": cps.CandidateA().to(device),
              "B": (cps.CandidateBSelector().to(device), cps.CandidateBReader().to(device))}[arm]
    params = (models.parameters() if arm == "A"
              else list(models[0].parameters()) + list(models[1].parameters()))
    opt = torch.optim.Adam(params, lr=1e-3)
    updates, exposure = 0, Counter()
    rng = random.Random(seed)
    t0 = time.perf_counter()
    while updates < STEPS:
        batch = []
        for _ in range(8):
            src = scenes.pos if updates % 2 == 0 else scenes.neg
            batch.append(src[(updates * 8 + len(batch)) % len(src)])
        xs = cps.batch_frames(batch).to(device)
        loss_gate = torch.tensor(0.0, device=device)
        loss_size = torch.tensor(0.0, device=device)
        if arm == "A":
            seq, gate = models(xs)
            loss_gate = F.binary_cross_entropy_with_logits(
                gate, torch.tensor([1.0 if b["positive"] else 0.0 for b in batch], device=device))
        else:
            sel, rdr = models
            obj, size = sel(xs)
            G = obj.shape[-1]
            loss_gate = F.binary_cross_entropy_with_logits(
                obj.squeeze(1), torch.stack([cps.make_target(b, G) for b in batch]).to(device))
            if variant == "B":                     # 단일 축: no_size 는 이 손실만 끈다
                pm = torch.tensor([b["positive"] and b["box"] is not None for b in batch], device=device)
                if pm.any():
                    wh_pred = size.mean(dim=(2, 3))
                    wh_true = torch.stack([torch.tensor([(b["box"][2] - b["box"][0]) / cps.IN_SIZE,
                                                         (b["box"][3] - b["box"][1]) / cps.IN_SIZE])
                                           for b in batch if b["positive"] and b["box"] is not None]).to(device)
                    wh_pred = wh_pred[pm.bool()]
                    loss_size = (F.mse_loss(wh_pred, wh_true, reduction="none").mean(dim=1) * pm[pm.bool()]).sum() / pm.sum()
        fb = rng.choice(first_batch)
        tgt = cps.encode_label(fb["label"])
        loss_ctc = torch.tensor(0.0, device=device)
        if arm == "A":
            seq_b, _ = models(fb["frame"].unsqueeze(0).to(device))
        else:
            seq_b = models[1](fb["tensor"].unsqueeze(0).to(device))
        T = seq_b.shape[-1]
        if T >= len(tgt) + 1:
            loss_ctc = F.ctc_loss(seq_b.permute(2, 0, 1).log_softmax(2),
                                  torch.tensor([tgt], device=device),
                                  torch.tensor([T], device=device),
                                  torch.tensor([len(tgt)], device=device),
                                  blank=10, zero_infinity=True)
            exposure[fb["id"]] += 1
        loss = loss_gate + loss_size + loss_ctc
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1
    ck = out / f"{variant}_s{seed}_last.pt"
    state = models.state_dict() if arm == "A" else dict(sel=models[0].state_dict(), rdr=models[1].state_dict())
    torch.save(dict(model=state, updates=updates, seed=seed, variant=variant), ck)
    return dict(variant=variant, seed=seed, updates=updates,
                seconds=round(time.perf_counter() - t0, 1),
                exposure_total=sum(exposure.values()),
                checkpoint=ck.name, checkpoint_sha256=sha256(ck))


def measure(variant, seed, ck_dir, scenes, first_batch, device):
    """마지막 체크포인트로: 승인11 디코드·히트맵 지지율(B 계열)·DC238 단계 분포."""
    st = torch.load(ck_dir / f"{variant}_s{seed}_last.pt", map_location=device)["model"]
    hits = 0
    support = None
    if variant == "A":
        m = cps.CandidateA().to(device).eval()
        m.load_state_dict(st)
        with torch.no_grad():
            hits = sum(1 for fb in first_batch
                       if cps.greedy(m(fb["frame"].unsqueeze(0).to(device))[0][0].cpu().numpy()) == fb["label"])
    else:
        sel = cps.CandidateBSelector().to(device).eval()
        sel.load_state_dict(st["sel"])
        rdr = cps.CandidateBReader().to(device).eval()
        rdr.load_state_dict(st["rdr"])
        with torch.no_grad():
            hits = sum(1 for fb in first_batch
                       if cps.greedy(rdr(fb["tensor"].unsqueeze(0).to(device))[0].cpu().numpy()) == fb["label"])
            inside = total = 0
            for it in scenes.pos[:40]:
                obj, _ = sel(it["x"].unsqueeze(0).to(device))
                heat = torch.sigmoid(obj[0, 0])
                yi, xi = divmod(int(heat.argmax()), heat.shape[1])
                G = heat.shape[0]
                cx, cy = (xi + .5) / G * cps.IN_SIZE, (yi + .5) / G * cps.IN_SIZE
                if it["box"] and it["box"][0] <= cx <= it["box"][2] and it["box"][1] <= cy <= it["box"][3]:
                    inside += 1
                total += 1
            support = f"{inside}/{total}"
    return dict(approved11_decode=f"{hits}/11", heatmap_support=support)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--first-batch", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    scenes = cps.AuditedScenes(audit)
    first_batch, review_sha = cps.load_first_batch(args.first_batch)
    results = dict(variants={}, seeds=SEEDS, steps=STEPS,
                   rule="사전 등록: 실기기 메모리·지연 측정 전 우열 확정 금지 — 경로 규모 기록",
                   single_axis=dict(name="B_no_size", removed="크기 헤드 손실만",
                                    observed_basis="경로 점검에서 B 약점=선택자 위치 학습(지지 1/40)"),
                   first_batch_review_sha=review_sha,
                   hash_bindings=dict(script_sha256=sha256(Path(__file__)),
                                      smoke_sha256=sha256(HERE / "candidate_paths_smoke.py")))
    for variant in ("A", "B", "B_no_size"):
        per_seed = []
        for seed in SEEDS:
            train = train_variant(variant, seed, scenes, first_batch, args.out, device)
            train.update(measure(variant, seed, args.out, scenes, first_batch, device))
            per_seed.append(train)
            print(json.dumps(train, ensure_ascii=False))
        results["variants"][variant] = per_seed
    (args.out / "compare.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({v: [dict(seed=r["seed"], dec=r["approved11_decode"], sup=r["heatmap_support"],
                               sec=r["seconds"]) for r in rs] for v, rs in results["variants"].items()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
