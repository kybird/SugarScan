"""71차 보조 진단 2 — 체크포인트별 평가 모드 손실의 요동이 BatchNorm running 통계 때문인지 가른다(학습 없음·판정에 쓰지 않음).
각 체크포인트(두 팔 × 7개)에 대해 ① 기록된 대로(eval, running 통계) 다시 읽어 curve71 곡선과 같은지 확인하고
② BN running 통계를 합성 train 1,585 GT 크롭으로만 다시 추정해(누적 평균·배치 32×50·고정 시드·기울기 없음) 같은 집합을 다시 읽는다.
② 의 값은 정본 성적이 아니다 — 요동의 출처를 가르는 진단이다. 실촬 크롭 553 도 읽지만 통계 추정에는 쓰지 않는다.
출력: _diag/reader_budget_curve71_20261128/eval/diag_bn71.json. 사용: C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u diag_bn71.py"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
D71 = HERE / "_diag" / "reader_budget_curve71_20261128"
E = D71 / "eval"
A, B = "b0", "b12"
ARMS = (A, B)
CK = (1000, 2500, 5000, 7500, 10000, 15000, 20000)
BS, NB, SEED = 32, 50, 20261128
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
T0 = time.perf_counter()
ev = J(E / "curve71.json")
tr = J(D71 / "train71.json")
assert ev["smoke"] is False and ev["gate"]["passed"] is True
import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, set_deterministic

dev = "cuda" if torch.cuda.is_available() else "cpu"
car.DEVICE = dbn.DEVICE = vpc.DEVICE = cs.DEVICE = dev
set_deterministic()


def evaluate(rdr, crops, values):
    """eval 모드·한 장씩 — curve71 의 read_set 과 같은 식(greedy·CTC loss)."""
    ex, losses = [], []
    with torch.no_grad():
        for crop, value in zip(crops, values):
            seq = rdr(torch.from_numpy(np.asarray(crop, np.float32)).to(dev).reshape(1, 1, *crop.shape))
            ex.append(car.greedy(seq[0].cpu().numpy()) == value)
            losses.append(float(vpc.ctc_batch(seq, [value])))
    return dict(n=len(ex), exact=sum(ex), loss_mean=round(float(np.mean(losses)), 6))


def evaluate_train_mode(rdr, crops, values, bs=64):
    """train 모드(배치 통계)로 읽는다 — 69·70차 BN 진단의 train_batch_stats 와 같은 보기. running 통계는 갱신하지 않는다(momentum 0, 실행 전후 비교)."""
    bns = [m for m in rdr.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.momentum = 0.0
    before = [(m.running_mean.clone(), m.running_var.clone()) for m in bns]
    rdr.train()
    ex, losses = [], []
    with torch.no_grad():
        for s in range(0, len(crops), bs):
            seq = rdr(torch.from_numpy(np.ascontiguousarray(crops[s:s + bs])).to(dev).unsqueeze(1))
            for k in range(seq.shape[0]):
                ex.append(car.greedy(seq[k].cpu().numpy()) == values[s + k])
                losses.append(float(vpc.ctc_batch(seq[k:k + 1], [values[s + k]])))
    rdr.eval()
    assert all(torch.equal(m.running_mean, b[0]) and torch.equal(m.running_var, b[1]) for m, b in zip(bns, before)), "running 통계가 바뀌었다"
    return dict(n=len(ex), exact=sum(ex), loss_mean=round(float(np.mean(losses)), 6), batch=bs)


def recalibrate(rdr, crops):
    """BN running 통계를 합성 train GT 크롭으로만 다시 추정 — 누적 평균(momentum=None)·배치 32×50·고정 순서·기울기 없음."""
    bns = [m for m in rdr.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    rdr.train()
    order = np.concatenate([np.random.default_rng(SEED).permutation(len(crops)) for _ in range(2)])[: BS * NB]
    with torch.no_grad():
        for s in range(0, len(order), BS):
            rdr(torch.from_numpy(np.ascontiguousarray(crops[order[s:s + BS]])).to(dev).unsqueeze(1))
    rdr.eval()
    return dict(n_bn=len(bns), batches=sorted({int(m.num_batches_tracked) for m in bns}))


pool = cs.Pool(HERE / "_diag" / "scale_pool_20261123")
tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
train_c = np.ascontiguousarray(pool.crops[tr_idx]).astype(np.float32)
val_c = np.stack([pool.crops[i] for i in va_idx])
train_v, val_v = pool.values(tr_idx), pool.values(va_idx)
z = np.load(D71 / "human553_crops.npz")
hum_c = np.ascontiguousarray(z["crops"]).astype(np.float32)
hum_v = [x["gt"] for x in J(D71 / "prereg71.json")["curves"]["human553"]["rows"]]
assert len(train_c) == 1585 and len(val_c) == 280 and len(hum_c) == 553
rows, recorded_ok = {}, True
for a in ARMS:
    for c in CK:
        rdr = CandidateBReader().to(dev).eval()
        rdr.load_state_dict(torch.load(D71 / "ckpt" / f"RDR_{a}_{c}.pt", map_location=dev)["state"])
        as_is = dict(train1585=evaluate(rdr, train_c, train_v), val280=evaluate(rdr, val_c, val_v), human553=evaluate(rdr, hum_c, hum_v))
        rc = ev["curves"][a][str(c)]
        same = all(as_is[s]["exact"] == rc[s]["exact"] and abs(as_is[s]["loss_mean"] - rc[s]["ctc_loss_mean"]) <= 1e-6 for s in as_is)
        recorded_ok = recorded_ok and same
        tmode = dict(train1585=evaluate_train_mode(rdr, train_c, train_v), val280=evaluate_train_mode(rdr, val_c, val_v), human553=evaluate_train_mode(rdr, hum_c, hum_v))
        info = recalibrate(rdr, train_c)
        rec = dict(train1585=evaluate(rdr, train_c, train_v), val280=evaluate(rdr, val_c, val_v), human553=evaluate(rdr, hum_c, hum_v))
        rows[f"{a}|{c}"] = dict(as_is=as_is, equal_to_curve71=bool(same), train_mode=tmode, recalibrated=rec, recal=info)
        print(f"  {a} {c}: 그대로 val {as_is['val280']['exact']}/280 손실 {as_is['val280']['loss_mean']:.4f}·train {as_is['train1585']['exact']}/1,585 손실 {as_is['train1585']['loss_mean']:.4f}·사람 {as_is['human553']['exact']}/553 손실 {as_is['human553']['loss_mean']:.4f}"
              f" → train 모드 val {tmode['val280']['exact']}/280 손실 {tmode['val280']['loss_mean']:.4f}·train {tmode['train1585']['exact']}/1,585 손실 {tmode['train1585']['loss_mean']:.4f}·사람 {tmode['human553']['exact']}/553 손실 {tmode['human553']['loss_mean']:.4f}"
              f" → BN 재추정 val {rec['val280']['exact']}/280 손실 {rec['val280']['loss_mean']:.4f}·train {rec['train1585']['exact']}/1,585 손실 {rec['train1585']['loss_mean']:.4f}·사람 {rec['human553']['exact']}/553 손실 {rec['human553']['loss_mean']:.4f} | 기록 일치 {same}", flush=True)
res = dict(scope="71차 보조 진단 2 — 체크포인트별 평가 모드 손실 요동의 출처 가르기(train 모드 배치 통계 읽기·BN running 통계 재추정). 판정·선택에 쓰지 않는다.",
           protocol=dict(train_mode="train 모드(배치 통계)·배치 64·running 통계 갱신 없음",recal="BN running 통계 재추정: 합성 train 1,585 GT 크롭만·누적 평균(momentum=None)·배치 32×50·고정 시드 20261128·기울기 없음", sets="train 1,585·보호 280·사람 크롭 553 (eval 모드·한 장씩·greedy·CTC loss)", device=dev),
           rows=rows, as_is_equal_to_curve71_all=bool(recorded_ok),
           hash_bindings=dict(script_sha256=sha(Path(__file__)), curve71_json=sha(E / "curve71.json"), train71_json=sha(D71 / "train71.json"), human553_crops_npz=sha(D71 / "human553_crops.npz"),
                              **{f"RDR_{a}_{c}": sha(D71 / "ckpt" / f"RDR_{a}_{c}.pt") for a in ARMS for c in CK}),
           seconds=round(time.perf_counter() - T0, 1))
assert not (E / "diag_bn71.json").exists(), "diag_bn71.json 이 이미 있다 — 덮어쓰지 않는다"
(E / "diag_bn71.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print("기록 일치 전부", res["as_is_equal_to_curve71_all"], "| sha", sha(E / "diag_bn71.json")[:16], f"{res['seconds']}s")
