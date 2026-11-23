"""W 선택자 5K — 같은 레시피에서 학습량 하나만 비교 (2026-11-24).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 14차. Codex 2026-11-23 23:39 판정:
"5K 는 W 와 동일 시드·순서·LR·배치·pool·기존 Gate·고정 j50 reader. 기존 2K 체크포인트에
optimizer state 와 RNG, plan cursor 가 남아 있으면 그것을 복원하고, 없으면 동일 초기값에서
5K 경로를 돌려 2K 텐서와 정확히 비교한다. **2K 일치 전 이후 비교를 유효 결과로 보고하지
않는다.** 3K/4K/5K 곡선과 dev 양성·음성, raw 와 끝 게이트, 새 실패를 별도 기록. 10K, size
변경, score 조정, 새 음성 학습은 지금 승인 안 함."

내 `save_ckpt` 는 가중치와 메타만 저장한다(optimizer·RNG·plan 커서 없음) → 두 번째
경로로 간다: 동일 시드로 5K 계획을 새로 세우면 앞 2,000 배치가 2K 계획과 같고(cs.make_plan
은 고정 시드 순열을 순서대로 쌓는다), 결정적 학습이라 2K 지점 체크포인트가 13차
`SEL_ctrl_4_4_2000.pt`(= 12차 W) 와 텐서 단위로 같아야 한다. 같지 않으면 이후 수치를
보고하지 않고 멈춘다.

사용(assets_dev/train, melotts):
  python -B -u diagnose_w_5k.py --pool _diag/scale_pool_20261123 \\
      --run _diag/scale_2k_20261123 --wide _diag/sel_wide_ab_20261124 --out _diag/w_5k_20261124
"""
import argparse
from collections import Counter
import hashlib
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
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, set_deterministic

HERE = Path(__file__).resolve().parent
DEVICE = cs.DEVICE
SEED, LR, BATCH = cs.SEED, cs.LR, cs.BATCH
STEPS = 5000
CKPTS = [250, 500, 1000, 1500, 2000, 3000, 4000, 5000]


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_state(a, b):
    return set(a) == set(b) and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)


def main():
    global DEVICE
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--wide", type=Path, required=True, help="13차 실행(SEL_ctrl_4_4_2000.pt = W)")
    ap.add_argument("--out", type=Path, required=True)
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
    run, wide = args.run.resolve(), args.wide.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    wj = json.loads((wide / "sel_wide_ab.json").read_text(encoding="utf-8"))
    prev_last = prev["design"]["checkpoints"][-1]
    reader_ck = run / "ckpt" / f"RDR_j50_{prev_last}.pt"
    ref2k = wide / "ckpt" / f"SEL_ctrl_4_4_{prev_last}.pt"
    gate = dict(reader_sha_ok=prev["reader"]["j50"]["checkpoint_sha256"][str(prev_last)] == sha_file(reader_ck),
                ref2k_sha_ok=wj["arms"]["ctrl_4_4"]["checkpoint_sha256"][str(prev_last)] == sha_file(ref2k),
                pool_json_sha_ok=prev["hash_bindings"]["pool_json_sha256"] == sha_file(pool.dir / "pool.json"),
                optimizer_state_in_ckpt="없음 — save_ckpt 는 가중치+메타만 저장 → 동일 초기값 5K 경로로 2K 비교(판정의 두 번째 경로)")
    gate["passed"] = bool(gate["reader_sha_ok"] and gate["ref2k_sha_ok"] and gate["pool_json_sha_ok"])
    print(f"gate passed={gate['passed']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 참조 체크포인트 해시가 기록과 다르다")

    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    sets = dict(val280=va_idx, val277_unexposed=[i for i in va_idx if pool.rows[i]["seed"] not in exposed],
                train_slice=tr_idx[:cs.READOUT_N])
    assert len(sets["val280"]) == 280 and len(sets["val277_unexposed"]) == 277
    plan = cs.make_plan(tr_idx, STEPS)
    plan2k = cs.make_plan(tr_idx, 2000)
    assert plan[:2000] == plan2k, "5K 계획의 앞 2,000 배치가 2K 계획과 다르다"
    rdr = CandidateBReader().to(DEVICE).eval()
    rdr.load_state_dict(torch.load(reader_ck, map_location=DEVICE)["state"])

    # ── 학습(W 레시피 그대로: 새 초기화, grid_mean BCE + size MSE, Adam 2e-3) ──
    shas, info = dw.train_arm("w5k", (4, 4), (4, 4), pool, plan, CKPTS, out)
    res = dict(scope="W 선택자 5K — 학습량 단일 비교(같은 레시피)", device=DEVICE, gate=gate,
               design=dict(seed=SEED, steps=STEPS, checkpoints=CKPTS, batch=BATCH, lr=LR,
                           recipe="dw.train_arm 그대로 — dilation(4,4)·padding(4,4) 새 초기화·grid_mean BCE·size MSE·고정 리더·게이트 0.25/0.02·단일 입력 추론",
                           reader=dict(file=reader_ck.name, sha256=sha_file(reader_ck)),
                           sets={k: len(v) for k, v in sets.items()}),
               training=info, checkpoint_sha256={str(k): v for k, v in shas.items()})
    print(f"[w5k] init {info['init_params_sha256'][:12]} gate loss {info['gate_loss_window_means']}", flush=True)

    # ── 2K 텐서 동치 — 이 증명 전에는 이후 수치를 보고하지 않는다 ──
    st2k = torch.load(out / "ckpt" / "SEL_w5k_2000.pt", map_location=DEVICE)["state"]
    ref = torch.load(ref2k, map_location=DEVICE)["state"]
    identical = same_state(st2k, ref)
    res["step2000_identical_to_W_2k"] = bool(identical)
    print(f"2K tensor identity to 13th ctrl(=12th W): {identical}", flush=True)
    if not identical:
        json.dump(vpc.jsonable(res), open(out / "w_5k.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        raise SystemExit("2K 지점이 W 2K 체크포인트와 텐서 단위로 같지 않다 — 3K/4K/5K 를 유효 결과로 보고하지 않는다")

    # ── 평가: 2K(재확인)·3K·4K·5K — dev 양성 3집합 + 음성 ──
    rows_by = {}
    for s in CKPTS[4:]:
        m = dw.SelectorWide(__import__("candidate_paths_smoke").CandidateBSelector().to(DEVICE).eval(),
                            (4, 4), (4, 4)).to(DEVICE)
        m.load_state_dict(torch.load(out / "ckpt" / f"SEL_w5k_{s}.pt", map_location=DEVICE)["state"])
        m = m.eval()
        res[str(s)] = {}
        for name, idxs in sets.items():
            rows = dw.eval_rows(m, rdr, pool, idxs)
            res[str(s)][name] = dw.summarize(rows)
            if name == "val280":
                rows_by[s] = rows
        v = res[str(s)]["val280"]
        t_ = res[str(s)]["train_slice"]
        print(f"[w5k {s}] val280 exact {v['raw_exact']} full {v['stroke_full']} IoU≥.5 {v['iou50']} "
              f"err {[round(x, 1) for x in v['median_abs_center_err_px']]} hcw {v['raw_highconf_wrong']} gate {v['gate_pass']} "
              f"final {v['final_exact']}/{v['final_wrong']} | train {t_['raw_exact']}/{t_['stroke_full']}/{t_['iou50']}", flush=True)
        json.dump(vpc.jsonable(res), open(out / "w_5k.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 새 실패 — 2K 대 3K/4K/5K (획 전체·raw exact·게이트 뒤 판정)
    def keymap(rows):
        return ({r["i"]: r["stroke_full"] for r in rows}, {r["i"]: r["raw_exact"] for r in rows},
                {r["i"]: r["outcome"] for r in rows})
    f2 = keymap(rows_by[2000])
    cmp = {}
    for s in (3000, 4000, 5000):
        fs = keymap(rows_by[s])
        cmp[str(s)] = {k: dict(gained=[i for i in fs[j] if fs[j][i] and not f2[j][i]],
                               lost=[i for i in fs[j] if f2[j][i] and not fs[j][i]])
                       for j, k in enumerate(("stroke_full", "raw_exact", "final_outcome"))}
    res["new_failures_vs_2k"] = cmp
    res["new_failures_counts"] = {s: {k: {kk: len(vv) for kk, vv in d.items()} for k, d in c.items()} for s, c in cmp.items()}

    groups, neg_meta = dab.build_negatives()
    res["negatives"] = dict(n_groups=len(neg_meta), seeds_sha256=hashlib.sha256(json.dumps(neg_meta).encode()).hexdigest(), arms={})
    for s in (2000, 3000, 4000, 5000):
        m = dw.SelectorWide(__import__("candidate_paths_smoke").CandidateBSelector().to(DEVICE).eval(),
                            (4, 4), (4, 4)).to(DEVICE)
        m.load_state_dict(torch.load(out / "ckpt" / f"SEL_w5k_{s}.pt", map_location=DEVICE)["state"])
        res["negatives"]["arms"][str(s)] = dab.eval_negatives(m.eval(), rdr, groups)
        print(f"[neg {s}] " + " · ".join(f"{k} pass {v['gate_pass']}/{v['n']} confirmed {len(v['confirmed'])}" for k, v in
                                         res["negatives"]["arms"][str(s)].items()), flush=True)
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=DEVICE,
                              gpu=(torch.cuda.get_device_name(0) if DEVICE == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), diagnose_selector_wide_ab_sha256=sha_file(HERE / "diagnose_selector_wide_ab.py"),
                                compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                                candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                                sel_wide_ab_json_sha256=sha_file(wide / "sel_wide_ab.json"))
    res["not_claimed"] = ["채택", "10K·size·score·새 음성 학습(미승인)", "실촬 성적"]
    json.dump(vpc.jsonable(res), open(out / "w_5k.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), identity=res["step2000_identical_to_W_2k"],
                          sha256=sha_file(out / "w_5k.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
