"""숫자 줄 가로 위치 학습 A/B — W 4K 한 시드(20261123) (2026-11-24, 20차-B).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-24 21:53:23 판정:
"승인 범위: 한 시드 20261123 W 4K, 대조 A 원래 train pool 명세/4K 체크포인트 재사용(기존 2K/4K 일치 계약),
B는 train 장면별 값·기기·증강 seed·raw recipe·배치 순서·초기화·학습 예산·임계·코드·고정 RDR_j50_2000 동일,
eligible 행에만 가로 이동. 장면 seed 재샘플·val 이동·마스크 불일치·crop padding·raw 배경 절차 변경 금지. …
A와 B 양쪽은 같은 기존 val 280/277과 음성 288로 예측 크롭 평가. … wrong confirmed·정확 confirmed·거절과
IoU 0 및 짝 gain/loss 제출. … 매칭 n 및 노출 수, 안전 회귀·양쪽 실촬 결과와 근거·익명 비교를 붙여 handoff.
이번에는 이어지는 3시드/5K/10K, 기준 레버 기본값 변경, 배포·실촬 학습 없음."

하는 일:
0) 관문 — A 체크포인트·리더·A 풀 해시가 15차 기록과 같은지, B 풀 파일이 build_shift_pool 의 동결 기록
   (assignment.json)과 같은지.
1) 동치 증명 — 15차 학습 루프(diagnose_w_3seed.train_seed)를 A 풀로 그대로 다시 돌려 2K/3K/4K 체크포인트가
   기존 A 와 텐서 단위로 같은지. 다르면 멈춘다(환경·코드가 바뀌어 A/B 비교가 순수하지 않다).
2) B 학습 — 같은 함수·같은 시드·같은 배치 계획, 입력만 B 풀. 2K/3K/4K 저장(판정 예산은 4K).
3) 평가 — 같은 함수(dw.eval_rows·dab.eval_negatives)로 val 280·val 277·train slice 256·음성 288.
   train slice 는 두 팔을 A 풀 프레임과 B 풀 프레임 양쪽에 교차 평가한다. 짝 비교(A 대 B)는
   획 전체·raw exact·확정 정답·확정 오답·IoU≥.5·게이트·셀 적중. val 280 을 숫자 줄 중심 x(≤0.40/>0.40)과
   가로 프로파일 여부로 가른다.

사용(assets_dev/train, melotts):
  python -B -u train_shift_ab.py --pool _diag/scale_pool_20261123 --bpool _diag/shift_pool_20261124 \\
      --run _diag/scale_2k_20261123 --three _diag/w_3seed_20261124 --assignment-sha <build_shift_pool 이 찍은 해시> \\
      --out _diag/w_shift_ab_20261124
"""
import argparse
from collections import Counter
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
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, IN_SIZE, set_deterministic

HERE = Path(__file__).resolve().parent
SEED = 20261123
BUDGETS = (2000, 3000, 4000)
DECIDED = 4000
WIDE_PROFILES = ("onetouch_ultramini", "wide_unknown")
X_CUT = 0.40
KEYS = {
    "stroke_full": lambda r: r["stroke_full"],
    "raw_exact": lambda r: r["raw_exact"],
    "final_correct": lambda r: r["outcome"] == "correct",
    "final_wrong": lambda r: r["outcome"] == "wrong",
    "final_gate_rejected": lambda r: r["stage"] == "detector_gate",
    "iou50": lambda r: r["iou"] >= .5,
    "gate_pass": lambda r: r["gate_pass"],
    "cell_hit": lambda r: r["cell_hit"],
}
ROW_FIELDS = ("i", "text", "confidence", "score", "fraction", "gt_cell_score", "iou", "cell_hit", "stroke_full", "stroke_cover",
              "stroke_state", "raw_exact", "raw_highconf_wrong", "gate_pass", "gate_reason", "stage", "outcome")


def sha_file(path):
    return d3.sha_file(path)


def flags(rows):
    return {r["i"]: {k: r[k] for k in ROW_FIELDS} for r in rows}


def lst(fl):
    return [dict(f) for _, f in sorted(fl.items())]


def cx(pool, i):
    g = pool.rows[i]["gt_box_letterbox"]
    return (g[0] + g[2]) / 2 / IN_SIZE


def stratum(pool, i):
    return ("wide" if pool.rows[i]["profile"] in WIDE_PROFILES else "other") + ("_x<=0.40" if cx(pool, i) <= X_CUT else "_x>0.40")


def table(rows):
    return dict(n=len(rows), stroke_full=sum(r["stroke_full"] for r in rows), raw_exact=sum(r["raw_exact"] for r in rows),
                raw_highconf_wrong=sum(r["raw_highconf_wrong"] for r in rows), iou50=sum(r["iou"] >= .5 for r in rows),
                iou0=sum(r["iou"] == 0 for r in rows), gate_pass=sum(r["gate_pass"] for r in rows),
                final_exact=sum(r["outcome"] == "correct" for r in rows), final_wrong=sum(r["outcome"] == "wrong" for r in rows),
                final_gate_rejected=sum(r["stage"] == "detector_gate" for r in rows),
                stage=dict(Counter(r["stage"] for r in rows)))


def paired(ra, rb, keys=("stroke_full", "raw_exact", "final_correct", "final_wrong", "iou50", "gate_pass", "cell_hit")):
    return {k: dw.pairs(ra, rb, KEYS[k]) for k in keys}


def by_stratum(pool, ra, rb):
    out = {}
    for s in sorted({stratum(pool, r["i"]) for r in ra}):
        a = [r for r in ra if stratum(pool, r["i"]) == s]
        b = [r for r in rb if stratum(pool, r["i"]) == s]
        out[s] = dict(a=table(a), b=table(b), paired=paired(a, b))
    return out


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True, help="A 풀")
    ap.add_argument("--bpool", type=Path, required=True, help="B 풀(build_shift_pool)")
    ap.add_argument("--run", type=Path, required=True, help="9차 실행(리더 RDR_j50_2000.pt·scale_2k.json)")
    ap.add_argument("--three", type=Path, required=True, help="15차 실행(A 체크포인트·w_3seed.json)")
    ap.add_argument("--assignment-sha", default="", help="build_shift_pool 이 찍은 assignment.json SHA")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=DECIDED, help="연기 검사용 — 기본 4,000(그 외는 B 학습·B 평가만)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    full = args.steps == DECIDED
    budgets = list(BUDGETS) if full else cs.ckpts_for(args.steps)
    run, three = args.run.resolve(), args.three.resolve()
    prev = json.loads((run / "scale_2k.json").read_text(encoding="utf-8"))
    tj = json.loads((three / "w_3seed.json").read_text(encoding="utf-8"))
    last = prev["design"]["checkpoints"][-1]
    reader_ck = run / "ckpt" / f"RDR_j50_{last}.pt"
    a_ck = {b: three / f"seed_{SEED}" / "ckpt" / f"SEL_w_{b}.pt" for b in budgets}
    asg_path = args.bpool.resolve() / "assignment.json"
    asg = json.loads(asg_path.read_text(encoding="utf-8"))
    bf = asg["b_pool_files"]

    # ── 0) 관문 ──
    a_files = dict(pool_json_sha256=sha_file(args.pool / "pool.json"), pool_inputs_sha256=sha_file(args.pool / "pool_inputs.npz"),
                   pool_grays_sha256=sha_file(args.pool / "pool_grays.npz"))
    gate = dict(
        reader_sha_ok=prev["reader"]["j50"]["checkpoint_sha256"][str(last)] == sha_file(reader_ck),
        a_pool_json_sha_ok=prev["hash_bindings"]["pool_json_sha256"] == a_files["pool_json_sha256"],
        a_ckpt_sha_ok=({str(b): tj["seeds"][str(SEED)]["checkpoint_sha256"][str(b)] == sha_file(a_ck[b]) for b in budgets} if full else "skipped(smoke)"),
        assignment_sha_ok=(sha_file(asg_path) == args.assignment_sha) if args.assignment_sha else "not_given",
        a_pool_in_assignment_ok=all(asg["gate"]["a_pool_files"][k] == v for k, v in a_files.items()),
        b_pool_sha_ok=(bf["pool_json_sha256"] == sha_file(args.bpool / "pool.json")
                       and bf["pool_inputs_sha256"] == sha_file(args.bpool / "pool_inputs.npz")
                       and bf["pool_grays_sha256"] == sha_file(args.bpool / "pool_grays.npz")))
    ck_ok = gate["a_ckpt_sha_ok"]                      # 전체 실행은 예산별 dict, 연기 검사는 "skipped(smoke)"
    gate["passed"] = bool(gate["reader_sha_ok"] and gate["a_pool_json_sha_ok"]
                          and (all(ck_ok.values()) if isinstance(ck_ok, dict) else ck_ok == "skipped(smoke)")
                          and gate["assignment_sha_ok"] in (True, "not_given") and gate["a_pool_in_assignment_ok"] and gate["b_pool_sha_ok"])
    print(f"gate {json.dumps(gate)}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 체크포인트·풀·동결 기록 해시가 기록과 다르다")
    pool_a, pool_b = cs.Pool(args.pool.resolve()), cs.Pool(args.bpool.resolve())
    assert len(pool_a.rows) == len(pool_b.rows), "행 수가 다르다"
    assert all(a["seed"] == b["seed"] and a["split"] == b["split"] and a["near_group"] == b["near_group"]
               for a, b in zip(pool_a.rows, pool_b.rows)), "B 풀의 시드·split·근접 그룹이 A 와 다르다"
    shifted = [i for i, r in enumerate(pool_b.rows) if r.get("shift")]
    assert all(pool_b.rows[i]["split"] == "train" for i in shifted), "val 이 이동했다"
    assert len(shifted) == asg["counts"]["shifted"]
    tr_idx = [r["i"] for r in pool_a.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool_a.rows if r["split"] == "val"]
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    sets = dict(val280=va_idx, val277=[i for i in va_idx if pool_a.rows[i]["seed"] not in exposed], train_slice=tr_idx[:cs.READOUT_N])
    assert len(sets["val280"]) == 280 and len(sets["val277"]) == 277
    fa, fb = np.load(args.pool / "pool_inputs.npz")["frames_u8"], np.load(args.bpool / "pool_inputs.npz")["frames_u8"]
    val_same = bool(np.array_equal(fa[va_idx], fb[va_idx]))
    uns = [i for i in range(len(pool_a.rows)) if i not in set(shifted)]
    uns_same = bool(np.array_equal(fa[uns], fb[uns]))
    only_shifted_differ = bool(np.array_equal(fa[shifted], fb[shifted]) is False)
    assert val_same and uns_same and only_shifted_differ, "처치하지 않은 행의 프레임이 A 와 다르거나 처치 행이 안 바뀌었다"
    plan = d3.make_plan_seeded(tr_idx, args.steps, SEED)
    if full:
        assert plan == cs.make_plan(tr_idx, DECIDED), "기본 시드 계획이 cs.make_plan 과 다르다"
    print(f"pool ok: shifted {len(shifted)} (train {len(tr_idx)}) val frames identical {val_same} unshifted frames identical {uns_same}", flush=True)

    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(reader_ck, map_location=dev)["state"])
    groups, _meta = dab.build_negatives()
    res = dict(scope="숫자 줄 가로 위치 학습 A/B — W 4K 한 시드(20261123), A 기존 체크포인트 재사용·B 는 eligible 행(+0.08)만 이동",
               device=dev, gate=gate, smoke=not full,
               design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, budgets=budgets, decided_budget=DECIDED, plan_steps=len(plan),
                           reader=dict(file=reader_ck.name, sha256=sha_file(reader_ck)),
                           a_ckpt_sha256=({str(b): sha_file(a_ck[b]) for b in budgets} if full else None),
                           assignment=dict(file=str(asg_path.relative_to(HERE)), sha256=sha_file(asg_path), shifted=asg["counts"]["shifted"],
                                           candidates=asg["counts"]["candidates"], not_shifted_reasons=asg["counts"]["not_shifted_reasons"]),
                           b_pool_files=bf,
                           sets={k: len(v) for k, v in sets.items()}, val_frames_identical=val_same, unshifted_frames_identical=uns_same,
                           shifted_in_train_slice=sum(1 for i in sets["train_slice"] if i in set(shifted)),
                           note="val 280 은 8~19차에서 반복 사용한 개발 검증셋 — 최종 판정 분모 아님"),
               parity=None, arms={}, eval={})
    (out / "shift_ab.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 1) 동치 증명: 같은 루프로 A 를 다시 학습 → 기존 A 2K/3K/4K 와 텐서 동치 ──
    if full:
        pdir = out / "parity_a" / "ckpt"
        pdir.mkdir(parents=True)
        shas, info = d3.train_seed(SEED, pool_a, plan, budgets, pdir)
        ident = {str(b): d3.same_state(torch.load(pdir / f"SEL_w_{b}.pt", map_location=dev)["state"],
                                       torch.load(a_ck[b], map_location=dev)["state"]) for b in budgets}
        res["parity"] = dict(training=info, retrained_sha256={str(b): v for b, v in shas.items()}, identical_to_A=ident,
                             a_init_same=info["init_params_sha256"] == tj["seeds"][str(SEED)]["training"]["init_params_sha256"])
        print(f"[parity] A retrain tensor identity {ident} init_same {res['parity']['a_init_same']}", flush=True)
        (out / "shift_ab.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
        if not all(ident.values()):
            raise SystemExit("다시 학습한 A 가 기존 A 와 텐서 단위로 같지 않다 — 결과를 보고하지 않는다")

    # ── 2) B 학습 ──
    bdir = out / f"seed_{SEED}_shift" / "ckpt"
    bdir.mkdir(parents=True)
    shas_b, info_b = d3.train_seed(SEED, pool_b, plan, budgets, bdir)
    init_a = tj["seeds"][str(SEED)]["training"]["init_params_sha256"]
    assert info_b["init_params_sha256"] == init_a, "B 의 초기화가 A 와 다르다"
    b_ck = {b: bdir / f"SEL_w_{b}.pt" for b in budgets}
    res["arms"]["B"] = dict(training=info_b, checkpoint_sha256={str(b): v for b, v in shas_b.items()}, init_same_as_A=True)
    print(f"[B] trained init {info_b['init_params_sha256'][:12]} gate loss {info_b['gate_loss_window_means']}", flush=True)
    (out / "shift_ab.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 3) 평가 ──
    for b in budgets:
        sels = {"B": d3.load_sel(b_ck[b]), **({"A": d3.load_sel(a_ck[b])} if full else {})}
        pools = {"A": pool_a, "B": pool_b}
        ev, store = {}, {}
        for arm in sels:
            rows = {name: dw.eval_rows(sels[arm], rdr, pools[arm], idxs) for name, idxs in sets.items()}
            ev[arm] = {**{k: dw.summarize(r) for k, r in rows.items()},
                       "width_val280": d3.width_subsets(pools[arm], rows["val280"]),
                       "negatives": dab.eval_negatives(sels[arm], rdr, groups),
                       "conf_cut_val280": d3.conf_cut_summary(d3.conf_cut(sels[arm], pools[arm], sets["val280"]))}
            store[arm] = {k: flags(r) for k, r in rows.items()}
        entry = {arm: ev[arm] for arm in ev}
        if full:
            # 교차: train slice 를 반대쪽 풀 프레임에서도 본다(처치 행의 숫자 줄 위치가 다르다)
            xa = flags(dw.eval_rows(sels["A"], rdr, pool_b, sets["train_slice"]))
            xb = flags(dw.eval_rows(sels["B"], rdr, pool_a, sets["train_slice"]))
            entry.update(
                paired={name: paired(lst(store["A"][name]), lst(store["B"][name])) for name in sets},
                strata_val280=by_stratum(pool_a, lst(store["A"]["val280"]), lst(store["B"]["val280"])),
                train_slice_cross=dict(
                    A_sel_on_A_frames=table(lst(store["A"]["train_slice"])), B_sel_on_B_frames=table(lst(store["B"]["train_slice"])),
                    A_sel_on_B_frames=table(lst(xa)), B_sel_on_A_frames=table(lst(xb))),
                rows=dict(A=store["A"], B=store["B"], A_sel_on_B_frames=xa, B_sel_on_A_frames=xb))
        res["eval"][str(b)] = entry
        for arm in ev:
            v = ev[arm]["val280"]
            print(f"[{b} {arm}] val280 exact {v['raw_exact']} full {v['stroke_full']} IoU≥.5 {v['iou50']} gate {v['gate_pass']} "
                  f"final {v['final_exact']}/{v['final_wrong']}/{v['final_gate_rejected']} hcw {v['raw_highconf_wrong']} | neg pass "
                  f"{sum(k['gate_pass'] for k in ev[arm]['negatives'].values())} conf "
                  f"{sum(len(k['confirmed']) for k in ev[arm]['negatives'].values())}", flush=True)
        (out / "shift_ab.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")

    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev,
                              gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = {k: sha_file(HERE / k) for k in (
        "train_shift_ab.py", "diagnose_w_3seed.py", "compare_scale_2k.py", "diagnose_selector_wide_ab.py", "diagnose_selector_loss_ab.py",
        "compare_ab_real_path.py", "candidate_paths_smoke.py", "build_shift_pool.py", "synth_panel.py", "certify_glyph_masks.py")}
    res["not_claimed"] = ["4K 배포 승인 아님", "3시드/5K/10K", "레버 기본값 변경", "실촬 성적(별도 채점 스크립트)"]
    (out / "shift_ab.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), sha256=sha_file(out / "shift_ab.json"),
                          b_ckpt_sha256=res["arms"]["B"]["checkpoint_sha256"], parity=res["parity"] and res["parity"]["identical_to_A"]),
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
