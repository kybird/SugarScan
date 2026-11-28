"""39차 — 혼동 영역 단일축 A/B 학습 (rows 0.30, 2026-11-25).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 21:39 지시(원문):
"검출기는 현재 비교 기준인 24차 rank B의 학습 코드·고정 손실 aux=0.01을 양팔에 공통으로 쓴다. 제안서의 aux=0으로 베이스를
바꾸지 않는다. 시드 20261123, 같은 랜덤 초기 텐서·optimizer·배치 순서·증강 난수·4,000스텝, 같은 학습 장면 1,585장.
체크포인트는 4K 판정, 2K 저장이 비용 없이 가능하면 궤적으로만. 기존 변경 없는 풀에 대해 이미 확인한 기본 렌더 해시와
동일 설정 재현 계약을 우선 재사용하고 … 계약이 깨지면 비교 전 handoff. 체크포인트의 텐서와 메타데이터 파일 SHA는
구분한다."

두 모드:
- contract: 기존 풀(변경 없음)으로 24차 rank B(w=0.01)를 --steps 까지 다시 학습해 `_diag/rank_ab_20261125/ckpt/SEL_rank_B_{s}.pt`
  와 텐서 동치(d3.same_state)·파일 SHA 를 각각 적는다. 어긋나면 학습 전 handoff.
- arms: A 풀(빗금)·B 풀(숫자)을 같은 `train_rank_ab.train_arm` 루프로 w=0.01 로 학습한다. 체크포인트 이름은
  SEL_rank_C39{A,B}_{step}.pt. 관문: 두 팔 pool.json 동치(라벨·순서), 캐시에서 변경 없는 행이 원본 풀과 동치·변경 행의
  416 입력이 두 팔에서 다름, 두 팔의 초기 파라미터 SHA 동치.

사용(assets_dev/train, melotts python -B -u):
  contract: confuse_train_39.py --mode contract --pool-a _diag/scale_pool_20261123 --rank _diag/rank_ab_20261125 --steps 1000 --out <새 폴더>
  arms:     confuse_train_39.py --mode arms --pool-a <A 풀> --pool-b <B 풀> --orig _diag/scale_pool_20261123 --rank _diag/rank_ab_20261125 --out <새 폴더>
"""
import argparse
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
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import train_rank_ab as tra
import verify_path_contract_32 as vpc

SEED = tra.SEED
W_AUX = tra.W_AUX


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def tensor_state_sha(path):
    """체크포인트 state 텐서의 SHA(파일 SHA 와 구분 — 메타데이터가 달라도 텐서는 같을 수 있다)."""
    st = torch.load(path, map_location="cpu")["state"]
    h = hashlib.sha256()
    for k in sorted(st):
        h.update(k.encode())
        h.update(np.ascontiguousarray(st[k].numpy()).tobytes())
    return h.hexdigest()


def cache_gate(pa, pb, orig_dir, bake=None):
    """학습에 들어가는 실제 캐시 검증 — 두 팔 pool.json 동치, 변경 없는 행은 원본 풀 픽셀 그대로, 변경 행은 두 팔이 다르고
    그 집합이 굽기 기록(bake39.json)과 같다."""
    n = len(pa.frames_u8)
    same_ab = [i for i in range(n) if np.array_equal(pa.frames_u8[i], pb.frames_u8[i])]
    diff_ab = [i for i in range(n) if i not in set(same_ab)]
    rows_same = pa.rows == pb.rows and len(pb.rows) == n
    box_same = all(pa.rows[i]["gt_box_letterbox"] == pb.rows[i]["gt_box_letterbox"] for i in range(n))
    zo = np.load(orig_dir / "pool_inputs.npz")
    og_f, og_c = zo["frames_u8"], zo["crops"]
    unchanged_ok = sum(bool(np.array_equal(pa.frames_u8[i], og_f[i]) and np.array_equal(pb.frames_u8[i], og_f[i])) for i in same_ab)
    changed_diff_orig = sum(not np.array_equal(pa.frames_u8[i], og_f[i]) and not np.array_equal(pb.frames_u8[i], og_f[i]) for i in diff_ab)
    crops_same = sum(bool(np.array_equal(pa.crops[i], pb.crops[i])) for i in range(n))
    crops_orig_same = sum(bool(np.array_equal(pa.crops[i], og_c[i]) and np.array_equal(pb.crops[i], og_c[i])) for i in range(n))
    res = dict(n=n, rows_identical=rows_same, boxes_identical=box_same, frames_identical_ab=len(same_ab), frames_differ_ab=len(diff_ab),
               unchanged_rows_equal_original=f"{unchanged_ok}/{len(same_ab)}",
               changed_rows_differ_from_original=f"{changed_diff_orig}/{len(diff_ab)}",
               crops_identical_ab=crops_same, crops_differ_ab=n - crops_same, crops_equal_original=crops_orig_same)
    if bake is not None:
        rec = json.loads((bake / "bake39.json").read_text(encoding="utf-8"))
        res["changed_set_equals_bake_record"] = diff_ab == [int(x) for x in rec["changed_indices"]]
    res["passed"] = bool(rows_same and box_same and unchanged_ok == len(same_ab) and changed_diff_orig == len(diff_ab)
                         and len(diff_ab) > 0 and res.get("changed_set_equals_bake_record", True))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("contract", "arms"), required=True)
    ap.add_argument("--pool-a", type=Path, required=True, help="contract 면 기존 풀, arms 면 A 풀(빗금)")
    ap.add_argument("--pool-b", type=Path, help="arms: B 풀(숫자)")
    ap.add_argument("--orig", type=Path, help="arms: 원본 풀(변경 없는 행 대조)")
    ap.add_argument("--bake", type=Path, help="arms: 굽기 출력 폴더(bake39.json — 변경 행 집합 대조)")
    ap.add_argument("--rank", type=Path, required=True, help="24차 rank A/B 폴더")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir()
    dev = args.device
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    from candidate_paths_smoke import set_deterministic
    set_deterministic()
    t0 = time.perf_counter()
    steps = args.steps
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    res = dict(scope="39차 혼동 영역 단일축 A/B 학습(rows 0.30, rank B 코드·aux=0.01 공통)", mode=args.mode, device=dev,
               smoke=steps != tra.DECIDED, design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, steps=steps, aux_weight=W_AUX,
                                                       ckpts=[c for c in tra.CKPTS if c <= steps], decided=tra.DECIDED), arms={})

    if args.mode == "contract":
        pool = cs.Pool(args.pool_a.resolve())
        tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
        plan = d3.make_plan_seeded(tr_idx, steps, SEED)
        shas, info = tra.train_arm("B", W_AUX, pool, plan, out / "ckpt")
        cmp = {str(c): dict(tensor_identical=d3.same_state(torch.load(out / "ckpt" / f"SEL_rank_B_{c}.pt", map_location=dev)["state"],
                                                            torch.load(args.rank / "ckpt" / f"SEL_rank_B_{c}.pt", map_location=dev)["state"]),
                            file_sha_match=shas[c] == hashlib.sha256((args.rank / "ckpt" / f"SEL_rank_B_{c}.pt").read_bytes()).hexdigest(),
                            tensor_sha_new=tensor_state_sha(out / "ckpt" / f"SEL_rank_B_{c}.pt"),
                            tensor_sha_24=tensor_state_sha(args.rank / "ckpt" / f"SEL_rank_B_{c}.pt")) for c in shas}
        res["contract"] = dict(checkpoints=cmp, training=info, init_matches_24th=info["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"])
        res["contract"]["passed"] = bool(cmp and all(v["tensor_identical"] for v in cmp.values()) and res["contract"]["init_matches_24th"])
        res["hash_bindings"] = dict(script_sha256=tra.sha_file(Path(__file__)), train_rank_ab_sha256=tra.sha_file(Path(tra.__file__)),
                                    pool_json_sha256=tra.sha_file(args.pool_a / "pool.json"), pool_inputs_sha256=tra.sha_file(args.pool_a / "pool_inputs.npz"),
                                    pool_grays_sha256=tra.sha_file(args.pool_a / "pool_grays.npz"), rank_ab_json_sha256=tra.sha_file(args.rank / "rank_ab.json"))
        res["seconds"] = round(time.perf_counter() - t0, 1)
        write_json(out / "train39.json", res)
        print(json.dumps(dict(contract=res["contract"]["passed"], init=res["contract"]["init_matches_24th"],
                              ck={k: (v["tensor_identical"], v["file_sha_match"]) for k, v in cmp.items()}, seconds=res["seconds"]),
                         ensure_ascii=False), flush=True)
        if not res["contract"]["passed"]:
            raise SystemExit("재현 계약 깨짐 — 비교 전 handoff (train39.json)")
        return

    # ── arms ──
    gate = dict(rank_b_sha_ok=tra.sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt") == rank["arms"]["B"]["checkpoint_sha256"]["4000"])
    pa, pb = cs.Pool(args.pool_a.resolve()), cs.Pool(args.pool_b.resolve())
    gate["cache"] = cache_gate(pa, pb, args.orig.resolve(), args.bake.resolve() if args.bake else None)
    gate["pool_json_identical"] = tra.sha_file(args.pool_a / "pool.json") == tra.sha_file(args.pool_b / "pool.json")
    gate["passed"] = bool(gate["rank_b_sha_ok"] and gate["cache"]["passed"] and gate["pool_json_identical"])
    res["gate"] = gate
    write_json(out / "train39.json", res)
    print(f"gate {json.dumps(gate, ensure_ascii=False)}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 학습하지 않는다 (train39.json)")

    tr_idx = [r["i"] for r in pa.rows if r["split"] == "train"]
    plan = d3.make_plan_seeded(tr_idx, steps, SEED)
    if steps == tra.DECIDED:
        assert plan == cs.make_plan(tr_idx, tra.DECIDED), "배치 계획이 cs.make_plan 과 다르다"
    inits = {}
    for name, pool in (("C39A", pa), ("C39B", pb)):
        shas, info = tra.train_arm(name, W_AUX, pool, plan, out / "ckpt")
        inits[name] = info["init_params_sha256"]
        res["arms"][name] = dict(training=info, checkpoint_sha256={str(c): v for c, v in shas.items()},
                                 checkpoint_tensor_sha256={str(c): tensor_state_sha(out / "ckpt" / f"SEL_rank_{name}_{c}.pt") for c in shas})
        write_json(out / "train39.json", res)
        print(f"[{name}] init {info['init_params_sha256'][:12]} gate {info['gate_loss_window_means']} aux {info['aux_loss_window_means']}", flush=True)
    res["init_identical"] = dict(arms=inits["C39A"] == inits["C39B"], vs_24th_B=inits["C39A"] == rank["arms"]["B"]["training"]["init_params_sha256"],
                                 train_scene_count=len(tr_idx), plan_first_batch=plan[0])
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev,
                              gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=tra.sha_file(Path(__file__)), train_rank_ab_sha256=tra.sha_file(Path(tra.__file__)),
                                diagnose_w_3seed_sha256=tra.sha_file(Path(d3.__file__)), compare_scale_2k_sha256=tra.sha_file(Path(cs.__file__)),
                                pool_a={k: tra.sha_file(args.pool_a / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                pool_b={k: tra.sha_file(args.pool_b / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                bake39_json_sha256=(tra.sha_file(args.bake / "bake39.json") if args.bake else None),
                                rank_ab_json_sha256=tra.sha_file(args.rank / "rank_ab.json"))
    res["not_claimed"] = ["앱 변경", "채택", "실촬 학습", "게이트·리더 변경", "rows 0.40·lcd·bezel 수준"]
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "train39.json", res)
    print(json.dumps(dict(init=res["init_identical"], seconds=res["seconds"],
                          shas={k: {c: v[:12] for c, v in a["checkpoint_sha256"].items() if c in ("2000", "4000")} for k, a in res["arms"].items()},
                          sha256=tra.sha_file(out / "train39.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
