"""43차 — A(25차 rank B) 기존 캐시·4K 체크포인트 재사용 동치 관문 (2026-11-26, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 00:02 지시(원문):
"25차 A의 기존 4K 체크포인트는 학습 시작 전 원본 캐시 SHA·코드 경로·설정·계획·시드의 동치가 확인되면 그대로 재사용하고
동일 학습을 다시 돌리지 않는다. 확인되지 않으면 추측으로 비교하지 말고 어느 지점이 다른지 handoff."

확인 것(사전 등록 카드 note 2026-11-26 00:07):
  ① 원본 캐시 3종(pool.json·pool_inputs.npz·pool_grays.npz) SHA = 9차 기록(scale_2k.json hash_bindings), 24차 관문·39차 계약 기록과 같은 값
  ② 학습 코드 경로 — train_rank_ab 의 로컬 import 폐합 전체(재귀). 기록에 해시가 있는 파일은 대조, 없는 파일은
     39차 재현 계약 실행 시각보다 수정 시각(mtime)이 앞서는지로 본다(계약이 그때의 폐합 전체를 움직여 24차 체크포인트를 재현했다).
     체크포인트 4K 파일 SHA = 24차 기록, 초기 파라미터 SHA = 24차 B·계약·39차 두 팔
  ③ 설정 aux 0.01·4,000스텝·시드 20261123·batch·lr·ckpts = 24차 design
  ④ 배치 계획 d3.make_plan_seeded == cs.make_plan, 첫 배치 = 39차 기록, 훈련 장면 1,585
  ⑤ 시드 + 39차 재현 계약 통과(250/500/1000 텐서·파일 동치)·계약의 첫 4창 손실 평균 = 24차 B 의 첫 4창

사용(assets_dev/train, melotts python -B -u):
  zoom_a_gate_43.py --pool _diag/scale_pool_20261123 --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123
      --contract _diag/confuse_39_contract_20261125 --train39 _diag/confuse_39_train_20261125 --out <json 경로>
"""
import argparse
import ast
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch

import compare_scale_2k as cs
import diagnose_w_3seed as d3
import train_rank_ab as tra

HERE = Path(__file__).resolve().parent
ROOT = "train_rank_ab"


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_state_sha(path):
    st = torch.load(path, map_location="cpu")["state"]
    h = hashlib.sha256()
    for k in sorted(st):
        h.update(k.encode())
        h.update(__import__("numpy").ascontiguousarray(st[k].numpy()).tobytes())
    return h.hexdigest()


def local_closure(root):
    """root 모듈부터 로컬 import 를 재귀로 모은다(정적, import 실행 없음). 이름순."""
    seen, stack = set(), [root]
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        p = HERE / f"{m}.py"
        if not p.exists():
            continue
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for n in names:
                b = n.split(".")[0]
                if (HERE / f"{b}.py").exists():
                    stack.append(b)
    return sorted(seen)


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--rank", type=Path, required=True, help="24차 rank A/B 폴더")
    ap.add_argument("--run", type=Path, required=True, help="9차 실행(scale_2k.json)")
    ap.add_argument("--contract", type=Path, required=True, help="39차 재현 계약 폴더(train39.json)")
    ap.add_argument("--train39", type=Path, required=True, help="39차 학습 폴더(train39.json)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rank, prev = load(args.rank / "rank_ab.json"), load(args.run / "scale_2k.json")
    con, t39 = load(args.contract / "train39.json"), load(args.train39 / "train39.json")
    contract_time = (args.contract / "train39.json").stat().st_mtime

    # ① 원본 캐시 3종
    files = (("pool_json_sha256", "pool.json"), ("pool_inputs_sha256", "pool_inputs.npz"), ("pool_grays_sha256", "pool_grays.npz"))
    pool_files = {}
    for k, f in files:
        now = sha_file(args.pool / f)
        pool_files[k] = dict(file=f, recorded_9th=prev["hash_bindings"][k], recorded_24th=None if k not in rank["hash_bindings"] else rank["hash_bindings"][k],
                             recorded_contract=con["hash_bindings"][k], now=now, ok=now == prev["hash_bindings"][k] == con["hash_bindings"][k])
    pool_files["rank_gate_pool_files_ok_24th"] = bool(rank["gate"]["pool_files_ok"])
    # ② 코드 경로 — 폐합 전체
    rec9 = {k[: -len("_sha256")]: v for k, v in prev["hash_bindings"].items() if k.endswith("_sha256")}
    rec24 = {k[: -len("_sha256")]: v for k, v in rank["hash_bindings"].items() if k.endswith("_sha256")}
    rec24["train_rank_ab"] = rank["hash_bindings"]["script_sha256"]
    recC = {k[: -len("_sha256")]: v for k, v in con["hash_bindings"].items() if k.endswith("_sha256")}
    rec39 = {k[: -len("_sha256")]: v for k, v in t39["hash_bindings"].items() if k.endswith("_sha256")}
    code = {}
    for m in local_closure(ROOT):
        p = HERE / f"{m}.py"
        now, mt = sha_file(p), p.stat().st_mtime
        rec = {n: r[m] for n, r in (("9th", rec9), ("24th", rec24), ("contract", recC), ("train39", rec39)) if m in r}
        if rec:
            state = "recorded_equal" if all(v == now for v in rec.values()) else "RECORDED_DIFFERS"
        else:
            state = "unrecorded_mtime_before_contract" if mt <= contract_time else "UNRECORDED_MODIFIED_AFTER_CONTRACT"
        code[m] = dict(sha256=now, mtime=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt)), recorded=rec, state=state)
    ck = args.rank / "ckpt" / "SEL_rank_B_4000.pt"
    ckpts = {s: dict(recorded=rank["arms"]["B"]["checkpoint_sha256"][str(s)], now=sha_file(args.rank / "ckpt" / f"SEL_rank_B_{s}.pt")) for s in (250, 500, 1000, 2000, 4000)}
    for s, v in ckpts.items():
        v["ok"] = v["recorded"] == v["now"]
    ckpt = dict(file="SEL_rank_B_4000.pt", file_sha256=ckpts[4000]["now"], tensor_sha256=tensor_state_sha(ck), ok=ckpts[4000]["ok"], all=ckpts)
    inits = dict(recorded_24th_B=rank["arms"]["B"]["training"]["init_params_sha256"], contract=con["contract"]["training"]["init_params_sha256"],
                 train39_A=t39["arms"]["C39A"]["training"]["init_params_sha256"], train39_B=t39["arms"]["C39B"]["training"]["init_params_sha256"])
    init = dict(inits, ok=bool(len(set(inits.values())) == 1 and t39["init_identical"]["vs_24th_B"]))
    # ③ 설정
    design = rank["design"]
    settings = dict(seed=dict(recorded=design["seed"], now=tra.SEED), steps=dict(recorded=design["steps"], now=tra.DECIDED),
                    batch=dict(recorded=design["batch"], now=cs.BATCH), lr=dict(recorded=design["lr"], now=cs.LR),
                    aux_weight=dict(recorded=rank["arms"]["B"]["training"]["aux_weight"], prereg=rank["gate"]["prereg_weights"]["B"], now=tra.W_AUX),
                    ckpts=dict(recorded=design["ckpts"], now=list(tra.CKPTS)))
    settings["ok"] = bool(settings["seed"]["recorded"] == settings["seed"]["now"] == 20261123
                          and settings["steps"]["recorded"] == settings["steps"]["now"] == design["decided"] == 4000
                          and settings["batch"]["recorded"] == settings["batch"]["now"] == 8
                          and abs(settings["lr"]["recorded"] - settings["lr"]["now"]) < 1e-12
                          and settings["aux_weight"]["recorded"] == settings["aux_weight"]["prereg"] == settings["aux_weight"]["now"] == 0.01
                          and list(settings["ckpts"]["recorded"]) == settings["ckpts"]["now"])
    # ④ 배치 계획
    pool = cs.Pool(args.pool.resolve())
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    plan = d3.make_plan_seeded(tr_idx, tra.DECIDED, tra.SEED)
    plan_c = dict(n_rows=len(pool.rows), n_train=len(tr_idx), batches=len(plan), seeded_equals_make_plan=bool(plan == cs.make_plan(tr_idx, tra.DECIDED)),
                  first_batch=plan[0], first_batch_equals_train39=bool(plan[0] == t39["init_identical"]["plan_first_batch"]),
                  n_train_equals_train39=bool(len(tr_idx) == t39["init_identical"]["train_scene_count"]),
                  plan_sha256=hashlib.sha256(json.dumps(plan).encode()).hexdigest())
    plan_c["ok"] = bool(plan_c["seeded_equals_make_plan"] and plan_c["first_batch_equals_train39"] and plan_c["n_train_equals_train39"] and plan_c["batches"] == 4000)
    # ⑤ 시드 + 39차 재현 계약
    w24 = rank["arms"]["B"]["training"]
    contract = dict(passed=con["contract"]["passed"], init_matches_24th=con["contract"]["init_matches_24th"],
                    checkpoints={k: dict(tensor_identical=v["tensor_identical"], file_sha_match=v["file_sha_match"]) for k, v in con["contract"]["checkpoints"].items()},
                    first4_window_means_equal_24th_B=bool(con["contract"]["training"]["gate_loss_window_means"] == w24["gate_loss_window_means"][:4]
                                                          and con["contract"]["training"]["size_loss_window_means"] == w24["size_loss_window_means"][:4]
                                                          and con["contract"]["training"]["aux_loss_window_means"] == w24["aux_loss_window_means"][:4]),
                    contract_train_rank_ab_equals_now=bool(recC["train_rank_ab"] == code["train_rank_ab"]["sha256"]))
    contract["ok"] = bool(contract["passed"] and contract["init_matches_24th"]
                          and all(v["tensor_identical"] and v["file_sha_match"] for v in contract["checkpoints"].values())
                          and contract["first4_window_means_equal_24th_B"] and contract["contract_train_rank_ab_equals_now"])
    GOOD = ("recorded_equal", "unrecorded_mtime_before_contract")
    checks = dict(pool_files=all(v["ok"] for k, v in pool_files.items() if isinstance(v, dict)),
                  code=all(v["state"] in GOOD for v in code.values()), checkpoint=ckpt["ok"], init=init["ok"], settings=settings["ok"], plan=plan_c["ok"],
                  contract=contract["ok"])
    res = dict(scope="43차 — A(25차 rank B) 기존 캐시·4K 체크포인트 재사용 동치 관문(무학습)", passed=bool(all(checks.values())), checks=checks,
               pool_files=pool_files, code=code, code_states=dict(Counter(v["state"] for v in code.values())),
               code_flagged={m: v for m, v in code.items() if v["state"] not in GOOD}, checkpoint=ckpt, init=init, settings=settings, plan=plan_c,
               contract=contract, contract_run=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(contract_time)),
               reuse_if_passed="A = _diag/rank_ab_20261125/ckpt/SEL_rank_B_4000.pt 그대로(재학습 없음)", script_sha256=sha_file(Path(__file__)))
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(passed=res["passed"], checks=checks, pool_files={k: v["ok"] for k, v in pool_files.items() if isinstance(v, dict)},
                          code_states=res["code_states"], code_flagged=list(res["code_flagged"]), ckpt=ckpt["ok"], ckpt_sha=ckpt["file_sha256"][:12],
                          init=init["ok"], settings=settings["ok"], plan=plan_c, contract=contract["ok"], contract_run=res["contract_run"]), ensure_ascii=False), flush=True)
    if not res["passed"]:
        raise SystemExit("A 재사용 동치 관문 미통과 — 어느 지점이 다른지 handoff")


if __name__ == "__main__":
    main()
