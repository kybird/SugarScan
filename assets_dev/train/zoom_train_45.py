"""45차 — 혼합 줌 팔 학습 (2026-11-26). A = 24차 rank B 4K 재사용(재학습 없음), 43차 전체 확대 팔(Z43B)은 보존 결과.

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 09:14 RESUMED(원문):
"25차 REF와 43차 전체 확대 팔은 보존된 결과를 쓰고, 새 혼합 팔 1개만 43차와 동일한 초기값·순서·시드 20261123·aux=.01·4K·고정 r5k·게이트로
학습/평가한다. … 장애가 생기면 원인을 고쳐 재시도하고, 실제 학습·평가를 막는 경우에만 handoff 한다."

관문(학습 전, 전부 내용 해시·기록 대조):
  ① A 재사용 — 원본 캐시 3종 SHA = 9차 기록, A 4K 파일 SHA = 24차 기록, 학습 코드 6개 파일 SHA = 기록, train_rank_ab 의 로컬 import 폐합
     해시 = 43차 관문 기록 스냅샷, 39차 재현 계약 통과.
  ② 혼합 캐시 기록 — mix45.json passed·전량, 산출 3종·원본·43차 확대 캐시 SHA = 기록(원본 = 9차 기록, 확대 = 굽기 기록), 배정 매니페스트 SHA.
  ③ 실제 학습 입력(cs.Pool) — 배정을 같은 규칙으로 다시 계산해 매니페스트와 동치, 행 식별 필드 전 행 동치, A 배정 행은 원본과·B 배정 행은
     43차 확대 캐시와 행·프레임·크롭·회색·획 좌표가 같음, val 행은 전부 A 이고 원본과 같음, 원본과 달라진 행은 B 배정 안에만.
  ④ 배치 계획 make_plan_seeded == make_plan, 첫 배치 = 39차 기록. 학습 뒤 초기 파라미터 SHA = 24차 B 기록.

사용(assets_dev/train, melotts python -B -u): zoom_train_45.py --orig _diag/scale_pool_20261123 --zoomb _diag/zoom_43_bake_b_20261126/B
    --mix <혼합 폴더> --rank _diag/rank_ab_20261125 --run _diag/scale_2k_20261123 --contract _diag/confuse_39_contract_20261125
    --train39 _diag/confuse_39_train_20261125 --gate43 _diag/zoom_43_20261126 --out <새 폴더> [--steps N]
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
import diagnose_w_3seed as d3
import train_rank_ab as tra
import verify_path_contract_32 as vpc
from zoom_a_gate_43 import local_closure

HERE = Path(__file__).resolve().parent
SEED, W_AUX = tra.SEED, tra.W_AUX
NAME = "Z45M"
TAG = "zoom45:"
IDENT = ("i", "seed", "value", "digit_n", "min_sep", "frozen", "protected127", "profile", "family", "inverted", "bezel", "c_deg", "seg_axis",
         "label_kinds", "split", "near_group", "value_seen_in_train")
CODE6 = (("train_rank_ab", "24th"), ("diagnose_w_3seed", "24th"), ("compare_scale_2k", "24th"), ("diagnose_selector_wide_ab", "24th"),
         ("candidate_paths_smoke", "9th"), ("compare_ab_real_path", "9th"))
PK = {"pool.json": "pool_json_sha256", "pool_inputs.npz": "pool_inputs_sha256", "pool_grays.npz": "pool_grays_sha256"}   # 파일명 → 9차 기록 키


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_state_sha(path):
    st = torch.load(path, map_location="cpu")["state"]
    h = hashlib.sha256()
    for k in sorted(st):
        h.update(k.encode())
        h.update(np.ascontiguousarray(st[k].numpy()).tobytes())
    return h.hexdigest()


def assign_again(rows):
    """Codex 규칙 그대로 다시 계산 — 훈련 행만 프로파일별 sha256('zoom45:'+seed) 오름차순 앞 floor(n/2) 이 B."""
    by = {}
    for i, r in enumerate(rows):
        if r["split"] == "train":
            by.setdefault(r["profile"], []).append(i)
    out = ["A"] * len(rows)
    for p in by:
        idx = sorted(by[p], key=lambda i: (hashlib.sha256(f"{TAG}{rows[i]['seed']}".encode()).hexdigest(), rows[i]["seed"]))
        for i in idx[:len(idx) // 2]:
            out[i] = "B"
    return out


def same_row(p, q, i):
    return bool(p.rows[i] == q.rows[i] and np.array_equal(p.frames_u8[i], q.frames_u8[i]) and np.array_equal(p.crops[i], q.crops[i])
                and np.array_equal(p.strokes(i)[0], q.strokes(i)[0]) and np.array_equal(p.strokes(i)[1], q.strokes(i)[1])
                and np.array_equal(p.gray(i), q.gray(i)))


def cache_gate(pa, pb, pm, mix):
    """③ — 학습이 실제로 읽는 cs.Pool 배열로 배정 캐시와 대조."""
    n = len(pm.frames_u8)
    rec = json.loads((mix / "mix45.json").read_text(encoding="utf-8"))
    asg = assign_again(pm.rows)
    man = {int(r["i"]): r["source"] for r in json.loads((mix / "mix45_assignment.json").read_text(encoding="utf-8"))["rows"]}
    ident_bad = [i for i in range(n) if any(pa.rows[i][k] != pm.rows[i][k] for k in IDENT)]
    a_bad = [i for i in range(n) if asg[i] == "A" and not same_row(pa, pm, i)]
    b_bad = [i for i in range(n) if asg[i] == "B" and not same_row(pb, pm, i)]
    val = [i for i in range(n) if pa.rows[i]["split"] != "train"]
    changed = [i for i in range(n) if not (pm.rows[i] == pa.rows[i] and np.array_equal(pm.frames_u8[i], pa.frames_u8[i]))]
    return dict(n=n, assignment_equals_manifest=bool(asg == [man[i] for i in range(n)]), assigned_B=asg.count("B"),
                identity_fields_equal_all_rows=not ident_bad, identity_bad=ident_bad[:8],
                A_rows_equal_original=f"{n - asg.count('B') - len(a_bad)}/{n - asg.count('B')}", A_bad=a_bad[:8],
                B_rows_equal_zoom43_cache=f"{asg.count('B') - len(b_bad)}/{asg.count('B')}", B_bad=b_bad[:8],
                val_rows_all_A_and_original=bool(all(asg[i] == "A" and same_row(pa, pm, i) for i in val)), n_val=len(val),
                changed_rows_vs_original=len(changed), changed_inside_B_only=bool(all(asg[i] == "B" for i in changed)),
                changed_outside_B=[i for i in changed if asg[i] != "B"][:8], mix_record_changed=rec.get("changed_rows_vs_original"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--orig", type=Path, required=True, help="원본 풀(= A)")
    ap.add_argument("--zoomb", type=Path, required=True, help="43차 확대 캐시 B 폴더")
    ap.add_argument("--mix", type=Path, required=True, help="45차 혼합 폴더(M/ · mix45.json · mix45_assignment.json)")
    ap.add_argument("--rank", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--train39", type=Path, required=True)
    ap.add_argument("--gate43", type=Path, required=True)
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
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    con = json.loads((args.contract / "train39.json").read_text(encoding="utf-8"))
    t39 = json.loads((args.train39 / "train39.json").read_text(encoding="utf-8"))
    g43 = json.loads((args.gate43 / "gate_a_reuse.json").read_text(encoding="utf-8"))
    mix = json.loads((args.mix / "mix45.json").read_text(encoding="utf-8"))
    res = dict(scope="45차 혼합 줌 팔 학습 — rank B 코드·aux=0.01, A 는 24차 rank B 4K 재사용·Z43B 은 보존 결과", device=dev, smoke=steps != tra.DECIDED,
               design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, steps=steps, aux_weight=W_AUX, ckpts=[c for c in tra.CKPTS if c <= steps], decided=tra.DECIDED), arms={})
    # ① A 재사용 — 관문 당시 스냅샷과 지금이 같은가(내용 해시만)
    now = lambda name: sha_file(HERE / f"{name}.py")
    rec24 = {k[: -len("_sha256")]: v for k, v in rank["hash_bindings"].items() if k.endswith("_sha256")}
    rec24["train_rank_ab"] = rank["hash_bindings"]["script_sha256"]
    rec9 = {k[: -len("_sha256")]: v for k, v in prev["hash_bindings"].items() if k.endswith("_sha256")}
    code6 = {m: dict(recorded=(rec24[m] if r == "24th" else rec9[m]), now=now(m), ok=(rec24[m] if r == "24th" else rec9[m]) == now(m)) for m, r in CODE6}
    closure = {m: dict(snapshot=g43["code"][m]["sha256"], now=sha_file(HERE / f"{m}.py")) for m in local_closure("train_rank_ab")}
    closure_changed = [m for m, v in closure.items() if v["snapshot"] != v["now"]]
    a_ck = args.rank / "ckpt" / "SEL_rank_B_4000.pt"
    a_reuse = dict(pool3_ok=all(sha_file(args.orig / f) == prev["hash_bindings"][k] for k, f in (("pool_json_sha256", "pool.json"), ("pool_inputs_sha256", "pool_inputs.npz"), ("pool_grays_sha256", "pool_grays.npz"))),
                   code6_ok=all(v["ok"] for v in code6.values()), a_ckpt_sha_ok=sha_file(a_ck) == rank["arms"]["B"]["checkpoint_sha256"]["4000"],
                   a_tensor_sha256=tensor_state_sha(a_ck), closure_modules=len(closure), closure_changed_since_gate=closure_changed,
                   contract_passed=bool(con["contract"]["passed"] and all(v["tensor_identical"] and v["file_sha_match"] for v in con["contract"]["checkpoints"].values())))
    a_reuse["ok"] = bool(a_reuse["pool3_ok"] and a_reuse["code6_ok"] and a_reuse["a_ckpt_sha_ok"] and not closure_changed and a_reuse["contract_passed"])
    # ② 혼합 캐시 기록
    hb = mix["hash_bindings"]
    m_files = {k: dict(recorded=hb["M"][k], now=sha_file(args.mix / "M" / k), ok=sha_file(args.mix / "M" / k) == hb["M"][k]) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")}
    canon = (args.mix / "mix45_assignment.json").read_bytes()
    m_rec = dict(files=m_files, mix_passed=bool(mix["verify"]["passed"]), mix_full=bool(mix["n_train"] == 1585 and mix["n_val"] == 280 and mix["tag"] == TAG),
                 sources_ok=bool(all(hb["orig"][k] == prev["hash_bindings"][PK[k]] for k in PK)
                                  and all(sha_file(args.zoomb / k) == hb["zoomb"][k] for k in PK)),
                 manifest_sha_ok=bool(hashlib.sha256(canon).hexdigest() == mix["manifest"]["assignment_sha256"]),
                 assigned_B=mix["assigned_B"], changed_rows_vs_original=mix["changed_rows_vs_original"])
    m_rec["ok"] = bool(all(v["ok"] for v in m_files.values()) and m_rec["mix_passed"] and m_rec["mix_full"] and m_rec["sources_ok"] and m_rec["manifest_sha_ok"])
    gate = dict(a_reuse=a_reuse, mix_cache=m_rec, code6=code6)
    res["gate"] = gate
    write_json(out / "train45.json", res)
    print(f"gate(1) a_reuse={a_reuse['ok']} mix_cache={m_rec['ok']} closure_changed={closure_changed}", flush=True)
    if not (a_reuse["ok"] and m_rec["ok"]):
        raise SystemExit("관문 미통과(기록 대조) — 학습하지 않는다 (train45.json)")
    # ③ 실제 학습 입력
    pa, pb, pm = cs.Pool(args.orig.resolve()), cs.Pool(args.zoomb.resolve()), cs.Pool(args.mix.resolve() / "M")
    gate["cache"] = cache_gate(pa, pb, pm, args.mix.resolve())
    # ④ 배치 계획
    tr_idx = [r["i"] for r in pm.rows if r["split"] == "train"]
    plan = d3.make_plan_seeded(tr_idx, steps, SEED)
    gate["plan"] = dict(n_train=len(tr_idx), seeded_equals_make_plan=bool(plan == cs.make_plan(tr_idx, steps)), first_batch=plan[0],
                        first_batch_equals_train39=bool(plan[0] == t39["init_identical"]["plan_first_batch"]))
    c = gate["cache"]
    gate["passed"] = bool(c["assignment_equals_manifest"] and c["identity_fields_equal_all_rows"] and c["A_rows_equal_original"].split("/")[0] == c["A_rows_equal_original"].split("/")[1]
                          and c["B_rows_equal_zoom43_cache"].split("/")[0] == c["B_rows_equal_zoom43_cache"].split("/")[1] and c["val_rows_all_A_and_original"]
                          and c["changed_inside_B_only"] and gate["plan"]["seeded_equals_make_plan"] and gate["plan"]["first_batch_equals_train39"])
    res["gate"] = gate
    write_json(out / "train45.json", res)
    print(f"gate(2) cache={c['assignment_equals_manifest']} A={c['A_rows_equal_original']} B={c['B_rows_equal_zoom43_cache']} val={c['val_rows_all_A_and_original']} "
          f"changed={c['changed_rows_vs_original']} insideB={c['changed_inside_B_only']} plan={gate['plan']} passed={gate['passed']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("캐시·계획 관문 미통과 — 학습하지 않는다 (train45.json)")
    shas, info = tra.train_arm(NAME, W_AUX, pm, plan, out / "ckpt")
    res["arms"][NAME] = dict(training=info, checkpoint_sha256={str(c): v for c, v in shas.items()},
                             checkpoint_tensor_sha256={str(c): tensor_state_sha(out / "ckpt" / f"SEL_rank_{NAME}_{c}.pt") for c in shas})
    res["init_identical"] = dict(vs_24th_B=info["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"], train_scene_count=len(tr_idx), plan_first_batch=plan[0])
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), train_rank_ab_sha256=now("train_rank_ab"), diagnose_w_3seed_sha256=now("diagnose_w_3seed"),
                                compare_scale_2k_sha256=now("compare_scale_2k"), zoom_a_gate_43_sha256=now("zoom_a_gate_43"),
                                orig={k: sha_file(args.orig / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                zoomb={k: sha_file(args.zoomb / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                mix={k: sha_file(args.mix / "M" / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                mix45_json_sha256=sha_file(args.mix / "mix45.json"), assignment_sha256=hashlib.sha256(canon).hexdigest(),
                                rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"))
    res["not_claimed"] = ["앱 변경", "채택", "실촬 학습", "게이트·리더 변경", "다른 혼합 비율·시드·문턱", "A·Z43B 재학습"]
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "train45.json", res)
    print(json.dumps(dict(init=res["init_identical"], seconds=res["seconds"], shas={c: v[:12] for c, v in res["arms"][NAME]["checkpoint_sha256"].items() if c in ("2000", "4000")},
                          gate=info["gate_loss_window_means"], aux=info["aux_loss_window_means"], sha256=sha_file(out / "train45.json")), ensure_ascii=False), flush=True)
    if not res["init_identical"]["vs_24th_B"]:
        raise SystemExit("초기 파라미터가 24차 B 와 다르다 — 비교 전 handoff")


if __name__ == "__main__":
    main()
