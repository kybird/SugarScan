"""43차 — 합성 촬영 배율(줌) 상향 B 팔 학습 (2026-11-26). A = 24차 rank B 4K 를 그대로 재사용(재학습 없음).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 00:02 지시(원문):
"양팔 동일 초기상태·시드 20261123·배치·증강·aux=.01·optimizer·4,000스텝이다."
Codex 2026-11-26 00:22(원문): "기존 4K 대조군은 그대로 쓰고 재학습하지 않는다. B 생성에는 현 synth_panel.py 파일 SHA를 바인딩하고, B 렌더에서
줌 외 변경 또는 실패 시 A 행을 쓰는 계약은 유지한다." … "캐시 학습 관문에 생성기 파일 전체 SHA 동일 조건은 두지 않는다. 파일 시간은 근거로 쓰지 않는다."

관문(학습 전, 전부 내용 해시·기록 대조 — 파일 수정 시각은 쓰지 않는다):
  ① A 재사용 — 원본 캐시 3종 SHA = 9차 기록, A 4K 파일 SHA·초기 파라미터 SHA = 24차 기록, 학습 코드 6개 파일 SHA = 기록(4개는 24차·2개는 9차),
     train_rank_ab 의 로컬 import 폐합 전체 SHA = 43차 관문 기록(gate_a_reuse.json) 스냅샷 — 관문과 학습 사이에 폐합 파일이 바뀌지 않았는지.
  ② B 캐시 — 파일 3종 SHA = 굽기 기록, 굽기 기록 passed·전량(스모크 아님)·선택 1,585, synth_panel.py SHA = 굽기 기록(B 를 구운 파일).
  ③ cs.Pool 로 읽은 실제 학습 입력 — 행 식별 필드 전 행 동치, 안 바뀐 행은 행·프레임·크롭·썸네일·회색·획 좌표가 원본과 동치,
     바뀐 행 집합 = 굽기 기록, 바뀐 행은 전부 train 이고 gt_box_letterbox = box*r+(dx,dy)·획 좌표 길이 = stroke_px·(identical 제외)프레임이 원본과 다름.
  ④ 배치 계획 make_plan_seeded == make_plan, 첫 배치 = 39차 기록.
학습 뒤 초기 파라미터 SHA = 24차 B 기록.

사용(assets_dev/train, melotts python -B -u): zoom_train_43.py --pool-a _diag/scale_pool_20261123 --bake <굽기 폴더> --rank _diag/rank_ab_20261125
    --run _diag/scale_2k_20261123 --contract _diag/confuse_39_contract_20261125 --train39 _diag/confuse_39_train_20261125
    --gate43 _diag/zoom_43_20261126 --out <새 폴더> [--steps N]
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
NAME = "Z43B"
IDENT = ("i", "seed", "value", "digit_n", "min_sep", "frozen", "protected127", "profile", "family", "inverted", "bezel", "c_deg", "seg_axis",
         "label_kinds", "split", "near_group", "value_seen_in_train")
CODE6 = (("train_rank_ab", "24th"), ("diagnose_w_3seed", "24th"), ("compare_scale_2k", "24th"), ("diagnose_selector_wide_ab", "24th"),
         ("candidate_paths_smoke", "9th"), ("compare_ab_real_path", "9th"))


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


def cache_gate(pa, pb, bake):
    """③ — 학습이 실제로 읽는 cs.Pool 배열로 원본 대조."""
    n = len(pa.frames_u8)
    used = [int(x) for x in bake["changed_indices"]]
    used_set = set(used)
    recs = {int(k): v for k, v in bake["records"].items()}
    ident_bad = [i for i in range(n) if any(pa.rows[i][k] != pb.rows[i][k] for k in IDENT)]
    same = [i for i in range(n) if i not in used_set]
    same_bad = [i for i in same if pa.rows[i] != pb.rows[i] or not (np.array_equal(pa.frames_u8[i], pb.frames_u8[i]) and np.array_equal(pa.crops[i], pb.crops[i])
                                                                     and np.array_equal(pa.gray(i), pb.gray(i))
                                                                     and np.array_equal(pa.strokes(i)[0], pb.strokes(i)[0]) and np.array_equal(pa.strokes(i)[1], pb.strokes(i)[1]))]
    ch_bad = []
    for i in used:
        rr, a, b = pb.rows[i], pa.rows[i], pb.rows[i]
        seg = pb.strokes(i)
        if (rr["split"] != "train" or rr["value"] != a["value"] or rr["gt_box_letterbox"] != [b["gt_box_orig"][0] * b["letterbox"]["r"] + b["letterbox"]["dx"], b["gt_box_orig"][1] * b["letterbox"]["r"] + b["letterbox"]["dy"],
                                                                                              b["gt_box_orig"][2] * b["letterbox"]["r"] + b["letterbox"]["dx"], b["gt_box_orig"][3] * b["letterbox"]["r"] + b["letterbox"]["dy"]]
                or len(seg[0]) != rr["stroke_px"] or any(pa.rows[i][k] != rr[k] for k in IDENT)
                or (recs[i]["category"] != "no_zoom_effect:identical" and np.array_equal(pa.frames_u8[i], pb.frames_u8[i]))):
            ch_bad.append(i)
    differing = [i for i in range(n) if not np.array_equal(pa.frames_u8[i], pb.frames_u8[i]) or pa.rows[i] != pb.rows[i] or not np.array_equal(pa.gray(i), pb.gray(i))]
    return dict(n=n, identity_fields_equal_all_rows=not ident_bad, identity_bad=ident_bad[:8],
                unchanged_rows_equal_original=f"{len(same) - len(same_bad)}/{len(same)}", unchanged_bad=same_bad[:8],
                used_equals_bake_record=bool(used == [int(x) for x in bake["changed_indices"]] and all(recs[i]["used"] for i in used)),
                differing_rows_all_used=bool(set(differing) <= used_set), differing_rows_outside_used=[i for i in differing if i not in used_set][:8], used=len(used),
                used_rows_consistent=f"{len(used) - len(ch_bad)}/{len(used)}", used_bad=ch_bad[:8],
                val_rows_unchanged=all(i in same for i in range(n) if pa.rows[i]["split"] != "train"),
                frames_differing_from_original=sum(not np.array_equal(pa.frames_u8[i], pb.frames_u8[i]) for i in range(n)),
                grays_differing_from_original=sum(not np.array_equal(pa.gray(i), pb.gray(i)) for i in range(n)),
                passed=bool(not ident_bad and not same_bad and not ch_bad and set(differing) <= used_set))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool-a", type=Path, required=True, help="원본 풀(= A)")
    ap.add_argument("--bake", type=Path, required=True, help="43차 굽기 폴더(B/ · bake43.json)")
    ap.add_argument("--rank", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--contract", type=Path, required=True)
    ap.add_argument("--train39", type=Path, required=True)
    ap.add_argument("--gate43", type=Path, required=True, help="43차 A 재사용 관문 폴더(gate_a_reuse.json)")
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
    bake = json.loads((args.bake / "bake43.json").read_text(encoding="utf-8"))
    res = dict(scope="43차 합성 촬영 배율(줌) 상향 B 팔 학습 — rank B 코드·aux=0.01, A 는 24차 rank B 4K 재사용", device=dev, smoke=steps != tra.DECIDED,
               design=dict(seed=SEED, batch=cs.BATCH, lr=cs.LR, steps=steps, aux_weight=W_AUX, ckpts=[c for c in tra.CKPTS if c <= steps], decided=tra.DECIDED), arms={})
    # ① A 재사용 — 관문 당시 스냅샷과 지금이 같은가(내용 해시만)
    now = lambda name: sha_file(HERE / f"{name}.py")
    rec24 = {k[: -len("_sha256")]: v for k, v in rank["hash_bindings"].items() if k.endswith("_sha256")}
    rec24["train_rank_ab"] = rank["hash_bindings"]["script_sha256"]
    rec9 = {k[: -len("_sha256")]: v for k, v in prev["hash_bindings"].items() if k.endswith("_sha256")}
    code6 = {m: dict(recorded=(rec24[m] if r == "24th" else rec9[m]), now=now(m), ok=(rec24[m] if r == "24th" else rec9[m]) == now(m)) for m, r in CODE6}
    closure = {m: dict(snapshot=g43["code"][m]["sha256"], now=sha_file(HERE / f"{m}.py")) for m in local_closure("train_rank_ab")}
    closure_changed = [m for m, v in closure.items() if v["snapshot"] != v["now"]]
    pool3 = {k: dict(recorded=prev["hash_bindings"][k], now=sha_file(args.pool_a / f), ok=sha_file(args.pool_a / f) == prev["hash_bindings"][k])
             for k, f in (("pool_json_sha256", "pool.json"), ("pool_inputs_sha256", "pool_inputs.npz"), ("pool_grays_sha256", "pool_grays.npz"))}
    a_ck = args.rank / "ckpt" / "SEL_rank_B_4000.pt"
    a_reuse = dict(pool3_ok=all(v["ok"] for v in pool3.values()), code6_ok=all(v["ok"] for v in code6.values()),
                   a_ckpt_sha_ok=sha_file(a_ck) == rank["arms"]["B"]["checkpoint_sha256"]["4000"],
                   a_tensor_sha256=tensor_state_sha(a_ck), closure_modules=len(closure), closure_changed_since_gate=closure_changed,
                   contract_passed=bool(con["contract"]["passed"] and all(v["tensor_identical"] and v["file_sha_match"] for v in con["contract"]["checkpoints"].values())),
                   gate43_record_passed=g43["passed"], gate43_code_states=g43["code_states"])
    a_reuse["ok"] = bool(a_reuse["pool3_ok"] and a_reuse["code6_ok"] and a_reuse["a_ckpt_sha_ok"] and not closure_changed and a_reuse["contract_passed"])
    # ② B 캐시 기록
    b_files = {k: dict(recorded=bake["hash_bindings"]["B"][k], now=sha_file(args.bake / "B" / k), ok=sha_file(args.bake / "B" / k) == bake["hash_bindings"]["B"][k])
               for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")}
    b_rec = dict(files=b_files, bake_passed=bool(bake["passed"]), bake_full=bool(not bake["smoke"] and bake["selected"] == 1585 and bake["composition"]["n_train"] == 1585),
                 synth_panel_sha256=sha_file(HERE / "synth_panel.py"), synth_panel_equals_bake=sha_file(HERE / "synth_panel.py") == bake["hash_bindings"]["scripts"]["synth_panel.py"],
                 used=bake.get("used"), of=bake.get("selected"))
    b_rec["ok"] = bool(all(v["ok"] for v in b_files.values()) and b_rec["bake_passed"] and b_rec["bake_full"] and b_rec["synth_panel_equals_bake"])
    gate = dict(a_reuse=a_reuse, b_cache=b_rec)
    res["gate"] = gate
    write_json(out / "train43.json", res)
    print(f"gate(1) a_reuse={a_reuse['ok']} b_cache={b_rec['ok']} closure_changed={closure_changed}", flush=True)
    if not (a_reuse["ok"] and b_rec["ok"]):
        raise SystemExit("관문 미통과(기록 대조) — 학습하지 않는다 (train43.json)")
    # ③ 실제 학습 입력
    pa, pb = cs.Pool(args.pool_a.resolve()), cs.Pool(args.bake.resolve() / "B")
    gate["cache"] = cache_gate(pa, pb, bake)
    # ④ 배치 계획
    tr_idx = [r["i"] for r in pb.rows if r["split"] == "train"]
    plan = d3.make_plan_seeded(tr_idx, steps, SEED)
    gate["plan"] = dict(n_train=len(tr_idx), seeded_equals_make_plan=bool(plan == cs.make_plan(tr_idx, steps)), first_batch=plan[0],
                        first_batch_equals_train39=bool(plan[0] == t39["init_identical"]["plan_first_batch"]))
    gate["passed"] = bool(gate["cache"]["passed"] and gate["plan"]["seeded_equals_make_plan"] and gate["plan"]["first_batch_equals_train39"])
    res["gate"] = gate
    write_json(out / "train43.json", res)
    print(f"gate(2) cache={gate['cache']['passed']} plan={gate['plan']} differing_frames={gate['cache']['frames_differing_from_original']}", flush=True)
    if not gate["passed"]:
        raise SystemExit("캐시·계획 관문 미통과 — 학습하지 않는다 (train43.json)")
    shas, info = tra.train_arm(NAME, W_AUX, pb, plan, out / "ckpt")
    res["arms"][NAME] = dict(training=info, checkpoint_sha256={str(c): v for c, v in shas.items()},
                             checkpoint_tensor_sha256={str(c): tensor_state_sha(out / "ckpt" / f"SEL_rank_{NAME}_{c}.pt") for c in shas})
    res["init_identical"] = dict(vs_24th_B=info["init_params_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"], train_scene_count=len(tr_idx), plan_first_batch=plan[0])
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), train_rank_ab_sha256=now("train_rank_ab"), diagnose_w_3seed_sha256=now("diagnose_w_3seed"),
                                compare_scale_2k_sha256=now("compare_scale_2k"), zoom_a_gate_43_sha256=now("zoom_a_gate_43"),
                                pool_a={k: sha_file(args.pool_a / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                pool_b={k: sha_file(args.bake / "B" / k) for k in ("pool.json", "pool_inputs.npz", "pool_grays.npz")},
                                bake43_json_sha256=sha_file(args.bake / "bake43.json"), gate_a_reuse_json_sha256=sha_file(args.gate43 / "gate_a_reuse.json"),
                                rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"), synth_panel_sha256=sha_file(HERE / "synth_panel.py"))
    res["not_claimed"] = ["앱 변경", "채택", "실촬 학습", "게이트·리더 변경", "다른 배율·혼합 팔", "A 재학습"]
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "train43.json", res)
    print(json.dumps(dict(init=res["init_identical"], seconds=res["seconds"], shas={c: v[:12] for c, v in res["arms"][NAME]["checkpoint_sha256"].items() if c in ("2000", "4000")},
                          gate=info["gate_loss_window_means"], aux=info["aux_loss_window_means"], sha256=sha_file(out / "train43.json")), ensure_ascii=False), flush=True)
    if not res["init_identical"]["vs_24th_B"]:
        raise SystemExit("초기 파라미터가 24차 B 와 다르다 — 비교 전 handoff")


if __name__ == "__main__":
    main()
