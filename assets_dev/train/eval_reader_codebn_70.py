"""70차 AC#3 — 추론과 같은 정규화(BN eval 음성 forward)로 학습한 코드 거절 리더(RDR_cb70_5000) 끝단 평가 (2026-11-28).

검토자 발급 카드 "추론과 같은 정규화로 코드 거절을 학습한다"(2026-11-28 11:00). 판정 조건은 prereg70.json(학습 전 봉인) 그대로 — 69차 의 68차 대비 7조건.
A = 68차 r12, 이전팔 = 69차 cb69(저장 행), B = 새 팔 cb70. r5k(0%)·ls55(25%)는 비교선.

- 실촬 2,745: 69차 저장 행(rows_real69.jsonl)의 pred_box_display 로 크롭을 복원(§56 경로 — 직접 복원, 어긋나면 ±1px 81탐색)해 65차 C 행의
  reader_input_sha256 와 대조하고 새 리더만 판독한다. 검출기 재추론 0.
- 보호 val280·음성 288: 69차 보호 캐시(protected_cache69.json 상자·crop_sha, protected_crops69.npz 크롭)를 재사용한다 — 검출기 재추론 0·재렌더 0.
  크롭 SHA 를 캐시와 대조한다.
- 보호 code 96장: 관문 통과 분모·빈 판독·비어 있지 않은 코드 정독·확신도·값 관문 거절을 팔별로 기록한다(코드 라벨은 seed 의 생성기 난수식으로 계산 —
  69차 봉인 1,024장면의 기록 코드값으로 식을 먼저 검증한다). 음성 학습 457장의 BN eval/train 진단은 따로 둔다.
- 판은 정량 자동 선정 ≤6장, GLM 은 열지 않는다(테두리 픽셀 자동 검사만).

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  eval_reader_codebn_70.py --out _diag/reader_codebn70_20261128/eval [--limit N]
"""
import argparse
import hashlib
import json
import platform
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D70 = HERE / "_diag" / "reader_codebn70_20261128"
D69 = HERE / "_diag" / "reader_codeblank69_20261127"
D68 = HERE / "_diag" / "reader_ratio68_20261127"
D65 = HERE / "_diag" / "on_dedup65_20261127"
D66 = HERE / "_diag" / "transition66_20261127"
REF, L25, A, PREV, B = "r5k", "ls55", "r12", "cb69", "cb70"
ARMS = (REF, L25, A, PREV, B)
NEG_KINDS = ("no_meter", "off_lcd", "code")
PANELS_MAX = 6
T0 = time.perf_counter()
CYAN, GREEN = (0, 230, 255), (60, 255, 90)
J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))


def sha_file(p):
    import diagnose_w_3seed as d3
    return d3.sha_file(p)


def write_json(path, value):
    import verify_path_contract_32 as vpc
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def missing_cls(raw, gt):
    raw = "" if raw is None else str(raw).strip()
    g = "" if gt is None else str(gt)
    if not raw or not g or raw == g:
        return None
    if len(raw) == len(g) - 1 and raw == g[1:]:
        return "first_missing"
    if len(raw) == len(g) - 1 and raw == g[:-1]:
        return "last_missing"
    return None


def judge(score, fraction, text, conf, source, value):
    import candidate_paths_smoke as cps
    return cps.classify_v2(score, fraction, text, conf, dict(source=source, value=value))


def code_value_of(seed):
    """기존 코드 음성 생성기의 코드값 뽑기식(render_neg_group 의 code 조리문) — 렌더 없이 seed 만으로."""
    cr = random.Random(f"{seed}:code")
    return cr.randint(601, 999) if cr.random() < 0.7 else cr.randint(1, 9)


def outcome_counts(items, arm, jf, gt_key, value_key=None):
    jj = [jf(r, arm) for r in items]
    cnt = Counter(x["outcome"] for x in jj)
    miss = Counter(x for r, x in zip(items, [missing_cls(r[arm]["text"], r[gt_key]) for r in items]) if x)
    dg = Counter()
    for r in items:
        t, g_ = (r[arm]["text"] or "").strip(), str(r[gt_key])
        if t.isdigit() and g_.isdigit():
            dg[f"{len(g_)}→{len(t)}"] += 1
    return dict(n=len(items), outcome=dict(cnt), correct=cnt.get("correct", 0), wrong=cnt.get("wrong", 0), unconfirmed=cnt.get("unconfirmed", 0),
                first_missing=miss.get("first_missing", 0), last_missing=miss.get("last_missing", 0), blank=sum(1 for r in items if not (r[arm]["text"] or "").strip()),
                digit_transitions=dict(sorted(dg.items())), to2_3digit=dg.get("3→2", 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--oracle", type=Path, default=HERE / "_diag" / "oracle_split_20261124")
    ap.add_argument("--out", type=Path, default=D70 / "eval")
    ap.add_argument("--limit", type=int, default=0, help="연기 — 실촬 앞 N장·val 앞 N장·음성 종별 앞 N장")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    for a in ("pool", "oracle", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    name = "reader70_smoke.json" if args.limit else "reader70.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    import score_w_real as sw
    import compare_scale_2k as cs
    import diagnose_selector_geometry as dsg
    import diagnose_w_3seed as d3
    import eval_confuse_39 as e39
    import candidate_paths_smoke as cps
    import verify_path_contract_32 as vpc
    from candidate_paths_smoke import CandidateBReader, crop_loader_path, crop_pixel_range, set_deterministic
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dsg.DEVICE = dev
    set_deterministic()
    pre70 = J(D70 / "prereg70.json")
    ctl70, tr70 = J(D70 / pre70["control"]["dir"] / "control70.json"), J(D70 / "train" / "train70.json")
    ev69, tr68, tr66 = J(D69 / "eval" / "reader69.json"), J(D68 / "train" / "reader_ratio68.json"), J(D66 / "transition66.json")
    rows69 = [json.loads(l) for l in (D69 / "eval" / "rows_real69.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val69 = {r["i"]: r for r in J(D69 / "eval" / "val_rows69.json")}
    neg69 = J(D69 / "eval" / "neg_rows69.json")["neg_out"]
    cache69 = J(D69 / "eval" / "protected_cache69.json")
    z = np.load(D69 / "eval" / "protected_crops69.npz")
    sj69 = J(D69 / "seal" / "code_seal69.json")
    sealed = np.ascontiguousarray(np.load(D69 / "seal" / "code_crops69.npz")["crops"]).astype(np.float32)
    Crow = {c: {r["id"]: r for r in (json.loads(l) for l in (D65 / "eval" / f"rows_{c}_C.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())} for c in ("datumo", "dc238")}
    CrowM = {**Crow["datumo"], **Crow["dc238"]}
    cbp = D70 / "train" / "ckpt" / "RDR_cb70_5000.pt"
    code_formula_ok = bool(sj69["rows"]) and all(code_value_of(r["seed"]) == r["code_value"] for r in sj69["rows"])
    g = dict(
        train70_ok=bool(tr70["smoke"] is False and tr70["gate"]["passed"] is True and tr70["training"]["updates"] == 5000
                        and tr70["negatives"]["n"] == 1000 and tr70["positives"]["pos_sha_eq_control"] is True),
        control70_ok=bool(ctl70["gate"]["passed"] is True and ctl70["gate"]["prefix_w0_tensor_identity_vs_68"] is True
                          and ctl70["gate"]["pos_sha_equal_69_control"] is True and ctl70["gate"]["neg_plan_equal_69"] is True),
        prereg70_ok=bool(pre70["control"]["passed"] is True and pre70["constants"]["neg_weight"] == 0.05 and pre70["constants"]["n_neg"] == 1000),
        b_sha_ok=bool(sha_file(cbp) == tr70["training"]["checkpoint_sha256"]["5000"]),
        arms_sha_ok=bool(sha_file(D68 / "train" / "ckpt" / "RDR_r12_5000.pt") == pre70["arms"]["A_r12"]["sha256"]
                         and sha_file(D69 / "train" / "ckpt" / "RDR_cb69_5000.pt") == pre70["arms"]["prev_cb69"]["sha256"]),
        seal_reuse_ok=bool(pre70["seal"]["seal_json"] == sha_file(D69 / "seal" / "code_seal69.json") and pre70["seal"]["crops_npz"] == sha_file(D69 / "seal" / "code_crops69.npz")),
        records69_ok=bool(ev69["gate"]["passed"] is True and ev69["smoke"] is False and len(rows69) == 2745 and len(cache69["val"]) == 280
                          and sum(len(v) for v in cache69["neg"].values()) == 288 and z["neg"].shape[0] == 287),
        code_label_formula_ok=code_formula_ok,
    )
    g["passed"] = bool(all(v is True for v in g.values()))
    write_json(out / "gate.json", dict(g, code_formula_checked_rows=len(sj69["rows"])))
    print("gate", json.dumps(g), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 평가를 시작하지 않는다 (gate.json)")
    rdrB = CandidateBReader().to(dev).eval()
    rdrB.load_state_dict(torch.load(cbp, map_location=dev)["state"])
    # ── 1) 실촬 — 69차 저장 행 + 복원 경로(검출기 재추론 0), 새 리더만 판독 ──
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    hb553 = {r_["id"]: [float(v) for v in r_["verify"]["band_box"]] for r_ in e39.jsonl(args.oracle / "rows_oracle.jsonl") if r_.get("limit") and r_.get("verify", {}).get("band_box")}
    rows_out, sha_fail, status_mm = [], [], []
    with torch.no_grad():
        for r69 in rows69[: (args.limit or len(rows69))]:
            i = r69["id"]
            base = CrowM[i]
            arr, _meta = sw.load_display(by_id[i]["path"])
            crop, crop_status = None, "no_crop"
            if r69["a_crop"]:
                box = [float(v) for v in r69["pred_box_display"]]
                crop = crop_loader_path(arr, box)
                ok = crop is not None and sw.tensor_sha(crop) == base["reader_input_sha256"]
                crop_status = "same" if ok else "search"
                if not ok:
                    H, W = arr.shape[:2]
                    rng0 = crop_pixel_range(arr.shape, box)
                    if rng0 is not None:
                        PX0, PY0, PX1, PY1 = rng0
                        found = False
                        for d0 in (-1, 0, 1):
                            for d1 in (-1, 0, 1):
                                for d2 in (-1, 0, 1):
                                    for d3_ in (-1, 0, 1):
                                        P = (PX0 + d0, PY0 + d1, PX1 + d2, PY1 + d3_)
                                        if not (0 <= P[0] < P[2] <= W and 0 <= P[1] < P[3] <= H):
                                            continue
                                        cand = cv2.resize(arr[P[1]:P[3], P[0]:P[2]], (144, 96)).astype(np.float32) / 255.0 - 0.5
                                        if sw.tensor_sha(cand) == base["reader_input_sha256"]:
                                            crop, crop_status, found = cand, "recovered", True
                                            break
                                    if found:
                                        break
                                if found:
                                    break
                            if found:
                                break
                if crop is None or sw.tensor_sha(crop) != base["reader_input_sha256"]:
                    sha_fail.append(dict(id=i, stored=base["reader_input_sha256"]))
                    continue
            if crop_status != r69["crop_status"]:
                status_mm.append(dict(id=i, run70=crop_status, run69=r69["crop_status"]))
            t_b, c_b = dsg.read_one(rdrB, crop)
            rows_out.append(dict(id=i, corpus=r69["corpus"], positive=r69["positive"], gt=r69["gt"], source=r69["source"],
                                 detector_score=r69["detector_score"], detector_fraction=r69["detector_fraction"], pred_box_display=r69["pred_box_display"],
                                 r5k=dict(r69["r5k"]), ls55=dict(r69["ls55"]), r12=dict(r69["r12"]), cb69=dict(r69["cb69"]),
                                 cb70=dict(text=t_b, conf=round(float(c_b), 5)), crop_status=crop_status, a_crop=r69["a_crop"]))
    crop_counts = dict(Counter(r["crop_status"] for r in rows_out))
    print("real crop contract", crop_counts, "| sha_fail", len(sha_fail), "| status mismatch vs 69", len(status_mm), flush=True)
    write_json(out / "crop_sha_failed.json", dict(n=len(sha_fail), rows=sha_fail[:20], status_mismatch=status_mm[:20]))
    with open(out / "rows_real70.jsonl", "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # ── 2) 보호 val280 — 69차 캐시 크롭(npz) 재사용(검출기 재추론 0·재렌더 0) ──
    val_out, val_mm = [], []
    val_i = [int(v) for v in z["val_i"]]
    with torch.no_grad():
        for k_, i in enumerate(val_i[: (args.limit or 280)]):
            vc, rowA = cache69["val"][str(i)], val69[i]
            crop = np.ascontiguousarray(z["val"][k_]).astype(np.float32)
            ok = (sw.tensor_sha(crop) == vc["crop_sha"] and abs(float(rowA["score"]) - float(vc["score"])) <= 1e-9 and abs(float(rowA["fraction"]) - float(vc["fraction"])) <= 1e-9)
            if not ok:
                val_mm.append(dict(i=i, reason="cache69 crop sha / score mismatch"))
                continue
            t_b, c_b = dsg.read_one(rdrB, crop)
            o_b = judge(float(vc["score"]), float(vc["fraction"]), t_b, c_b, "human", int(rowA["value"]))
            val_out.append(dict(i=i, value=int(rowA["value"]), score=float(vc["score"]), fraction=float(vc["fraction"]),
                                r5k=dict(rowA["r5k"]), ls55=dict(rowA["ls55"]), r12=dict(rowA["r12"]), cb69=dict(rowA["cb69"]),
                                cb70=dict(text=t_b, conf=round(float(c_b), 5), outcome=o_b["outcome"])))
    # ── 3) 보호 음성 288 — 69차 캐시(상자·점수·크롭 SHA)·크롭 npz 재사용(검출기 재추론 0·재렌더 0) ──
    neg_out, neg_mm, neg_items = {}, {}, {}
    k_npz, lim = 0, (args.limit or 96)
    with torch.no_grad():
        for kind in NEG_KINDS:
            rr, mm = [], []
            for j, cc in enumerate(cache69["neg"][kind]):
                rowA = neg69[kind][j]
                crop = None
                if cc["crop_sha"] is not None:
                    crop = np.ascontiguousarray(z["neg"][k_npz]).astype(np.float32)
                    k_npz += 1
                    if sw.tensor_sha(crop) != cc["crop_sha"] or rowA["seed"] != cc["seed"] or abs(float(rowA["score"]) - float(cc["score"])) > 1e-9 \
                            or abs(float(rowA["fraction"]) - float(cc["fraction"])) > 1e-9:
                        mm.append(dict(seed=cc["seed"], reason="cache69 crop sha / score mismatch"))
                        crop = None
                if j >= lim:
                    continue
                t_b, c_b = dsg.read_one(rdrB, crop) if crop is not None else ("", 0.0)
                o_b = judge(float(cc["score"]), float(cc["fraction"]), t_b, c_b, "synthetic_negative", None)
                lab = code_value_of(cc["seed"]) if kind == "code" else None
                rr.append(dict(seed=cc["seed"], score=float(cc["score"]), fraction=float(cc["fraction"]), crop_ok=crop is not None, box_orig=cc["box_orig"],
                               code_value=lab, code_label3=(f"{lab:03d}" if lab is not None else None),
                               r5k=dict(rowA["r5k"]), ls55=dict(rowA["ls55"]), r12=dict(rowA["r12"]), cb69=dict(rowA["cb69"]),
                               cb70=dict(text=t_b, conf=round(float(c_b), 5), stage=o_b["stage"], outcome=o_b["outcome"])))
                neg_items[(kind, cc["seed"])] = dict(crop=crop, glass_box_orig=cc["glass_box_orig"])
            neg_out[kind], neg_mm[kind] = rr, mm
    assert k_npz == z["neg"].shape[0], (k_npz, z["neg"].shape)
    print("val mismatch", len(val_mm), "| neg mismatch", {k: len(v) for k, v in neg_mm.items()}, "| npz crops used", k_npz, flush=True)
    write_json(out / "val_rows70.json", val_out)
    write_json(out / "neg_rows70.json", dict(neg_out=neg_out, mismatches=dict(val=val_mm[:10], neg={k: v[:5] for k, v in neg_mm.items()})))
    c_runs = dict(real=0, protected_val=0, protected_neg=0, re_render=0,
                  note="검출기 재추론 0 — 실촬은 69차 저장 행+복원, val280·음성 288 은 69차 보호 캐시(상자·점수·크롭 SHA)와 크롭 npz 재사용(재렌더 0)")
    # ── 4) 집계 ──
    res = dict(scope="70차 — 추론과 같은 정규화(음성 forward 동안 BN eval) 코드 거절 리더 끝단. A(r12)=68차·이전팔(cb69)=69차 저장 행 재사용, B(cb70)=이번 실행. 검출기 재추론 0(69차 보호 캐시·크롭 npz 재사용).",
               device=dev, smoke=bool(args.limit), detector_re_runs=c_runs, crop_contract=crop_counts, crop_sha_failed_n=len(sha_fail),
               crop_status_mismatch_vs_69=len(status_mm), gate=g, code_label_formula=dict(checked_rows=len(sj69["rows"]), ok=code_formula_ok),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), reader70_json=None,
                                  rows_real69=sha_file(D69 / "eval" / "rows_real69.jsonl"), val_rows69=sha_file(D69 / "eval" / "val_rows69.json"),
                                  neg_rows69=sha_file(D69 / "eval" / "neg_rows69.json"), reader69_json=sha_file(D69 / "eval" / "reader69.json"),
                                  protected_cache69=sha_file(D69 / "eval" / "protected_cache69.json"), protected_crops69_npz=sha_file(D69 / "eval" / "protected_crops69.npz"),
                                  diag_bn_mode69=sha_file(D69 / "eval" / "diag_bn_mode69.json"),
                                  rows_datumo_C=sha_file(D65 / "eval" / "rows_datumo_C.jsonl"), rows_dc238_C=sha_file(D65 / "eval" / "rows_dc238_C.jsonl"),
                                  r12_ckpt=sha_file(D68 / "train" / "ckpt" / "RDR_r12_5000.pt"), cb69_ckpt=sha_file(D69 / "train" / "ckpt" / "RDR_cb69_5000.pt"),
                                  cb70_ckpt=sha_file(cbp), train70_json=sha_file(D70 / "train" / "train70.json"),
                                  control70_json=sha_file(D70 / pre70["control"]["dir"] / "control70.json"), prereg70_json=sha_file(D70 / "prereg70.json"),
                                  code_seal69_json=sha_file(D69 / "seal" / "code_seal69.json"), code_crops69_npz=sha_file(D69 / "seal" / "code_crops69.npz"),
                                  trans66_json=sha_file(D66 / "transition66.json")))
    rj = lambda r, arm: judge(r["detector_score"], r["detector_fraction"], r[arm]["text"], r[arm]["conf"], r["source"], r["gt"])   # 실촬 행 판정
    agg = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in rows_out if r["corpus"] == c and (args.limit or r["crop_status"] in ("same", "recovered"))]
        agg[c] = dict(n=len(rs), positive={a_: outcome_counts([r for r in rs if r["positive"]], a_, rj, "gt") for a_ in ARMS},
                      trap={a_: dict(n=sum(1 for r in rs if not r["positive"]),
                                     unlabeled_confirmed=sum(1 for r in rs if not r["positive"] and rj(r, a_)["outcome"] == "unlabeled_confirmed"),
                                     stage_confirmed=sum(1 for r in rs if not r["positive"] and rj(r, a_)["stage"] == "confirmed")) for a_ in ARMS})
        pos_flag = {}
        for a_ in ARMS:
            w553 = [r for r in rs if r["id"] in hb553 and rj(r, a_)["outcome"] == "wrong"]
            iou = lambda r: float(vpc.box_iou([float(v) for v in r["pred_box_display"]], hb553[r["id"]]))
            pos_flag[a_] = dict(wrong_confirmed_553=len(w553), position_ok=sum(1 for r in w553 if iou(r) >= .5), position_mislocated=sum(1 for r in w553 if iou(r) < .5))
        agg[c]["wrong_confirmed_553_position"] = pos_flag
    res["by_corpus"] = agg
    vj = lambda r, arm: judge(r["score"], r["fraction"], r[arm]["text"], r[arm]["conf"], "human", r["value"])
    nj = lambda r, arm: judge(r["score"], r["fraction"], r[arm]["text"], r[arm]["conf"], "synthetic_negative", None)
    cons_mm = sum(1 for r in val_out for a_ in (REF, L25, A, PREV) if vj(r, a_)["outcome"] != r[a_]["outcome"]) \
        + sum(1 for kind in neg_out for r in neg_out[kind] for a_ in (REF, L25, A, PREV) if nj(r, a_)["outcome"] != r[a_]["outcome"])
    res["val280"] = {a_: outcome_counts(val_out, a_, vj, "value") for a_ in ARMS}
    gp = lambda r: bool(r["score"] >= cps.GATE_SCORE and r["fraction"] >= cps.GATE_AREA)
    txt = lambda r, arm: (r[arm]["text"] or "").strip()
    ng_cnt = {}
    for a_ in ARMS:
        d_ = {}
        for kind in neg_out:
            rk = neg_out[kind]
            jj = [nj(r, a_) for r in rk]
            gpr = [r for r in rk if gp(r)]
            gpj = [x for x, r in zip(jj, rk) if gp(r)]
            d_[kind] = dict(n=len(jj), gate_pass=len(gpr), stage=dict(Counter(x["stage"] for x in jj)), outcome=dict(Counter(x["outcome"] for x in jj)),
                            confirmed=sum(x["stage"] == "confirmed" for x in jj), rejected=sum(x["outcome"] == "rejected" for x in jj),
                            blank_all=sum(1 for r in rk if not txt(r, a_)),
                            gate_pass_stage=dict(Counter(x["stage"] for x in gpj)), gate_pass_blank=sum(1 for r in gpr if not txt(r, a_)),
                            gate_pass_nonblank=sum(1 for r in gpr if txt(r, a_)),
                            gate_pass_mean_conf=(round(float(np.mean([r[a_]["conf"] for r in gpr])), 5) if gpr else None),
                            gate_pass_value_gate=sum(x["stage"] == "value_gate" for x in gpj), gate_pass_confidence_gate=sum(x["stage"] == "confidence_gate" for x in gpj),
                            confirmed_seeds=[r["seed"] for x, r in zip(jj, rk) if x["stage"] == "confirmed"])
            if kind == "code":
                d_[kind]["gate_pass_code_exact"] = (sum(1 for r in gpr if txt(r, a_) == r["code_label3"]) if code_formula_ok else None)
                d_[kind]["all_code_exact"] = (sum(1 for r in rk if txt(r, a_) == r["code_label3"]) if code_formula_ok else None)
        ng_cnt[a_] = d_
    gpc = [r for r in neg_out["code"] if gp(r)]
    for a_ in (PREV, B):
        ng_cnt[a_]["code"]["conf_drop_vs_r12_median"] = (float(np.median([r[A]["conf"] - r[a_]["conf"] for r in gpc])) if gpc else None)
        ng_cnt[a_]["code"]["conf_drop_vs_prev_median"] = (float(np.median([r[PREV]["conf"] - r[a_]["conf"] for r in gpc])) if gpc else None)
    res["negatives"] = ng_cnt
    conf_ = lambda r, arm: nj(r, arm)["stage"] == "confirmed"
    neg_pairs = {}
    for kind in neg_out:
        rk = neg_out[kind]
        neg_pairs[kind] = {}
        for nm_, x in (("B_vs_A", A), ("B_vs_prev", PREV)):
            p_ = dict(recovered_confirmed=[r["seed"] for r in rk if conf_(r, x) and not conf_(r, B)],
                      new_confirmed=[r["seed"] for r in rk if conf_(r, B) and not conf_(r, x)],
                      gate_pass_to_blank=[r["seed"] for r in rk if gp(r) and txt(r, x) and not txt(r, B)],
                      gate_pass_text_changed=sum(1 for r in rk if gp(r) and txt(r, x) != txt(r, B)))
            if kind == "code" and code_formula_ok:
                p_["gate_pass_exact_lost"] = [r["seed"] for r in rk if gp(r) and txt(r, x) == r["code_label3"] and txt(r, B) != r["code_label3"]]
                p_["gate_pass_exact_gained"] = [r["seed"] for r in rk if gp(r) and txt(r, x) != r["code_label3"] and txt(r, B) == r["code_label3"]]
            neg_pairs[kind][nm_] = p_
    res["negative_pairs"] = neg_pairs
    # ── 4-2) 음성 학습 457장의 BN eval/train 진단(보호 code 96장과 가른다) ──
    import compare_ab_real_path as car
    import diagnose_bn_stats as dbn
    diag, diag69 = {}, J(D69 / "eval" / "diag_bn_mode69.json")["sealed"]
    for arm, path in ((A, D68 / "train" / "ckpt" / "RDR_r12_5000.pt"), (PREV, D69 / "train" / "ckpt" / "RDR_cb69_5000.pt"), (B, cbp)):
        for mode in ("eval_running_stat", "train_batch_stats"):
            m = CandidateBReader().to(dev)
            m.load_state_dict(torch.load(path, map_location=dev)["state"])
            bns = [b for b in m.modules() if isinstance(b, torch.nn.modules.batchnorm._BatchNorm)]
            if mode == "train_batch_stats":
                m.train()
                for b in bns:
                    b.momentum = 0.0
            else:
                m.eval()
            outs = []
            with torch.no_grad():
                for x in sealed:
                    s_ = m(torch.from_numpy(np.asarray(x, np.float32)).to(dev).unsqueeze(0).unsqueeze(1))[0].cpu().numpy()
                    outs.append((car.greedy(s_), float(dbn.ctc_conf(s_))))
            st, confs, blank, exact = Counter(), [], 0, 0
            for row, (text, cf) in zip(sj69["sealed"], outs):
                vv = cps.classify_v2(row["score"], row["fraction"], text, cf, dict(source="synthetic_negative", value=None))
                st[vv["stage"]] += 1
                confs.append(cf)
                blank += not text.strip()
                exact += text.strip() == f"{row['code_value']:03d}"
            diag[f"{arm}|{mode}"] = dict(n=len(outs), stage=dict(st), confirmed=st.get("confirmed", 0), blank=blank, reads_code_label3=exact, mean_conf=round(float(np.mean(confs)), 5))
    diag69_ok = all(diag[k] == diag69[k] for k in diag69 if k.startswith(("r12|", "cb69|")))
    res["sealed_train_negatives_bn_diag"] = dict(note="학습에 쓴 봉인 코드 크롭 457개를 BN eval(running stat = 추론)·train(배치 통계) 모드로 읽은 분포 — 보호 code 96장과 가른 별도 진단",
                                                 rows=diag, equal_to_69_diag=diag69_ok)
    # ── 4-3) 진단 집합(66차 고정)·짝 전이 ──
    jrow = {r["id"]: r for r in rows_out}

    def diag_set(ids, label):
        rs = [jrow[i] for i in ids if i in jrow]
        d_ = dict(label=label, n=len(ids), matched=len(rs), missing=len(ids) - len(rs))
        for a_ in ARMS:
            jj = [rj(r, a_) for r in rs]
            d_[a_] = dict(correct=sum(x["outcome"] == "correct" for x in jj), wrong=sum(x["outcome"] == "wrong" for x in jj),
                          first_missing=sum(1 for r in rs if missing_cls(r[a_]["text"], r["gt"]) == "first_missing"),
                          to2=sum(1 for r in rs if txt(r, a_).isdigit() and len(txt(r, a_)) == 2 and len(str(r["gt"])) == 3))
        d_["B_vs_A"] = dict(correcting=sum(1 for r in rs if rj(r, A)["outcome"] != "correct" and rj(r, B)["outcome"] == "correct"),
                            breaking=sum(1 for r in rs if rj(r, A)["outcome"] == "correct" and rj(r, B)["outcome"] != "correct"))
        return d_
    res["diagnostics"] = dict(new_wrong_66=diag_set([x["id"] for x in tr66["new_wrong"]["rows"]], "66차 새 오확정"),
                              datumo_3digit=diag_set([r["id"] for r in rows_out if r["corpus"] == "datumo" and r["positive"] and len(str(r["gt"])) == 3], "Datumo 양성 3자리 층"),
                              dc238_lost_66=diag_set([x["id"] for x in tr66["dc238_positive"]["lost_correct_rows"]], "66차 DC238 정답 이탈"))

    def pair(items, jf, keyf):
        j = {keyf(r): {a_: jf(r, a_)["outcome"] for a_ in ARMS} for r in items}

        def mk(x, y):
            return dict(new_wrong=[k for k, o in j.items() if o[y] == "wrong" and o[x] != "wrong"],
                        recovered_wrong=[k for k, o in j.items() if o[x] == "wrong" and o[y] != "wrong"],
                        gained_correct=[k for k, o in j.items() if o[y] == "correct" and o[x] != "correct"],
                        lost_correct=[k for k, o in j.items() if o[x] == "correct" and o[y] != "correct"])
        return mk, j
    paired = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in rows_out if r["corpus"] == c and r["positive"] and (args.limit or r["crop_status"] in ("same", "recovered"))]
        mk, _ = pair(rs, rj, lambda r: r["id"])
        paired[c] = dict(n=len(rs), B_vs_A=mk(A, B), B_vs_prev=mk(PREV, B), B_vs_r5k=mk(REF, B), B_vs_ls55=mk(L25, B))
    mk, _ = pair(val_out, vj, lambda r: r["i"])
    paired["val280"] = dict(n=len(val_out), B_vs_A=mk(A, B), B_vs_prev=mk(PREV, B), B_vs_r5k=mk(REF, B), B_vs_ls55=mk(L25, B))
    res["paired_counts"] = {c: {k: ({kk: len(vv) for kk, vv in d.items()} if isinstance(d, dict) else d) for k, d in p.items()} for c, p in paired.items()}
    res["paired_ids"] = paired
    # ── 5) 판정(prereg70.json evaluation.rule 그대로 — 68차 A=r12 대비 7조건) ──
    dtA, dtP, dtB = agg["datumo"]["positive"][A], agg["datumo"]["positive"][PREV], agg["datumo"]["positive"][B]
    dpA, dpP, dpB = agg["dc238"]["positive"][A], agg["dc238"]["positive"][PREV], agg["dc238"]["positive"][B]
    negA, negP, negB, negR, negL = ng_cnt[A], ng_cnt[PREV], ng_cnt[B], ng_cnt[REF], ng_cnt[L25]
    tot = lambda d_: sum(v["confirmed"] for v in d_.values())
    base, baseP = pre70["evaluation"]["baselines_68_r12"], pre70["evaluation"]["prev_69_cb69"]
    baseline_ok = dict(datumo_correct=dtA["correct"] == base["datumo_correct"], datumo_wrong=dtA["wrong"] == base["datumo_wrong"],
                       dc238_positive_correct=dpA["correct"] == base["dc238_positive_correct"], dc238_positive_wrong=dpA["wrong"] == base["dc238_positive_wrong"],
                       val280_correct=res["val280"][A]["correct"] == base["val280_correct"],
                       neg_code_confirmed=negA["code"]["confirmed"] == base["neg_code_confirmed"], neg_total_confirmed=tot(negA) == base["neg_total_confirmed"])
    prev_ok = dict(datumo_correct=dtP["correct"] == baseP["datumo_correct"], datumo_wrong=dtP["wrong"] == baseP["datumo_wrong"],
                   dc238_positive_correct=dpP["correct"] == baseP["dc238_positive_correct"], dc238_positive_wrong=dpP["wrong"] == baseP["dc238_positive_wrong"],
                   val280_correct=res["val280"][PREV]["correct"] == baseP["val280_correct"],
                   neg_code_confirmed=negP["code"]["confirmed"] == baseP["neg_code_confirmed"], neg_total_confirmed=tot(negP) == baseP["neg_total_confirmed"])
    cond = dict(
        c1_protected_code_confirmed_decreases=negB["code"]["confirmed"] < negA["code"]["confirmed"],
        c2_protected_negatives_confirmed_not_increases=tot(negB) <= tot(negA),
        c3_datumo_correct_not_decreases=dtB["correct"] >= dtA["correct"],
        c4_datumo_wrong_not_increases=dtB["wrong"] <= dtA["wrong"],
        c5_dc238_positive_correct_not_decreases=dpB["correct"] >= dpA["correct"],
        c6_dc238_positive_wrong_not_increases=dpB["wrong"] <= dpA["wrong"],
        c7_val280_correct_not_decreases=res["val280"][B]["correct"] >= res["val280"][A]["correct"],
    )
    gc = {a_: ng_cnt[a_]["code"] for a_ in ARMS}
    gen = dict(
        protected_code_gate_pass=dict(n=gc[A]["gate_pass"],
                                      blank={a_: gc[a_]["gate_pass_blank"] for a_ in ARMS}, nonblank={a_: gc[a_]["gate_pass_nonblank"] for a_ in ARMS},
                                      code_exact={a_: gc[a_]["gate_pass_code_exact"] for a_ in ARMS}, mean_conf={a_: gc[a_]["gate_pass_mean_conf"] for a_ in ARMS},
                                      value_gate_rejected={a_: gc[a_]["gate_pass_value_gate"] for a_ in ARMS}, confidence_gate={a_: gc[a_]["gate_pass_confidence_gate"] for a_ in ARMS},
                                      confirmed={a_: gc[a_]["confirmed"] for a_ in ARMS}),
        blank_increased_B_vs_A=bool(gc[B]["gate_pass_blank"] > gc[A]["gate_pass_blank"]), code_exact_decreased_B_vs_A=bool(gc[B]["gate_pass_code_exact"] < gc[A]["gate_pass_code_exact"]),
        blank_increased_B_vs_prev=bool(gc[B]["gate_pass_blank"] > gc[PREV]["gate_pass_blank"]),
        note="오확정이 한 건 줄어도 빈 판독 증가나 코드 판독 감소가 없으면 빈 CTC 거절 일반화 근거로 쓰지 않는다(카드 AC#3)",
    )
    gen["generalization_evidence_on_protected_code"] = bool(gen["blank_increased_B_vs_A"] and gen["code_exact_decreased_B_vs_A"])
    passed = bool(all(cond.values()) and all(baseline_ok.values()) and all(prev_ok.values()))
    res["candidate"] = dict(
        conditions=cond, passed=passed, failed=[k for k, v in cond.items() if not v],
        parts=dict(protected_code_confirmed=dict(A=negA["code"]["confirmed"], PREV=negP["code"]["confirmed"], B=negB["code"]["confirmed"], gate_pass=negA["code"]["gate_pass"]),
                   protected_negatives_confirmed=dict(A=tot(negA), PREV=tot(negP), B=tot(negB)),
                   datumo_correct=dict(A=dtA["correct"], PREV=dtP["correct"], B=dtB["correct"]), datumo_wrong=dict(A=dtA["wrong"], PREV=dtP["wrong"], B=dtB["wrong"]),
                   dc238_positive_correct=dict(A=dpA["correct"], PREV=dpP["correct"], B=dpB["correct"]), dc238_positive_wrong=dict(A=dpA["wrong"], PREV=dpP["wrong"], B=dpB["wrong"]),
                   val280_correct=dict(A=res["val280"][A]["correct"], PREV=res["val280"][PREV]["correct"], B=res["val280"][B]["correct"])),
        reference=dict(r5k=dict(datumo_correct=agg["datumo"]["positive"][REF]["correct"], datumo_wrong=agg["datumo"]["positive"][REF]["wrong"], dc238_positive_correct=agg["dc238"]["positive"][REF]["correct"],
                                val280_correct=res["val280"][REF]["correct"], neg_code_confirmed=negR["code"]["confirmed"], neg_total_confirmed=tot(negR)),
                       ls55=dict(datumo_correct=agg["datumo"]["positive"][L25]["correct"], datumo_wrong=agg["datumo"]["positive"][L25]["wrong"], dc238_positive_correct=agg["dc238"]["positive"][L25]["correct"],
                                 val280_correct=res["val280"][L25]["correct"], neg_code_confirmed=negL["code"]["confirmed"], neg_total_confirmed=tot(negL))),
        baselines_68_r12=base, baseline_recount_ok=baseline_ok, prev_69_recount_ok=prev_ok, stored_outcome_mismatch_vs_rejudge=cons_mm,
        generalization=gen, excluded=dict(real_crop_sha_fail=len(sha_fail), val_cache_mismatch=len(val_mm), neg_cache_mismatch={k: len(v) for k, v in neg_mm.items()}),
        decision=("판정 조건 7개 전부 충족" if passed else "판정 조건 미충족"), rule=pre70["evaluation"]["rule"])
    # ── 6) 판(정량 자동 선정 ≤6: 보호 code 빈 판독 전환·확정 해소·실촬 정답 상실, 해시 순서) ──
    hkey = lambda s, tag: hashlib.sha256(f"70{tag}:{s}".encode()).hexdigest()
    blank_seeds = sorted(neg_pairs["code"]["B_vs_A"]["gate_pass_to_blank"], key=lambda s: hkey(s, "b"))[:3]
    lost_ids = sorted(set(paired["datumo"]["B_vs_A"]["lost_correct"] + paired["dc238"]["B_vs_A"]["lost_correct"]), key=lambda i: hkey(i, "l"))
    rec_seeds = sorted([s for s in neg_pairs["code"]["B_vs_A"]["recovered_confirmed"] if s not in blank_seeds], key=lambda s: hkey(s, "r"))[:2]
    picks = [dict(kind="neg_blank", seed=s) for s in blank_seeds]
    picks += [dict(kind="loss_real", id=i) for i in lost_ids[: PANELS_MAX - len(picks) - len(rec_seeds)]]
    picks += [dict(kind="neg_recovered", seed=s) for s in rec_seeds[: PANELS_MAX - len(picks)]]
    picks = picks[:PANELS_MAX]
    res["panels"] = make_panels(out, picks, by_id, jrow, hb553, neg_items, neg_out) if picks else dict(n=0)
    res["panels"]["picks"] = picks
    res["mismatch_detail"] = dict(val=val_mm[:10], neg={k: v[:5] for k, v in neg_mm.items()}, crop_status=status_mm[:10])
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["reproduce"] = "cd assets_dev/train; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_reader_codebn_70.py --out <새 폴더>/eval; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_70.py <새 폴더>/eval"
    res["seconds"] = round(time.perf_counter() - T0, 1)
    res["hash_bindings"]["reader70_json"] = None
    write_json(out / name, res)
    res["hash_bindings"]["reader70_json"] = sha_file(out / name)
    write_json(out / name, res)          # 최종 기록(자기 해시 제외 — 재집계가 파일 해시로 대조)
    print(json.dumps(dict(smoke=res["smoke"], crop=crop_counts, sha_fail=len(sha_fail), status_mm=len(status_mm), val=dict(n=len(val_out), mm=len(val_mm)),
                          neg={k: dict(n=len(v), mm=len(neg_mm[k])) for k, v in neg_out.items()}, parts=res["candidate"]["parts"], conditions=cond,
                          decision=res["candidate"]["decision"], baseline_ok=all(baseline_ok.values()), prev_ok=all(prev_ok.values()),
                          generalization={k: v for k, v in gen.items() if k != "protected_code_gate_pass"}, diag69_ok=diag69_ok,
                          panels=res["panels"].get("n"), seconds=res["seconds"], sha256=sha_file(out / name)[:16]), ensure_ascii=False), flush=True)
    print("out", out / name, flush=True)


def make_panels(out, picks, by_id, jrow, hb553, neg_items, neg_out):
    """실촬 = [실제 416 입력 ×2 + 저장 C top1 상자(초록) + 사람 밴드(청록, 있으면)], 합성 음성 = [리더 입력 크롭(캐시) ×4] — 머리글에 다섯 판 판독문.
    그린 상자는 테두리 색을 픽셀로 확인한다(열지 않는다)."""
    from PIL import Image, ImageDraw, ImageFont
    from candidate_paths_smoke import IN_SIZE
    from train_band import letterbox
    import score_w_real as sw
    pd = out / "panels"
    pd.mkdir(exist_ok=True)
    checks = []
    LINES = (("r5k   ", REF), ("ls55  ", L25), ("r12 A ", A), ("cb69  ", PREV), ("cb70 B", B))
    for n_, pk in enumerate(picks, 1):
        drawn, overlay = [], None
        if pk["kind"] == "loss_real":
            i = pk["id"]
            r = jrow[i]
            arr, _meta = sw.load_display(by_id[i]["path"])
            lb416, rl, dx_, dy_ = letterbox(arr, IN_SIZE)
            S = 2
            im = Image.fromarray(lb416).convert("RGB").resize((IN_SIZE * S, IN_SIZE * S), Image.NEAREST)
            d = ImageDraw.Draw(im)
            boxes = [([float(v) for v in r["pred_box_display"]], GREEN)]
            if hb553.get(i):
                boxes.append((hb553[i], CYAN))
            for b, col in boxes:
                b4 = [b[0] * rl + dx_, b[1] * rl + dy_, b[2] * rl + dx_, b[3] * rl + dy_]
                d.rectangle([b4[0] * S, b4[1] * S, b4[2] * S, b4[3] * S], outline=col, width=2)
                drawn.append((b4, col))
            header = f"70 loss_real #{n_}  {r['corpus']}  gt {r['gt']}  (crop {r['crop_status']})"
            lines = [(lab, r[arm]) for lab, arm in LINES]
            tag = "l"
            overlay = im
        else:
            seed = pk["seed"]
            r = next(r for r in neg_out["code"] if r["seed"] == seed)
            crop = neg_items[("code", seed)]["crop"]
            u8 = np.clip(np.rint((np.asarray(crop, np.float64) + 0.5) * 255.0), 0, 255).astype(np.uint8)
            im = Image.fromarray(u8).convert("RGB").resize((144 * 4, 96 * 4), Image.NEAREST)
            header = f"70 {pk['kind']} #{n_}  neg code  {seed}  code {r['code_label3']}  score {r['score']:.3f}"
            lines = [(lab, r[arm]) for lab, arm in LINES]
            tag = "n"
        HEAD = 132
        canvas = Image.new("RGB", (im.width, HEAD + im.height + 8), (16, 16, 16))
        canvas.paste(im, (0, HEAD))
        dr = ImageDraw.Draw(canvas)
        try:
            f_big, f_small = ImageFont.truetype("arial.ttf", 17), ImageFont.truetype("arial.ttf", 13)
        except OSError:
            f_big = f_small = ImageFont.load_default()
        dr.text((10, 4), header, fill=(255, 255, 255), font=f_big)
        for q_, (lab, x) in enumerate(lines):
            dr.text((10, 30 + 20 * q_), f"{lab} '{(x['text'] or '').strip()}' conf {x['conf']:.3f}", fill=(255, 255, 255), font=f_small)
        found = None
        if drawn:
            found = True
            for b_, col in drawn:
                x0, y0, x1, y1 = int(round(b_[0] * 2)), int(round(b_[1] * 2)), int(round(b_[2] * 2)), int(round(b_[3] * 2))
                pts = ([(x, y0) for x in range(x0, x1 + 1, 3)] + [(x, y1) for x in range(x0, x1 + 1, 3)] + [(x0, y) for y in range(y0, y1 + 1, 3)] + [(x1, y) for y in range(y0, y1 + 1, 3)])
                pts = [(x, y) for x, y in pts if 0 <= x < overlay.width and 0 <= y < overlay.height]
                if not pts or not any(overlay.getpixel(pt) == col for pt in pts):
                    found = False
            assert found, ("그린 상자 테두리 색이 판에 없다", pk)
        png = pd / f"{tag}{n_:02d}.png"
        canvas.save(png)
        checks.append(dict(panel=png.name, kind=pk["kind"], id=pk.get("id"), seed=pk.get("seed"), sha256=sha_file(png), overlay_pixels_found=found))
    (pd / "manifest_public.json").write_text(json.dumps(dict(rows=[dict(anon=c["panel"], png=c["panel"], sha256=c["sha256"], kind=c["kind"], n=1) for c in checks]), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(checks), checks=checks, public_sha256=sha_file(pd / "manifest_public.json"),
                note="실촬: 실제 416 입력 2배·초록=저장 C top1 상자·청록=사람 밴드(있으면) / 합성 음성: 69차 캐시 리더 입력 크롭 4배. 머리글에 r5k/ls55/r12/cb69/cb70 판독문. GLM 은 열지 않았다(테두리 픽셀 자동 검사만).")


if __name__ == "__main__":
    main()
