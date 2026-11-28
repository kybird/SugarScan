"""69차 AC#3 — 코드 거절 리더(RDR_cb69_5000) 끝단 평가 (2026-11-28).

검토자 발급 카드 "코드 크롭을 거절하도록 합성 리더를 학습한다"(2026-11-27 23:42) AC#3. 판정 조건은 prereg69.json(학습 전 봉인) 그대로다.
A = 68차 r12(저장 행 rows_real68.jsonl·val_rows68.json·neg_rows68.json), B = 이번 실행(cb69). r5k(0%)·ls55(25%)는 운영·이력 비교선으로 따로 적는다.

- 실촬 2,745: 68차 저장 행의 pred_box_display 로 크롭을 복원(§56 경로 — 직접 복원, 어긋나면 ±1px 81탐색)해 65차 C 행의 reader_input_sha256 와
  대조하고 새 리더만 판독한다. 검출기 재추론 0. 복원 SHA 불일치는 제외·보고(유효 n).
- 보호 val280: 68차 캐시(protected_cache68.json)의 상자로 크롭을 복원해 캐시 crop_sha·frame_sha 와 대조한다(검출기 재추론 0).
- 보호 음성 288: 68차 캐시에 상자가 없어 C 검출기를 장면당 1회 재실행(65·68차 와 같은 경로 lcd_eval_62.output)한 뒤 캐시의 점수·면적·
  crop_sha 와 대조한다. 이번 실행의 상자·크롭을 protected_cache69.json·protected_crops69.npz 에 남겨 다음 라운드는 재실행 없이 복원한다.
- 주 판정(68차 A 대비): 보호 code 오확정 감소, 전체 보호 음성 오확정 비증가, Datumo/DC238 정답 비열화·오확정 비증가, 보호 합성 정답 비열화.
- 문자열 일치(classify_v2 고정 규칙)와 위치 적중(553 라벨 사진)을 가르고, 개별 장면(음성 seed 단위 뒤집힘)과 일반화 증거
  (학습 음성 457 크롭 대 보호 음성 96 장면의 거절)를 가른다.
- 판은 정량 자동 선정 ≤6장, GLM 은 열지 않는다(테두리 픽셀 자동 검사만).

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  eval_reader_codeblank_69.py --out _diag/reader_codeblank69_20261127/eval [--limit N]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D69 = HERE / "_diag" / "reader_codeblank69_20261127"
D68 = HERE / "_diag" / "reader_ratio68_20261127"
D65 = HERE / "_diag" / "on_dedup65_20261127"
D66 = HERE / "_diag" / "transition66_20261127"
REF, L25, A, B = "r5k", "ls55", "r12", "cb69"
ARMS = (REF, L25, A, B)
NEG_KINDS = ("no_meter", "off_lcd", "code")
PANELS_MAX = 6
T0 = time.perf_counter()
CYAN, GREEN = (0, 230, 255), (60, 255, 90)


def sha_file(p):
    import diagnose_w_3seed as d3
    return d3.sha_file(p)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--oracle", type=Path, default=HERE / "_diag" / "oracle_split_20261124")
    ap.add_argument("--out", type=Path, default=D69 / "eval")
    ap.add_argument("--limit", type=int, default=0, help="연기 — 실촬 앞 N장·val 앞 N장·음성 4그룹")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    for a in ("pool", "oracle", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    name = "reader69_smoke.json" if args.limit else "reader69.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    import score_w_real as sw
    import compare_ab_real_path as car
    import compare_scale_2k as cs
    import diagnose_selector_geometry as dsg
    import diagnose_w_3seed as d3
    import eval_confuse_39 as e39
    import lcd_eval_62 as e62
    import candidate_paths_smoke as cps
    import verify_path_contract_32 as vpc
    from lcd_eval_60 import build_negatives_lcd
    from candidate_paths_smoke import CandidateBReader, crop_loader_path, crop_pixel_range, set_deterministic
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dsg.DEVICE = e62.DEVICE = dev
    set_deterministic()
    J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    pre = J(D69 / "prereg69.json")
    tr69, ctl, sj = J(D69 / "train" / "train69.json"), J(D69 / pre["control"]["dir"] / "control69.json"), J(D69 / "seal" / "code_seal69.json")
    sealed_rows = J(D69 / "train" / "sealed_rows69.json")
    ev68, tr68 = J(D68 / "eval" / "reader68.json"), J(D68 / "train" / "reader_ratio68.json")
    rows68 = [json.loads(l) for l in (D68 / "eval" / "rows_real68.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val68 = {r["i"]: r for r in J(D68 / "eval" / "val_rows68.json")}
    neg68 = J(D68 / "eval" / "neg_rows68.json")["neg_out"]
    cache68 = J(D68 / "eval" / "protected_cache68.json")
    tr66 = J(D66 / "transition66.json")
    Crow = {c: {r["id"]: r for r in (json.loads(l) for l in (D65 / "eval" / f"rows_{c}_C.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())} for c in ("datumo", "dc238")}
    CrowM = {**Crow["datumo"], **Crow["dc238"]}
    r12p, cbp = D68 / "train" / "ckpt" / "RDR_r12_5000.pt", D69 / "train" / "ckpt" / "RDR_cb69_5000.pt"
    g = dict(
        train69_ok=bool(tr69["smoke"] is False and tr69["gate"]["passed"] is True and tr69["training"]["updates"] == 5000
                        and tr69["negatives"]["n"] == 1000 and tr69["positives"]["pos_sha_eq_control"] is True),
        control69_ok=bool(ctl["gate"]["passed"] is True and ctl["gate"]["prefix_w0_tensor_identity_vs_68"] is True),
        prereg_ok=bool(pre["control"]["passed"] is True and pre["constants"]["neg_weight"] == 0.05 and pre["constants"]["n_neg"] == 1000),
        seal_ok=bool(pre["seal"]["seal_json"] == sha_file(D69 / "seal" / "code_seal69.json") == tr69["seal"]["seal_json"]
                     and pre["seal"]["crops_npz"] == sha_file(D69 / "seal" / "code_crops69.npz") == sj["files"]["crops_npz_sha256"]
                     and sj["gate"]["passed"] is True and sj["counts"]["distinct"] >= 128),
        b_sha_ok=bool(sha_file(cbp) == tr69["training"]["checkpoint_sha256"]["5000"]),
        a_sha_ok=bool(sha_file(r12p) == tr68["training"]["checkpoint_sha256"]["5000"] == ev68["hash_bindings"]["r12_ckpt"]),
        rows68_ok=bool(len(rows68) == 2745 and ev68["gate"]["passed"] is True and ev68["smoke"] is False),
        eval65_ok=bool(J(D65 / "eval" / "eval65.json")["gate"]["assets"]["passed"] is True),
    )
    g["passed"] = bool(all(v is True for v in g.values()))
    write_json(out / "gate.json", g)
    print("gate", json.dumps(g), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 평가를 시작하지 않는다 (gate.json)")
    rdrB = CandidateBReader().to(dev).eval()
    rdrB.load_state_dict(torch.load(cbp, map_location=dev)["state"])
    # ── 1) 실촬 — 68차 저장 행 + 67차 복원 경로(검출기 재추론 0), 새 리더만 판독 ──
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    hb553 = {r_["id"]: [float(v) for v in r_["verify"]["band_box"]] for r_ in e39.jsonl(args.oracle / "rows_oracle.jsonl") if r_.get("limit") and r_.get("verify", {}).get("band_box")}
    n_scenes = args.limit or len(rows68)
    rows_out, sha_fail, status_mm = [], [], []
    with torch.no_grad():
        for r68 in rows68[:n_scenes]:
            i = r68["id"]
            base = CrowM[i]
            arr, _meta = sw.load_display(by_id[i]["path"])
            crop, crop_status = None, "no_crop"
            if r68["a_crop"]:
                box = [float(v) for v in r68["pred_box_display"]]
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
            if crop_status != r68["crop_status"]:
                status_mm.append(dict(id=i, run69=crop_status, run68=r68["crop_status"]))
            t_b, c_b = dsg.read_one(rdrB, crop)
            rows_out.append(dict(id=i, corpus=r68["corpus"], positive=r68["positive"], gt=r68["gt"], source=r68["source"],
                                 detector_score=r68["detector_score"], detector_fraction=r68["detector_fraction"], pred_box_display=r68["pred_box_display"],
                                 r5k=dict(r68["r5k"]), ls55=dict(r68["ls55"]), r12=dict(r68["r12"]), cb69=dict(text=t_b, conf=round(float(c_b), 5)),
                                 crop_status=crop_status, crop_status_68=r68["crop_status"], a_crop=r68["a_crop"]))
    crop_counts = dict(Counter(r["crop_status"] for r in rows_out))
    print("real crop contract", crop_counts, "| sha_fail", len(sha_fail), "| status mismatch vs 68", len(status_mm), flush=True)
    write_json(out / "crop_sha_failed.json", dict(n=len(sha_fail), rows=sha_fail[:20], status_mismatch=status_mm[:20]))
    with open(out / "rows_real69.jsonl", "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # ── 2) 보호 val280 — 68차 캐시 상자로 복원(검출기 재추론 0) ──
    pool = cs.Pool(args.pool)
    va_idx = [r_["i"] for r_ in pool.rows if r_["split"] == "val"][: (args.limit or 280)]
    val_out, val_crops, val_meta, val_mm = [], [], {}, []
    with torch.no_grad():
        for i in va_idx:
            vc, rowA = cache68["val"][str(i)], val68[i]
            g_ = pool.gray(i)
            crop = crop_loader_path(g_, vc["box"])
            ok = (crop is not None and sw.tensor_sha(crop) == vc["crop_sha"] and sha_bytes(np.ascontiguousarray(g_).tobytes()) == vc["frame_sha"]
                  and abs(float(rowA["score"]) - float(vc["score"])) <= 1e-9 and abs(float(rowA["fraction"]) - float(vc["fraction"])) <= 1e-9)
            if not ok:
                val_mm.append(dict(i=i, reason="cache restore mismatch", crop_ok=crop is not None))
                continue
            t_b, c_b = dsg.read_one(rdrB, crop)
            o_b = judge(float(vc["score"]), float(vc["fraction"]), t_b, c_b, "human", int(pool.rows[i]["value"]))
            val_out.append(dict(i=i, value=int(pool.rows[i]["value"]), score=float(vc["score"]), fraction=float(vc["fraction"]),
                                r5k=dict(rowA["r5k"]), ls55=dict(rowA["ls55"]), r12=dict(rowA["r12"]), cb69=dict(text=t_b, conf=round(float(c_b), 5), outcome=o_b["outcome"])))
            val_crops.append(crop)
            val_meta[str(i)] = dict(frame_sha=vc["frame_sha"], box=vc["box"], score=vc["score"], fraction=vc["fraction"], crop_sha=vc["crop_sha"])
    # ── 3) 보호 음성 288 — C 검출기 장면당 1회 재실행(68차 와 같은 경로) + 68차 캐시 점수·면적·crop_sha 대조 ──
    selC = e62.load_b(D65 / "train" / "ckpt" / "SEL_C_4000.pt")
    groups, neg_meta = build_negatives_lcd(args.workers, (4 if args.limit else None))
    assert neg_meta["rerender_identical_all"], neg_meta["mismatches"][:3]
    neg_out, neg_mm, neg_crops, neg_cache, neg_frame = {}, {}, [], {}, {}
    with torch.no_grad():
        for kind, items in groups.items():
            rr, mm = [], []
            neg_cache[kind] = []
            for k_, it in enumerate(items):
                rowA, cc = neg68[kind][k_], cache68["neg"][kind][k_]
                pb, _obj = e62.output(selC, rdrB, it["gray"], it["x"], it["r"], it["dx"], it["dy"])
                csha = sw.tensor_sha(pb["crop"]) if pb["crop"] is not None else None
                neg_frame[(kind, it["seed"])] = it
                if not (rowA["seed"] == it["seed"] == cc["seed"]):
                    mm.append(dict(k=k_, reason="seed order", stored=rowA["seed"], repro=it["seed"]))
                    continue
                if not (abs(float(pb["score"]) - float(cc["score"])) <= 1e-9 and abs(float(pb["fraction"]) - float(cc["fraction"])) <= 1e-9 and csha == cc["crop_sha"]):
                    mm.append(dict(seed=it["seed"], reason="cache mismatch", stored=(cc["score"], cc["fraction"], cc["crop_sha"][:12] if cc["crop_sha"] else None),
                                   repro=(float(pb["score"]), float(pb["fraction"]), csha[:12] if csha else None)))
                    continue
                o_b = judge(float(pb["score"]), float(pb["fraction"]), pb["text"], pb["confidence"], "synthetic_negative", None)
                rr.append(dict(seed=it["seed"], score=float(pb["score"]), fraction=float(pb["fraction"]), box_orig=vpc.jsonable(pb["orig_box"]),
                               r5k=dict(rowA["r5k"]), ls55=dict(rowA["ls55"]), r12=dict(rowA["r12"]),
                               cb69=dict(text=pb["text"], conf=round(float(pb["confidence"]), 5), stage=o_b["stage"], outcome=o_b["outcome"])))
                if pb["crop"] is not None:
                    neg_crops.append(np.asarray(pb["crop"], np.float32))
                neg_cache[kind].append(dict(seed=it["seed"], score=float(pb["score"]), fraction=float(pb["fraction"]), crop_sha=csha,
                                            box_orig=vpc.jsonable(pb["orig_box"]), glass_box_orig=it["glass_box_orig"]))
            neg_out[kind], neg_mm[kind] = rr, mm
    print("val mismatch", len(val_mm), "| neg mismatch", {k: len(v) for k, v in neg_mm.items()}, flush=True)
    write_json(out / "val_rows69.json", val_out)
    write_json(out / "neg_rows69.json", dict(neg_out=neg_out, mismatches=dict(val=val_mm[:10], neg={k: v[:5] for k, v in neg_mm.items()})))
    write_json(out / "protected_cache69.json", dict(val=val_meta, neg=neg_cache,
                                                    note="val280 = 68차 캐시 상자로 복원(검출기 재추론 0) · 음성 288 = C 검출기 장면당 1회 재실행(68차 캐시 점수·면적·crop_sha 대조)의 상자·크롭 SHA"))
    np.savez(out / "protected_crops69.npz", val=np.stack(val_crops).astype(np.float32) if val_crops else np.zeros((0, 96, 144), np.float32),
             val_i=np.array([r["i"] for r in val_out], dtype=np.int64),
             neg=np.stack(neg_crops).astype(np.float32) if neg_crops else np.zeros((0, 96, 144), np.float32))
    c_runs = dict(real=0, protected_val=0, protected_neg=neg_meta["n_items"],
                  note="실촬 0(저장 행+복원) · val280 0(캐시 상자 복원) · 음성 288 장면 1회(캐시 대조)")
    # ── 4) 집계 ──
    res = dict(scope="69차 — 코드 거절 리더 끝단. A(r12)=68차 저장 행 재사용, B(cb69)=이번 실행. 실촬 0(복원)·val280 0(캐시 상자 복원)·음성 288 검출기 1회(캐시 대조).",
               device=dev, smoke=bool(args.limit), detector_re_runs=c_runs, crop_contract=crop_counts, crop_sha_failed_n=len(sha_fail),
               crop_status_mismatch_vs_68=len(status_mm), gate=g,
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), reader69_json=None,
                                  rows_real68=sha_file(D68 / "eval" / "rows_real68.jsonl"), val_rows68=sha_file(D68 / "eval" / "val_rows68.json"),
                                  neg_rows68=sha_file(D68 / "eval" / "neg_rows68.json"), reader68_json=sha_file(D68 / "eval" / "reader68.json"),
                                  protected_cache68=sha_file(D68 / "eval" / "protected_cache68.json"),
                                  rows_datumo_C=sha_file(D65 / "eval" / "rows_datumo_C.jsonl"), rows_dc238_C=sha_file(D65 / "eval" / "rows_dc238_C.jsonl"),
                                  neg_rows_C=sha_file(D65 / "eval" / "neg_rows_C.json"),
                                  r12_ckpt=sha_file(r12p), cb69_ckpt=sha_file(cbp), train69_json=sha_file(D69 / "train" / "train69.json"),
                                  control69_json=sha_file(D69 / pre["control"]["dir"] / "control69.json"), prereg69_json=sha_file(D69 / "prereg69.json"),
                                  code_seal69_json=sha_file(D69 / "seal" / "code_seal69.json"), code_crops69_npz=sha_file(D69 / "seal" / "code_crops69.npz"),
                                  trans66_json=sha_file(D66 / "transition66.json")))
    rj = lambda r, arm: judge(r["detector_score"], r["detector_fraction"], r[arm]["text"], r[arm]["conf"], r["source"], r["gt"])   # 실촬 행 판정
    agg = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in rows_out if r["corpus"] == c and (args.limit or r["crop_status"] in ("same", "recovered"))]
        agg[c] = dict(n=len(rs), positive={a_: arm_summary([r for r in rs if r["positive"]], a_, rj) for a_ in ARMS},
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
    # 저장 결과(outcome)과 이번 재판정의 일관성 — val·음성의 세 비교 팔은 저장 행에 outcome 이 있다
    cons_mm = sum(1 for r in val_out for a_ in (REF, L25, A) if judge(r["score"], r["fraction"], r[a_]["text"], r[a_]["conf"], "human", r["value"])["outcome"] != r[a_]["outcome"]) \
        + sum(1 for kind in neg_out for r in neg_out[kind] for a_ in (REF, L25, A)
              if judge(r["score"], r["fraction"], r[a_]["text"], r[a_]["conf"], "synthetic_negative", None)["outcome"] != r[a_]["outcome"])
    vj = lambda r, arm: judge(r["score"], r["fraction"], r[arm]["text"], r[arm]["conf"], "human", r["value"])
    res["val280"] = {a_: outcome_counts(val_out, a_, vj) for a_ in ARMS}
    nj = lambda r, arm: judge(r["score"], r["fraction"], r[arm]["text"], r[arm]["conf"], "synthetic_negative", None)
    gp = lambda r: bool(r["score"] >= cps.GATE_SCORE and r["fraction"] >= cps.GATE_AREA)
    ng_cnt = {}
    for a_ in ARMS:
        d_ = {}
        for kind in neg_out:
            jj = [nj(r, a_) for r in neg_out[kind]]
            gpr = [r for r in neg_out[kind] if gp(r)]
            gpj = [x for x, r in zip(jj, neg_out[kind]) if gp(r)]
            d_[kind] = dict(n=len(jj), gate_pass=len(gpr), stage=dict(Counter(x["stage"] for x in jj)), outcome=dict(Counter(x["outcome"] for x in jj)),
                            confirmed=sum(x["stage"] == "confirmed" for x in jj), gate_pass_stage=dict(Counter(x["stage"] for x in gpj)),
                            gate_pass_blank=sum(1 for r in gpr if not (r[a_]["text"] or "").strip()),
                            gate_pass_mean_conf=(round(float(np.mean([r[a_]["conf"] for r in gpr])), 5) if gpr else None),
                            confirmed_seeds=[r["seed"] for x, r in zip(jj, neg_out[kind]) if x["stage"] == "confirmed"])
        ng_cnt[a_] = d_
    res["negatives"] = ng_cnt
    conf = lambda r, arm: nj(r, arm)["stage"] == "confirmed"
    neg_pairs = {kind: dict(
        B_vs_A=dict(recovered_confirmed=[r["seed"] for r in neg_out[kind] if conf(r, A) and not conf(r, B)],
                    new_confirmed=[r["seed"] for r in neg_out[kind] if conf(r, B) and not conf(r, A)],
                    gate_pass_text_changed=sum(1 for r in neg_out[kind] if gp(r) and (r[A]["text"] or "") != (r[B]["text"] or "")),
                    gate_pass_conf_drop_median=(float(np.median([r[A]["conf"] - r[B]["conf"] for r in neg_out[kind] if gp(r)])) if any(gp(r) for r in neg_out[kind]) else None)),
        B_vs_ref=dict(recovered_confirmed=[r["seed"] for r in neg_out[kind] if conf(r, REF) and not conf(r, B)],
                      new_confirmed=[r["seed"] for r in neg_out[kind] if conf(r, B) and not conf(r, REF)])) for kind in neg_out}
    res["negative_pairs"] = neg_pairs
    def sealed_sum(rows):
        return dict(n=len(rows), stage=dict(Counter(r["stage"] for r in rows)), confirmed=sum(r["stage"] == "confirmed" for r in rows),
                    blank=sum(1 for r in rows if not r["text"].strip()), mean_conf=round(float(np.mean([r["conf"] for r in rows])), 5))
    sd = {arm: sealed_sum(sealed_rows[arm]) for arm in ("A", "B")}
    res["sealed_train_negatives"] = dict(note="학습에 쓴 봉인 코드 크롭을 각 리더로 읽은 결과(train/sealed_rows69.json) — 훈련집합 거절(보호 음성과 가르는 대조군)",
                                         A_r12=sd["A"], B_cb69=sd["B"])
    # ── 진단 집합(66차 고정) ──
    jrow = {r["id"]: r for r in rows_out}

    def diag(ids, label):
        rs = [jrow[i] for i in ids if i in jrow]
        d_ = dict(label=label, n=len(ids), matched=len(rs), missing=len(ids) - len(rs))
        for a_ in ARMS:
            jj = [rj(r, a_) for r in rs]
            d_[a_] = dict(correct=sum(x["outcome"] == "correct" for x in jj), wrong=sum(x["outcome"] == "wrong" for x in jj),
                          first_missing=sum(1 for r in rs if missing_cls(r[a_]["text"], r["gt"]) == "first_missing"),
                          to2=sum(1 for r in rs if (r[a_]["text"] or "").strip().isdigit() and len((r[a_]["text"] or "").strip()) == 2 and len(str(r["gt"])) == 3))
        d_["B_vs_A"] = dict(correcting=sum(1 for r in rs if rj(r, A)["outcome"] != "correct" and rj(r, B)["outcome"] == "correct"),
                            breaking=sum(1 for r in rs if rj(r, A)["outcome"] == "correct" and rj(r, B)["outcome"] != "correct"))
        return d_
    res["diagnostics"] = dict(new_wrong_66=diag([x["id"] for x in tr66["new_wrong"]["rows"]], "66차 새 오확정"),
                              datumo_3digit=diag([r["id"] for r in rows_out if r["corpus"] == "datumo" and r["positive"] and len(str(r["gt"])) == 3], "Datumo 양성 3자리 층"),
                              dc238_lost_66=diag([x["id"] for x in tr66["dc238_positive"]["lost_correct_rows"]], "66차 DC238 정답 이탈"))
    # ── 짝 전이 ──
    def pair(items, jf, keyf):
        j = {keyf(r): {a_: jf(r, a_)["outcome"] for a_ in ARMS} for r in items}
        mk = lambda x, y: dict(new_wrong=[k for k, o in j.items() if o[y] == "wrong" and o[x] != "wrong"],
                               recovered_wrong=[k for k, o in j.items() if o[x] == "wrong" and o[y] != "wrong"],
                               gained_correct=[k for k, o in j.items() if o[y] == "correct" and o[x] != "correct"],
                               lost_correct=[k for k, o in j.items() if o[x] == "correct" and o[y] != "correct"])
        return mk, j
    paired = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in rows_out if r["corpus"] == c and r["positive"] and (args.limit or r["crop_status"] in ("same", "recovered"))]
        mk, _ = pair(rs, rj, lambda r: r["id"])
        paired[c] = dict(n=len(rs), B_vs_A=mk(A, B), B_vs_r5k=mk(REF, B), B_vs_ls55=mk(L25, B))
    mk, _ = pair(val_out, vj, lambda r: r["i"])
    paired["val280"] = dict(n=len(val_out), B_vs_A=mk(A, B), B_vs_r5k=mk(REF, B), B_vs_ls55=mk(L25, B))
    res["paired_counts"] = {c: {k: ({kk: len(vv) for kk, vv in d.items()} if isinstance(d, dict) else d) for k, d in p.items()} for c, p in paired.items()}
    res["paired_ids"] = paired
    # ── 판정(prereg69.json evaluation.rule 그대로 — 68차 A=r12 대비) ──
    dtA, dtB = agg["datumo"]["positive"][A], agg["datumo"]["positive"][B]
    dpA, dpB = agg["dc238"]["positive"][A], agg["dc238"]["positive"][B]
    negA, negB, negR, negL = ng_cnt[A], ng_cnt[B], ng_cnt[REF], ng_cnt[L25]
    tot = lambda d_: sum(v["confirmed"] for v in d_.values())
    base = pre["evaluation"]["baselines_68_r12"]
    baseline_ok = dict(datumo_correct=dtA["correct"] == base["datumo_correct"], datumo_wrong=dtA["wrong"] == base["datumo_wrong"],
                       dc238_positive_correct=dpA["correct"] == base["dc238_positive_correct"], dc238_positive_wrong=dpA["wrong"] == base["dc238_positive_wrong"],
                       val280_correct=res["val280"][A]["correct"] == base["val280_correct"],
                       neg_code_confirmed=negA["code"]["confirmed"] == base["neg_code_confirmed"], neg_total_confirmed=tot(negA) == base["neg_total_confirmed"])
    cond = dict(
        c1_protected_code_confirmed_decreases=negB["code"]["confirmed"] < negA["code"]["confirmed"],
        c2_protected_negatives_confirmed_not_increases=tot(negB) <= tot(negA),
        c3_datumo_correct_not_decreases=dtB["correct"] >= dtA["correct"],
        c4_datumo_wrong_not_increases=dtB["wrong"] <= dtA["wrong"],
        c5_dc238_positive_correct_not_decreases=dpB["correct"] >= dpA["correct"],
        c6_dc238_positive_wrong_not_increases=dpB["wrong"] <= dpA["wrong"],
        c7_val280_correct_not_decreases=res["val280"][B]["correct"] >= res["val280"][A]["correct"],
    )
    passed = bool(all(cond.values()) and all(baseline_ok.values()))
    res["candidate"] = dict(conditions=cond, passed=passed, failed=[k for k, v in cond.items() if not v],
                            parts=dict(protected_code_confirmed=dict(A=negA["code"]["confirmed"], B=negB["code"]["confirmed"], gate_pass=negA["code"]["gate_pass"]),
                                       protected_negatives_confirmed=dict(A=tot(negA), B=tot(negB)),
                                       datumo_correct=dict(A=dtA["correct"], B=dtB["correct"]), datumo_wrong=dict(A=dtA["wrong"], B=dtB["wrong"]),
                                       dc238_positive_correct=dict(A=dpA["correct"], B=dpB["correct"]), dc238_positive_wrong=dict(A=dpA["wrong"], B=dpB["wrong"]),
                                       val280_correct=dict(A=res["val280"][A]["correct"], B=res["val280"][B]["correct"])),
                            reference=dict(
                                r5k=dict(datumo_correct=agg["datumo"]["positive"][REF]["correct"], datumo_wrong=agg["datumo"]["positive"][REF]["wrong"],
                                         dc238_positive_correct=agg["dc238"]["positive"][REF]["correct"], val280_correct=res["val280"][REF]["correct"],
                                         neg_code_confirmed=negR["code"]["confirmed"], neg_total_confirmed=tot(negR)),
                                ls55=dict(datumo_correct=agg["datumo"]["positive"][L25]["correct"], datumo_wrong=agg["datumo"]["positive"][L25]["wrong"],
                                          dc238_positive_correct=agg["dc238"]["positive"][L25]["correct"], val280_correct=res["val280"][L25]["correct"],
                                          neg_code_confirmed=negL["code"]["confirmed"], neg_total_confirmed=tot(negL)),
                                cb69=dict(datumo_correct=dtB["correct"], datumo_wrong=dtB["wrong"], dc238_positive_correct=dpB["correct"],
                                          val280_correct=res["val280"][B]["correct"], neg_code_confirmed=negB["code"]["confirmed"], neg_total_confirmed=tot(negB))),
                            baselines_68_r12=base, baseline_recount_ok=baseline_ok, stored_outcome_mismatch_vs_rejudge=cons_mm,
                            excluded=dict(real_crop_sha_fail=len(sha_fail), val_cache_mismatch=len(val_mm), neg_cache_mismatch={k: len(v) for k, v in neg_mm.items()}),
                            decision=("판정 조건 7개 전부 충족" if passed else "판정 조건 미충족"), rule=pre["evaluation"]["rule"])
    # ── 판(정량 자동 선정 ≤6: 보호 음성 확정 해소·새 확정·실촬 정답 상실, 해시 순서) ──
    rec_seeds = sorted({s for kind in neg_pairs for s in neg_pairs[kind]["B_vs_A"]["recovered_confirmed"]}, key=lambda s: hashlib.sha256(f"69n:{s}".encode()).hexdigest())
    new_seeds = sorted({s for kind in neg_pairs for s in neg_pairs[kind]["B_vs_A"]["new_confirmed"]}, key=lambda s: hashlib.sha256(f"69e:{s}".encode()).hexdigest())
    lost_ids = sorted(set(paired["datumo"]["B_vs_A"]["lost_correct"] + paired["dc238"]["B_vs_A"]["lost_correct"]), key=lambda i: hashlib.sha256(f"69l:{i}".encode()).hexdigest())
    picks = [dict(kind="neg_recovered", seed=s) for s in rec_seeds[:3]] + [dict(kind="neg_new", seed=s) for s in new_seeds[:2]]
    picks += [dict(kind="loss_real", id=i) for i in lost_ids[: PANELS_MAX - len(picks)]]
    picks = picks[:PANELS_MAX]
    res["panels"] = make_panels(out, picks, by_id, jrow, hb553, neg_frame, neg_cache, neg_out) if picks else dict(n=0)
    res["panels"]["picks"] = picks
    res["mismatch_detail"] = dict(val=val_mm[:10], neg={k: v[:5] for k, v in neg_mm.items()}, crop_status=status_mm[:10])
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["reproduce"] = "cd assets_dev/train; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_reader_codeblank_69.py --out <새 폴더>; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_69.py <새 폴더>"
    res["seconds"] = round(time.perf_counter() - T0, 1)
    res["hash_bindings"]["reader69_json"] = None
    write_json(out / name, res)
    res["hash_bindings"]["reader69_json"] = sha_file(out / name)
    write_json(out / name, res)          # 최종 기록(자기 해시 제외 — 재집계가 파일 해시로 대조)
    print(json.dumps(dict(smoke=res["smoke"], crop=crop_counts, sha_fail=len(sha_fail), status_mm=len(status_mm), val=dict(n=len(val_out), mm=len(val_mm)),
                          neg={k: dict(n=len(v), mm=len(neg_mm[k])) for k, v in neg_out.items()},
                          parts=res["candidate"]["parts"], conditions=cond, decision=res["candidate"]["decision"],
                          baseline_ok=all(baseline_ok.values()), panels=res["panels"].get("n"), seconds=res["seconds"], sha256=sha_file(out / name)[:16]), ensure_ascii=False), flush=True)
    print("out", out / name, flush=True)


def outcome_counts(items, arm, jf):
    jj = [jf(r, arm) for r in items]
    cnt = Counter(x["outcome"] for x in jj)
    miss = Counter(x for r, x in zip(items, [missing_cls(r[arm]["text"], r["value"]) for r in items]) if x)
    return dict(n=len(items), outcome=dict(cnt), correct=cnt.get("correct", 0), wrong=cnt.get("wrong", 0), unconfirmed=cnt.get("unconfirmed", 0),
                first_missing=miss.get("first_missing", 0), last_missing=miss.get("last_missing", 0), blank=sum(1 for r in items if not (r[arm]["text"] or "").strip()))


def arm_summary(sel, arm, rj):
    """실촬 양성 행 한 팔 요약 — 68차 eval_reader_ratio_68.arm_summary 과 같은 항목."""
    jj = [rj(r, arm) for r in sel]
    cnt = Counter(x["outcome"] for x in jj)
    miss = Counter(x for r, x in zip(sel, [missing_cls(r[arm]["text"], r["gt"]) for r in sel]) if x)
    dg = Counter()
    for r in sel:
        t, g_ = (r[arm]["text"] or "").strip(), str(r["gt"])
        if t.isdigit() and g_.isdigit():
            dg[f"{len(g_)}→{len(t)}"] += 1
    return dict(n=len(sel), outcome=dict(cnt), correct=cnt.get("correct", 0), wrong=cnt.get("wrong", 0), unconfirmed=cnt.get("unconfirmed", 0),
                first_missing=miss.get("first_missing", 0), last_missing=miss.get("last_missing", 0), blank=sum(1 for r in sel if not (r[arm]["text"] or "").strip()),
                digit_transitions=dict(sorted(dg.items())))


def make_panels(out, picks, by_id, jrow, hb553, neg_frame, neg_cache, neg_out):
    """한 장면 = [실제 416 입력 ×2 + 상자(초록 = C top1, 실촬은 저장 상자) + 사람 밴드(청록, 있으면) 또는 유리 AABB(청록)] — 머리글에 네 판 판독문.
    테두리 색을 픽셀로 확인한다(열지 않는다)."""
    from PIL import Image, ImageDraw, ImageFont
    from candidate_paths_smoke import IN_SIZE
    from train_band import letterbox
    import score_w_real as sw
    pd = out / "panels"
    pd.mkdir(exist_ok=True)
    checks = []
    for n_, pk in enumerate(picks, 1):
        if pk["kind"] == "loss_real":
            i = pk["id"]
            r = jrow[i]
            arr, _meta = sw.load_display(by_id[i]["path"])
            gray = arr
            boxes = [([float(v) for v in r["pred_box_display"]], GREEN)]
            hb = hb553.get(i)
            if hb:
                boxes.append((hb, CYAN))
            header = f"69 loss_real #{n_}  {r['corpus']}  gt {r['gt']}  (crop {r['crop_status']})"
            lines = [(lab, r[arm]) for lab, arm in (("r5k  ", REF), ("ls55 ", L25), ("r12 A", A), ("cb69 B", B))]
            tag = "l"
        else:
            seed = pk["seed"]
            kind = next(k for k in neg_out if any(r["seed"] == seed for r in neg_out[k]))
            r = next(r for r in neg_out[kind] if r["seed"] == seed)
            it = neg_frame[(kind, seed)]
            gray, r_ = it["gray"], it["r"]
            boxes = [([float(v) for v in r["box_orig"]], GREEN)]
            if it.get("glass_box_orig"):
                boxes.append(([float(v) for v in it["glass_box_orig"]], CYAN))
            header = f"69 {pk['kind']} #{n_}  neg {kind}  {seed}  score {r['score']:.3f}"
            lines = [(lab, r[arm]) for lab, arm in (("r5k  ", REF), ("ls55 ", L25), ("r12 A", A), ("cb69 B", B))]
            tag = "n"
        lb416, rl, dx_, dy_ = letterbox(gray, IN_SIZE)
        S = 2
        im = Image.fromarray(lb416).convert("RGB").resize((IN_SIZE * S, IN_SIZE * S), Image.NEAREST)
        d = ImageDraw.Draw(im)
        drawn = []
        for b, col in boxes:
            b4 = [b[0] * rl + dx_, b[1] * rl + dy_, b[2] * rl + dx_, b[3] * rl + dy_]
            d.rectangle([b4[0] * S, b4[1] * S, b4[2] * S, b4[3] * S], outline=col, width=2)
            drawn.append((b4, col))
        HEAD = 112
        canvas = Image.new("RGB", (IN_SIZE * S, HEAD + IN_SIZE * S + 8), (16, 16, 16))
        canvas.paste(im, (0, HEAD))
        dr = ImageDraw.Draw(canvas)
        try:
            f_big, f_small = ImageFont.truetype("arial.ttf", 17), ImageFont.truetype("arial.ttf", 13)
        except OSError:
            f_big = f_small = ImageFont.load_default()
        dr.text((10, 4), header, fill=(255, 255, 255), font=f_big)
        for q_, (lab, x) in enumerate(lines):
            dr.text((10, 30 + 20 * q_), f"{lab} '{(x['text'] or '').strip()}' conf {x['conf']:.3f}", fill=(255, 255, 255), font=f_small)
        px_bad = []
        for b_, col in drawn:
            x0, y0, x1, y1 = int(round(b_[0] * S)), int(round(b_[1] * S)), int(round(b_[2] * S)), int(round(b_[3] * S))
            pts = ([(x, y0) for x in range(x0, x1 + 1, 3)] + [(x, y1) for x in range(x0, x1 + 1, 3)] + [(x0, y) for y in range(y0, y1 + 1, 3)] + [(x1, y) for y in range(y0, y1 + 1, 3)])
            pts = [(x, y) for x, y in pts if 0 <= x < im.width and 0 <= y < im.height]
            if not pts or not any(im.getpixel(pt) == col for pt in pts):
                px_bad.append(dict(color=list(col), box416=[round(v, 2) for v in b_]))
        assert not px_bad, ("그린 상자 테두리 색이 판에 없다", pk, px_bad)
        png = pd / f"{tag}{n_:02d}.png"
        canvas.save(png)
        checks.append(dict(panel=png.name, kind=pk["kind"], id=pk.get("id"), seed=pk.get("seed"), sha256=sha_file(png), overlay_pixels_found=True))
    (pd / "manifest_public.json").write_text(json.dumps(dict(rows=[dict(anon=c["panel"], png=c["panel"], sha256=c["sha256"], kind=c["kind"], n=1) for c in checks]), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(checks), checks=checks, public_sha256=sha_file(pd / "manifest_public.json"),
                note="실제 416 입력 2배, 초록=C top1 상자, 청록=사람 밴드(실촬) 또는 유리 AABB(합성), 머리글에 r5k/ls55/r12/cb69 판독문. GLM 은 열지 않았다(테두리 픽셀 자동 검사만).")


if __name__ == "__main__":
    main()
