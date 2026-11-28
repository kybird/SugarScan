"""67차 — 고정한 혈당 크롭에서 국소 대비 학습(55차) 리더 비교 (2026-11-27).
검토자 발급 카드 "고정한 혈당 크롭에서 국소 대비 학습 리더를 비교한다"(2026-11-27 22:18)의 AC 1~4.

A = 65차 C 저장 행(C 검출기 × r5k, _diag/on_dedup65_20261127/eval — 사진 ID·검출 점수·면적·리더 입력 픽셀 SHA 저장).
B = 같은 C 의 후보·크롭·게이트에 리더만 55차 체크포인트(RDR_ls55_5000.pt, sha 55e03e0138ad88cd…)로 바꾼 팔 — 새 검출기 학습·합성 생성·라벨 수정 없음.

입력 복원 계약(AC#1):
- 실촬 2,745: 저장 pred_box_display 로 크롭 복원(§56 의 crop_loader_path + 경계 ±1px 81탐색) → 저장 reader_input_sha256 과 같은 행만 B 판독. 불일치는 명시적으로 제외·보고.
- val280·음성 288: 크롭이 저장에 없으므로 §65 채점 경로(lcd_eval_62 score_val/score_neg 과 같은 순서·같은 r5k 대신 B)로 장면을 다시 지나되,
  재현된 검출 점수·면적이 65차 C 저장 값과 같은 장면만 B 판독에 쓴다(다르면 제외·보고 — 검출기 재추론으로 불일치를 숨기지 않는다).
판정(AC#3): e1 Datumo 정확 확정 증가, e2 Datumo 오확정 감소, e3 DC238 양성 정확 확정 비열화, e4 보호 양성(val280) 정확 확정 비열화, e5 음성 최종 오확정 비증가.
첫자리 누락·3자리→2자리 전이는 별도 보고. 위치 미상에 판독 원인 라벨을 붙이지 않는다. DC238 검출 관문 거절은 B raw 정답이어도 운영 정답으로 세지 않는다(classify_v2 계약).

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  reader_on_c67.py --out _diag/reader_on_c67_20261127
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
ROOT65 = HERE / "_diag" / "on_dedup65_20261127"
TRAIN55 = HERE / "_diag" / "lowsided55_20261126"
TRANS66 = HERE / "_diag" / "transition66_20261127"
A, B = "A", "B"
B55_SHA = "55e03e0138ad88cd960f69b50feee7fe3e5ab0d461aba9c3028a6d67230740c5"
T0 = time.perf_counter()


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a, d in (("c65", ROOT65), ("train55", TRAIN55), ("trans66", TRANS66)):
        ap.add_argument(f"--{a}", type=Path, default=d)
    for a in ("three", "run", "rank", "rb", "hm47", "oracle", "pool"):
        ap.add_argument(f"--{a}", type=Path, default=HERE / "_diag" / {"three": "w_3seed_20261124", "run": "scale_2k_20261123", "rank": "rank_ab_20261125",
                                                                        "rb": "reader_budget_20261125", "hm47": "heatmap_47_b_20261126",
                                                                        "oracle": "oracle_split_20261124", "pool": "scale_pool_20261123"}[a])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 — 실촬 앞 N장·val 앞 N장·음성 4개씩만")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    for a in ("c65", "train55", "trans66", "three", "run", "rank", "rb", "hm47", "oracle", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    name = "reader67_smoke.json" if args.limit else "reader67.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    import score_w_real as sw
    import diagnose_selector_geometry as dsg
    import compare_scale_2k as cs
    import lcd_eval_62 as e62
    from lcd_eval_60 import _load_cache, build_negatives_lcd
    from candidate_paths_smoke import CandidateBReader, crop_loader_path, crop_pixel_range, set_deterministic
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = e62.DEVICE = dsg.DEVICE = dev
    set_deterministic()
    J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    ev65, tr55, tr66 = J(args.c65 / "eval" / "eval65.json"), J(args.train55 / "lowsided55.json"), J(args.trans66 / "transition66.json")
    gate55 = J(args.train55 / "gate.json")
    # ── 0) 관문 — A 저장 행·B 체크포인트 계보·65차/55차 기록 ──
    g = dict(a_rows_sha_ok={f"rows_{c}_C": sha_file(args.c65 / "eval" / f"rows_{c}_C.jsonl") == ev65["hash_bindings"]["new_rows"][f"rows_{c}_C"] for c in ("datumo", "dc238")},
             a_eval65_nonsmoke_ok=ev65["smoke"] is False and ev65["gate"]["assets"]["passed"] is True,
             a_c_model_sha_ok=sha_file(args.c65 / "train" / "ckpt" / "SEL_C_4000.pt") == ev65["model"]["C"],
             a_r5k_sha_ok=sha_file(args.rb / "ckpt" / "RDR_j50_5000.pt") == ev65["model"]["rdr_r5k"],
             b55_sha_ok=sha_file(args.train55 / "ckpt" / "RDR_ls55_5000.pt") == B55_SHA == tr55["training"]["checkpoint_sha256"]["5000"],
             b55_provenance_ok=gate55.get("passed") is True and gate55.get("r5k_provenance_ok") is True,
             b55_base_ok=tr55["r5k"]["sha256"] == sha_file(args.rb / "ckpt" / "RDR_j50_5000.pt"),
             trans66_ok=tr66["gate"]["passed"] is True and tr66["hash_bindings"]["script_sha256"] == sha_file(HERE / "transition66.py"))
    g["passed"] = bool(all(v is True for k, v in g.items() if k.endswith("_ok") and not isinstance(v, dict)) and all(g["a_rows_sha_ok"].values()))
    write_json(out / "gate.json", {k: v for k, v in g.items()})
    print("gate", json.dumps({k: v for k, v in g.items() if k != "a_rows_sha_ok"}, ensure_ascii=False), flush=True)
    assert g["passed"], g
    rdrB = CandidateBReader().to(dev).eval()
    rdrB.load_state_dict(torch.load(args.train55 / "ckpt" / "RDR_ls55_5000.pt", map_location=dev)["state"])
    # ── 1) 실촬 2,745 — §56 크롭 복원 계약 + B 판독 ──
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    Crow = {c: {r["id"]: r for r in (json.loads(l) for l in (args.c65 / "eval" / f"rows_{c}_C.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())} for c in ("datumo", "dc238")}
    assert not sw.verify_images(photos if not args.limit else photos[:args.limit]), "사진 SHA 불일치"
    rows_out = []
    sha_fail = []
    n_scenes = args.limit or 2745
    with torch.no_grad():
        for p in photos[:n_scenes]:
            r = Crow["datumo"].get(p["id"]) or Crow["dc238"].get(p["id"])
            if r is None:
                continue
            arr, meta = sw.load_display(p["path"])
            crop, crop_status, crop_sha_ok = None, "no_crop", None
            if r.get("crop_ok"):
                box = [float(v) for v in r["pred_box_display"]]
                crop = crop_loader_path(arr, box)
                sha = sw.tensor_sha(crop) if crop is not None else None
                crop_sha_ok = sha == r["reader_input_sha256"]
                crop_status = "same" if crop_sha_ok else "search"
                if not crop_sha_ok:                        # §56 과 같은 조치 — 저장 상자가 2자리 반올림이라 경계가 어긋난 경우 ±1px 81탐색
                    H, W = arr.shape[:2]
                    rng0 = crop_pixel_range(arr.shape, box)
                    if rng0 is not None:
                        PX0, PY0, PX1, PY1 = rng0
                        for d0 in (-1, 0, 1):
                            for d1 in (-1, 0, 1):
                                for d2 in (-1, 0, 1):
                                    for d3 in (-1, 0, 1):
                                        P = (PX0 + d0, PY0 + d1, PX1 + d2, PY1 + d3)
                                        if not (0 <= P[0] < P[2] <= W and 0 <= P[1] < P[3] <= H):
                                            continue
                                        cand = cv2.resize(arr[P[1]:P[3], P[0]:P[2]], (144, 96)).astype(np.float32) / 255.0 - 0.5
                                        if sw.tensor_sha(cand) == r["reader_input_sha256"]:
                                            crop, crop_sha_ok, crop_status = cand, True, "recovered"
                                            break
                                    if crop_sha_ok:
                                        break
                                if crop_sha_ok:
                                    break
                            if crop_sha_ok:
                                break
                if not crop_sha_ok:
                    sha_fail.append(dict(id=r["id"], stored=r["reader_input_sha256"], rebuilt=sha))
            b_text, b_conf = "", 0.0
            if crop is not None and crop_sha_ok:
                b_text, b_conf = dsg.read_one(rdrB, crop)
            rows_out.append(dict(id=r["id"], corpus=r["corpus"], positive=r["positive"], gt=r["gt_value"], source=r["label_source"],
                                 detector_score=r["detector_score"], detector_fraction=r["detector_fraction"], pred_box_display=r["pred_box_display"],
                                 A=dict(text=r["reader_text"], conf=r["reader_confidence"], stage=r["stage"], outcome=r["outcome"]),
                                 B=dict(text=b_text, conf=round(float(b_conf), 5)),
                                 crop_status=crop_status, crop_sha_ok=crop_sha_ok, a_crop=r.get("crop_ok", False)))
    crop_counts = dict(Counter(r["crop_status"] for r in rows_out))
    print("real crop contract", crop_counts, "| sha_fail", len(sha_fail), flush=True)
    write_json(out / "crop_sha_failed.json", dict(n=len(sha_fail), rows=sha_fail[:20]))
    with open(out / "rows_real67.jsonl", "w", encoding="utf-8") as f:      # 재집계용 실촬 행(A·B 텍스트·판정 재적용 가능)
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # ── 2) val280·음성 288 — §65 채점 경로 재현(리더만 B) + 저장 검출 점수·면적 동치 계약 ──
    import candidate_paths_smoke as cps
    valC = {o["i"]: o["row"] for o in _load_cache(args.c65 / "eval" / "val_cache_C.jsonl")}
    negC = J(args.c65 / "eval" / "neg_rows_C.json")
    selC = e62.load_b(args.c65 / "train" / "ckpt" / "SEL_C_4000.pt")
    pool = cs.Pool(args.pool)
    va_idx = [r_["i"] for r_ in pool.rows if r_["split"] == "val"][: (args.limit or 280)]
    val_out, val_mismatch = [], []
    with torch.no_grad():
        for i in va_idx:
            rowA = valC.get(i)
            x, r_, dx_, dy_ = cps.frame_tensor(pool.gray(i))
            pb, _obj = e62.output(selC, rdrB, pool.gray(i), x, r_, dx_, dy_)
            if rowA is not None and not (abs(float(pb["score"]) - float(rowA["score"])) <= 1e-9 and abs(float(pb["fraction"]) - float(rowA["fraction"])) <= 1e-9):
                val_mismatch.append(dict(i=i, stored=(rowA["score"], rowA["fraction"]), repro=(pb["score"], pb["fraction"])))
                continue
            vB = cps.classify_v2(pb["score"], pb["fraction"], pb["text"], pb["confidence"], dict(source="human", value=int(pool.rows[i]["value"])))
            val_out.append(dict(i=i, value=pool.rows[i]["value"], score=pb["score"], fraction=pb["fraction"],
                                A=dict(text=rowA["text"], conf=rowA["confidence"], stage=rowA["stage"], outcome=rowA["outcome"]) if rowA else None,
                                B=dict(text=pb["text"], conf=pb["confidence"], stage=vB["stage"], outcome=vB["outcome"])))
    groups, neg_meta = build_negatives_lcd(args.workers, (4 if args.limit else None))
    assert neg_meta["rerender_identical_all"], neg_meta["mismatches"][:3]
    neg_out, neg_mismatch = {}, {}
    with torch.no_grad():
        for kind, items in groups.items():
            rr, mm = [], []
            for k_, it in enumerate(items):
                rowA = negC[kind]["rows"][k_]
                pb, _obj = e62.output(selC, rdrB, it["gray"], it["x"], it["r"], it["dx"], it["dy"])
                if not (abs(float(pb["score"]) - float(rowA["score"])) <= 1e-9 and abs(float(pb["fraction"]) - float(rowA["fraction"])) <= 1e-9):
                    mm.append(dict(seed=it["seed"], stored=(rowA["score"], rowA["fraction"]), repro=(pb["score"], pb["fraction"])))
                    continue
                vB = cps.classify_v2(pb["score"], pb["fraction"], pb["text"], pb["confidence"], dict(source="synthetic_negative", value=None))
                rr.append(dict(seed=it["seed"], score=pb["score"], fraction=pb["fraction"],
                               A=dict(text=rowA["text"], conf=rowA["confidence"], stage=rowA["stage"], outcome=rowA["outcome"]),
                               B=dict(text=pb["text"], conf=pb["confidence"], stage=vB["stage"], outcome=vB["outcome"])))
            neg_out[kind] = rr
            neg_mismatch[kind] = mm
    print("val mismatch", len(val_mismatch), "| neg mismatch", {k: len(v) for k, v in neg_mismatch.items()}, flush=True)
    write_json(out / "val_rows67.json", val_out)
    write_json(out / "neg_rows67.json", dict(neg_out=neg_out, val_mismatch=val_mismatch[:10], neg_mismatch={k: v[:5] for k, v in neg_mismatch.items()}))
    # ── 3) 채점(classify_v2 계약 — 검출 점수·면적은 A 저장 값 그대로) ──
    def judge_real(row):
        o = {}
        for arm in (A, B):
            v = cps.classify_v2(row["detector_score"], row["detector_fraction"], row[arm]["text"], row[arm]["conf"],
                                dict(source=row["source"], value=row["gt"]))
            o[arm] = v
        return o

    res = dict(scope="67차 — 65차 C 저장 행(A: C 검출기×r5k) 대 같은 크롭의 55차 국소 대비 리더(B: RDR_ls55_5000). 검출기·전처리·후처리·문턱 고정, 검출기 재추론 없음(재현 검출 점수·면적 ≠ 저장 값인 장면은 제외·보고).",
               device=dev, smoke=bool(args.limit), gate=g, crop_contract=crop_counts, crop_sha_failed_n=len(sha_fail),
               val280=dict(n=len(val_out), mismatch=len(val_mismatch)), negatives=dict(n={k: len(v) for k, v in neg_out.items()}, mismatch={k: len(v) for k, v in neg_mismatch.items()}),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), eval65_json=sha_file(args.c65 / "eval" / "eval65.json"),
                                  rows_datumo_C=sha_file(args.c65 / "eval" / "rows_datumo_C.jsonl"), rows_dc238_C=sha_file(args.c65 / "eval" / "rows_dc238_C.jsonl"),
                                  val_cache_C=sha_file(args.c65 / "eval" / "val_cache_C.jsonl"), neg_rows_C=sha_file(args.c65 / "eval" / "neg_rows_C.json"),
                                  b55_ckpt=sha_file(args.train55 / "ckpt" / "RDR_ls55_5000.pt"), train55_json=sha_file(args.train55 / "lowsided55.json"),
                                  trans66_json=sha_file(args.trans66 / "transition66.json")))
    agg = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in rows_out if r["corpus"] == c and (args.limit or r["crop_sha_ok"] or not r["a_crop"])]
        pos = [r for r in rs if r["positive"]]
        trap = [r for r in rs if not r["positive"]]

        def arm_summary(sel, arm):
            cnt = Counter(judge_real(r)[arm]["outcome"] for r in sel)
            miss = Counter(x for r in sel for x in [missing_cls(r[arm]["text"], r["gt"])] if x)
            dg = Counter()
            for r in sel:
                t, g_ = (r[arm]["text"] or "").strip(), str(r["gt"])
                if t.isdigit() and g_.isdigit():
                    dg[f"{len(g_)}→{len(t)}"] += 1
            return dict(n=len(sel), outcome=dict(cnt), correct=cnt.get("correct", 0), wrong=cnt.get("wrong", 0), unconfirmed=cnt.get("unconfirmed", 0),
                        first_missing=miss.get("first_missing", 0), last_missing=miss.get("last_missing", 0), blank=sum(1 for r in sel if not (r[arm]["text"] or "").strip()),
                        digit_transitions=dict(sorted(dg.items())))

        agg[c] = dict(positive={a_: arm_summary(pos, a_) for a_ in (A, B)},
                      trap={a_: dict(n=len(trap), unlabeled_confirmed=sum(1 for r in trap if judge_real(r)[a_]["outcome"] == "unlabeled_confirmed"),
                                     stage_confirmed=sum(1 for r in trap if judge_real(r)[a_]["stage"] == "confirmed")) for a_ in (A, B)},
                      n=len(rs))
    res["by_corpus"] = agg

    def val_arm(arm):
        cnt = Counter(r[arm]["outcome"] for r in val_out)
        miss = Counter(x for r in val_out for x in [missing_cls(r[arm]["text"], r["value"])] if x)
        return dict(n=len(val_out), outcome=dict(cnt), correct=cnt.get("correct", 0), wrong=cnt.get("wrong", 0),
                    first_missing=miss.get("first_missing", 0), last_missing=miss.get("last_missing", 0))

    res["val280_arms"] = {a_: val_arm(a_) for a_ in (A, B)}
    res["negatives_arms"] = {a_: {k: dict(n=len(neg_out[k]), gate_pass=sum(1 for r in neg_out[k] if r[a_]["stage"] != "detector_gate"),
                                                    confirmed=sum(1 for r in neg_out[k] if r[a_]["stage"] == "confirmed")) for k in neg_out} for a_ in (A, B)}
    # ── 4) 진단 집합(사전 고정) — 66차 새 오확정 36·Datumo 3자리 층·DC238 정답 이탈 2 ──
    jrow = {r["id"]: r for r in rows_out}
    nw66 = [x["id"] for x in tr66["new_wrong"]["rows"]]
    d3 = [r["id"] for r in rows_out if r["corpus"] == "datumo" and r["positive"] and len(str(r["gt"])) == 3]
    lost66 = [x["id"] for x in tr66["dc238_positive"]["lost_correct_rows"]]

    def diag(ids, label):
        rs = [jrow[i] for i in ids if i in jrow]
        return dict(label=label, n=len(ids), matched=len(rs), missing=len(ids) - len(rs), ids=ids,
                    A=dict(correct=sum(judge_real(r)[A]["outcome"] == "correct" for r in rs), wrong=sum(judge_real(r)[A]["outcome"] == "wrong" for r in rs),
                           first_missing=sum(1 for r in rs if missing_cls(r[A]["text"], r["gt"]) == "first_missing"),
                           to2=sum(1 for r in rs if (r[A]["text"] or "").strip().isdigit() and len((r[A]["text"] or "").strip()) == 2 and len(str(r["gt"])) == 3)),
                    B=dict(correct=sum(judge_real(r)[B]["outcome"] == "correct" for r in rs), wrong=sum(judge_real(r)[B]["outcome"] == "wrong" for r in rs),
                           first_missing=sum(1 for r in rs if missing_cls(r[B]["text"], r["gt"]) == "first_missing"),
                           to2=sum(1 for r in rs if (r[B]["text"] or "").strip().isdigit() and len((r[B]["text"] or "").strip()) == 2 and len(str(r["gt"])) == 3)),
                    b_text_change_correcting=sum(1 for r in rs if judge_real(r)[A]["outcome"] != "correct" and judge_real(r)[B]["outcome"] == "correct"),
                    b_text_change_breaking=sum(1 for r in rs if judge_real(r)[A]["outcome"] == "correct" and judge_real(r)[B]["outcome"] != "correct"))

    res["diagnostics"] = dict(new_wrong_66=diag(nw66, "66차 새 오확정 36장"), datumo_3digit=diag(d3, "Datumo 양성 3자리 층"), dc238_lost_66=diag(lost66, "66차 DC238 정답 이탈 2장"))
    # ── 5) 짝 전이(실촬 양성) ──
    paired = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in rows_out if r["corpus"] == c and r["positive"] and (args.limit or r["crop_sha_ok"] or not r["a_crop"])]
        j = {r["id"]: judge_real(r) for r in rs}
        paired[c] = dict(n=len(rs),
                         new_wrong=[r["id"] for r in rs if j[r["id"]][B]["outcome"] == "wrong" and j[r["id"]][A]["outcome"] != "wrong"],
                         recovered_wrong=[r["id"] for r in rs if j[r["id"]][A]["outcome"] == "wrong" and j[r["id"]][B]["outcome"] != "wrong"],
                         gained_correct=[r["id"] for r in rs if j[r["id"]][B]["outcome"] == "correct" and j[r["id"]][A]["outcome"] != "correct"],
                         lost_correct=[r["id"] for r in rs if j[r["id"]][A]["outcome"] == "correct" and j[r["id"]][B]["outcome"] != "correct"])
    vj = {r["i"]: (r[A]["outcome"], r[B]["outcome"]) for r in val_out}
    paired["val280"] = dict(n=len(val_out), new_wrong=[i for i, (a_, b_) in vj.items() if b_ == "wrong" and a_ != "wrong"],
                            recovered_wrong=[i for i, (a_, b_) in vj.items() if a_ == "wrong" and b_ != "wrong"],
                            gained_correct=[i for i, (a_, b_) in vj.items() if b_ == "correct" and a_ != "correct"],
                            lost_correct=[i for i, (a_, b_) in vj.items() if a_ == "correct" and b_ != "correct"])
    res["paired"] = {c: {k: (len(v) if isinstance(v, list) else v) for k, v in d.items()} for c, d in paired.items()}
    res["paired_ids"] = {c: {k: v for k, v in d.items() if isinstance(v, list)} for c, d in paired.items()}
    # ── 6) 판정(AC#3) — 제외가 있으면 그 사유와 함께 ──
    if not args.limit:
        dtA, dtB = agg["datumo"]["positive"][A], agg["datumo"]["positive"][B]
        dpA, dpB = agg["dc238"]["positive"][A], agg["dc238"]["positive"][B]
        vA, vB = res["val280_arms"][A], res["val280_arms"][B]
        confA = sum(v_["confirmed"] for v_ in res["negatives_arms"][A].values())
        confB = sum(v_["confirmed"] for v_ in res["negatives_arms"][B].values())
        excluded = dict(real_crop_sha_fail=len(sha_fail), val_detector_mismatch=len(val_mismatch),
                        neg_detector_mismatch={k: len(v) for k, v in neg_mismatch.items()})
        cond = dict(e1_datumo_correct_increases=dtB["correct"] > dtA["correct"], e2_datumo_wrong_decreases=dtB["wrong"] < dtA["wrong"],
                    e3_dc238_positive_correct_not_decreases=dpB["correct"] >= dpA["correct"], e4_val280_correct_not_decreases=vB["correct"] >= vA["correct"],
                    e5_negatives_confirmed_not_increases=confB <= confA)
        res["candidate"] = dict(conditions=cond, passed=all(cond.values()), failed=[k for k, v in cond.items() if not v],
                                parts=dict(datumo_correct=dict(A=dtA["correct"], B=dtB["correct"]), datumo_wrong=dict(A=dtA["wrong"], B=dtB["wrong"]),
                                           dc238_positive_correct=dict(A=dpA["correct"], B=dpB["correct"]), val280_correct=dict(A=vA["correct"], B=vB["correct"]),
                                           negatives_confirmed=dict(A=confA, B=confB)),
                                excluded=excluded,
                                decision=("판정 조건 5개 전부 충족" if all(cond.values()) else "판정 조건 미충족"),
                                rule="AC#3: Datumo 정확 확정 증가·오확정 감소, DC238 양성 정확 확정 비열화, 보호 양성 정확 확정 비열화·음성 최종 오확정 비증가. 제외 사유와 유효 n 을 함께 보고한다. 위치 미상에 판독 원인 라벨을 부여하지 않는다.")
    # ── 7) 판(정량 선별 ≤6: B 가 회복시킨 장·B 가 망친 장, 해시 순서) ──
    picks = []
    pool_ids = paired["datumo"]["gained_correct"] + paired["datumo"]["recovered_wrong"]
    picks += [dict(id=i, kind="gain") for i in sorted(set(pool_ids), key=lambda i: hashlib.sha256(f"67g:{i}".encode()).hexdigest())][:3]
    pool_ids = paired["datumo"]["new_wrong"] + paired["datumo"]["lost_correct"]
    picks += [dict(id=i, kind="loss") for i in sorted(set(pool_ids), key=lambda i: hashlib.sha256(f"67l:{i}".encode()).hexdigest())][:3 - len(picks)]
    if args.limit and not picks:
        picks = [dict(id=r["id"], kind=("gain" if q < 1 else "loss")) for q, r in enumerate(rows_out[:2])]
    import eval_confuse_39 as e39
    hb_map = {r_["id"]: [float(v) for v in r_["verify"]["band_box"]] for r_ in e39.jsonl(args.oracle / "rows_oracle.jsonl") if r_.get("limit") and r_.get("verify", {}).get("band_box")}
    res["panels"] = make_panels(out, picks, by_id, jrow, judge_real, hb_map) if picks else dict(n=0)
    res["panels"]["picks"] = picks
    res["mismatch_detail"] = dict(val=val_mismatch[:10], neg={k: v[:5] for k, v in neg_mismatch.items()})
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["reproduce"] = "cd assets_dev/train; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u reader_on_c67.py --out <새 폴더>; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_67.py _diag/reader_on_c67_20261127"
    res["seconds"] = round(time.perf_counter() - T0, 1)
    write_json(out / name, res)
    print(json.dumps(dict(smoke=res["smoke"], gate=g["passed"], crop=crop_counts, sha_fail=len(sha_fail), val=dict(n=len(val_out), mm=len(val_mismatch)),
                          neg={k: dict(n=len(v), mm=len(neg_mismatch[k])) for k, v in neg_out.items()},
                          candidate=res.get("candidate", {}).get("decision"), conditions=res.get("candidate", {}).get("conditions"),
                          panels=res["panels"].get("n"), seconds=res["seconds"], sha256=sha_file(out / name)[:16]), ensure_ascii=False), flush=True)
    print("out", out / name, flush=True)


def make_panels(out, picks, by_id, jrow, judge_real, hb_map):
    """한 사진 = [실제 416 입력 + C top1 상자(초록) + 사람 밴드(청록, 있으면)] — 머리글에 A/B 판독문·확신도·판정. 테두리 색을 픽셀로 확인한다(열지 않는다)."""
    from PIL import Image, ImageDraw, ImageFont
    from candidate_paths_smoke import IN_SIZE
    from train_band import letterbox
    import score_w_real as sw
    CYAN, GREEN = (0, 230, 255), (60, 255, 90)
    pd = out / "panels"
    pd.mkdir(exist_ok=True)
    checks, public = [], []
    for n_, pk in enumerate(picks, 1):
        i = pk["id"]
        p = by_id[i]
        r = jrow[i]
        arr, _meta = sw.load_display(p["path"])
        lb416, r_, dx_, dy_ = letterbox(arr, IN_SIZE)
        S = 2
        im = Image.fromarray(lb416).convert("RGB").resize((IN_SIZE * S, IN_SIZE * S), Image.NEAREST)
        d = ImageDraw.Draw(im)
        drawn = []
        hb = hb_map.get(i)
        if hb:
            hb4 = [hb[0] * r_ + dx_, hb[1] * r_ + dy_, hb[2] * r_ + dx_, hb[3] * r_ + dy_]
            d.rectangle([v * S for v in hb4], outline=CYAN, width=2)
            drawn.append((hb4, CYAN))
        b = r["pred_box_display"]
        if b:
            b4 = [b[0] * r_ + dx_, b[1] * r_ + dy_, b[2] * r_ + dx_, b[3] * r_ + dy_]
            d.rectangle([b4[0] * S, b4[1] * S, b4[2] * S, b4[3] * S], outline=GREEN, width=2)
            drawn.append((b4, GREEN))
        HEAD = 76
        canvas = Image.new("RGB", (IN_SIZE * S, HEAD + IN_SIZE * S + 8), (16, 16, 16))
        canvas.paste(im, (0, HEAD))
        dr = ImageDraw.Draw(canvas)
        try:
            f_big, f_small = ImageFont.truetype("arial.ttf", 17), ImageFont.truetype("arial.ttf", 13)
        except OSError:
            f_big = f_small = ImageFont.load_default()
        ja, jb = judge_real(r)[A], judge_real(r)[B]
        dr.text((10, 4), f"67 {pk['kind']} #{n_}  {r['corpus']}  gt {r['gt']}  (crop {r['crop_status']})", fill=(255, 255, 255), font=f_big)
        dr.text((10, 30), f"A r5k   '{r[A]['text']}' conf {r[A]['conf']:.3f} → {ja['outcome']}", fill=(255, 255, 255), font=f_small)
        dr.text((10, 52), f"B ls55  '{r[B]['text']}' conf {r[B]['conf']:.3f} → {jb['outcome']}", fill=(255, 255, 255), font=f_small)
        px_bad = []
        for b_, col in drawn:
            x0, y0, x1, y1 = int(round(b_[0] * S)), int(round(b_[1] * S)), int(round(b_[2] * S)), int(round(b_[3] * S))
            pts = ([(x, y0) for x in range(x0, x1 + 1, 3)] + [(x, y1) for x in range(x0, x1 + 1, 3)] + [(x0, y) for y in range(y0, y1 + 1, 3)] + [(x1, y) for y in range(y0, y1 + 1, 3)])
            pts = [(x, y) for x, y in pts if 0 <= x < im.width and 0 <= y < im.height]
            if not pts or not any(im.getpixel(pt) == col for pt in pts):
                px_bad.append(dict(color=list(col), box416=[round(v, 2) for v in b_]))
        assert not px_bad, ("그린 상자 테두리 색이 판에 없다", pk, px_bad)
        png = pd / f"{'g' if pk['kind'] == 'gain' else 'l'}{n_:02d}.png"
        canvas.save(png)
        checks.append(dict(panel=png.name, kind=pk["kind"], id=i, corpus=r["corpus"], sha256=sha_file(png), overlay_pixels_found=True))
        public.append(dict(anon=png.name, png=png.name, sha256=sha_file(png), kind=pk["kind"], n=1))
    (pd / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(checks), checks=checks, public_sha256=sha_file(pd / "manifest_public.json"),
                note="실제 416 입력 2배, 초록=C top1 상자(저장), 청록=사람 밴드(있으면). 머리글에 A(r5k)/B(ls55) 판독문·확신도·판정. GLM 은 열지 않았다(테두리 픽셀 자동 검사만).")


if __name__ == "__main__":
    main()