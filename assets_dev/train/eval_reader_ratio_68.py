"""68차 — 12.5% 국소 대비 리더(RDR_r12_5000) 끝단 평가 (2026-11-27).

A(0%) = 65차 C 저장 행(rows_*_C.jsonl — C 검출기×r5k). B(25%) = 67차 rows_real67.jsonl 의 B 팔(ls55). C(12.5%) = 이번 실행(RDR_r12_5000).
검토자 발급 카드 "국소 대비 증강 비율을 줄여 합성 리더를 학습한다"(2026-11-27 22:40) AC#2·#3.

- 실촬 2,745: rows_real67.jsonl 의 pred_box_display·detector_score·fraction·reader_input_sha256 을 그대로 써 크롭을 복원(§56 경로 — 직접 복원, 어긋나면 ±1px 81탐색)하고
  새 리더만 판독한다. 검출기 재추론 0. 복원 SHA 불일치는 제외·보고(유효 n).
- 보호집합(val280 280·음성 288): 기존 산출에 크롭이 없어 C 검출기를 각 장면에 정확히 1회 실행(lcd_eval_62.output — 검출과 새 리더 판독이 한 호출)해
  사진/seed·프레임 해시·상자·점수·면적·크롭 SHA 를 캐시(protected_cache68.json)하고, 65차 저장 점수·면적과 대조(mismatch 보고)한다. 실촬과 달리 이 568장면의
  검출 순전파는 이번 라운드에서 실제로 실행됐다(67차에도 1회 있었다 — 역사 구분은 §67 정정에 적는다).
- 세 팔 공통: classify_v2(저장/재현 검출 점수·면적 + 각 팔 텍스트·확신도)로 판정을 재적용해 계약을 통일한다. 검출 관문 거절은 그대로 유지.
- 판정(AC#3, 0% 대비): Datumo 정답 증가·오답 감소, DC238 양성 정답 비열화·오답 비증가, val280 정답 비열화, 음성 확정 비증가 — 전부 참이어야 통과.
  25% 팔과의 짝 비교(정답·오답·거절·첫자리 누락·회복/이탈)를 함께 저장. 위치 미상은 그대로 둔다.
- 검증 가능한 위치 오인 표기: 553 라벨 사진의 오답 확정을 사람 밴드 IoU(<.5 = 위치 오인)로 별도 표기(문자열 일치 집계는 고정 규칙 그대로).

사용(assets_dev/train, C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u):
  eval_reader_ratio_68.py --out _diag/reader_ratio68_20261127/eval [--limit N]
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
D68 = HERE / "_diag" / "reader_ratio68_20261127"
D67 = HERE / "_diag" / "reader_on_c67_20261127"
D65 = HERE / "_diag" / "on_dedup65_20261127"
B55_SHA = "55e03e0138ad88cd960f69b50feee7fe3e5ab0d461aba9c3028a6d67230740c5"
A, B, C = "r5k", "ls55", "r12"
ARMS = (A, B, C)
T0 = time.perf_counter()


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
    for a in ("pool", "oracle"):
        ap.add_argument(f"--{a}", type=Path, default=HERE / "_diag" / {"pool": "scale_pool_20261123", "oracle": "oracle_split_20261124"}[a])
    ap.add_argument("--out", type=Path, default=D68 / "eval")
    ap.add_argument("--limit", type=int, default=0, help="연기 — 실촬 앞 N장·val 앞 N장·음성 4개씩")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    for a in ("pool", "oracle", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    name = "reader68_smoke.json" if args.limit else "reader68.json"
    if (out / name).exists():
        raise SystemExit(f"{name} 이 이미 있다 — 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    import score_w_real as sw
    import diagnose_selector_geometry as dsg
    import compare_scale_2k as cs
    import eval_confuse_39 as e39
    import candidate_paths_smoke as cps
    import verify_path_contract_32 as vpc
    import lcd_eval_62 as e62
    from lcd_eval_60 import build_negatives_lcd, _load_cache
    from candidate_paths_smoke import CandidateBReader, crop_loader_path, crop_pixel_range, set_deterministic
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dsg.DEVICE = e62.DEVICE = dev
    set_deterministic()
    J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    tr68 = J(D68 / "train" / "reader_ratio68.json")
    ev65 = J(D65 / "eval" / "eval65.json")
    tr66 = J(HERE / "_diag" / "transition66_20261127" / "transition66.json")
    ev67 = J(D67 / "reader67.json")
    rows67 = [json.loads(l) for l in (D67 / "rows_real67.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    Crow = {c: {r["id"]: r for r in (json.loads(l) for l in (D65 / "eval" / f"rows_{c}_C.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())} for c in ("datumo", "dc238")}
    valC = {o["i"]: o["row"] for o in _load_cache(D65 / "eval" / "val_cache_C.jsonl")}
    val67 = {r_["i"]: r_ for r_ in J(D67 / "val_rows67.json")}
    negC = J(D65 / "eval" / "neg_rows_C.json")
    neg67 = J(D67 / "neg_rows67.json")["neg_out"]
    # ── 0) 관문 ──
    g = dict(
        train68_nonsmoke_ok=tr68["smoke"] is False and tr68["training"]["updates"] == 5000 and tr68["gate"]["passed"] is True,
        train68_budget_ok=tr68["training"]["exposures"].get("transformed_L") == 2501 and tr68["training"]["exposures"].get("transformed_R") == 2501
        and tr68["assignment"]["down_select"]["total"] == 5002 and tr68["assignment"]["down_select"]["counts"] == {"L": 2501, "R": 2501},
        r12_sha_ok=sha_file(D68 / "train" / "ckpt" / "RDR_r12_5000.pt") == tr68["training"]["checkpoint_sha256"]["5000"],
        b55_sha_ok=tr68["base55"]["sha256"] == B55_SHA,
        rows67_ok=bool(len(rows67) == 2745 and ev67["gate"]["passed"] is True and ev67["smoke"] is False and ev67["crop_sha_failed_n"] == 0
                       and ev67["crop_contract"] == {"same": 2691, "recovered": 54}),
        eval65_ok=ev65["smoke"] is False and ev65["gate"]["assets"]["passed"] is True,
        trans66_ok=tr66["gate"]["passed"] is True)
    g["passed"] = bool(all(v is True for v in g.values()))
    write_json(out / "gate.json", g)
    print("gate", json.dumps(g), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 평가를 시작하지 않는다 (gate.json)")
    rdr12 = CandidateBReader().to(dev).eval()
    rdr12.load_state_dict(torch.load(D68 / "train" / "ckpt" / "RDR_r12_5000.pt", map_location=dev)["state"])
    # ── 1) 실촬 — 67차 복원 경로(검출기 재추론 0), 새 리더만 판독 ──
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _info, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745
    by_id = {p["id"]: p for p in photos}
    hb553 = {r_["id"]: [float(v) for v in r_["verify"]["band_box"]] for r_ in e39.jsonl(args.oracle / "rows_oracle.jsonl") if r_.get("limit") and r_.get("verify", {}).get("band_box")}
    CrowM = {**Crow["datumo"], **Crow["dc238"]}
    n_scenes = args.limit or len(rows67)
    rows_out, sha_fail = [], []
    with torch.no_grad():
        for r67 in rows67[:n_scenes]:
            i = r67["id"]
            base = CrowM[i]
            arr, _meta = sw.load_display(by_id[i]["path"])
            crop, crop_status = None, "no_crop"
            if r67["a_crop"]:
                box = [float(v) for v in r67["pred_box_display"]]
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
                                    for d3 in (-1, 0, 1):
                                        P = (PX0 + d0, PY0 + d1, PX1 + d2, PY1 + d3)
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
            t12, c12 = dsg.read_one(rdr12, crop)
            rows_out.append(dict(id=i, corpus=r67["corpus"], positive=r67["positive"], gt=r67["gt"], source=r67["source"],
                                 detector_score=r67["detector_score"], detector_fraction=r67["detector_fraction"], pred_box_display=r67["pred_box_display"],
                                 r5k=r67["A"], ls55=r67["B"], r12=dict(text=t12, conf=round(float(c12), 5)),
                                 crop_status=crop_status, a_crop=r67["a_crop"]))
    crop_counts = dict(Counter(r["crop_status"] for r in rows_out))
    print("real crop contract", crop_counts, "| sha_fail", len(sha_fail), flush=True)
    write_json(out / "crop_sha_failed.json", dict(n=len(sha_fail), rows=sha_fail[:20]))
    with open(out / "rows_real68.jsonl", "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # ── 2) 보호집합 — C 검출기 1회 재실행(검출+새 리더 판독 한 호출) + 메타 캐시 ──
    selC = e62.load_b(D65 / "train" / "ckpt" / "SEL_C_4000.pt")
    pool = cs.Pool(args.pool)
    va_idx = [r_["i"] for r_ in pool.rows if r_["split"] == "val"][: (args.limit or 280)]
    val_out, val_mm, val_meta = [], [], {}
    with torch.no_grad():
        for i in va_idx:
            rowA = valC.get(i)
            if rowA is None:
                continue
            x, r_, dx_, dy_ = cps.frame_tensor(pool.gray(i))
            pb, _obj = e62.output(selC, rdr12, pool.gray(i), x, r_, dx_, dy_)
            val_meta[i] = dict(frame_sha=sha_bytes(np.ascontiguousarray(pool.gray(i)).tobytes()),
                               box=vpc.jsonable(pb["orig_box"]), score=float(pb["score"]), fraction=float(pb["fraction"]),
                               crop_sha=sw.tensor_sha(pb["crop"]) if pb.get("crop") is not None else None)
            if not (abs(float(pb["score"]) - float(rowA["score"])) <= 1e-9 and abs(float(pb["fraction"]) - float(rowA["fraction"])) <= 1e-9):
                val_mm.append(dict(i=i, stored=(rowA["score"], rowA["fraction"]), repro=(float(pb["score"]), float(pb["fraction"]))))
                continue
            o12 = judge(float(pb["score"]), float(pb["fraction"]), pb["text"], pb["confidence"], "human", int(pool.rows[i]["value"]))
            oB = judge(float(pb["score"]), float(pb["fraction"]), val67[i]["B"]["text"], val67[i]["B"]["conf"], "human", int(pool.rows[i]["value"]))
            val_out.append(dict(i=i, value=int(pool.rows[i]["value"]), score=float(pb["score"]), fraction=float(pb["fraction"]),
                                r5k=dict(text=rowA["text"], conf=rowA["confidence"], outcome=rowA["outcome"]),
                                ls55=dict(text=val67[i]["B"]["text"], conf=val67[i]["B"]["conf"], outcome=oB["outcome"]),
                                r12=dict(text=pb["text"], conf=round(float(pb["confidence"]), 5), outcome=o12["outcome"])))
    groups, neg_meta = build_negatives_lcd(args.workers, (4 if args.limit else None))
    assert neg_meta["rerender_identical_all"], neg_meta["mismatches"][:3]
    neg_out, neg_mm, neg_meta_cache = {}, {}, {}
    with torch.no_grad():
        for kind, items in groups.items():
            rr, mm = [], []
            neg_meta_cache[kind] = []
            for k_, it in enumerate(items):
                rowA = negC[kind]["rows"][k_]
                pb, _obj = e62.output(selC, rdr12, it["gray"], it["x"], it["r"], it["dx"], it["dy"])
                neg_meta_cache[kind].append(dict(seed=it["seed"], score=float(pb["score"]), fraction=float(pb["fraction"]),
                                                 crop_sha=sw.tensor_sha(pb["crop"]) if pb.get("crop") is not None else None))
                if rowA["seed"] != it["seed"]:
                    mm.append(dict(k=k_, reason="seed order", stored=rowA["seed"], repro=it["seed"]))
                    continue
                if not (abs(float(pb["score"]) - float(rowA["score"])) <= 1e-9 and abs(float(pb["fraction"]) - float(rowA["fraction"])) <= 1e-9):
                    mm.append(dict(seed=it["seed"], stored=(rowA["score"], rowA["fraction"]), repro=(float(pb["score"]), float(pb["fraction"]))))
                    continue
                o12 = judge(float(pb["score"]), float(pb["fraction"]), pb["text"], pb["confidence"], "synthetic_negative", None)
                oB = judge(float(pb["score"]), float(pb["fraction"]), neg67[kind][k_]["B"]["text"], neg67[kind][k_]["B"]["conf"], "synthetic_negative", None)
                rr.append(dict(seed=it["seed"], score=float(pb["score"]), fraction=float(pb["fraction"]),
                               r5k=dict(text=rowA["text"], conf=rowA["confidence"], stage=rowA["stage"], outcome=rowA["outcome"]),
                               ls55=dict(text=neg67[kind][k_]["B"]["text"], conf=neg67[kind][k_]["B"]["conf"], stage=oB["stage"], outcome=oB["outcome"]),
                               r12=dict(text=pb["text"], conf=round(float(pb["confidence"]), 5), stage=o12["stage"], outcome=o12["outcome"])))
            neg_out[kind] = rr
            neg_mm[kind] = mm
    print("val mismatch", len(val_mm), "| neg mismatch", {k: len(v) for k, v in neg_mm.items()}, flush=True)
    write_json(out / "val_rows68.json", val_out)
    write_json(out / "neg_rows68.json", dict(neg_out=neg_out, mismatches=dict(val=val_mm[:10], neg={k: v[:5] for k, v in neg_mm.items()})))
    write_json(out / "protected_cache68.json", dict(val=val_meta, neg=neg_meta_cache,
                                                    note="C 검출기 보호집합 1회 재실행의 메타 캐시(AC#2) — 67차에도 같은 568장면 1회가 있었다(역사 구분은 §67 정정)."))
    c_runs = dict(real=0, protected_val=len(va_idx), protected_neg=neg_meta["n_items"],
                  note="실촬 0(저장 행+복원) · 보호집합 568장면 1회(검출+새 리더 판독 한 호출)")
    # ── 3) 집계 ──
    res = dict(scope="68차 — 12.5% 국소 대비 리더 끝단. A(0%)=65차 C 저장 행·B(25%)=67차 저장 행 재사용, C(12.5%)=이번 실행. "
                     "실촬은 67차 복원 경로(검출기 재추론 0), 보호집합은 C 검출기 1회 재실행+캐시.",
               device=dev, smoke=bool(args.limit),
               detector_re_runs=c_runs, crop_contract=crop_counts, crop_sha_failed_n=len(sha_fail),
               gate=g,
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), reader68_json=None,
                                  rows_real67=sha_file(D67 / "rows_real67.jsonl"), val_rows67=sha_file(D67 / "val_rows67.json"),
                                  neg_rows67=sha_file(D67 / "neg_rows67.json"), reader67_json=sha_file(D67 / "reader67.json"),
                                  rows_datumo_C=sha_file(D65 / "eval" / "rows_datumo_C.jsonl"), rows_dc238_C=sha_file(D65 / "eval" / "rows_dc238_C.jsonl"),
                                  val_cache_C=sha_file(D65 / "eval" / "val_cache_C.jsonl"), neg_rows_C=sha_file(D65 / "eval" / "neg_rows_C.json"),
                                  r12_ckpt=sha_file(D68 / "train" / "ckpt" / "RDR_r12_5000.pt"), train68_json=sha_file(D68 / "train" / "reader_ratio68.json"),
                                  trans66_json=sha_file(HERE / "_diag" / "transition66_20261127" / "transition66.json")))
    agg = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in rows_out if r["corpus"] == c and (args.limit or r["crop_status"] in ("same", "recovered"))]

        def arm_summary(sel, arm):
            jj = [judge(r["detector_score"], r["detector_fraction"], r[arm]["text"], r[arm]["conf"], r["source"], r["gt"]) for r in sel]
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
        agg[c] = dict(n=len(rs), positive={a_: arm_summary([r for r in rs if r["positive"]], a_) for a_ in ARMS},
                      trap={a_: dict(n=sum(1 for r in rs if not r["positive"]),
                                     unlabeled_confirmed=sum(1 for r in rs if not r["positive"] and judge(r["detector_score"], r["detector_fraction"], r[a_]["text"], r[a_]["conf"], r["source"], r["gt"])["outcome"] == "unlabeled_confirmed"),
                                     stage_confirmed=sum(1 for r in rs if not r["positive"] and judge(r["detector_score"], r["detector_fraction"], r[a_]["text"], r[a_]["conf"], r["source"], r["gt"])["stage"] == "confirmed")) for a_ in ARMS})
        # 검증 가능한 위치 오인 표기(553 라벨 사진의 오답 확정)
        pos_flag = {}
        for a_ in ARMS:
            w553 = [r for r in rs if r["id"] in hb553 and judge(r["detector_score"], r["detector_fraction"], r[a_]["text"], r[a_]["conf"], r["source"], r["gt"])["outcome"] == "wrong"]
            import verify_path_contract_32 as vpc
            pos_flag[a_] = dict(wrong_confirmed_553=len(w553),
                                position_ok=sum(1 for r in w553 if float(vpc.box_iou([float(v) for v in r["pred_box_display"]], hb553[r["id"]])) >= .5),
                                position_mislocated=sum(1 for r in w553 if float(vpc.box_iou([float(v) for v in r["pred_box_display"]], hb553[r["id"]])) < .5))
        agg[c]["wrong_confirmed_553_position"] = pos_flag
    res["by_corpus"] = agg
    va_cnt = {}
    for a_ in ARMS:
        if a_ == A:
            va_cnt[a_] = dict(n=len(val_out), correct=sum(1 for r in val_out if r[A]["outcome"] == "correct"), wrong=sum(1 for r in val_out if r[A]["outcome"] == "wrong"),
                              first_missing=sum(1 for r in val_out if missing_cls(r[A]["text"], r["value"]) == "first_missing"),
                              last_missing=sum(1 for r in val_out if missing_cls(r[A]["text"], r["value"]) == "last_missing"))
        else:
            jj = [judge(r["score"], r["fraction"], r[a_]["text"], r[a_]["conf"], "human", r["value"]) for r in val_out]
            cnt = Counter(x["outcome"] for x in jj)
            miss = Counter(x for r, x in zip(val_out, [missing_cls(r[a_]["text"], r["value"]) for r in val_out]) if x)
            va_cnt[a_] = dict(n=len(val_out), correct=cnt.get("correct", 0), wrong=cnt.get("wrong", 0), first_missing=miss.get("first_missing", 0), last_missing=miss.get("last_missing", 0))
    res["val280"] = va_cnt
    ng_cnt = {}
    for a_ in ARMS:
        d = {}
        for kind in neg_out:
            if a_ == A:
                d[kind] = dict(n=len(neg_out[kind]), gate_pass=sum(1 for r in neg_out[kind] if r[A]["stage"] != "detector_gate"),
                               confirmed=sum(1 for r in neg_out[kind] if r[A]["stage"] == "confirmed"))
            else:
                d[kind] = dict(n=len(neg_out[kind]), gate_pass=sum(1 for r in neg_out[kind] if r[a_]["stage"] != "detector_gate"),
                               confirmed=sum(1 for r in neg_out[kind] if r[a_]["stage"] == "confirmed"))
        ng_cnt[a_] = d
    res["negatives"] = ng_cnt
    # ── 진단 집합(66차 고정) ──
    jrow = {r["id"]: r for r in rows_out}

    def diag(ids, label):
        rs = [jrow[i] for i in ids if i in jrow]
        d_ = dict(label=label, n=len(ids), matched=len(rs), missing=len(ids) - len(rs))
        for a_ in ARMS:
            jj = [judge(r["detector_score"], r["detector_fraction"], r[a_]["text"], r[a_]["conf"], r["source"], r["gt"]) for r in rs]
            d_[a_] = dict(correct=sum(x["outcome"] == "correct" for x in jj), wrong=sum(x["outcome"] == "wrong" for x in jj),
                          first_missing=sum(1 for r, x in zip(rs, [missing_cls(r[a_]["text"], r["gt"]) for r in rs]) if x == "first_missing"),
                          to2=sum(1 for r, x in zip(rs, jj) if (r[a_]["text"] or "").strip().isdigit() and len((r[a_]["text"] or "").strip()) == 2 and len(str(r["gt"])) == 3))
        d_["C_vs_A"] = dict(correcting=sum(1 for r in rs if judge(r["detector_score"], r["detector_fraction"], r[A]["text"], r[A]["conf"], r["source"], r["gt"])["outcome"] != "correct"
                                           and judge(r["detector_score"], r["detector_fraction"], r[C]["text"], r[C]["conf"], r["source"], r["gt"])["outcome"] == "correct"),
                            breaking=sum(1 for r in rs if judge(r["detector_score"], r["detector_fraction"], r[A]["text"], r[A]["conf"], r["source"], r["gt"])["outcome"] == "correct"
                                         and judge(r["detector_score"], r["detector_fraction"], r[C]["text"], r[C]["conf"], r["source"], r["gt"])["outcome"] != "correct"))
        return d_
    res["diagnostics"] = dict(new_wrong_66=diag([x["id"] for x in tr66["new_wrong"]["rows"]], "66차 새 오확정"),
                              datumo_3digit=diag([r["id"] for r in rows_out if r["corpus"] == "datumo" and r["positive"] and len(str(r["gt"])) == 3], "Datumo 양성 3자리 층"),
                              dc238_lost_66=diag([x["id"] for x in tr66["dc238_positive"]["lost_correct_rows"]], "66차 DC238 정답 이탈"))
    # ── 짝 전이 ──
    paired = {}
    for c in ("datumo", "dc238"):
        rs = [r for r in rows_out if r["corpus"] == c and r["positive"] and (args.limit or r["crop_status"] in ("same", "recovered"))]
        j = {r["id"]: {a_: judge(r["detector_score"], r["detector_fraction"], r[a_]["text"], r[a_]["conf"], r["source"], r["gt"])["outcome"] for a_ in ARMS} for r in rs}
        paired[c] = dict(n=len(rs),
                         C_vs_A=dict(new_wrong=[i for i, o in j.items() if o[C] == "wrong" and o[A] != "wrong"], recovered_wrong=[i for i, o in j.items() if o[A] == "wrong" and o[C] != "wrong"],
                                     gained_correct=[i for i, o in j.items() if o[C] == "correct" and o[A] != "correct"], lost_correct=[i for i, o in j.items() if o[A] == "correct" and o[C] != "correct"]),
                         C_vs_B=dict(new_wrong=[i for i, o in j.items() if o[C] == "wrong" and o[B] != "wrong"], recovered_wrong=[i for i, o in j.items() if o[B] == "wrong" and o[C] != "wrong"],
                                     gained_correct=[i for i, o in j.items() if o[C] == "correct" and o[B] != "correct"], lost_correct=[i for i, o in j.items() if o[B] == "correct" and o[C] != "correct"]))
    vj = {r["i"]: {a_: (r[a_]["outcome"] if a_ == A else judge(r["score"], r["fraction"], r[a_]["text"], r[a_]["conf"], "human", r["value"])["outcome"]) for a_ in ARMS} for r in val_out}
    paired["val280"] = dict(n=len(val_out),
                            C_vs_A=dict(new_wrong=[i for i, o in vj.items() if o[C] == "wrong" and o[A] != "wrong"], recovered_wrong=[i for i, o in vj.items() if o[A] == "wrong" and o[C] != "wrong"],
                                        gained_correct=[i for i, o in vj.items() if o[C] == "correct" and o[A] != "correct"], lost_correct=[i for i, o in vj.items() if o[A] == "correct" and o[C] != "correct"]),
                            C_vs_B=dict(new_wrong=[i for i, o in vj.items() if o[C] == "wrong" and o[B] != "wrong"], recovered_wrong=[i for i, o in vj.items() if o[B] == "wrong" and o[C] != "wrong"],
                                        gained_correct=[i for i, o in vj.items() if o[C] == "correct" and o[B] != "correct"], lost_correct=[i for i, o in vj.items() if o[B] == "correct" and o[C] != "correct"]))
    res["paired_counts"] = {c: {k: ({kk: len(vv) for kk, vv in d.items()} if isinstance(d, dict) else d) for k, d in p.items()} for c, p in paired.items()}
    res["paired_ids"] = paired
    # ── 판정(AC#3, 0% 대비) ──
    dtA, dtC = agg["datumo"]["positive"][A], agg["datumo"]["positive"][C]
    dpA, dpC = agg["dc238"]["positive"][A], agg["dc238"]["positive"][C]
    cond = dict(e1_datumo_correct_increases=dtC["correct"] > dtA["correct"], e2_datumo_wrong_decreases=dtC["wrong"] < dtA["wrong"],
                e3_dc238_positive_correct_not_decreases=dpC["correct"] >= dpA["correct"], e4_dc238_positive_wrong_not_increases=dpC["wrong"] <= dpA["wrong"],
                e5_val280_correct_not_decreases=res["val280"][C]["correct"] >= res["val280"][A]["correct"],
                e6_negatives_confirmed_not_increases=sum(v["confirmed"] for v in res["negatives"][C].values()) <= sum(v["confirmed"] for v in res["negatives"][A].values()))
    res["candidate"] = dict(conditions=cond, passed=all(cond.values()), failed=[k for k, v in cond.items() if not v],
                            parts=dict(datumo_correct=dict(A=dtA["correct"], C=dtC["correct"]), datumo_wrong=dict(A=dtA["wrong"], C=dtC["wrong"]),
                                       dc238_positive_correct=dict(A=dpA["correct"], C=dpC["correct"]), dc238_positive_wrong=dict(A=dpA["wrong"], C=dpC["wrong"]),
                                       val280_correct=dict(A=res["val280"][A]["correct"], C=res["val280"][C]["correct"]),
                                       negatives_confirmed=dict(A=sum(v["confirmed"] for v in res["negatives"][A].values()), C=sum(v["confirmed"] for v in res["negatives"][C].values()))),
                            vs_25pct=dict(datumo_correct=dict(B=agg["datumo"]["positive"][B]["correct"], C=dtC["correct"]),
                                          datumo_wrong=dict(B=agg["datumo"]["positive"][B]["wrong"], C=dtC["wrong"]),
                                          val280_correct=dict(B=res["val280"][B]["correct"], C=res["val280"][C]["correct"]),
                                          negatives_confirmed=dict(B=sum(v["confirmed"] for v in res["negatives"][B].values()), C=sum(v["confirmed"] for v in res["negatives"][C].values()))),
                            excluded=dict(real_crop_sha_fail=len(sha_fail), val_repro_mismatch=len(val_mm), neg_repro_mismatch={k: len(v) for k, v in neg_mm.items()}),
                            decision=("판정 조건 6개 전부 충족" if all(cond.values()) else "판정 조건 미충족"),
                            rule="AC#3: Datumo 정답 증가·오답 감소, DC238 양성 정답 비열화·오답 비증가, val280 정답 비열화, 음성 확정 비증가(0% 대비). 25% 팔과의 짝 비교는 함께 저장.")
    # ── 판(정량 선별 ≤6: C 가 정답 회복시킨 장·망친 장, 해시 순서) ──
    picks = []
    gpool = set(paired["datumo"]["C_vs_A"]["gained_correct"]) | set(paired["datumo"]["C_vs_A"]["recovered_wrong"])
    lpool = (set(paired["datumo"]["C_vs_A"]["new_wrong"]) | set(paired["datumo"]["C_vs_A"]["lost_correct"])) - gpool
    picks += [dict(id=i, kind="gain") for i in sorted(gpool - lpool, key=lambda i: hashlib.sha256(f"68g:{i}".encode()).hexdigest())][:3]
    picks += [dict(id=i, kind="loss") for i in sorted(lpool, key=lambda i: hashlib.sha256(f"68l:{i}".encode()).hexdigest())][:3 - len(picks)]
    if args.limit and not picks:
        picks = [dict(id=r["id"], kind=("gain" if q < 1 else "loss")) for q, r in enumerate(rows_out[:2])]
    res["panels"] = make_panels(out, picks, by_id, jrow, hb553) if picks else dict(n=0)
    res["panels"]["picks"] = picks
    res["mismatch_detail"] = dict(val=val_mm[:10], neg={k: v[:5] for k, v in neg_mm.items()})
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["reproduce"] = "cd assets_dev/train; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u eval_reader_ratio_68.py --out <새 폴더>; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_68.py _diag/reader_ratio68_20261127/eval"
    res["seconds"] = round(time.perf_counter() - T0, 1)
    res["hash_bindings"]["reader68_json"] = None
    write_json(out / name, res)
    res["hash_bindings"]["reader68_json"] = sha_file(out / name)
    write_json(out / name, res)          # 최종 기록(자기 해시 제외 — 재집계가 파일 해시로 대조)
    print(json.dumps(dict(smoke=res["smoke"], crop=crop_counts, sha_fail=len(sha_fail), val=dict(n=len(val_out), mm=len(val_mm)),
                          neg={k: dict(n=len(v), mm=len(neg_mm[k])) for k, v in neg_out.items()},
                          candidate=res["candidate"]["decision"], conditions=cond, panels=res["panels"].get("n"),
                          seconds=res["seconds"], sha256=sha_file(out / name)[:16]), ensure_ascii=False), flush=True)
    print("out", out / name, flush=True)


def make_panels(out, picks, by_id, jrow, hb553):
    """한 사진 = [실제 416 입력 + C top1 상자(초록) + 사람 밴드(청록, 있으면)] — 머리글에 r5k/ls55/r12 판독문. 테두리 색을 픽셀로 확인한다(열지 않는다)."""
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
        r = jrow[i]
        arr, _meta = sw.load_display(by_id[i]["path"])
        lb416, r_, dx_, dy_ = letterbox(arr, IN_SIZE)
        S = 2
        im = Image.fromarray(lb416).convert("RGB").resize((IN_SIZE * S, IN_SIZE * S), Image.NEAREST)
        d = ImageDraw.Draw(im)
        drawn = []
        hb = hb553.get(i)
        if hb:
            hb4 = [hb[0] * r_ + dx_, hb[1] * r_ + dy_, hb[2] * r_ + dx_, hb[3] * r_ + dy_]
            d.rectangle([v * S for v in hb4], outline=CYAN, width=2)
            drawn.append((hb4, CYAN))
        b = r["pred_box_display"]
        if b:
            b4 = [b[0] * r_ + dx_, b[1] * r_ + dy_, b[2] * r_ + dx_, b[3] * r_ + dy_]
            d.rectangle([b4[0] * S, b4[1] * S, b4[2] * S, b4[3] * S], outline=GREEN, width=2)
            drawn.append((b4, GREEN))
        HEAD = 92
        canvas = Image.new("RGB", (IN_SIZE * S, HEAD + IN_SIZE * S + 8), (16, 16, 16))
        canvas.paste(im, (0, HEAD))
        dr = ImageDraw.Draw(canvas)
        try:
            f_big, f_small = ImageFont.truetype("arial.ttf", 17), ImageFont.truetype("arial.ttf", 13)
        except OSError:
            f_big = f_small = ImageFont.load_default()
        dr.text((10, 4), f"68 {pk['kind']} #{n_}  {r['corpus']}  gt {r['gt']}  (crop {r['crop_status']})", fill=(255, 255, 255), font=f_big)
        for q_, (lab, arm) in enumerate((("r5k  ", A), ("ls55 ", B), ("r12  ", C))):
            x = r[arm]
            dr.text((10, 30 + 20 * q_), f"{lab} '{(x['text'] or '').strip()}' conf {x['conf']:.3f}", fill=(255, 255, 255), font=f_small)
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
                note="실제 416 입력 2배, 초록=C top1 상자(저장), 청록=사람 밴드(있으면), 머리글에 r5k/ls55/r12 판독문. GLM 은 열지 않았다(테두리 픽셀 자동 검사만).")


if __name__ == "__main__":
    main()
