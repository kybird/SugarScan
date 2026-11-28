"""66차 — 65차 C 의 새 오확정을 검출·관문·크롭·판독 단계로 분해한다 (2026-11-27, 저장 행만 — 새 추론·학습 0).

검토자 발급 카드 "합성 훈련 후보의 새 오확정을 검출과 판독으로 분해한다"(2026-11-27 21:04, 원문은 카드)의 AC 1~3:
 ① Datumo 2,507·DC238 양성 207을 id 로 C/REF 짝지어 누락·중복·GT 불일치 확인, REF→C 전이(새 오확정 36·오답 해소 19·회복 39·이탈 33) 재현,
   전이마다 REF/C 최종 상태와 마지막 통과 단계의 교차표, DC238 양성 정답에서 무엇을 잃었는지.
 ② 위치 553장: 봉인 ID 집합(43차 position_candidates)과 사람 밴드 상자 좌표 근거를 먼저 확인하고, 각 팔 행의 pred_box_display 로 IoU 를 다시 계산해
   저장 값(REF 43차 후보 IoU·C position IoU·band_diag IoU)과 맞는 행만 쓴다. 위치 라벨이 없는 사진은 '위치 미상'.
 ③ 다음 한 팔의 근거: 새 오확정의 위치 검증 가능 비율·관문 이전 거절 수 / 위치 오인·크롭 문제·위치가 맞아도 판독 오답 / 기기·자릿수별 수와 미상 분모 /
   정확 위치인데 관문에서 막힌 C 사진의 점수·면적 사유와 REF 차이. 관측하지 못한 원인은 단정하지 않는다.
입력: _diag/on_dedup65_20261127/eval(C 행)·_diag/zoom_43_eval_20261126(REF 행·위치 후보)·_diag/oracle_split_20261124(사람 밴드 상자).
사용(assets_dev/train): C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u transition66.py --out _diag/transition66_20261127
"""
import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_confuse_39 as e39
import verify_path_contract_32 as vpc

HERE = Path(__file__).resolve().parent
T0 = time.perf_counter()
REF, C = "REF", "C"
STAGE_ORDER = ["검출 관문 거절(score)", "검출 관문 거절(area)", "검출 관문 거절(score+area)", "판독 빈 출력", "값 파싱 실패", "확신도 미달", "오답 확정", "정답 확정"]
SETS = (("new_wrong", "새 오확정"), ("resolved_wrong", "오답 해소"), ("recovered", "정답 회복"), ("regressed", "정답 이탈"))


def lines(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def box(b):
    return None if not b else [float(v) for v in b]


def iou(a, b):
    return float(vpc.box_iou(a, b)) if a and b else 0.0


def inter_over(a, b):
    """a∩b / area(b) — b 가 기준(사람 밴드 또는 예측 상자)."""
    if not a or not b:
        return 0.0
    w, h = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return (w * h) / ab if ab > 0 else 0.0


def last_stage(r):
    """저장 행의 stage·gate_reason·outcome 으로 마지막 통과 단계."""
    if r["stage"] == "detector_gate":
        return "검출 관문 거절(" + (r.get("gate_reason") or "?") + ")"
    return {"reader": "판독 빈 출력", "value_gate": "값 파싱 실패", "confidence_gate": "확신도 미달"}.get(r["stage"], "오답 확정" if r["outcome"] == "wrong" else "정답 확정" if r["outcome"] == "correct" else str(r["stage"]))


def gate_reason_from_flags(r, th):
    sc, ar = r["detector_score"] >= th["detector"], r["detector_fraction"] >= th["min_fraction"]
    return "" if sc and ar else "score+area" if not sc and not ar else "score" if not sc else "area"


def read_class(r):
    """확정 행의 판독문과 GT 의 자릿수 관계(저장 문자열만)."""
    g, p = str(int(r["gt_value"])), str(r.get("reader_text") or "")
    if not p.isdigit():
        return "판독문 숫자 아님"
    if p == g:
        return "정답(일치)"
    if len(p) < len(g):
        return "앞자리 소실(뒷자리만)" if g.endswith(p) else "뒷자리 소실(앞자리만)" if g.startswith(p) else "자릿수 부족(부분 일치 아님)"
    if len(p) == len(g):
        return "자릿수 같음·값 다름(" + str(sum(1 for a, b in zip(g, p) if a != b)) + "자리 불일치)"
    return "자릿수 초과"


def digit_relation(r):
    g, p = str(int(r["gt_value"])), str(r.get("reader_text") or "")
    if not p.isdigit():
        return "비숫자"
    if len(p) < len(g):
        return "뒷자리만 일치" if g.endswith(p) else "앞자리만 일치" if g.startswith(p) else "자릿수 부족·불일치"
    return "자릿수 같음"


def med(vals):
    v = [x for x in vals if x is not None]
    return round(statistics.median(v), 4) if v else None


def q(vals, p):
    v = sorted(x for x in vals if x is not None)
    return round(v[min(len(v) - 1, int(p * len(v)))], 4) if v else None


def cross(rows_a, rows_b, ids):
    """기준 팔(a) 마지막 단계 × 새 팔(b) 마지막 단계 교차표(행·열 합 포함)."""
    tab = {s: Counter() for s in STAGE_ORDER}
    for i in ids:
        tab[last_stage(rows_a[i])][last_stage(rows_b[i])] += 1
    used = [s for s in STAGE_ORDER if sum(tab[s].values())]
    used_b = [t for t in STAGE_ORDER if any(tab[s][t] for s in STAGE_ORDER)]
    return dict(n=len(ids), rows={s: {t: tab[s][t] for t in used_b} | {"합": sum(tab[s].values())} for s in used},
                cols={t: sum(tab[s][t] for s in STAGE_ORDER) for t in used_b} | {"합": len(ids)})


def pos_block(ids, rows, P, th):
    """위치 라벨이 있는 사진만 — IoU·교집합 비율·점수·면적·관문·크롭·판독 일치."""
    lab = [i for i in ids if P[i]["labeled"] and rows[i].get("_pos_ok")]
    row = lambda k: rows[k]
    return dict(n=len(ids), n_labeled=sum(P[i]["labeled"] for i in ids), n_labeled_usable=len(lab), n_unknown=sum(not P[i]["labeled"] for i in ids),
                iou_ge_05=sum(row(i)["_iou"] >= .5 for i in lab), iou_zero=sum(row(i)["_iou"] == 0 for i in lab), iou_median=med([row(i)["_iou"] for i in lab]),
                inter_over_human_median=med([row(i)["_inter_h"] for i in lab]), inter_over_pred_median=med([row(i)["_inter_p"] for i in lab]),
                gate_pass=sum(row(i)["_gate"] for i in lab), score_pass=sum(row(i)["detector_score"] >= th["detector"] for i in lab), area_pass=sum(row(i)["detector_fraction"] >= th["min_fraction"] for i in lab),
                iou_ge_05_and_gate=sum(row(i)["_iou"] >= .5 and row(i)["_gate"] for i in lab), iou_ge_05_not_gate=sum(row(i)["_iou"] >= .5 and not row(i)["_gate"] for i in lab),
                score_median=med([row(i)["detector_score"] for i in lab]), fraction_median=med([row(i)["detector_fraction"] for i in lab]),
                crop_ok=sum(bool(row(i)["crop_ok"]) for i in lab), confirmed=sum(row(i)["stage"] == "confirmed" for i in lab),
                read_match_gt=sum(row(i)["outcome"] == "correct" for i in lab), confirmed_wrong=sum(row(i)["outcome"] == "wrong" for i in lab),
                wrong_pos_mislocated=sum(row(i)["outcome"] == "wrong" and row(i)["_iou"] < .5 for i in lab),
                wrong_pos_ok_crop_bad=sum(row(i)["outcome"] == "wrong" and row(i)["_iou"] >= .5 and not row(i)["crop_ok"] for i in lab),
                wrong_pos_ok_crop_ok=sum(row(i)["outcome"] == "wrong" and row(i)["_iou"] >= .5 and bool(row(i)["crop_ok"]) for i in lab))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--c65", type=Path, default=HERE / "_diag" / "on_dedup65_20261127" / "eval", help="65차 평가 폴더(C 행·eval65.json)")
    ap.add_argument("--e43", type=Path, default=HERE / "_diag" / "zoom_43_eval_20261126", help="43차 저장(REF 행·위치 후보)")
    ap.add_argument("--oracle", type=Path, default=HERE / "_diag" / "oracle_split_20261124", help="사람 밴드 상자(rows_oracle.jsonl)")
    for a in ("three", "run", "rank", "rb", "hm47", "pool"):
        ap.add_argument(f"--{a}", type=Path, default=HERE / "_diag" / {"three": "w_3seed_20261124", "run": "scale_2k_20261123", "rank": "rank_ab_20261125", "rb": "reader_budget_20261125",
                                                                        "hm47": "heatmap_47_b_20261126", "pool": "scale_pool_20261123"}[a])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for a in ("c65", "e43", "oracle", "three", "run", "rank", "rb", "hm47", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    if (out / "transition66.json").exists():
        raise SystemExit("transition66.json 이 이미 있다 — 기존 산출을 덮어쓰지 않는다.")
    out.mkdir(parents=True, exist_ok=True)
    J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    ev65, ev43 = J(args.c65 / "eval65.json"), J(args.e43 / "eval43.json")
    pc = J(args.e43 / "position_candidates.json")["rows"][REF]
    th = ev65["model"]["thresholds"]
    COH = ("datumo", "dc238")
    Craw, Rraw = {c: lines(args.c65 / f"rows_{c}_C.jsonl") for c in COH}, {c: lines(args.e43 / f"rows_{c}_REF.jsonl") for c in COH}
    hb = {r["id"]: [float(v) for v in r["verify"]["band_box"]] for r in e39.jsonl(args.oracle / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
    g = dict(c_rows_sha_ok=all(sha(args.c65 / f"rows_{c}_C.jsonl") == ev65["hash_bindings"]["new_rows"][f"rows_{c}_C"] for c in COH),
             ref_rows_sha_ok=all(sha(args.e43 / f"rows_{c}_REF.jsonl") == ev43["hash_bindings"]["rows"][f"{c}_REF"] == ev65["hash_bindings"]["stored_rows"]["REF"][f"rows_{c}_REF"] for c in COH),
             sealed_set_ok=bool(len(pc) == 553 == len(hb) and set(pc) == set(hb) and ev65["position"]["n"] == 553 and ev65["position"]["n_stored"] == 553),
             eval_nonsmoke_ok=bool(not ev65["smoke"] and not ev43["smoke"] and ev65["candidate"]["passed"] is True),
             c_model_sha_ok=bool(sha(args.c65.parent / "train" / "ckpt" / "SEL_C_4000.pt") == ev65["model"][C]))
    g["passed"] = bool(all(g.values()))
    print("gate", json.dumps(g), flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 멈춘다")
    Cr = {r["id"]: r for r in Craw["datumo"] + Craw["dc238"]}
    Rr = {r["id"]: r for r in Rraw["datumo"] + Rraw["dc238"]}
    # ── ① 짝짓기: 누락·중복·GT 불일치 ──
    pair = {}
    for name, c_, pos in (("datumo", "datumo", False), ("dc238_positive", "dc238", True)):
        ids_c, ids_r = [r["id"] for r in Craw[c_] if (r["positive"] or not pos)], [r["id"] for r in Rraw[c_] if (r["positive"] or not pos)]
        sc, sr = set(ids_c), set(ids_r)
        pair[name] = dict(n_c=len(ids_c), n_ref=len(ids_r), dup_c=len(ids_c) - len(sc), dup_ref=len(ids_r) - len(sr), missing_in_c=len(sr - sc), missing_in_ref=len(sc - sr), common=len(sc & sr),
                          gt_mismatch=sum(Cr[i]["gt_value"] != Rr[i]["gt_value"] for i in sc & sr), positive_mismatch=sum(Cr[i]["positive"] != Rr[i]["positive"] for i in sc & sr))
    common = sorted(set(Cr) & set(Rr))
    # ── ② 위치 좌표 근거: 사람 밴드 상자 + 각 팔 행의 pred_box_display 로 IoU 를 다시 계산해 저장 값과 맞는 행만 쓴다 ──
    basis = {}
    for arm, rows in ((REF, Rr), (C, Cr)):
        b = Counter()
        for i in common:
            r = rows[i]
            r["_pos_ok"] = False
            if i not in hb:
                r["_iou"] = r["_inter_h"] = r["_inter_p"] = r["_gate"] = None
                continue
            pb = box(r.get("pred_box_display"))
            if not pb:
                b["no_box"] += 1
                r["_iou"] = r["_inter_h"] = r["_inter_p"] = r["_gate"] = None
                continue
            v, ih, ip = iou(pb, hb[i]), inter_over(pb, hb[i]), inter_over(hb[i], pb)
            gate = bool(r["detector_score"] >= th["detector"] and r["detector_fraction"] >= th["min_fraction"])
            r.update(_iou=v, _inter_h=ih, _inter_p=ip, _gate=gate)
            stored_iou = pc[i]["cands"][0]["iou"] if arm == REF else (r.get("position") or {}).get("iou")
            stored_gate = pc[i]["cands"][0]["gate"] if arm == REF else (r.get("position") or {}).get("gate")
            bd = (r.get("band_diag") or {}).get("iou")
            ok = (stored_iou is not None and abs(v - float(stored_iou)) <= 1e-4 and gate == bool(stored_gate)
                  and gate == (bool(r["score_pass"]) and bool(r["area_pass"])) and (r.get("gate_reason") or "") == gate_reason_from_flags(r, th)
                  and (bd is None or abs(v - float(bd)) <= 1e-4)
                  and (arm == C or abs(float(pc[i]["cands"][0]["score"]) - float(r["detector_score"])) <= 1e-5))
            r["_pos_ok"] = bool(ok)
            b["labeled"] += 1
            b["used"] += bool(ok)
            b["stored_iou_match"] += bool(stored_iou is not None and abs(v - float(stored_iou)) <= 1e-4)
            b["has_band_diag"] += bd is not None
            b["band_diag_match"] += bd is not None and abs(v - float(bd)) <= 1e-4
            b["gate_match_stored"] += gate == bool(stored_gate)
            b["gate_flags_consistent"] += gate == (bool(r["score_pass"]) and bool(r["area_pass"])) and (r.get("gate_reason") or "") == gate_reason_from_flags(r, th)
        basis[arm] = dict(b)
    pos_ok_all = all(Rr[i]["_pos_ok"] and Cr[i]["_pos_ok"] for i in hb)
    g["position_basis_ok"] = bool(pos_ok_all and all(basis[a]["used"] == 553 for a in (REF, C)))
    print("position basis", json.dumps({a: basis[a] for a in basis}, ensure_ascii=False), "| all rows usable:", pos_ok_all, flush=True)
    # ── 전이 분류(REF → C) ──
    def cls(o, n):
        if n == "wrong" and o != "wrong":
            return "new_wrong"
        if o == "wrong" and n != "wrong":
            return "resolved_wrong"
        if n == "correct" and o != "correct":
            return "recovered"
        if o == "correct" and n != "correct":
            return "regressed"
        return "unchanged_" + n

    dt = [i for i in common if Cr[i]["corpus"] == "datumo"]
    dp = [i for i in common if Cr[i]["corpus"] == "dc238" and Cr[i]["positive"]]
    T = {i: cls(Rr[i]["outcome"], Cr[i]["outcome"]) for i in common}
    sets = {k: [i for i in dt if T[i] == k] for k, _ in SETS}
    tr65 = ev65["transitions"]["datumo:C_vs_REF"]
    trans_ok = dict(new_wrong=len(sets["new_wrong"]) == tr65["n_new_wrong"] == 36, resolved_wrong=len(sets["resolved_wrong"]) == tr65["n_resolved_wrong"] == 19,
                    recovered=len(sets["recovered"]) == tr65["n_recovered"] == 39, regressed=len(sets["regressed"]) == tr65["n_regressed"] == 33)
    matrix = {o: Counter(Cr[i]["outcome"] for i in dt if Rr[i]["outcome"] == o) for o in ("correct", "wrong", "unconfirmed")}
    LAB = {i: {"labeled": i in hb} for i in common}
    res = dict(scope="66차 65차 C 의 REF 대비 전이를 마지막 통과 단계(검출 관문·판독·값·확신도·확정)와 위치 라벨로 분해 — 저장 행만, 새 추론·학습 0",
               generated_at=time.strftime("%Y-%m-%d %H:%M:%S"), gate=g, thresholds=th, pairing=pair,
               position_basis=dict(REF=basis[REF], C=basis[C], all_rows_usable=bool(pos_ok_all), n_labeled=len(hb),
                                   rule="사람 밴드 상자(oracle rows_oracle verify.band_box)와 각 팔 행의 pred_box_display 로 IoU 를 다시 계산 — REF 는 43차 후보 rank1 IoU·gate·score, C 는 position IoU·gate, band_diag IoU(있는 행), score_pass·area_pass·gate_reason 과 1e-4(점수 1e-5) 안으로 같은 행만 위치 분석에 쓴다. 라벨 없는 사진은 위치 미상."),
               datumo=dict(n=len(dt), matrix={o: dict(matrix[o]) for o in matrix}, sets={k: len(v) for k, v in sets.items()}, reproduce_65th=trans_ok,
                           last_stage=dict(REF=dict(Counter(last_stage(Rr[i]) for i in dt)), C=dict(Counter(last_stage(Cr[i]) for i in dt)))),
               transitions={}, new_wrong={}, dc238_positive={}, position={}, blocked_at_gate={}, by_device={}, by_digits={}, panels={}, hash_bindings={})
    for k, name in SETS:
        ids = sets[k]
        res["transitions"][k] = dict(name=name, n=len(ids), cross_last_stage=cross(Rr, Cr, ids),
                                     ref_last_stage=dict(Counter(last_stage(Rr[i]) for i in ids)), c_last_stage=dict(Counter(last_stage(Cr[i]) for i in ids)),
                                     ref_rejected_at_gate=sum(Rr[i]["stage"] == "detector_gate" for i in ids), c_rejected_at_gate=sum(Cr[i]["stage"] == "detector_gate" for i in ids),
                                     ref_gate_reason=dict(Counter(Rr[i]["gate_reason"] for i in ids)), c_gate_reason=dict(Counter(Cr[i]["gate_reason"] for i in ids)),
                                     c_conf_median=med([Cr[i]["reader_confidence"] for i in ids if Cr[i]["stage"] == "confirmed"]), ref_conf_median=med([Rr[i]["reader_confidence"] for i in ids if Rr[i]["stage"] == "confirmed"]),
                                     position=dict(REF=pos_block(ids, Rr, LAB, th), C=pos_block(ids, Cr, LAB, th)),
                                     ref_read_class=dict(Counter(read_class(Rr[i]) for i in ids if Rr[i]["stage"] == "confirmed")),
                                     c_read_class=dict(Counter(read_class(Cr[i]) for i in ids if Cr[i]["stage"] == "confirmed")),
                                     device=dict(Counter(Cr[i]["device_key"] for i in ids)))
    # ── ③-①② 새 오확정 36장 분해 ──
    nw = sets["new_wrong"]
    detail = lambda i: dict(id=i, gt=Cr[i]["gt_value"], device_key=Cr[i]["device_key"],
                            REF=dict(last_stage=last_stage(Rr[i]), outcome=Rr[i]["outcome"], score=Rr[i]["detector_score"], fraction=Rr[i]["detector_fraction"], gate_reason=Rr[i]["gate_reason"],
                                     reader_text=Rr[i]["reader_text"], conf=Rr[i]["reader_confidence"], iou=Rr[i]["_iou"]),
                            C=dict(last_stage=last_stage(Cr[i]), reader_text=Cr[i]["reader_text"], predicted=Cr[i]["predicted_value"], conf=Cr[i]["reader_confidence"], score=Cr[i]["detector_score"],
                                   fraction=Cr[i]["detector_fraction"], crop_ok=Cr[i]["crop_ok"], iou=Cr[i]["_iou"], gate=Cr[i]["_gate"], read_class=read_class(Cr[i]), digit_relation=digit_relation(Cr[i])))
    res["new_wrong"] = dict(n=len(nw), ref_last_stage=dict(Counter(last_stage(Rr[i]) for i in nw)), ref_rejected_at_gate=sum(Rr[i]["stage"] == "detector_gate" for i in nw),
                            position_verifiable=sum(i in hb for i in nw), position_unknown=sum(i not in hb for i in nw),
                            verifiable_detail=[dict(id=i, iou=Cr[i]["_iou"], inter_over_human=Cr[i]["_inter_h"], gate=Cr[i]["_gate"], read_class=read_class(Cr[i])) for i in nw if i in hb],
                            c_read_class=dict(Counter(read_class(Cr[i]) for i in nw)), c_digit_relation=dict(Counter(digit_relation(Cr[i]) for i in nw)),
                            c_crop_ok=sum(bool(Cr[i]["crop_ok"]) for i in nw), c_score_median=med([Cr[i]["detector_score"] for i in nw]), c_fraction_median=med([Cr[i]["detector_fraction"] for i in nw]),
                            c_conf_median=med([Cr[i]["reader_confidence"] for i in nw]), c_gt_digits=dict(Counter(len(str(int(Cr[i]["gt_value"]))) for i in nw)),
                            c_pred_digits=dict(Counter(Cr[i]["predicted_digit_n"] for i in nw)), device=dict(Counter(Cr[i]["device_key"] for i in nw)), rows=[detail(i) for i in nw])
    res["resolved_wrong"] = dict(n=len(sets["resolved_wrong"]), ref_read_class=dict(Counter(read_class(Rr[i]) for i in sets["resolved_wrong"])), c_last_stage=dict(Counter(last_stage(Cr[i]) for i in sets["resolved_wrong"])),
                                 c_reader_text=dict(Counter(Cr[i]["reader_text"] for i in sets["resolved_wrong"])), rows=[detail(i) for i in sets["resolved_wrong"]])
    res["recovered"] = dict(n=len(sets["recovered"]), rows=[detail(i) for i in sets["recovered"]])
    res["regressed"] = dict(n=len(sets["regressed"]), c_last_stage=dict(Counter(last_stage(Cr[i]) for i in sets["regressed"])),
                            c_reader_text=dict(Counter(Cr[i]["reader_text"] for i in sets["regressed"])), rows=[detail(i) for i in sets["regressed"]])
    # ── ① DC238 양성 207: 무엇을 잃었나 ──
    dm = {o: Counter(Cr[i]["outcome"] for i in dp if Rr[i]["outcome"] == o) for o in ("correct", "wrong", "unconfirmed")}
    dp_T = {i: cls(Rr[i]["outcome"], Cr[i]["outcome"]) for i in dp}
    res["dc238_positive"] = dict(n=len(dp), matrix={o: dict(dm[o]) for o in dm}, sets=dict(Counter(dp_T.values())),
                                 last_stage=dict(REF=dict(Counter(last_stage(Rr[i]) for i in dp)), C=dict(Counter(last_stage(Cr[i]) for i in dp))),
                                 position=dict(REF=pos_block(dp, Rr, LAB, th), C=pos_block(dp, Cr, LAB, th)),
                                 cross_last_stage=cross(Rr, Cr, dp), lost_correct_rows=[detail(i) for i in dp if dp_T[i] == "regressed"],
                                 c_iou_ge_05_but_not_confirmed=[detail(i) for i in dp if Cr[i]["_iou"] is not None and Cr[i]["_iou"] >= .5 and Cr[i]["stage"] != "confirmed"])
    # ── ② 위치 553: 팔별 요약 ──
    all553 = sorted(hb)
    res["position"] = dict(n=len(all553), by_corpus=dict(Counter(Cr[i]["corpus"] for i in all553)), REF=pos_block(all553, Rr, LAB, th), C=pos_block(all553, Cr, LAB, th))
    # ── ③-④ 정확 위치(IoU≥.50)인데 관문에서 막힌 사진 ──
    blk = {REF: [i for i in all553 if Rr[i]["_pos_ok"] and Rr[i]["_iou"] >= .5 and not Rr[i]["_gate"]], C: [i for i in all553 if Cr[i]["_pos_ok"] and Cr[i]["_iou"] >= .5 and not Cr[i]["_gate"]]}
    reason = lambda r: "score+area" if r["detector_score"] < th["detector"] and r["detector_fraction"] < th["min_fraction"] else "score" if r["detector_score"] < th["detector"] else "area"
    res["blocked_at_gate"] = {a: dict(n=len(blk[a]), reasons=dict(Counter(reason(rows[i]) for i in blk[a])), score_median=med([rows[i]["detector_score"] for i in blk[a]]),
                                      score_q10=q([rows[i]["detector_score"] for i in blk[a]], .1), score_q90=q([rows[i]["detector_score"] for i in blk[a]], .9), score_max=max((rows[i]["detector_score"] for i in blk[a]), default=None),
                                      fraction_median=med([rows[i]["detector_fraction"] for i in blk[a]]), fraction_min=min((rows[i]["detector_fraction"] for i in blk[a]), default=None), iou_median=med([rows[i]["_iou"] for i in blk[a]]),
                                      other_arm_on_same_photos=dict(Counter(last_stage((Cr if a == REF else Rr)[i]) for i in blk[a])),
                                      other_arm_same_blocked=sum(1 for i in blk[a] if i in set(blk[C if a == REF else REF])))
                           for a, rows in ((REF, Rr), (C, Cr))}
    res["blocked_at_gate"]["overlap"] = len(set(blk[REF]) & set(blk[C]))
    res["blocked_at_gate"]["gate_not_changed"] = "관문 값(0.25·0.02)은 그대로 두고 사실만 셌다"
    # ── ③-③ 기기·자릿수(분모 명시) ──
    for key, fn in (("device_key", lambda r: r["device_key"]), ("gt_digits", lambda r: str(len(str(int(r["gt_value"])))))):
        tab = {}
        for i in dt:
            k = fn(Cr[i])
            t = tab.setdefault(k, dict(n=0, REF_correct=0, REF_wrong=0, C_correct=0, C_wrong=0, new_wrong=0, recovered=0, regressed=0, resolved_wrong=0))
            t["n"] += 1
            t["REF_correct"] += Rr[i]["outcome"] == "correct"
            t["REF_wrong"] += Rr[i]["outcome"] == "wrong"
            t["C_correct"] += Cr[i]["outcome"] == "correct"
            t["C_wrong"] += Cr[i]["outcome"] == "wrong"
            if T[i] in t:
                t[T[i]] += 1
        res["by_device" if key == "device_key" else "by_digits"] = dict(n_devices=len(tab), unknown=sum(1 for i in dt if not Cr[i]["device_key"]) if key == "device_key" else 0,
                                                                         table=dict(sorted(tab.items(), key=lambda kv: -kv[1]["n"])))
    # ── 행 파일(사진마다 REF·C 요약) + 결과 JSON ──
    def slim(r):
        d = {k: r.get(k) for k in ("outcome", "stage", "gate_reason", "detector_score", "detector_fraction", "crop_ok", "reader_text", "reader_confidence", "predicted_value", "predicted_digit_n", "pred_box_display")}
        d["last_stage"] = last_stage(r)
        if r.get("_iou") is not None:
            d.update(iou=r["_iou"], inter_over_human=r["_inter_h"], inter_over_pred=r["_inter_p"], gate=r["_gate"])
        if r["stage"] == "confirmed":
            d["read_class"] = read_class(r)
        return d

    with open(out / "rows_transition.jsonl", "w", encoding="utf-8") as f:
        for i in common:
            f.write(json.dumps(dict(id=i, corpus=Cr[i]["corpus"], positive=Cr[i]["positive"], gt_value=Cr[i]["gt_value"], device_key=Cr[i]["device_key"], position_labeled=i in hb,
                                    transition=T[i], REF=slim(Rr[i]), C=slim(Cr[i])), ensure_ascii=False) + "\n")
    res["hash_bindings"] = dict(script_sha256=sha(Path(__file__)), c_rows={f"rows_{c}_C": sha(args.c65 / f"rows_{c}_C.jsonl") for c in COH}, ref_rows={f"rows_{c}_REF": sha(args.e43 / f"rows_{c}_REF.jsonl") for c in COH},
                                eval65_json=sha(args.c65 / "eval65.json"), eval43_json=sha(args.e43 / "eval43.json"), position_candidates=sha(args.e43 / "position_candidates.json"),
                                rows_oracle=sha(args.oracle / "rows_oracle.jsonl"), rows_transition=sha(out / "rows_transition.jsonl"))
    res["environment"] = dict(python=platform.python_version())
        # ── ④ 검수판(정량 선별 ≤6, 열지 않음): 라벨이 있는 새 오확정 전부 + DC238 정답 이탈 — REF|C 두 타일 ──
    picks = [("new_wrong_labeled", i) for i in sorted((i for i in nw if i in hb), key=lambda i: hashlib.sha256(f"66nw:{i}".encode()).hexdigest())][:3]
    picks += [("dc238_lost_correct", i) for i in sorted((i for i in dp if dp_T[i] == "regressed"), key=lambda i: hashlib.sha256(f"66dc:{i}".encode()).hexdigest())][:6 - len(picks)]
    if picks:
        import compare_ab_real_path as car
        import diagnose_bn_stats as dbn
        import diagnose_w_3seed as d3
        import score_w_real as sw
        dbn.DEVICE = car.DEVICE = vpc.DEVICE = d3.DEVICE = "cpu"
        g16, ctx = sw.gate(args)
        photos, _lists, mismatch, missing = sw.build_lists(ctx["fz"], None)
        assert not (mismatch or missing), (bool(mismatch), bool(missing))
        res["panels"] = make_panels(out, picks, {p["id"]: p for p in photos}, Rr, Cr, hb)
        res["panels"]["round16_assertions"] = bool(g16["passed"])
        res["panels"]["picks"] = [dict(kind=k, id=i) for k, i in picks]
    res["reproduce"] = "cd assets_dev/train; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u transition66.py --out <새 폴더>; C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u recount_66.py _diag/transition66_20261127 _diag/on_dedup65_20261127 _diag/zoom_43_eval_20261126 _diag/oracle_split_20261124"
    res["seconds"] = round(time.perf_counter() - T0, 1)
    (out / "transition66.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(gate=g["passed"], position_basis=g["position_basis_ok"], reproduce_65th=trans_ok, sets={k: len(v) for k, v in sets.items()},
                          new_wrong=dict(n=len(nw), ref_gate=sum(Rr[i]["stage"] == "detector_gate" for i in nw), labeled=sum(i in hb for i in nw), read_class=res["new_wrong"]["c_read_class"],
                                         digit=res["new_wrong"]["c_digit_relation"]),
                          dc238=res["dc238_positive"]["sets"], blocked={a: res["blocked_at_gate"][a]["n"] for a in (REF, C)}, panels=res["panels"].get("n"),
                          out="transition66.json", sha256=sha(out / "transition66.json")[:16], seconds=res["seconds"]), ensure_ascii=False), flush=True)
    print("out", out / "transition66.json", flush=True)


def make_panels(out, picks, by_id, Rr, Cr, hb):
    """한 사진 = [실제 416 입력 ×2 + 사람 밴드(청록) + REF top1 상자(빨강) | 같은 입력 + C top1 상자(초록)]. 숫자는 저장 행. 테두리 색을 픽셀로 확인한다."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import score_w_real as sw
    from candidate_paths_smoke import IN_SIZE
    from train_band import letterbox
    CYAN, RED, GREEN = (0, 230, 255), (255, 60, 60), (60, 255, 90)
    pd = out / "panels"
    pd.mkdir(exist_ok=True)
    checks, public = [], []
    for n, (kind, i) in enumerate(picks, 1):
        p = by_id[i]
        arr, _meta = sw.load_display(p["path"])
        lb416, r, dx, dy = letterbox(arr, IN_SIZE)
        to416 = lambda b: None if not b else [b[0] * r + dx, b[1] * r + dy, b[2] * r + dx, b[3] * r + dy]
        S = 2
        tiles = []
        for arm, rows, col in ((REF, Rr, RED), (C, Cr, GREEN)):
            im = Image.fromarray(lb416).convert("RGB").resize((IN_SIZE * S, IN_SIZE * S), Image.NEAREST)
            d = ImageDraw.Draw(im)
            drawn = []
            hb4 = to416(hb[i])
            d.rectangle([v * S for v in hb4], outline=CYAN, width=2)
            drawn.append((hb4, CYAN))
            b = to416(rows[i].get("pred_box_display"))
            if b is not None:
                d.rectangle([b[0] * S, b[1] * S, b[2] * S, b[3] * S], outline=col, width=2)
                drawn.append((b, col))
            tiles.append((arm, im, drawn))
        W, HEAD = IN_SIZE * S, 80
        canvas = Image.new("RGB", (2 * W + 8, HEAD + W + 16), (16, 16, 16))
        for k_, (title, im, _d) in enumerate(tiles):
            canvas.paste(im, (k_ * (W + 8), HEAD))
        dr = ImageDraw.Draw(canvas)
        try:
            f_big, f_small = ImageFont.truetype("arial.ttf", 18), ImageFont.truetype("arial.ttf", 13)
        except OSError:
            f_big = f_small = ImageFont.load_default()
        lab = lambda rows: f"{last_stage(rows[i])} '{rows[i]['reader_text']}' score {rows[i]['detector_score']:.4f} frac {rows[i]['detector_fraction']:.4f} iou {rows[i]['_iou']:.2f} crop {'T' if rows[i]['crop_ok'] else 'F'}"
        dr.text((10, 4), f"66 {kind} #{n}  {p['corpus']}  id ...{i[-28:]}  gt {Cr[i]['gt_value']}", fill=(255, 255, 255), font=f_big)
        dr.text((10, 32), "REF " + lab(Rr), fill=(255, 255, 255), font=f_small)
        dr.text((10, 52), "C   " + lab(Cr) + ("  " + read_class(Cr[i]) if Cr[i]["stage"] == "confirmed" else ""), fill=(255, 255, 255), font=f_small)
        px_bad = []
        for title, im, drawn in tiles:
            for b, col in drawn:
                x0, y0, x1, y1 = int(round(b[0] * S)), int(round(b[1] * S)), int(round(b[2] * S)), int(round(b[3] * S))
                pts = ([(x, y0) for x in range(x0, x1 + 1, 3)] + [(x, y1) for x in range(x0, x1 + 1, 3)] + [(x0, y) for y in range(y0, y1 + 1, 3)] + [(x1, y) for y in range(y0, y1 + 1, 3)])
                pts = [(x, y) for x, y in pts if 0 <= x < im.width and 0 <= y < im.height]
                if not pts or not any(im.getpixel(pt) == col for pt in pts):
                    px_bad.append(dict(tile=title, color=list(col), box416=[round(v, 2) for v in b]))
        assert not px_bad, ("그린 상자 테두리 색이 판에 없다", kind, i, px_bad)
        name = f"{kind}_{n:02d}.png"
        canvas.save(pd / name)
        back = np.asarray(Image.open(pd / name).convert("RGB"))
        assert back.shape == (HEAD + W + 16, 2 * W + 8, 3), back.shape
        checks.append(dict(panel=name, kind=kind, id=i, corpus=p["corpus"], size=list(back.shape), sha256=sha(pd / name), overlay_pixels_found=True))
        public.append(dict(anon=name, png=name, sha256=sha(pd / name), kind=kind, n=1))
    (pd / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(checks), checks=checks, public_sha256=sha(pd / "manifest_public.json"),
                note="왼쪽부터 [REF top1 상자(빨강)] [C top1 상자(초록)], cyan=사람 밴드, 같은 실제 416 입력 2배. GLM 은 열지 않았다(테두리 픽셀 자동 검사만).")


if __name__ == "__main__":
    main()
