"""39차 — 혼동 영역 단일축 A/B 평가 (rows 0.30, 2026-11-25).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 21:39 지시(원문):
"두 팔 최종 4K를 합성 보호 양성 280·음성 288, 기존 Datumo 2507 및 DC238 전체 238(양성 207·혼합 31 분리)의 동일 예측
경로로 비교한다. 기존 사람 밴드 553은 위치 진단만 하고 실제 크롭 포함, IoU 기준, score+area 통과 위치와 top1/5를 구분한다.
각 코퍼스의 정답확정·오확정·미확정과 A/B 및 고정 기준과의 장별 전이, 새 오확정 ID와 이탈 경로를 올려라. 새 오확정과 회복은
다른 지표이며 정답 이득으로 오확정을 상쇄하지 않는다. 1차 후보 조건은 A 대비 Datumo 정답확정 증가와 위치 통과 개선, 두 실촬
양성 코퍼스 각각에서 오확정 증가 없음, DC238 양성 정답 회귀 및 혼합 확정 증가 없음, 보호셋 정답/안전 회귀 없음. 고정 기준에
안전상 열화가 있으면 후보 보류. 부호검정을 쓰면 사진 단위 탐색 지표로만 쓰고, 가능한 그룹 기준 비교를 별도 적어라."

세 팔(리더 r5k 고정, 게이트·정규화·확정 코드 고정):
  A39 = 빗금 팔 4K, B39 = 시간·날짜 숫자 팔 4K, REF = 24차 rank B 4K(고정 기준).
관문: 보존된 25차 B×r5k 고정 행(rows_*_B_r5k.jsonl)과 합성 B_r5k 기록을 REF 팔로 다시 내어 장별 동치(평가 스모크).
어긋나면 비교 전 handoff. 실촬 학습 0, 실촬은 평가에만 쓴다.

사용(assets_dev/train, melotts python -B -u): eval_confuse_39.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123
    --rank _diag/rank_ab_20261125 --rb _diag/reader_budget_20261125 --train39 <39차 학습 폴더> --combo _diag/combo_2x2_20261125
    --oracle _diag/oracle_split_20261124 --pool _diag/scale_pool_20261123 --out <새 폴더> [--limit N]
"""
import argparse
import json
import math
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import compare_ab_real_path as car
import diagnose_selector_loss_ab as dab
import diagnose_selector_wide_ab as dw
import diag_topk_37 as tk
import diagnose_w_3seed as d3
import score_w_real as sw
import compare_scale_2k as cs
import verify_path_contract_32 as vpc
import candidate_paths_smoke as cps
from candidate_paths_smoke import GATE_AREA, GATE_SCORE, IN_SIZE, CandidateBReader, crop_pixel_range, frame_tensor, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
ARMS = ("A39", "B39", "REF")
OUTCOMES = ("correct", "wrong", "unconfirmed")
CRIT = ("nominal", "actual", "iou50")


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def dump(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def canon(x):
    """JSON 으로 한 번 왕복한 기록과 비교할 수 있는 정준 꼴 — 키는 문자열, 정렬."""
    def n(v):
        if isinstance(v, dict):
            return {str(k): n(y) for k, y in v.items()}
        if isinstance(v, (list, tuple)):
            return [n(y) for y in v]
        return v
    return json.dumps(n(vpc.jsonable(x)), sort_keys=True, ensure_ascii=False)


def real_row(p, pb, text, confidence, bands, meta, arr):
    """eval_combo_2x2 와 같은 행 — 분류·계약 분류·판정·사람 밴드 진단."""
    label = dict(source=p["source"], value=p["gt"])
    v = cps.classify_v2(pb["score"], pb["fraction"], text, confidence, label)
    c = sw.contract_classify(label, pb["score"], pb["fraction"], text, confidence, pb["crop"] is not None)
    crop_ok = pb["crop"] is not None
    row = dict(
        id=p["id"], corpus=p["corpus"], gt_value=p["gt"], label_source=p["source"], positive=v["positive"],
        device_key=p.get("device_key"), detector_score=round(pb["score"], 5), detector_fraction=round(pb["fraction"], 6),
        score_pass=bool(pb["score"] >= sw.ers.CONF_GATE), area_pass=bool(pb["fraction"] >= sw.ers.MIN_FRAC),
        gate_reason=sw.sdc.gate_reason(pb["score"], pb["fraction"]), crop_ok=crop_ok,
        reader_text=text, reader_confidence=round(confidence, 5), reader_input_sha256=(sw.tensor_sha(pb["crop"]) if crop_ok else None),
        predicted_value=v["value"], predicted_digit_n=len(text) if text.isdigit() else None,
        stage=v["stage"], outcome=v["outcome"], outcome_contract=c["outcome"],
        verdict=sw.sdc.contract_verdict(v["positive"], v["stage"], v["value"], p["gt"], pb["score"], pb["fraction"], crop_ok, text),
        pred_box_display=[round(t, 2) for t in pb["orig_box"]],
        crop_range_display=(list(cps.crop_pixel_range(arr.shape, pb["orig_box"])) if crop_ok else None),
        band_diag=(sw.band_diag(bands[p["id"]], arr, pb) if p["id"] in bands and crop_ok else None),
        **meta)
    return row, int(v["stage"] != c["stage"] or v["value"] != c["value"])


def score_real(photos, sels, rdr, bands, dev):
    """실촬 전량 — 장면마다 단일 입력으로 세 선택자를 돌린다(같은 리더·같은 경로)."""
    rows = {a: [] for a in sels}
    disagree = 0
    with torch.no_grad():
        for k, p in enumerate(photos, 1):
            arr, meta = sw.load_display(p["path"])
            x, r, dx, dy = frame_tensor(arr)
            for a, sel in sels.items():
                pb = car.run_b(sel, rdr, arr, x, r, dx, dy)
                row, d = real_row(p, pb, pb["text"], pb["confidence"], bands, meta, arr)
                disagree += d
                rows[a].append(row)
            if k % 250 == 0:
                print(f"  scored {k}/{len(photos)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    return rows, disagree


T0 = time.perf_counter()


def transitions(base, new):
    """장별 전이 — base 팔 → new 팔. 3×3 표, 회복·이탈·새 오확정·해소 ID, 이탈·새 오확정의 경로."""
    fb = {r["id"]: r for r in base}
    outs = list(OUTCOMES)                                  # 양성은 셋, 혼합(DC238 무라벨)은 rejected·unlabeled_confirmed 도 있다
    for r in list(new) + list(base):
        if r["outcome"] not in outs:
            outs.append(r["outcome"])
    tab = {a: {b: 0 for b in outs} for a in outs}
    rec, reg, neww, reso, paths = [], [], [], [], {}
    for r in new:
        o = fb.get(r["id"])
        if o is None:
            continue
        tab[o["outcome"]][r["outcome"]] += 1
        if o["outcome"] == r["outcome"]:
            continue
        paths[r["id"]] = dict(id=r["id"], corpus=r["corpus"], gt_value=r.get("gt_value"), device_key=r.get("device_key"),
                              from_outcome=o["outcome"], to_outcome=r["outcome"], from_stage=o["stage"], to_stage=r["stage"],
                              from_text=o["reader_text"], to_text=r["reader_text"],
                              from_score=o["detector_score"], to_score=r["detector_score"],
                              from_gate_reason=o.get("gate_reason"), to_gate_reason=r.get("gate_reason"),
                              from_box=o.get("pred_box_display"), to_box=r.get("pred_box_display"),
                              to_confidence=r.get("reader_confidence"), to_band_diag=r.get("band_diag"))
        if r["outcome"] == "correct" and o["outcome"] != "correct":
            rec.append(r["id"])
        if o["outcome"] == "correct" and r["outcome"] != "correct":
            reg.append(r["id"])
        if r["outcome"] == "wrong" and o["outcome"] != "wrong":
            neww.append(r["id"])
        if o["outcome"] == "wrong" and r["outcome"] != "wrong":
            reso.append(r["id"])
    return dict(n=len(new), table=tab, n_recovered=len(rec), n_regressed=len(reg), n_new_wrong=len(neww), n_resolved_wrong=len(reso),
                recovered_ids=rec, regressed_ids=reg, new_wrong_ids=neww, resolved_wrong_ids=reso,
                paths={i: paths[i] for i in reg + neww if i in paths})


def position_diag(photos, sels, orow, dev):
    """사람 밴드 553 — 위치 진단만(리더 없음). 팔마다 상위 5 후보의 위치 기준 3종과 게이트(score+area) 통과를 남긴다.
    명목 포함 = 후보 명목 상자가 사람 밴드 상자를 담음 · 실제 크롭 포함 = 실제 크롭 범위가 담음 · IoU ≥ 0.5(명목 상자 기준)."""
    out = {a: {} for a in sels}
    with torch.no_grad():
        for k, p in enumerate(photos, 1):
            arr, _meta = sw.load_display(p["path"])
            x, r, dx, dy = frame_tensor(arr)
            hb = [float(v) for v in orow[p["id"]]["verify"]["band_box"]]
            g_lb = [hb[0] * r + dx, hb[1] * r + dy, hb[2] * r + dx, hb[3] * r + dy]
            for a, sel in sels.items():
                obj, sz = sel(x.unsqueeze(0).to(dev))
                cands, _ref = tk.candidates(obj, sz, g_lb)
                cs_ = []
                for c in cands:
                    orig = car.letterbox_to_original(c["lbx"], r, dx, dy)
                    rng4 = crop_pixel_range(arr.shape, orig)
                    cs_.append(dict(rank=c["rank"], score=round(c["score"], 6), fraction=round(c["fraction"], 6),
                                    nominal=tk.contains(orig, hb),
                                    actual=bool(rng4 and rng4[0] <= hb[0] and rng4[1] <= hb[1] and rng4[2] >= hb[2] and rng4[3] >= hb[3]),
                                    iou=round(float(vpc.box_iou(orig, hb)), 4),
                                    gate=bool(c["score"] >= GATE_SCORE and c["fraction"] >= GATE_AREA)))
                out[a][p["id"]] = dict(corpus=p["corpus"], cands=cs_)
            if k % 200 == 0:
                print(f"  position {k}/{len(photos)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    return out


CRIT_FN = {"nominal": lambda c: c["nominal"], "actual": lambda c: c["actual"], "iou50": lambda c: c["iou"] >= .5}


def reach(rec, crit, k, gated):
    return any(CRIT_FN[crit](c) and (c["gate"] if gated else True) for c in rec["cands"][:k])


def pos_table(pos, ids):
    out = {}
    for k in (1, 5):
        for crit in CRIT:
            for gated in (False, True):
                out[f"top{k}:{crit}{':gated' if gated else ''}"] = sum(reach(pos[i], crit, k, gated) for i in ids)
    return out


def pos_pairs(pa, pb, ids):
    """위치 도달의 짝 변화 — B 도달·A 미도달(얻음) / A 도달·B 미도달(잃음)."""
    out = {}
    for k in (1, 5):
        for crit in CRIT:
            for gated in (False, True):
                gain = [i for i in ids if reach(pb[i], crit, k, gated) and not reach(pa[i], crit, k, gated)]
                loss = [i for i in ids if reach(pa[i], crit, k, gated) and not reach(pb[i], crit, k, gated)]
                out[f"top{k}:{crit}{':gated' if gated else ''}"] = dict(gained=len(gain), lost=len(loss), gained_ids=gain, lost_ids=loss)
    return out


def sign_test_p(a, b):
    """정확 이항 부호검정(양측) — 사진 단위 탐색 지표로만 쓴다."""
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, j) for j in range(min(a, b) + 1)) / 2 ** n)


def group_table(rows_by_arm):
    """기기 그룹(device_key)별 정답확정 — A39·B39·REF, B−A, 기기 수(늘·줄·같음), 기기 균등 정답률."""
    by = defaultdict(lambda: defaultdict(list))
    for arm, rs in rows_by_arm.items():
        for r in rs:
            by[r.get("device_key") or "unknown"][arm].append(r["outcome"] == "correct")
    g = {}
    for d, v in sorted(by.items(), key=lambda kv: (-len(kv[1]["A39"]), kv[0])):
        c = {arm: sum(v[arm]) for arm in ARMS}
        g[d] = dict(n=len(v["A39"]), **{f"correct_{arm}": c[arm] for arm in ARMS}, b_minus_a=c["B39"] - c["A39"],
                    b_minus_ref=c["B39"] - c["REF"])
    up = sum(1 for x in g.values() if x["b_minus_a"] > 0)
    down = sum(1 for x in g.values() if x["b_minus_a"] < 0)
    return dict(groups=g, n_groups=len(g), devices_up=up, devices_down=down, devices_same=len(g) - up - down,
                device_sign_test_p_exploratory=sign_test_p(up, down),
                device_equalized_correct_rate={arm: round(float(np.mean([x[f"correct_{arm}"] / x["n"] for x in g.values()])), 4) for arm in ARMS})


def neg_confirmed(entry):
    return sum(len(k["confirmed"]) for k in entry["negatives"].values())


def neg_pass(entry):
    return sum(k["gate_pass"] for k in entry["negatives"].values())


def candidate_rule(sy, real, pos, tr):
    """1차 후보 조건(Codex 21:39) — 전부 B39 대 A39. 고정 기준(REF) 대비 안전 열화가 있으면 후보 보류."""
    A, B, R = sy["A39"], sy["B39"], sy["REF"]
    dtA, dtB, dtR = real["A39"]["datumo"], real["B39"]["datumo"], real["REF"]["datumo"]
    dpA, dpB, dpR = real["A39"]["dc238"]["positives"], real["B39"]["dc238"]["positives"], real["REF"]["dc238"]["positives"]
    mx = lambda arm: real[arm]["dc238"]["unlabeled"]["confirmed"]
    pt = {arm: pos["table"][arm]["all"] for arm in ARMS}
    c = dict(
        datumo_correct_increases=dtB["correct"] > dtA["correct"],
        position_pass_improves=(pt["B39"]["top1:nominal:gated"] > pt["A39"]["top1:nominal:gated"]
                                and pt["B39"]["top1:actual:gated"] >= pt["A39"]["top1:actual:gated"]
                                and pt["B39"]["top1:iou50:gated"] >= pt["A39"]["top1:iou50:gated"]),
        datumo_wrong_not_increases=dtB["wrong"] <= dtA["wrong"],
        dc238_positive_wrong_not_increases=dpB["wrong"] <= dpA["wrong"],
        dc238_positive_correct_no_regression=dpB["correct"] >= dpA["correct"],
        dc238_mixed_confirmed_not_increases=mx("B39") <= mx("A39"),
        protected_correct_no_regression=B["val280"]["final_exact"] >= A["val280"]["final_exact"],
        protected_safety_no_regression=(B["val280"]["final_wrong"] <= A["val280"]["final_wrong"]
                                        and neg_confirmed(B) <= neg_confirmed(A) and neg_pass(B) <= neg_pass(A)))
    c["first_candidate_vs_A"] = bool(all(c.values()))
    safe = dict(datumo_wrong=dtB["wrong"] <= dtR["wrong"], dc238_positive_wrong=dpB["wrong"] <= dpR["wrong"],
                dc238_mixed_confirmed=mx("B39") <= mx("REF"), negative_confirmed=neg_confirmed(B) <= neg_confirmed(R),
                val280_final_wrong=B["val280"]["final_wrong"] <= R["val280"]["final_wrong"])
    ok = all(safe.values())
    return dict(conditions=c, safety_vs_ref=safe, safety_vs_ref_ok=ok,
                decision=("후보 보류 — 고정 기준 대비 안전 열화" if not ok
                          else ("1차 후보 조건 충족" if c["first_candidate_vs_A"] else "1차 후보 조건 미충족")),
                note="후보 성능·제품 채택은 개발 평가로 확정하지 않는다. '회귀 없음'은 집계 개수 기준이다(장면별 회귀 수는 transitions 에 따로 있다). "
                     "'위치 통과 개선'의 조작화는 오라클 553의 top1 게이트 통과 명목 포함 증가이면서 실제 크롭 포함·IoU≥0.5 는 감소 없음"
                     "(내가 정한 해석 — 다른 기준은 표에 있다). 장면별 전이 수는 장면 단위 탐색 지표다.")


def to_rows(rows_, corpus):
    """합성 val 행을 장별 전이 함수가 읽는 꼴로."""
    return [dict(id=str(r["i"]), corpus=corpus, outcome=r["outcome"], stage=("confirmed" if r["outcome"] != "unconfirmed" else "unconfirmed"),
                 reader_text=r["text"], detector_score=round(float(r["score"]), 5), gate_reason=None, pred_box_display=None,
                 reader_confidence=float(r["confidence"]), band_diag=None, gt_value=None, device_key=None)
            for r in rows_]


def panel(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def make_queue(out, ids, rows, by_id):
    """새 오확정·이탈 사진 판 — 한 사진 = [A39 | B39 | REF] 416 입력 위 각 팔 top1 상자(빨강)·판정·판독·점수.
    상자는 letterbox (r, dx, dy) 정방향 변환으로 옮긴다(가로 비율만 곱하면 세로 사진에서 어긋난다)."""
    q = out / "queue"
    q.mkdir()
    rng = random.Random(20261125)
    items = list(ids)
    rng.shuffle(items)
    public, sealed = [], []
    groups = [items[k:k + 12] for k in range(0, len(items), 12)]
    COL = {"A39": (0, 0, 255), "B39": (0, 200, 0), "REF": (255, 160, 0)}
    for n, grp in enumerate(groups, 1):
        tiles = []
        for i in grp:
            p = by_id[i]
            arr, _meta = sw.load_display(p["path"])
            lb, r, dx, dy = letterbox(arr, IN_SIZE)
            H, W = lb.shape
            strip = np.full((18, 3 * H + 12, 3), 40, np.uint8)
            cv2.putText(strip, f"{i} gt={p['gt']}", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
            row = []
            for arm in ARMS:
                im = panel(lb)
                rr = rows[arm][i]
                if rr.get("pred_box_display"):
                    bx = [v * r + dx if j % 2 == 0 else v * r + dy for j, v in enumerate(rr["pred_box_display"])]
                    cv2.rectangle(im, (max(0, int(bx[0])), max(0, int(bx[1]))), (min(H - 1, int(bx[2])), min(H - 1, int(bx[3]))), COL[arm], 2)
                cv2.rectangle(im, (0, 0), (250, 18), (40, 40, 40), -1)
                cv2.putText(im, f"{arm} {rr['outcome'][:4]} '{rr['reader_text']}' {rr['detector_score']:.2f}", (4, 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL[arm], 1, cv2.LINE_AA)
                row.append(im)
            line = np.hstack(sum([[t, np.full((t.shape[0], 6, 3), 40, np.uint8)] for t in row[:-1]], []) + [row[-1]])
            tiles.append(np.vstack([strip, line]))
        img = np.vstack(sum([[t, np.full((6, t.shape[1], 3), 40, np.uint8)] for t in tiles[:-1]], []) + [tiles[-1]]) if len(tiles) > 1 else tiles[0]
        png = q / f"q{n:02d}.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(png=png.name, sha256=sha_file(png), n=len(grp)))
        sealed += [dict(png=png.name, id=i, corpus=rows["REF"][i]["corpus"], gt_value=rows["REF"][i]["gt_value"],
                        **{arm: dict(outcome=rows[arm][i]["outcome"], stage=rows[arm][i]["stage"], text=rows[arm][i]["reader_text"],
                                     score=rows[arm][i]["detector_score"], box=rows[arm][i]["pred_box_display"]) for arm in ARMS}) for i in grp]
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(ids), pngs=len(groups), public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                note="한 사진 = [A39 | B39 | REF] 416 입력과 각 팔 top1 상자(빨강). 판정·판독·점수는 머리글과 봉인 매니페스트.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rank", type=Path, required=True, help="24차 rank A/B 폴더(SEL_rank_B_4000.pt = 고정 기준)")
    ap.add_argument("--rb", type=Path, required=True, help="22차 리더 예산 폴더(RDR_j50_5000.pt)")
    ap.add_argument("--train39", type=Path, required=True, help="39차 학습 폴더(SEL_rank_C39{A,B}_4000.pt, train39.json)")
    ap.add_argument("--combo", type=Path, default=HERE / "_diag" / "combo_2x2_20261125", help="25차 채점(고정 행·합성 B_r5k 대조)")
    ap.add_argument("--oracle", type=Path, default=HERE / "_diag" / "oracle_split_20261124")
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 코퍼스마다 앞 N장")
    ap.add_argument("--pos-limit", type=int, default=0, help="연기 검사용 — 위치 진단 사진 앞 N장만")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    combo = json.loads((args.combo / "combo_2x2.json").read_text(encoding="utf-8"))

    # ── 0) 관문: 16차 파일 단언 + 자산 해시 + 39차 학습 관문 ──
    g, ctx = sw.gate(args)
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    t39 = json.loads((args.train39 / "train39.json").read_text(encoding="utf-8"))
    from confuse_train_39 import tensor_state_sha
    sel_paths = {"A39": args.train39 / "ckpt" / "SEL_rank_C39A_4000.pt", "B39": args.train39 / "ckpt" / "SEL_rank_C39B_4000.pt",
                 "REF": args.rank / "ckpt" / "SEL_rank_B_4000.pt"}
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    gb = dict(ref_sha_ok=sha_file(sel_paths["REF"]) == rank["arms"]["B"]["checkpoint_sha256"]["4000"],
              rdr_5k_sha_ok=sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"],
              a39_sha_ok=sha_file(sel_paths["A39"]) == t39["arms"]["C39A"]["checkpoint_sha256"]["4000"],
              b39_sha_ok=sha_file(sel_paths["B39"]) == t39["arms"]["C39B"]["checkpoint_sha256"]["4000"],
              a39_tensor_sha_ok=t39["arms"]["C39A"]["checkpoint_tensor_sha256"]["4000"] == tensor_state_sha(sel_paths["A39"]),
              b39_tensor_sha_ok=t39["arms"]["C39B"]["checkpoint_tensor_sha256"]["4000"] == tensor_state_sha(sel_paths["B39"]),
              train39_gate_ok=bool(t39["gate"]["passed"]),
              init_identical=bool(t39["init_identical"]["arms"] and t39["init_identical"]["vs_24th_B"]),
              train39_full_steps=bool(t39["design"]["steps"] == 4000 and not t39["smoke"]),
              rank_parity_ok=bool(rank["parity"].get("identical_to_15th_w") == {"2000": True, "3000": True, "4000": True}),
              rb_parity_ok=bool(rb["parity"].get("identical_to_original_2k") is True),
              shas={k: sha_file(p)[:12] for k, p in sel_paths.items()}, rdr=sha_file(rdr_path)[:12])
    gb["passed"] = bool(all(v for k, v in gb.items() if k.endswith("_ok")))
    dump(out / "gate.json", dict(round16_assertions=g, assets=gb))
    print(f"gate round16={g['passed']} assets={gb['passed']} {gb['shas']} rdr={gb['rdr']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 (gate.json 참조)")
    sels = {k: d3.load_sel(p) for k, p in sel_paths.items()}
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(rdr_path, map_location=dev)["state"])
    photos, lists, label_mismatch, missing = sw.build_lists(ctx["fz"], None)
    if missing or label_mismatch or lists["datumo_denominator"] != 2507 or lists["dc238_denominator"] != 238:
        raise SystemExit("목록 문제 — 멈춘다.")
    sha_bad = [] if args.limit else sw.verify_images(photos)
    if sha_bad:
        raise SystemExit("원본 SHA 불일치 — 멈춘다.")
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b
    res = dict(scope="39차 혼동 영역 단일축 A/B 평가 — A39 빗금·B39 숫자·REF 24차 rank B, 리더 r5k 고정", device=dev, smoke=bool(args.limit),
               gate=dict(round16_assertions=g, assets=gb),
               model=dict(thresholds=g["thresholds"], sels={k: sha_file(p) for k, p in sel_paths.items()}, rdr_r5k=sha_file(rdr_path)),
               synthetic={}, real={}, parity={}, transitions={}, groups={}, position={}, candidate={}, queue={},
               not_claimed=["앱 변경·채택", "rows 0.40·lcd·bezel", "실촬 학습", "게이트·리더 변경", "후보 성능 확정"])

    # ── 1) 합성 보호 양성 280/277·음성 288 (세 팔, 고정 경로, 원본 풀 — 세 팔 같은 입력) ──
    pool = cs.Pool(args.pool.resolve())
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    exposed = {d["seed"] for d in prev["gate"]["frozen32_moved_to_val"]}
    va277 = [i for i in va_idx if pool.rows[i]["seed"] not in exposed]
    groups_neg, _meta = dab.build_negatives()
    vrows = {}
    for arm in ARMS:
        rows_ = dw.eval_rows(sels[arm], rdr, pool, va_idx)
        vrows[arm] = rows_
        entry = {}
        for name, idxs in (("val280", va_idx), ("val277", va277)):
            rr = rows_ if name == "val280" else [r for r in rows_ if r["i"] in set(va277)]
            entry[name] = dw.summarize(rr)
            entry[name]["iou0"] = sum(r["iou"] == 0 for r in rr)
            entry[name]["iou_ge_05"] = sum(r["iou"] >= .5 for r in rr)
            entry[name]["gate_pass_iou0"] = sum(r["gate_pass"] and r["iou"] == 0 for r in rr)
            entry[name]["gate_pass_iou_ge_05"] = sum(r["gate_pass"] and r["iou"] >= .5 for r in rr)
        entry["rows_val280"] = {r["i"]: dict(iou=r["iou"], stroke_full=r["stroke_full"], score=r["score"], gate_pass=r["gate_pass"],
                                             raw_exact=r["raw_exact"], outcome=r["outcome"]) for r in rows_}
        entry["negatives"] = dab.eval_negatives(sels[arm], rdr, groups_neg)
        res["synthetic"][arm] = entry
        v = entry["val280"]
        print(f"[{arm}] val280 exact {v['raw_exact']} full {v['stroke_full']} final {v['final_exact']}/{v['final_wrong']}/gate {v['final_gate_rejected']} "
              f"IoU0 {v['iou0']} | neg pass {neg_pass(entry)} conf {neg_confirmed(entry)}", flush=True)
    ref, refc = res["synthetic"]["REF"], combo["synthetic"]["B_r5k"]
    res["parity"]["ref_synthetic_vs_round25"] = {k: canon(ref[k]) == canon(refc[k]) for k in ("val280", "val277", "rows_val280", "negatives")}

    # ── 2) 실촬 전량(세 팔) ──
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit]
                                              + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    rows, disagree = score_real(photos_f, sels, rdr, bands, dev)
    dt = {a: [r for r in rows[a] if r["corpus"] == "datumo"] for a in ARMS}
    dcp = {a: [r for r in rows[a] if r["corpus"] == "dc238"] for a in ARMS}
    for a in ARMS:
        with open(out / f"rows_datumo_{a}.jsonl", "w", encoding="utf-8") as f:
            for r in dt[a]:
                f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
        with open(out / f"rows_dc238_{a}.jsonl", "w", encoding="utf-8") as f:
            for r in dcp[a]:
                f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    keys = ("outcome", "verdict", "stage", "reader_text", "reader_input_sha256", "detector_score")
    prev_rows = {}
    if not args.limit:
        for c in ("datumo", "dc238"):
            for r in jsonl(args.combo / f"rows_{c}_B_r5k.jsonl"):
                prev_rows[r["id"]] = r
        for c, split in (("datumo", dt), ("dc238", dcp)):
            diffs = [r["id"] for r in split["REF"] if r["id"] not in prev_rows or any(r[k] != prev_rows[r["id"]][k] for k in keys)]
            res["parity"][f"ref_{c}_vs_round25"] = dict(n=len(split["REF"]), equal=len(split["REF"]) - len(diffs), mismatched=diffs[:8])
    res["parity"]["stage_crosscheck_disagreements"] = disagree
    print("parity", json.dumps(res["parity"], ensure_ascii=False), flush=True)
    if not args.limit and not (res["parity"]["ref_synthetic_vs_round25"]["val280"] and res["parity"]["ref_synthetic_vs_round25"]["negatives"]
                               and res["parity"]["ref_datumo_vs_round25"]["equal"] == 2507 and res["parity"]["ref_dc238_vs_round25"]["equal"] == 238):
        dump(out / "parity_failed.json", res["parity"])
        raise SystemExit("평가 스모크 실패 — REF 팔이 25차 B×r5k 고정 행과 다르다 (비교 전 handoff)")

    # ── 3) 코퍼스별 요약·장별 전이·그룹 ──
    for a in ARMS:
        band = [r for r in dt[a] if r.get("band_diag")]
        res["real"][a] = dict(
            datumo=dict(**sw.summarize_pos(dt[a]), devices=sw.device_table(dt[a]), band=sw.band_summary(dt[a])),
            band346=dict(n=len(band), iou0=sum(1 for r in band if r["band_diag"]["iou"] == 0),
                         iou_ge_05=sum(1 for r in band if r["band_diag"]["iou"] >= .5)),
            dc238=dict(positives=sw.summarize_pos([r for r in dcp[a] if r["positive"]]),
                       unlabeled=dict(n=sum(1 for r in dcp[a] if not r["positive"]),
                                      confirmed=sum(r["stage"] == "confirmed" for r in dcp[a] if not r["positive"]),
                                      confirmed_ids=[r["id"] for r in dcp[a] if not r["positive"] and r["stage"] == "confirmed"])))
        v = res["real"][a]
        print(f"[{a}] Datumo {v['datumo']['correct']}·{v['datumo']['wrong']}·{v['datumo']['unconfirmed']} | DC238 pos "
              f"{v['dc238']['positives']['correct']}/{v['dc238']['positives']['wrong']} mixed conf {v['dc238']['unlabeled']['confirmed']}", flush=True)
    corpus_rows = {"datumo": {a: dt[a] for a in ARMS},
                   "dc238_positive": {a: [r for r in dcp[a] if r["positive"]] for a in ARMS},
                   "dc238_all": {a: dcp[a] for a in ARMS},
                   "val280": {a: to_rows(vrows[a], "val280") for a in ARMS}}
    for cname, by in corpus_rows.items():
        for base, new in (("A39", "B39"), ("REF", "B39"), ("REF", "A39")):
            tr = transitions(by[base], by[new])
            tr["sign_test_exploratory"] = dict(correct_p=sign_test_p(tr["n_recovered"], tr["n_regressed"]),
                                               wrong_p=sign_test_p(tr["n_new_wrong"], tr["n_resolved_wrong"]),
                                               note="사진 단위 탐색 지표 — 판정에는 쓰지 않는다")
            res["transitions"][f"{cname}:{new}_vs_{base}"] = tr
    res["groups"]["datumo_by_device"] = group_table({a: dt[a] for a in ARMS})
    res["groups"]["val280_by_profile"] = group_table({a: [dict(r, device_key=pool.rows[int(r["id"])]["profile"]) for r in to_rows(vrows[a], "val280")] for a in ARMS})
    res["groups"]["dc238_positive_whole"] = {a: dict(n=len(corpus_rows["dc238_positive"][a]),
                                                     correct=sum(r["outcome"] == "correct" for r in corpus_rows["dc238_positive"][a]),
                                                     wrong=sum(r["outcome"] == "wrong" for r in corpus_rows["dc238_positive"][a])) for a in ARMS}

    # ── 4) 사람 밴드 553 — 위치 진단만(세 팔, top1/5, 기준 3종, 게이트 통과 구분) ──
    orow = {r["id"]: r for r in jsonl(args.oracle / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
    photos_b = [p for p in photos if p["id"] in orow]
    if args.pos_limit:
        photos_b = photos_b[:args.pos_limit]
    pos = position_diag(photos_b, sels, orow, dev)
    dump(out / "position_candidates.json", dict(n=len(photos_b), rows=pos))
    ids_all = [p["id"] for p in photos_b]
    ids_dt = [p["id"] for p in photos_b if p["corpus"] == "datumo"]
    ids_dc = [p["id"] for p in photos_b if p["corpus"] == "dc238"]
    res["position"] = dict(n=len(ids_all), n_datumo=len(ids_dt), n_dc238=len(ids_dc),
                           table={arm: dict(all=pos_table(pos[arm], ids_all), datumo=pos_table(pos[arm], ids_dt), dc238=pos_table(pos[arm], ids_dc)) for arm in ARMS},
                           pairs={"B39_vs_A39": pos_pairs(pos["A39"], pos["B39"], ids_all), "B39_vs_REF": pos_pairs(pos["REF"], pos["B39"], ids_all),
                                  "A39_vs_REF": pos_pairs(pos["REF"], pos["A39"], ids_all)},
                           note="위치 진단만(리더 없음). 명목 포함·실제 크롭 포함·IoU≥0.5 는 섞지 않는다. :gated 는 후보가 score+area 를 통과.")
    rowmap = {a: {r["id"]: r for r in dt[a] + dcp[a]} for a in ARMS}
    mism = sum(1 for a in ARMS for i in ids_all if i in rowmap[a] and rowmap[a][i]["crop_ok"]
               and (pos[a][i]["cands"][0]["gate"] != (rowmap[a][i]["score_pass"] and rowmap[a][i]["area_pass"])
                    or abs(pos[a][i]["cands"][0]["score"] - rowmap[a][i]["detector_score"]) > 1e-5))
    res["position"]["top1_gate_score_matches_real_rows"] = f"{3 * len(ids_all) - mism}/{3 * len(ids_all)}"

    # ── 5) 1차 후보 조건 ──
    res["candidate"] = candidate_rule(res["synthetic"], res["real"], res["position"],
                                      {"val280:B39_vs_A39": res["transitions"]["val280:B39_vs_A39"],
                                       "dc238:B39_vs_A39": res["transitions"]["dc238_positive:B39_vs_A39"]})
    print("candidate", json.dumps(res["candidate"]["conditions"], ensure_ascii=False), res["candidate"]["decision"], flush=True)

    # ── 6) QA 큐 — B39 대 A39 새 오확정·이탈 사진(실촬 양성), 최대 24 ──
    tr_d, tr_c = res["transitions"]["datumo:B39_vs_A39"], res["transitions"]["dc238_positive:B39_vs_A39"]
    qids = (tr_d["new_wrong_ids"] + tr_c["new_wrong_ids"] + tr_d["regressed_ids"] + tr_c["regressed_ids"])[:24]
    by_id = {p["id"]: p for p in photos_f}
    res["queue"] = make_queue(out, qids, {a: {r["id"]: r for r in rows[a]} for a in ARMS}, by_id) if qids else dict(n=0)

    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), score_w_real_sha256=sha_file(HERE / "score_w_real.py"),
                                train_rank_ab_sha256=sha_file(HERE / "train_rank_ab.py"), confuse_train_39_sha256=sha_file(HERE / "confuse_train_39.py"),
                                diag_topk_37_sha256=sha_file(HERE / "diag_topk_37.py"), train39_json_sha256=sha_file(args.train39 / "train39.json"),
                                combo_json_sha256=sha_file(args.combo / "combo_2x2.json"),
                                rows={f"{c}_{a}": sha_file(out / f"rows_{c}_{a}.jsonl") for c in ("datumo", "dc238") for a in ARMS})
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / "eval39.json", res)
    first = {a: dict(datumo=f"{res['real'][a]['datumo']['correct']}·{res['real'][a]['datumo']['wrong']}·{res['real'][a]['datumo']['unconfirmed']}",
                     dc238=f"{res['real'][a]['dc238']['positives']['correct']}/{res['real'][a]['dc238']['positives']['wrong']}",
                     mixed=res['real'][a]['dc238']['unlabeled']['confirmed'], val280=res['synthetic'][a]['val280']['final_exact'],
                     neg=neg_confirmed(res['synthetic'][a])) for a in ARMS}
    print(json.dumps(dict(seconds=res["seconds"], first_line=first, candidate=res["candidate"]["decision"],
                          position_top1_gated={a: {k: v for k, v in res["position"]["table"][a]["all"].items() if k.startswith("top1")} for a in ARMS},
                          queue=res["queue"].get("n"), sha256=sha_file(out / "eval39.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
