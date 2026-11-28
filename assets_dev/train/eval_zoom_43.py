"""43차 — 합성 촬영 배율(줌) 상향 축 A/B 평가 (2026-11-26).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 00:02 지시(원문):
"보호 280·음성 288은 기존 입력 그대로 평가. 기존 리더 r5k·게이트 고정 및 REF 행 2745/2745 동치 후 Datumo 2,507, DC238 207 양성·31 혼합,
사람 밴드 553의 top1 위치 및 게이트 통과를 짝 비교한다. 작은/중간/큰 밴드 층을 코퍼스마다 기준 입력에서 분리해 기록하고, 작은 밴드 및
회전이 퇴행하는지 함께 본다. 후보 조건은 39차 기준대로 실촬 정답 증가와 위치 개선, 양성 각 코퍼스 오확정 및 혼합 확정 증가 없음,
보호셋 안전·정답과 DC238 정답의 회귀 없음. 오확정 전이와 현장 크롭 사례를 handoff."

두 팔(리더 r5k·게이트·정규화·확정 코드 고정): Z43B = zoom_range 0.70~1.0 로 구운 B 팔 4K, REF = 24차 rank B 4K(= A, 고정 기준).
함수는 39차 eval_confuse_39 를 그대로 불러 쓴다(실촬 채점·전이·위치 진단·보호셋). 실촬 학습 0, 실촬은 평가에만 쓴다.

관문: REF 팔을 다시 내어 25차 B×r5k 고정 행(rows_*_B_r5k.jsonl: Datumo 2,507 + DC238 238 = 2,745)·합성 B_r5k 기록과 장별 동치.
어긋나면 비교 전 handoff.

층(사전 등록 2026-11-26 00:07 note, 관측 전 정함):
  밴드 크기 = REF top1 상자 짧은 변의 416 letterbox px 를 코퍼스별 3분위수로 small·mid·large. REF 상자가 없는 사진은 Z43B top1 상자로 두고
  따로 센다(둘 다 없으면 no_box). 3분위 절단점은 REF 값으로만 자른다. 사람 밴드 553 은 사람 밴드 상자 짧은 변으로 같은 층을 따로 적는다(정답 기준).
  회전 = EXIF 방향 태그 6·8 이거나 사람 밴드 쿼드 pose 가 sideways. 둘을 따로 헤아려 적는다(pose 는 553 에만 있다).

사용(assets_dev/train, melotts python -B -u): eval_zoom_43.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123
    --rank _diag/rank_ab_20261125 --rb _diag/reader_budget_20261125 --train43 <43차 학습 폴더> --bake <43차 굽기 폴더>
    --combo _diag/combo_2x2_20261125 --oracle _diag/oracle_split_20261124 --pool _diag/scale_pool_20261123 --out <새 폴더> [--limit N]
"""
import argparse
import json
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_selector_loss_ab as dab
import diagnose_selector_wide_ab as dw
import diagnose_w_3seed as d3
import eval_confuse_39 as e39
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import IN_SIZE, CandidateBReader, frame_tensor, set_deterministic
from train_band import letterbox
from zoom_train_43 import tensor_state_sha

HERE = Path(__file__).resolve().parent
T0 = time.perf_counter()
ARMS = ("Z43B", "REF")
NEW, BASE = "Z43B", "REF"
sha_file, jsonl, dump, canon = e39.sha_file, e39.jsonl, e39.dump, e39.canon
transitions, sign_test_p = e39.transitions, e39.sign_test_p
neg_confirmed, neg_pass, to_rows = e39.neg_confirmed, e39.neg_pass, e39.to_rows
q = lambda vals: (lambda v: dict(n=int(len(v)), min=round(float(v.min()), 3), p5=round(float(np.percentile(v, 5)), 3), p50=round(float(np.median(v)), 3),
                                 p95=round(float(np.percentile(v, 95)), 3), max=round(float(v.max()), 3)) if len(v) else dict(n=0))(np.asarray([x for x in vals if x is not None], np.float64))


def scale_of(row):
    return IN_SIZE / max(int(row["disp_w"]), int(row["disp_h"]))


def short_side_416(row):
    """top1 상자(pred_box_display, 표시 프레임 좌표) 짧은 변을 416 letterbox px 로."""
    b = row.get("pred_box_display")
    return None if not b else round(min(b[2] - b[0], b[3] - b[1]) * scale_of(row), 2)


def terciles(vals):
    v = [x for x in vals if x is not None]
    return [float(x) for x in np.percentile(v, [100 / 3, 200 / 3])] if v else None


def band_class(v, cut):
    return None if v is None else ("small" if v <= cut[0] else "mid" if v <= cut[1] else "large")


def stratum(ids, rb, rn):
    if not ids:
        return dict(n=0)
    tr = transitions([rb[i] for i in ids], [rn[i] for i in ids])
    return dict(n=len(ids), ref=dict(Counter(rb[i]["outcome"] for i in ids)), new=dict(Counter(rn[i]["outcome"] for i in ids)),
                n_recovered=tr["n_recovered"], n_regressed=tr["n_regressed"], n_new_wrong=tr["n_new_wrong"], n_resolved_wrong=tr["n_resolved_wrong"],
                recovered_ids=tr["recovered_ids"], regressed_ids=tr["regressed_ids"], new_wrong_ids=tr["new_wrong_ids"], resolved_wrong_ids=tr["resolved_wrong_ids"])


def size_layers(ids, rb, rn, orow):
    """밴드 크기 층 — REF top1 상자 짧은 변(416 px) 코퍼스별 3분위. REF 상자 없는 사진은 Z43B 상자(따로 셈). 사람 밴드가 있으면 그 상자로도."""
    ref_v = {i: short_side_416(rb[i]) for i in ids}
    cut = terciles(ref_v.values())
    layers, src = {}, {}
    for i in ids:
        v = ref_v[i]
        src[i] = "REF"
        if v is None:
            v, src[i] = short_side_416(rn[i]), "Z43B"
        c = band_class(v, cut) if cut else None
        layers[i] = c or "no_box"
    hcut = terciles([round(min(orow[i]["verify"]["band_box"][2] - orow[i]["verify"]["band_box"][0], orow[i]["verify"]["band_box"][3] - orow[i]["verify"]["band_box"][1]) * scale_of(rb[i]), 2)
                     for i in ids if i in orow])
    human = {i: (band_class(round(min(orow[i]["verify"]["band_box"][2] - orow[i]["verify"]["band_box"][0], orow[i]["verify"]["band_box"][3] - orow[i]["verify"]["band_box"][1]) * scale_of(rb[i]), 2), hcut) or "none"
                  if i in orow else "none") for i in ids} if hcut else {i: "none" for i in ids}
    return dict(n=len(ids), cut_ref_short_side_416=cut, n_size_from_new_box=sum(1 for i in ids if src[i] == "Z43B"), n_no_box=sum(1 for i in ids if layers[i] == "no_box"),
                ref_short_side=q(ref_v.values()), new_short_side=q(short_side_416(rn[i]) for i in ids), layers=layers, human_layers=human, cut_human_short_side_416=hcut)


def rotation_layer(ids, rows, orow):
    """회전 층(사전 등록) = EXIF 6·8 ∪ 사람 밴드 pose sideways. 구성 요소를 따로 적는다."""
    ex = {i: rows[i].get("exif_orientation") in (6, 8) for i in ids}
    side = {i: bool(i in orow and orow[i].get("pose") == "sideways") for i in ids}
    return dict(n=len(ids), registered=[i for i in ids if ex[i] or side[i]], exif_68=[i for i in ids if ex[i]], sideways=[i for i in ids if side[i]],
                exif_values=dict(Counter(str(rows[i].get("exif_orientation")) for i in ids)),
                tilt_ge30=[i for i in ids if i in orow and orow[i].get("angle") is not None and abs(float(orow[i]["angle"])) >= 30],
                pose_values=dict(Counter(str(orow[i].get("pose")) for i in ids if i in orow)))


def score_calib(rows_):
    """점수 보정 — raw 점수 분포·게이트 통과 수(39차 §42차 9절 ②)."""
    return dict(n=len(rows_), score_all=q(r["detector_score"] for r in rows_), score_crop_ok=q(r["detector_score"] for r in rows_ if r["crop_ok"]),
                score_pass=sum(r["score_pass"] for r in rows_), area_pass=sum(r["area_pass"] for r in rows_),
                gate_both=sum(r["score_pass"] and r["area_pass"] for r in rows_), crop_ok=sum(r["crop_ok"] for r in rows_),
                gate_reasons=dict(Counter(r.get("gate_reason") for r in rows_)))


def crop_u8(c):
    if c is None:
        return None
    a = c.detach().cpu().numpy() if hasattr(c, "detach") else np.asarray(c)
    a = np.squeeze(a)
    return cv2.cvtColor(np.clip(a * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def make_queue(out, ids, rows, by_id, sels, rdr, dev):
    """현장 크롭 사례 판 — 한 사진 = [REF 416 입력+top1 상자 | REF 리더 입력 크롭 ×2 | Z43B 416 입력+top1 상자 | Z43B 리더 입력 크롭 ×2].
    상자는 letterbox (r, dx, dy) 정방향 변환. 판정·판독·점수·층은 머리글과 봉인 매니페스트."""
    qd = out / "queue"
    qd.mkdir()
    crops = {}
    with torch.no_grad():
        for i in ids:
            p = by_id[i]
            arr, _m = sw.load_display(p["path"])
            x, r, dx, dy = frame_tensor(arr)
            for a in ARMS:
                crops[(i, a)] = car.run_b(sels[a], rdr, arr, x, r, dx, dy)["crop"]
    COL = {"Z43B": (0, 200, 0), "REF": (255, 160, 0)}
    items = list(ids)
    random.Random(20261126).shuffle(items)
    public, sealed = [], []
    for n, grp in enumerate([items[k:k + 6] for k in range(0, len(items), 6)], 1):
        tiles = []
        for i in grp:
            p = by_id[i]
            arr, _m = sw.load_display(p["path"])
            lb, r, dx, dy = letterbox(arr, IN_SIZE)
            H, W = lb.shape
            head = np.full((36, 2 * H + 2 * 288 + 18, 3), 40, np.uint8)
            texts = [f"{i} gt={p['gt']} {p['corpus']} dev={p.get('device_key')}",
                     " | ".join(f"{a} {rows[a][i]['outcome'][:4]} '{rows[a][i]['reader_text']}' {rows[a][i]['detector_score']:.2f} short {short_side_416(rows[a][i])}" for a in ARMS)]
            for k, t in enumerate(texts):
                cv2.putText(head, t, (4, 14 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
            row = []
            for a in ARMS:
                im = e39.panel(lb)
                rr = rows[a][i]
                if rr.get("pred_box_display"):
                    bx = [v * r + dx if j % 2 == 0 else v * r + dy for j, v in enumerate(rr["pred_box_display"])]
                    cv2.rectangle(im, (max(0, int(bx[0])), max(0, int(bx[1]))), (min(H - 1, int(bx[2])), min(H - 1, int(bx[3]))), COL[a], 2)
                cv2.rectangle(im, (0, 0), (150, 18), (40, 40, 40), -1)
                cv2.putText(im, f"{a} {rr['outcome'][:4]}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL[a], 1, cv2.LINE_AA)
                c = crop_u8(crops[(i, a)])
                cr = np.full((H, 288, 3), 40, np.uint8)
                if c is not None:
                    cr[(H - 192) // 2:(H - 192) // 2 + 192] = cv2.resize(c, (288, 192), interpolation=cv2.INTER_NEAREST)
                cv2.putText(cr, "reader input x2" if c is not None else "no crop", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
                row += [im, cr]
            line = np.hstack(sum([[t, np.full((t.shape[0], 6, 3), 40, np.uint8)] for t in row[:-1]], []) + [row[-1]])
            tiles.append(np.vstack([head, line]))
        img = np.vstack(sum([[t, np.full((6, t.shape[1], 3), 40, np.uint8)] for t in tiles[:-1]], []) + [tiles[-1]]) if len(tiles) > 1 else tiles[0]
        png = qd / f"q{n:02d}.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(png=png.name, sha256=sha_file(png), n=len(grp)))
        sealed += [dict(png=png.name, id=i, corpus=rows[BASE][i]["corpus"], gt_value=rows[BASE][i]["gt_value"], device_key=rows[BASE][i].get("device_key"),
                        **{a: dict(outcome=rows[a][i]["outcome"], stage=rows[a][i]["stage"], text=rows[a][i]["reader_text"], score=rows[a][i]["detector_score"],
                                   box=rows[a][i]["pred_box_display"], gate_reason=rows[a][i].get("gate_reason"), reader_confidence=rows[a][i]["reader_confidence"],
                                   short_side_416=short_side_416(rows[a][i]), crop_sha=rows[a][i]["reader_input_sha256"]) for a in ARMS}) for i in grp]
    (qd / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qd / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(ids), pngs=len(public), public_sha256=sha_file(qd / "manifest_public.json"), sealed_sha256=sha_file(qd / "manifest_sealed.json"),
                note="한 사진 = [REF 416 입력+top1 상자 | REF 리더 입력 크롭 ×2 | Z43B 416 입력+top1 상자 | Z43B 리더 입력 크롭 ×2]. 크롭이 없으면 no crop.")


def candidate_rule(sy, real, pos):
    """1차 후보 조건(사전 등록 6항 — 39차 집계 기준). 전부 Z43B 대 REF(= A)."""
    N, B = sy[NEW], sy[BASE]
    dtN, dtB = real[NEW]["datumo"], real[BASE]["datumo"]
    dpN, dpB = real[NEW]["dc238"]["positives"], real[BASE]["dc238"]["positives"]
    mx = lambda arm: real[arm]["dc238"]["unlabeled"]["confirmed"]
    pt = {arm: pos["table"][arm]["all"] for arm in ARMS}
    c = dict(datumo_correct_increases=dtN["correct"] > dtB["correct"],
             position_pass_improves=(pt[NEW]["top1:nominal:gated"] > pt[BASE]["top1:nominal:gated"]
                                     and pt[NEW]["top1:actual:gated"] >= pt[BASE]["top1:actual:gated"]
                                     and pt[NEW]["top1:iou50:gated"] >= pt[BASE]["top1:iou50:gated"]),
             datumo_wrong_not_increases=dtN["wrong"] <= dtB["wrong"], dc238_positive_wrong_not_increases=dpN["wrong"] <= dpB["wrong"],
             dc238_mixed_confirmed_not_increases=mx(NEW) <= mx(BASE),
             protected_correct_no_regression=N["val280"]["final_exact"] >= B["val280"]["final_exact"],
             protected_safety_no_regression=(N["val280"]["final_wrong"] <= B["val280"]["final_wrong"] and neg_confirmed(N) <= neg_confirmed(B) and neg_pass(N) <= neg_pass(B)),
             dc238_positive_correct_no_regression=dpN["correct"] >= dpB["correct"])
    return dict(conditions=c, first_candidate=bool(all(c.values())), decision=("1차 후보 조건 충족" if all(c.values()) else "1차 후보 조건 미충족"),
                note="후보 성능·제품 채택은 개발 평가로 확정하지 않는다. '회귀 없음'은 집계 개수 기준이다(장면별 회귀 수는 transitions 에 따로 있다). "
                     "'위치 통과 개선' = 오라클 553 top1 게이트 통과 명목 포함 증가이면서 실제 크롭 포함·IoU≥0.5 감소 없음.")


def group_table(rows_by_arm):
    """기기 그룹(device_key)별 정답확정 — Z43B·REF, Z43B−REF, 기기 수(늘·줄·같음), 기기 균등 정답률."""
    by = defaultdict(lambda: defaultdict(list))
    for arm, rs in rows_by_arm.items():
        for r in rs:
            by[r.get("device_key") or "unknown"][arm].append(r["outcome"] == "correct")
    g = {}
    for d, v in sorted(by.items(), key=lambda kv: (-len(kv[1][BASE]), kv[0])):
        c = {arm: sum(v[arm]) for arm in ARMS}
        g[d] = dict(n=len(v[BASE]), **{f"correct_{arm}": c[arm] for arm in ARMS}, new_minus_base=c[NEW] - c[BASE])
    up = sum(1 for x in g.values() if x["new_minus_base"] > 0)
    down = sum(1 for x in g.values() if x["new_minus_base"] < 0)
    return dict(groups=g, n_groups=len(g), devices_up=up, devices_down=down, devices_same=len(g) - up - down,
                device_sign_test_p_exploratory=sign_test_p(up, down),
                device_equalized_correct_rate={arm: round(float(np.mean([x[f"correct_{arm}"] / x["n"] for x in g.values()])), 4) for arm in ARMS})


def real_summary(dcp_a, dt_a):
    band = [r for r in dt_a if r.get("band_diag")]
    dpos = [r for r in dcp_a if r["positive"]]
    return dict(
        datumo=dict(**sw.summarize_pos(dt_a), devices=sw.device_table(dt_a), band=sw.band_summary(dt_a)),
        band346=dict(n=len(band), iou0=sum(1 for r in band if r["band_diag"]["iou"] == 0), iou_ge_05=sum(1 for r in band if r["band_diag"]["iou"] >= .5)),
        dc238=dict(positives=sw.summarize_pos(dpos),
                   unlabeled=dict(n=sum(1 for r in dcp_a if not r["positive"]), confirmed=sum(r["stage"] == "confirmed" for r in dcp_a if not r["positive"]),
                                  confirmed_ids=[r["id"] for r in dcp_a if not r["positive"] and r["stage"] == "confirmed"])),
        score_calibration=dict(datumo=score_calib(dt_a), dc238_positive=score_calib(dpos)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--rank", type=Path, required=True, help="24차 rank A/B 폴더(SEL_rank_B_4000.pt = A = 고정 기준)")
    ap.add_argument("--rb", type=Path, required=True, help="22차 리더 예산 폴더(RDR_j50_5000.pt)")
    ap.add_argument("--train43", type=Path, required=True, help="43차 학습 폴더(SEL_rank_Z43B_4000.pt, train43.json)")
    ap.add_argument("--bake", type=Path, required=True, help="43차 굽기 폴더(bake43.json)")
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

    # ── 0) 관문: 16차 파일 단언 + 자산 해시 + 43차 학습·굽기 기록 ──
    g, ctx = sw.gate(args)
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    t43 = json.loads((args.train43 / "train43.json").read_text(encoding="utf-8"))
    sel_paths = {NEW: args.train43 / "ckpt" / "SEL_rank_Z43B_4000.pt", BASE: args.rank / "ckpt" / "SEL_rank_B_4000.pt"}
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    gb = dict(ref_sha_ok=sha_file(sel_paths[BASE]) == rank["arms"]["B"]["checkpoint_sha256"]["4000"],
              rdr_5k_sha_ok=sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"],
              new_sha_ok=sha_file(sel_paths[NEW]) == t43["arms"][NEW]["checkpoint_sha256"]["4000"],
              new_tensor_sha_ok=t43["arms"][NEW]["checkpoint_tensor_sha256"]["4000"] == tensor_state_sha(sel_paths[NEW]),
              train43_gate_ok=bool(t43["gate"]["passed"]), init_identical=bool(t43["init_identical"]["vs_24th_B"]),
              train43_full_steps=bool(t43["design"]["steps"] == 4000 and not t43["smoke"]),
              bake_json_bound=sha_file(args.bake / "bake43.json") == t43["hash_bindings"]["bake43_json_sha256"],
              bake_passed_ok=bool(t43["gate"]["b_cache"]["bake_passed"] and t43["gate"]["b_cache"]["bake_full"]),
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
    res = dict(scope="43차 합성 촬영 배율(줌) 상향 A/B 평가 — Z43B(줌 0.70~1.0)·REF(24차 rank B = A), 리더 r5k 고정", device=dev, smoke=bool(args.limit),
               gate=dict(round16_assertions=g, assets=gb),
               model=dict(thresholds=g["thresholds"], sels={k: sha_file(p) for k, p in sel_paths.items()}, rdr_r5k=sha_file(rdr_path)),
               synthetic={}, real={}, parity={}, transitions={}, groups={}, position={}, strata={}, candidate={}, queue={},
               not_claimed=["앱 변경·채택", "실촬 학습", "게이트·리더 변경", "다른 배율·혼합 팔", "후보 성능 확정"])

    # ── 1) 합성 보호 양성 280/277·음성 288 (두 팔, 고정 경로, 원본 풀 — 두 팔 같은 입력) ──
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
    res["parity"]["ref_synthetic_vs_round25"] = {k: canon(res["synthetic"][BASE][k]) == canon(combo["synthetic"]["B_r5k"][k]) for k in ("val280", "val277", "rows_val280", "negatives")}
    # 1b) 합성 val 을 416 밴드 높이(풀 라벨) 계급으로 — 작은 밴드 층(§42차 9절 ①)
    hgt = {i: pool.rows[i]["gt_box_letterbox"][3] - pool.rows[i]["gt_box_letterbox"][1] for i in va_idx}
    hcut = terciles(hgt.values())
    res["strata"]["val280_by_band_height"] = dict(cut_416_px=hcut, arms={arm: {c: dict(n=sum(1 for r in vrows[arm] if band_class(hgt[r["i"]], hcut) == c),
                                                                                   **{k: dw.summarize([r for r in vrows[arm] if band_class(hgt[r["i"]], hcut) == c])[k]
                                                                                      for k in ("raw_exact", "final_exact", "final_wrong", "final_gate_rejected")},
                                                                                   iou_ge_05=sum(r["iou"] >= .5 for r in vrows[arm] if band_class(hgt[r["i"]], hcut) == c))
                                                               for c in ("small", "mid", "large")} for arm in ARMS})

    # ── 2) 실촬 전량(두 팔) ──
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit]
                                              + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    rows, disagree = e39.score_real(photos_f, sels, rdr, bands, dev)
    dt = {a: [r for r in rows[a] if r["corpus"] == "datumo"] for a in ARMS}
    dcp = {a: [r for r in rows[a] if r["corpus"] == "dc238"] for a in ARMS}
    for a in ARMS:
        for c, split in (("datumo", dt), ("dc238", dcp)):
            with open(out / f"rows_{c}_{a}.jsonl", "w", encoding="utf-8") as f:
                for r in split[a]:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    keys = ("outcome", "verdict", "stage", "reader_text", "reader_input_sha256", "detector_score")
    if not args.limit:
        prev_rows = {}
        for c in ("datumo", "dc238"):
            for r in jsonl(args.combo / f"rows_{c}_B_r5k.jsonl"):
                prev_rows[r["id"]] = r
        for c, split in (("datumo", dt), ("dc238", dcp)):
            diffs = [r["id"] for r in split[BASE] if r["id"] not in prev_rows or any(r[k] != prev_rows[r["id"]][k] for k in keys)]
            res["parity"][f"ref_{c}_vs_round25"] = dict(n=len(split[BASE]), equal=len(split[BASE]) - len(diffs), mismatched=diffs[:8])
        res["parity"]["ref_rows_total_equal"] = f"{res['parity']['ref_datumo_vs_round25']['equal'] + res['parity']['ref_dc238_vs_round25']['equal']}/2745"
    res["parity"]["stage_crosscheck_disagreements"] = disagree
    print("parity", json.dumps(res["parity"], ensure_ascii=False), flush=True)
    if not args.limit and not (res["parity"]["ref_synthetic_vs_round25"]["val280"] and res["parity"]["ref_synthetic_vs_round25"]["negatives"]
                               and res["parity"]["ref_datumo_vs_round25"]["equal"] == 2507 and res["parity"]["ref_dc238_vs_round25"]["equal"] == 238):
        dump(out / "parity_failed.json", res["parity"])
        raise SystemExit("평가 스모크 실패 — REF 팔이 25차 B×r5k 고정 행과 다르다 (비교 전 handoff)")

    # ── 3) 코퍼스별 요약·장별 전이·그룹·점수 보정 ──
    for a in ARMS:
        res["real"][a] = real_summary(dcp[a], dt[a])
        v = res["real"][a]
        print(f"[{a}] Datumo {v['datumo']['correct']}·{v['datumo']['wrong']}·{v['datumo']['unconfirmed']} | DC238 pos "
              f"{v['dc238']['positives']['correct']}/{v['dc238']['positives']['wrong']} mixed conf {v['dc238']['unlabeled']['confirmed']}", flush=True)
    rowm = {a: {r["id"]: r for r in rows[a]} for a in ARMS}
    rb_, rn_ = rowm[BASE], rowm[NEW]
    ids_dt = [r["id"] for r in dt[BASE]]
    ids_dcp = [r["id"] for r in dcp[BASE] if r["positive"]]
    for cname, ids in (("datumo", ids_dt), ("dc238_positive", ids_dcp), ("dc238_all", [r["id"] for r in dcp[BASE]])):
        tr = transitions([rb_[i] for i in ids], [rn_[i] for i in ids])
        tr["sign_test_exploratory"] = dict(correct_p=sign_test_p(tr["n_recovered"], tr["n_regressed"]), wrong_p=sign_test_p(tr["n_new_wrong"], tr["n_resolved_wrong"]),
                                           note="사진 단위 탐색 지표 — 판정에는 쓰지 않는다")
        res["transitions"][f"{cname}:{NEW}_vs_{BASE}"] = tr
    res["transitions"]["val280:Z43B_vs_REF"] = transitions(to_rows(vrows[BASE], "val280"), to_rows(vrows[NEW], "val280"))
    res["groups"]["datumo_by_device"] = group_table(dt)
    res["groups"]["val280_by_profile"] = group_table({a: [dict(r, device_key=pool.rows[int(r["id"])]["profile"]) for r in to_rows(vrows[a], "val280")] for a in ARMS})

    # ── 4) 사람 밴드 553 — 위치 진단만(두 팔, top1/5, 기준 3종, 게이트 통과 구분) + 층별 위치 ──
    orow = {r["id"]: r for r in jsonl(args.oracle / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
    photos_b = [p for p in photos if p["id"] in orow]
    if args.pos_limit:
        photos_b = photos_b[:args.pos_limit]
    pos = e39.position_diag(photos_b, sels, orow, dev)
    dump(out / "position_candidates.json", dict(n=len(photos_b), rows=pos))
    ids_all = [p["id"] for p in photos_b]
    ids_dtb = [p["id"] for p in photos_b if p["corpus"] == "datumo"]
    ids_dcb = [p["id"] for p in photos_b if p["corpus"] == "dc238"]
    res["position"] = dict(n=len(ids_all), n_datumo=len(ids_dtb), n_dc238=len(ids_dcb),
                           table={arm: dict(all=e39.pos_table(pos[arm], ids_all), datumo=e39.pos_table(pos[arm], ids_dtb), dc238=e39.pos_table(pos[arm], ids_dcb)) for arm in ARMS},
                           pairs={"Z43B_vs_REF": e39.pos_pairs(pos[BASE], pos[NEW], ids_all)},
                           note="위치 진단만(리더 없음). 명목 포함·실제 크롭 포함·IoU≥0.5 는 섞지 않는다. :gated 는 후보가 score+area 를 통과.")
    mism = sum(1 for a in ARMS for i in ids_all if i in rowm[a] and rowm[a][i]["crop_ok"]
               and (pos[a][i]["cands"][0]["gate"] != (rowm[a][i]["score_pass"] and rowm[a][i]["area_pass"])
                    or abs(pos[a][i]["cands"][0]["score"] - rowm[a][i]["detector_score"]) > 1e-5))
    res["position"]["top1_gate_score_matches_real_rows"] = f"{2 * len(ids_all) - mism}/{2 * len(ids_all)}"

    # ── 5) 층 — 밴드 크기(코퍼스별 REF top1 짧은 변 3분위)·회전(EXIF 6·8 ∪ pose sideways) ──
    for cname, ids in (("datumo", ids_dt), ("dc238_positive", ids_dcp)):
        L = size_layers(ids, rb_, rn_, orow)
        R = rotation_layer(ids, rb_, orow)
        res["strata"][f"{cname}_band_size"] = dict(
            n=L["n"], cut_ref_short_side_416=L["cut_ref_short_side_416"], n_size_from_new_box=L["n_size_from_new_box"], n_no_box=L["n_no_box"],
            ref_short_side=L["ref_short_side"], new_short_side=L["new_short_side"], layers=L["layers"],
            by_layer={c: stratum([i for i in ids if L["layers"][i] == c], rb_, rn_) for c in ("small", "mid", "large", "no_box")},
            cut_human_short_side_416=L["cut_human_short_side_416"],
            by_human_band_size={c: stratum([i for i in ids if L["human_layers"][i] == c], rb_, rn_) for c in ("small", "mid", "large") if L["cut_human_short_side_416"]})
        res["strata"][f"{cname}_rotation"] = dict(
            n=R["n"], n_registered=len(R["registered"]), n_exif_68=len(R["exif_68"]), n_sideways=len(R["sideways"]), n_tilt_ge30=len(R["tilt_ge30"]),
            exif_values=R["exif_values"], pose_values=R["pose_values"],
            registered=stratum(R["registered"], rb_, rn_), not_registered=stratum([i for i in ids if i not in set(R["registered"])], rb_, rn_),
            sideways=stratum(R["sideways"], rb_, rn_), tilt_ge30=stratum(R["tilt_ge30"], rb_, rn_))
        bs = {k: [v.get("n", 0), v.get("ref", {}).get("correct", 0), v.get("new", {}).get("correct", 0), v.get("n_regressed", 0), v.get("n_new_wrong", 0)]
              for k, v in res["strata"][f"{cname}_band_size"]["by_layer"].items()}
        rg = res["strata"][f"{cname}_rotation"]["registered"]
        print(f"strata {cname} size(n,ref_ok,new_ok,regressed,new_wrong)={json.dumps(bs)} rot n={rg.get('n', 0)} ref_ok={rg.get('ref', {}).get('correct', 0)} "
              f"new_ok={rg.get('new', {}).get('correct', 0)} regressed={rg.get('n_regressed', 0)} new_wrong={rg.get('n_new_wrong', 0)}", flush=True)
    ids_pos = [i for i in ids_all if i in rb_]
    Lp = size_layers(ids_pos, rb_, rn_, orow)
    res["position"]["cut_ref_short_side_416_553"] = Lp["cut_ref_short_side_416"]
    res["position"]["cut_human_short_side_416_553"] = Lp["cut_human_short_side_416"]
    res["position"]["by_layer"] = {c: {arm: e39.pos_table(pos[arm], [i for i in ids_pos if Lp["layers"][i] == c]) for arm in ARMS} for c in ("small", "mid", "large") if Lp["cut_ref_short_side_416"]}
    res["position"]["by_human_band_size"] = {c: {arm: e39.pos_table(pos[arm], [i for i in ids_pos if Lp["human_layers"][i] == c]) for arm in ARMS} for c in ("small", "mid", "large") if Lp["cut_human_short_side_416"]}
    res["position"]["by_pose"] = {p: {arm: e39.pos_table(pos[arm], [i for i in ids_pos if orow[i].get("pose") == p]) for arm in ARMS} for p in ("upright", "tilted", "sideways", "undetermined")}
    res["position"]["by_exif_68"] = {t: {arm: e39.pos_table(pos[arm], [i for i in ids_pos if (rb_[i].get("exif_orientation") in (6, 8)) == t]) for arm in ARMS} for t in (True, False)}

    # ── 6) 후보 조건(사전 등록 6항) ──
    res["candidate"] = candidate_rule(res["synthetic"], res["real"], res["position"])
    print("candidate", json.dumps(res["candidate"]["conditions"], ensure_ascii=False), res["candidate"]["decision"], flush=True)

    # ── 7) 현장 크롭 사례 판 — Z43B 대 REF 새 오확정·이탈 사진(실촬 양성), 최대 24 ──
    tr_d, tr_c = res["transitions"]["datumo:Z43B_vs_REF"], res["transitions"]["dc238_positive:Z43B_vs_REF"]
    qids = (tr_d["new_wrong_ids"] + tr_c["new_wrong_ids"] + tr_d["regressed_ids"] + tr_c["regressed_ids"])[:24]
    by_id = {p["id"]: p for p in photos_f}
    res["queue"] = make_queue(out, qids, rowm, by_id, sels, rdr, dev) if qids else dict(n=0)

    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), eval_confuse_39_sha256=sha_file(Path(e39.__file__)), score_w_real_sha256=sha_file(Path(sw.__file__)),
                                train43_json_sha256=sha_file(args.train43 / "train43.json"), bake43_json_sha256=sha_file(args.bake / "bake43.json"),
                                combo_json_sha256=sha_file(args.combo / "combo_2x2.json"),
                                rows={f"{c}_{a}": sha_file(out / f"rows_{c}_{a}.jsonl") for c in ("datumo", "dc238") for a in ARMS})
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / "eval43.json", res)
    first = {a: dict(datumo=f"{res['real'][a]['datumo']['correct']}·{res['real'][a]['datumo']['wrong']}·{res['real'][a]['datumo']['unconfirmed']}",
                     dc238=f"{res['real'][a]['dc238']['positives']['correct']}/{res['real'][a]['dc238']['positives']['wrong']}",
                     mixed=res["real"][a]["dc238"]["unlabeled"]["confirmed"], val280=res["synthetic"][a]["val280"]["final_exact"],
                     neg=neg_confirmed(res["synthetic"][a])) for a in ARMS}
    print(json.dumps(dict(seconds=res["seconds"], first_line=first, candidate=res["candidate"]["decision"],
                          position_top1_gated={a: {k: v for k, v in res["position"]["table"][a]["all"].items() if k.startswith("top1")} for a in ARMS},
                          queue=res["queue"].get("n"), sha256=sha_file(out / "eval43.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
