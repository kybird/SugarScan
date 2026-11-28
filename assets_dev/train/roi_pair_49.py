"""49차 — 가이드 ROI 무학습 소규모 짝 비교 (2026-11-26, 15:00 종료, 학습·리더·앱 변경 없음).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 14:32 RESUMED(원문):
"49차는 사용자 질문에 대한 가이드 ROI 무학습 소규모 짝 비교 하나만, 15:00 KST 종료. 배포 코드 변경 없이 25차 REF 고정 검출기에서 A 전체
프레임 대 B 기존 앱 가이드 ROI를 화면에서 먼저 자른 입력을 비교한다. lib/ocr/src/engine/ocr_frame.dart의 guideBoxFor를 그대로 따르고
EXIF가 적용된 표시 프레임의 W/H를 사용한다. 양팔 모두 기존 416 letterbox·같은 체크포인트, B는 ROI의 정수 범위를 저장하고 역변환에서 ROI
원점을 더해 원본 표시 좌표로 IoU를 잰다. 고정 사람 밴드 553 중 Datumo/DC238 각 최대 12장, 코퍼스별 ROI가 밴드를 모두 담는 군 최대 8·
경계 걸림/밖 최대 4를 sha256('roi49:'+corpus+':'+id) 순서로 정해 최대 24장. 사람 상자는 층화와 채점에만 사용하고 ROI 위치에는 사용하지
않는다. 부족한 층은 그대로 표시한다. A의 top1 저장 행 점수·상자/실제 크롭 SHA를 대조한다. ROI 좌표 왕복을 가로·세로 fixture로 확인한다.
양팔 top1 IoU>=.50·score/area 조건·ROI 경계로 생긴 누락을 행 단위 보고한다. area fraction의 기준 창 변경을 명시하고 원본 대비 상자 면적도
별도 저장한다. 저장된 REF와 같은 리더 추론은 시간 여유가 있으면 한 번만, 없으면 위치 비교까지만 산출한다. 실제 카메라에서 사용자가 맞춘
프레임 또는 배포 모델의 성적이라고 부르지 않는다."

ROI = ocr_frame.dart:58 guideBoxFor(W/H) (폭 .80, 높이 .80·(W/H)/(0.579·3) 을 [.01,1] 로 묶음, 가로·세로 중앙) 를
segment_rule_engine.dart:240 _cropRoi 의 정수 반올림( round(좌×W), round(너비×W) — 0 에서 먼 쪽 ) 으로 자른다.
B 의 면적비는 ROI 창(자른 조각의 416 letterbox) 기준이라 A 와 창이 다르다 — 같은 상자를 전체 프레임 letterbox 창에 놓았을 때의
면적비(area_frac_full_window)를 따로 저장한다.

사용(assets_dev/train, melotts python -B -u): roi_pair_49.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123
    --rank _diag/rank_ab_20261125 --rb _diag/reader_budget_20261125 --combo _diag/combo_2x2_20261125 --oracle _diag/oracle_split_20261124
    --eval43 _diag/zoom_43_eval_20261126 --out <새 폴더> [--no-reader]
"""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import compare_ab_real_path as car
import diagnose_selector_geometry as dsg
import diagnose_w_3seed as d3
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import GATE_AREA, GATE_SCORE, IN_SIZE, CandidateBReader, classify_v2, crop_loader_path, frame_tensor, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
IOU50, N_PER_CORPUS, N_IN, N_OUT = 0.50, 12, 8, 4


def sha_file(path):
    return d3.sha_file(path)


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def tsha(c):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(c, dtype=np.float32)).tobytes()).hexdigest()


def rnd(x):
    """Dart num.round() — 0 에서 먼 쪽으로 반올림."""
    return int(np.floor(x + 0.5)) if x >= 0 else -int(np.floor(-x + 0.5))


def guide_roi(W, H, width=0.80, cell_aspect=0.579, digits=3):
    """ocr_frame.dart guideBoxFor(W/H) + segment_rule_engine._cropRoi 의 정수 범위."""
    ratio = cell_aspect * digits
    height = min(1.0, max(0.01, width * (W / H) / ratio))
    left, top = (1 - width) / 2, (1 - height) / 2
    x0, y0, w, h = rnd(left * W), rnd(top * H), rnd(width * W), rnd(height * H)
    return dict(frame_aspect=W / H, normalized=dict(left=left, top=top, width=width, height=height),
                x0=x0, y0=y0, x1=x0 + w, y1=y0 + h, w=w, h=h)


def iou(a, b):
    return float(vpc.box_iou(list(a), list(b)))


def iou_box_rect(a, x0, y0, x1, y1):
    """상자 a 와 사각형 [x0,x1)×[y0,y1) 의 IoU."""
    return iou(a, [x0, y0, x1, y1])


def band_frac_in_roi(hb, roi):
    """밴드가 ROI 안에 든 면적 비율 = 교집합 / 밴드 면적 — 사람 밴드(표시 좌표)와 ROI 정수 경계만으로.
    정정(2026-11-26 14:48 Codex): 처음 코드는 band_area*iou/ROI 면적 을 저장해 '모두 담음' 층이 0.00 으로 표시됐다."""
    inter = max(0.0, min(hb[2], roi["x1"]) - max(hb[0], roi["x0"])) * max(0.0, min(hb[3], roi["y1"]) - max(hb[1], roi["y0"]))
    area = (hb[2] - hb[0]) * (hb[3] - hb[1])
    return inter / area if area > 0 else None


def intersection_fixture():
    """교집합 fixture — 완전 포함=1·부분=정해진 비율·불교차=0."""
    roi = dict(x0=100, y0=200, x1=1100, y1=500)
    full = band_frac_in_roi([150.0, 250.0, 300.0, 280.0], roi)
    part = band_frac_in_roi([50.0, 250.0, 300.0, 350.0], roi)        # 가로 250 중 ROI 안 200, 세로 100 → 200*100/(250*100) = 0.8
    corner = band_frac_in_roi([1050.0, 450.0, 1200.0, 550.0], roi)   # 오른쪽 150·아래 100 중 ROI 안은 50×50 → 2500/(150*100) = 1/6
    out = band_frac_in_roi([1200.0, 600.0, 1300.0, 650.0], roi)
    touch = band_frac_in_roi([1100.0, 200.0, 1200.0, 300.0], roi)    # 경계만 닿음 → 0
    assert full == 1.0 and abs(part - 0.8) < 1e-12 and abs(corner - 1 / 6) < 1e-12 and out == 0.0 and touch == 0.0, (full, part, corner, out, touch)
    return dict(full=full, partial=part, corner=corner, disjoint=out, touching=touch)


def fix_from(src, out):
    """정정 산출 — 원본 rows.jsonl 의 저장 좌표(human_band·roi 정수 경계)만으로 비율을 다시 계산한다. 새 추론 0."""
    src, out = src.resolve(), out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(l) for l in (src / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    res = json.loads((src / "roi49.json").read_text(encoding="utf-8"))
    fixed, mismatch = [], []
    for r in rows:
        f = band_frac_in_roi(r["human_band"], r["roi"])
        if (f is not None and f >= 1.0 - 1e-9) != (r["stratum"] == "roi_contains_band"):
            mismatch.append(r["id"])
        fixed.append(dict(r, band_area_fraction_in_roi=f, band_area_fraction_in_roi_original=r["band_area_fraction_in_roi"]))
    with open(out / "rows_fixed.jsonl", "w", encoding="utf-8") as fh:
        for r in fixed:
            fh.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + chr(10))
    by = {strat: dict(n=sum(r["stratum"] == strat for r in fixed), f_eq_1=sum(r["stratum"] == strat and r["band_area_fraction_in_roi"] == 1.0 for r in fixed),
                      f_values=sorted({round(r["band_area_fraction_in_roi"], 4) for r in fixed if r["stratum"] == strat and r["band_area_fraction_in_roi"] is not None})) for strat in ("roi_contains_band", "roi_boundary_or_out")}
    o = dict(scope="49차 정정 — band_area_fraction_in_roi 를 저장 좌표만으로 재계산(교집합/밴드 면적). 새 추론·새 표본·판정 변경 없음.", n=len(fixed),
             source=str(src), source_rows_sha256=sha_file(src / "rows.jsonl"), source_roi49_sha256=sha_file(src / "roi49.json"),
             source_script_sha256_recorded_in_original=res["hash_bindings"]["script_sha256"], fixed_script_sha256=sha_file(Path(__file__)),
             fixture=intersection_fixture(), stratum_vs_f_eq1_mismatches=mismatch, by_stratum=by,
             rows=[dict(id=r["id"], corpus=r["corpus"], stratum=r["stratum"], f_original=r["band_area_fraction_in_roi_original"], f_fixed=r["band_area_fraction_in_roi"]) for r in fixed],
             rows_fixed_sha256=sha_file(out / "rows_fixed.jsonl"), unchanged="위치·게이트·판독 결과·표본 선택은 원본 그대로다(필드를 건드리지 않았다).")
    write_json(out / "roi49_fix.json", o)
    print(json.dumps(dict(n=o["n"], fixture=o["fixture"], mismatches=mismatch, by_stratum=by, rows_fixed_sha256=o["rows_fixed_sha256"][:16],
                          out=str(out / "roi49_fix.json"), sha=sha_file(out / "roi49_fix.json")[:16]), ensure_ascii=False), flush=True)
    return o


def contains(outer, inner):
    return bool(outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3])


def area_frac_full_window(box, r_full):
    """같은 상자를 전체 프레임 letterbox 창에 놓았을 때의 면적비 — (상자 면적·r²)/416². A 의 fraction 과 같은 기준 창."""
    return float((box[2] - box[0]) * (box[3] - box[1]) * r_full * r_full / (IN_SIZE * IN_SIZE))


def fixtures():
    """ROI 좌표 왕복(가로·세로·정방형) + guide_roi 손계산 대조."""
    out = {}
    for name, (W, H) in (("landscape", (4032, 3024)), ("portrait", (3024, 4032)), ("square", (3000, 3000))):
        roi = guide_roi(W, H)
        sub_w, sub_h = roi["x1"] - roi["x0"], roi["y1"] - roi["y0"]
        lb, r, dx, dy = letterbox(np.zeros((sub_h, sub_w), np.uint8), IN_SIZE)
        assert lb.shape == (IN_SIZE, IN_SIZE) and r == min(IN_SIZE / sub_h, IN_SIZE / sub_w)
        worst = 0.0
        for box in ([5.0, 7.0, sub_w - 9.0, sub_h - 11.0], [0.0, 0.0, float(sub_w), float(sub_h)], [sub_w * 0.3, sub_h * 0.2, sub_w * 0.7, sub_h * 0.9]):
            fwd = [box[0] * r + dx, box[1] * r + dy, box[2] * r + dx, box[3] * r + dy]          # ROI 조각 좌표 → letterbox(정방향 v·r+pad)
            back = car.letterbox_to_original(fwd, r, dx, dy)                                       # 역변환 → ROI 조각 좌표
            disp = [back[0] + roi["x0"], back[1] + roi["y0"], back[2] + roi["x0"], back[3] + roi["y0"]]   # + ROI 원점 → 표시 좌표
            shown = [box[0] + roi["x0"], box[1] + roi["y0"], box[2] + roi["x0"], box[3] + roi["y0"]]
            worst = max(worst, max(abs(p - q) for p, q in zip(back, box)), max(abs(p - q) for p, q in zip(disp, shown)))
        out[name] = dict(W=W, H=H, roi=roi, sub=[sub_w, sub_h], r=r, pad=[dx, dy], roundtrip_max_abs_err=worst)
        assert worst < 1e-9
    p = out["portrait"]["roi"]
    assert (p["x0"], p["w"]) == (302, 2419) and p["y0"] == rnd(((1 - 0.8 * 0.75 / 1.737) / 2) * 4032), p        # 손계산: 좌 302.4→302, 폭 2419.2→2419
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("three", "run", "rb", "rank", "combo", "oracle", "eval43"):
        ap.add_argument(f"--{a}", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-reader", action="store_true", help="리더 추론 생략(위치 비교만)")
    ap.add_argument("--fix-from", type=Path, help="정정 모드 — 원본 49차 폴더의 저장 좌표만으로 band_area_fraction_in_roi 재계산(다른 인자 불필요)")
    args = ap.parse_args()
    if args.fix_from is not None:
        fix_from(args.fix_from, args.out)
        return
    for a in ("three", "run", "rb", "rank", "combo", "oracle", "eval43", "out"):
        if getattr(args, a) is None:
            ap.error(f"--{a} 이 필요하다 (--fix-from 정정 모드에는 불필요)")
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dsg.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    g, ctx = sw.gate(args)
    assert g["passed"], "16차 단언 관문 미통과"
    combo = json.loads((args.combo / "combo_2x2.json").read_text(encoding="utf-8"))
    sel_path, rdr_path = args.rank / "ckpt" / "SEL_rank_B_4000.pt", args.rb / "ckpt" / "RDR_j50_5000.pt"
    gate = dict(selector_B_sha_ok=sha_file(sel_path) == combo["model"]["sels"]["B"], r5k_sha_ok=sha_file(rdr_path) == combo["model"]["readers"]["r5k"])
    gate["passed"] = all(gate.values())
    write_json(out / "gate.json", dict(round16=g, assets=gate, selector_B_sha256=sha_file(sel_path), r5k_sha256=sha_file(rdr_path)))
    assert gate["passed"], "관문 미통과 (gate.json 참조)"
    fx = fixtures()
    write_json(out / "fixtures.json", fx)
    sel = d3.load_sel(sel_path)
    rdr = None
    if not args.no_reader:
        rdr = CandidateBReader().to(dev).eval()
        rdr.load_state_dict(torch.load(rdr_path, map_location=dev)["state"])
    photos, counts, mism, missing = sw.build_lists(ctx["fz"], None)
    assert not mism and not missing and len(photos) == 2745, (len(photos), bool(mism), bool(missing))
    orow = {r["id"]: r for r in (json.loads(l) for l in (args.oracle / "rows_oracle.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()) if r.get("limit") and r.get("verify", {}).get("band_box")}
    assert len(orow) == 553, len(orow)
    ref = {r["id"]: r for c in ("datumo", "dc238") for r in (json.loads(l) for l in (args.eval43 / f"rows_{c}_REF.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    by_id = {p["id"]: p for p in photos}
    hkey = lambda i, c: hashlib.sha256(f"roi49:{c}:{i}".encode()).hexdigest()
    # ── 층화: ROI 정규화 상자(표시 프레임 W/H 로 계산)가 사람 밴드를 모두 담는가 — 사람 상자는 층화·채점에만 ──
    strat = {"datumo": {"in": [], "edge_or_out": []}, "dc238": {"in": [], "edge_or_out": []}}
    geom = {}
    for i, o in orow.items():
        p = by_id[i]
        arr, _meta = sw.load_display(p["path"])
        H, W = arr.shape[:2]
        hb = [float(v) for v in o["verify"]["band_box"]]
        roi = guide_roi(W, H)
        rect = [float(roi["x0"]), float(roi["y0"]), float(roi["x1"]), float(roi["y1"])]
        inside = contains(rect, hb)
        geom[i] = dict(hb=hb, roi=roi, disp=[int(W), int(H)], corpus=p["corpus"], band_in_roi=inside)
        strat[p["corpus"]]["in" if inside else "edge_or_out"].append(i)
    picked = {}
    for c, d in strat.items():
        picked[c] = dict(in_=sorted(d["in"], key=lambda i: hkey(i, c))[:N_IN], edge=sorted(d["edge_or_out"], key=lambda i: hkey(i, c))[:N_OUT])
    ids = [(i, "roi_contains_band", c) for c in picked for i in picked[c]["in_"]] + [(i, "roi_boundary_or_out", c) for c in picked for i in picked[c]["edge"]]
    assert len(ids) <= 2 * N_PER_CORPUS, len(ids)
    sel_photos = [by_id[i] for i, _, _ in ids]
    assert not sw.verify_images(sel_photos), "사진 SHA 가 기록과 다른 것이 있다"
    rows, par = [], Counter()
    with torch.no_grad():
        for i, stratum, c in ids:
            arr, _meta = sw.load_display(by_id[i]["path"])
            H, W = arr.shape[:2]
            hb, roi = geom[i]["hb"], geom[i]["roi"]
            rect = [float(roi["x0"]), float(roi["y0"]), float(roi["x1"]), float(roi["y1"])]
            band_in = band_frac_in_roi(hb, roi)                                      # 교집합 면적 / 밴드 면적 (정정 2026-11-26 14:48)
            rr = ref[i]
            row = dict(id=i, corpus=c, stratum=stratum, gt=rr["gt_value"], label_source=rr["label_source"], disp=[int(W), int(H)], human_band=hb, roi=roi,
                       band_area_fraction_in_roi=band_in)
            # ── A: 전체 프레임 ──
            x, r, dx, dy = frame_tensor(arr)
            obj, sz = sel(x.unsqueeze(0).to(dev))
            pb = car.predict_box(obj, sz)
            box_a = car.letterbox_to_original(pb["lbx"], r, dx, dy)
            crop_a = crop_loader_path(arr, box_a)
            sha_a = tsha(crop_a) if crop_a is not None else None
            ok = dict(score=round(pb["score"], 5) == rr["detector_score"],
                      box=([round(v, 2) for v in box_a] == rr["pred_box_display"]) if rr.get("pred_box_display") else None,
                      crop_sha=(sha_a == rr["reader_input_sha256"]) if rr.get("reader_input_sha256") else None)
            for k, v in ok.items():
                if v is False:
                    par[k] += 1
            row["A_full_frame"] = dict(score=round(pb["score"], 5), fraction=round(pb["fraction"], 6), box=[round(v, 2) for v in box_a], iou_human=round(iou(box_a, hb), 4),
                                       gate=bool(pb["score"] >= GATE_SCORE and pb["fraction"] >= GATE_AREA), crop_sha256=sha_a, parity_vs_stored_REF=ok,
                                       text=None, conf=None, stage=None, outcome=None)
            # ── B: ROI 를 먼저 자름 ──
            sub = arr[roi["y0"]:roi["y1"], roi["x0"]:roi["x1"]]
            xb, rb, dxb, dyb = frame_tensor(sub)
            objb, szb = sel(xb.unsqueeze(0).to(dev))
            pbb = car.predict_box(objb, szb)
            pb_b = car.letterbox_to_original(pbb["lbx"], rb, dxb, dyb)
            box_b = [pb_b[0] + roi["x0"], pb_b[1] + roi["y0"], pb_b[2] + roi["x0"], pb_b[3] + roi["y0"]]
            crop_b = crop_loader_path(arr, box_b)
            sha_b = tsha(crop_b) if crop_b is not None else None
            touch = [abs(box_b[0] - rect[0]) <= 1.0, abs(box_b[1] - rect[1]) <= 1.0, abs(box_b[2] - rect[2]) <= 1.0, abs(box_b[3] - rect[3]) <= 1.0]   # ROI 경계에 닿는 변
            f_full = area_frac_full_window(box_b, r)
            row["B_roi_crop"] = dict(score=round(pbb["score"], 5), fraction_roi_window=round(pbb["fraction"], 6), area_frac_full_window=round(f_full, 6),
                                     box_local_in_roi=[round(v, 2) for v in pb_b], box=[round(v, 2) for v in box_b], iou_human=round(iou(box_b, hb), 4),
                                     gate_roi_window=bool(pbb["score"] >= GATE_SCORE and pbb["fraction"] >= GATE_AREA),
                                     gate_full_window_equiv=bool(pbb["score"] >= GATE_SCORE and f_full >= GATE_AREA),
                                     box_touches_roi_edge=[bool(t) for t in touch], roi_crop_shape=[int(sub.shape[0]), int(sub.shape[1])], letterbox=dict(r=rb, dx=dxb, dy=dyb),
                                     crop_sha256=sha_b, text=None, conf=None, stage=None, outcome=None)
            if rdr is not None:
                label = dict(source=rr["label_source"], value=rr["gt_value"])
                for arm, crop, sc, fr in (("A_full_frame", crop_a, pb["score"], pb["fraction"]), ("B_roi_crop", crop_b, pbb["score"], pbb["fraction"])):
                    text, conf = dsg.read_one(rdr, crop)
                    v = classify_v2(sc, fr, text, conf, label)
                    row[arm].update(text=text, conf=round(conf, 5), stage=v["stage"], outcome=v["outcome"])
                par["reader_text"] += int(row["A_full_frame"]["text"] != rr["reader_text"])
            rows.append(row)
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for r_ in rows:
            f.write(json.dumps(vpc.jsonable(r_), ensure_ascii=False) + "\n")
    # ── 집계 ──
    def agg(rs):
        a = [r["A_full_frame"] for r in rs]
        b = [r["B_roi_crop"] for r in rs]
        return dict(n=len(rs), A_top1_iou50=sum(x["iou_human"] >= IOU50 for x in a), B_top1_iou50=sum(x["iou_human"] >= IOU50 for x in b),
                    A_top1_iou50_gated=sum(x["iou_human"] >= IOU50 and x["gate"] for x in a),
                    B_top1_iou50_gated_roi_window=sum(x["iou_human"] >= IOU50 and x["gate_roi_window"] for x in b),
                    B_top1_iou50_gated_full_window_equiv=sum(x["iou_human"] >= IOU50 and x["gate_full_window_equiv"] for x in b),
                    A_gate_pass=sum(x["gate"] for x in a), B_gate_pass_roi_window=sum(x["gate_roi_window"] for x in b), B_gate_pass_full_window_equiv=sum(x["gate_full_window_equiv"] for x in b),
                    B_box_touches_roi_edge=sum(any(x["box_touches_roi_edge"]) for x in b),
                    B_box_touches_roi_edge_and_iou_lt50=sum(any(x["box_touches_roi_edge"]) and x["iou_human"] < IOU50 for x in b),
                    A_outcomes=dict(Counter(x["outcome"] for x in a)) if rdr is not None else None, B_outcomes=dict(Counter(x["outcome"] for x in b)) if rdr is not None else None,
                    A_score_p50=round(float(np.median([x["score"] for x in a])), 5), B_score_p50=round(float(np.median([x["score"] for x in b])), 5),
                    A_iou_p50=round(float(np.median([x["iou_human"] for x in a])), 4), B_iou_p50=round(float(np.median([x["iou_human"] for x in b])), 4),
                    B_fraction_roi_window_p50=round(float(np.median([x["fraction_roi_window"] for x in b])), 5), B_area_frac_full_window_p50=round(float(np.median([x["area_frac_full_window"] for x in b])), 5),
                    A_fraction_p50=round(float(np.median([x["fraction"] for x in a])), 5))
    res = dict(scope="49차 — 가이드 ROI 무학습 소규모 짝 비교(A 전체 프레임 대 B guideBoxFor ROI 선자르기, 25차 REF 고정 검출기)", device=dev, gate=gate, reader_used=rdr is not None,
               strata_pool={c: {k: len(v) for k, v in d.items()} for c, d in strat.items()}, picked={c: {k: len(v) for k, v in d.items()} for c, d in picked.items()}, n=len(rows),
               parity_A_vs_stored_REF=dict(failures=dict(par), n=len(rows)), fixtures={k: dict(roi=v["roi"], roundtrip_max_abs_err=v["roundtrip_max_abs_err"]) for k, v in fx.items()},
               overall=agg(rows), by_stratum={s: agg([r for r in rows if r["stratum"] == s]) for s in ("roi_contains_band", "roi_boundary_or_out")},
               by_corpus={c: agg([r for r in rows if r["corpus"] == c]) for c in ("datumo", "dc238")},
               by_corpus_stratum={f"{c}:{s}": agg([r for r in rows if r["corpus"] == c and r["stratum"] == s]) for c in ("datumo", "dc238") for s in ("roi_contains_band", "roi_boundary_or_out")},
               limits=["최대 24장(코퍼스별 최대 12)이라 수치는 짝 비교일 뿐 통계적 성적이 아니다.",
                       "ROI 는 사진의 EXIF 적용 표시 프레임 W/H 로 guideBoxFor 를 부른 것이다 — 실제 카메라에서 사용자가 맞춘 프레임이나 배포 모델의 성적이 아니다.",
                       "라이브 앱의 ONNX 검출기(bandnet_crnn_engine)는 ROI 를 실제로 자르지 않는다(Codex 12:56 note) — B 는 'ROI 를 자르면 어떻게 되는가' 를 본 가상 팔이다.",
                       "B 의 게이트 면적비는 ROI 창 기준이라 A 와 창이 다르다 — 게이트 통과 위치는 ROI 창 기준과 전체 창 환산 두 가지를 함께 적었다.",
                       "사람 상자는 층화와 채점에만 썼고 ROI 위치에는 쓰지 않았다."],
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), selector_B_sha256=sha_file(sel_path), r5k_sha256=sha_file(rdr_path),
                                  rows_sha256=sha_file(out / "rows.jsonl"), ocr_frame_dart_sha256=sha_file(HERE.parent.parent / "lib/ocr/src/engine/ocr_frame.dart"),
                                  segment_rule_engine_dart_sha256=sha_file(HERE.parent.parent / "lib/ocr/src/engines/segment_rule/segment_rule_engine.dart"),
                                  stored_ref_rows={c: sha_file(args.eval43 / f"rows_{c}_REF.jsonl") for c in ("datumo", "dc238")}),
               seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "roi49.json", res)
    print("gate", gate, "| reader", rdr is not None, "| n", len(rows), "| picked", res["picked"], "| pool", res["strata_pool"], flush=True)
    print("parity", res["parity_A_vs_stored_REF"], flush=True)
    for k, v in (("overall", res["overall"]), ("in", res["by_stratum"]["roi_contains_band"]), ("edge_or_out", res["by_stratum"]["roi_boundary_or_out"]),
                 ("datumo", res["by_corpus"]["datumo"]), ("dc238", res["by_corpus"]["dc238"])):
        print(k, json.dumps(v, ensure_ascii=False), flush=True)
    print("seconds", res["seconds"], "| out", out / "roi49.json", sha_file(out / "roi49.json")[:16], flush=True)


if __name__ == "__main__":
    main()
