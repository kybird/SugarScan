"""실촬 오라클 진단 — 고정 A 4K·고정 RDR_j50_2000 로 검출 한계와 판독 한계를 같은 사진에 분리 (2026-11-24, 21차, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-24 22:54:45 판정:
"다음은 줌 재학습이나 리더 해상도 변경 전에, 고정 A 4K와 고정 RDR_j50_2000으로 실촬에서 검출과 판독 한계를 같은
사진에 분리. 사람 좌표 정본이 있는 Datumo 346 및 DC238 양성 중 좌표 검증을 통과한 전체(기대 207, 크기/EXIF/매칭으로
제외 시 분모와 ID 명시). 판독 입력 경로 같은 crop_loader_path에 (1) 모델 top1, (2) 실제 중심+사람 band 크기,
(3) 사람 band 중심+해당 크기, (4) 독자가 기존 관점 보정을 실제 지원할 때만 별도 참고 직교화. GT 사용은 오라클
진단이며 배포 성적/확정 지표와 섞지 않는다. (1)은 16차 A와 텐서 SHA·사진별 stage 일치, (3)도 모듈 normal loader를
사용. 독자가 교사 입력을 받아도 얼마나 맞히는지 raw exact, 글자오류·저확신/빈출력의 계층 및 GT에서 새롭게 맞힌
사례. 각각 원본→EXIF→휘도에서 상자와 픽셀이 맞는지 확정, 밴드 좌표 일치 확인. 입력 크기/기울기/극성/기기별·작은
폭 21/26 층에서 n, 루프 거듭해도 정확한 새 결과를 가로형 하위집합과 별도로. 값 정답 없거나 표시 다른 31장은 main
oracle 분모에 넣지 말고 별 보고. 난이도 극단과 사람 밴드 마진 혼입·반사 케이스의 실제 모델 입력 QA 익명 큐는 Codex.
실촬 학습 0·별도 앱 변경 0, 고정 후보/실촬 99% 판정은 이 진단에서 내리지 않는다."

모집단 — 사람 좌표가 있는 사진 553장: Datumo 346(band_boxes.jsonl 사람 쿼드) + DC238 값 양성 중 쿼드가 있는
207장(eval_real_judge.LABELS). 쿼드 좌표는 EXIF 를 적용한 표시 프레임 기준이다(18차 자가 같은 좌표계를 쓴다).

좌표 검증(통과해야 오라클 분모): ① 매칭 — 16차 목록·원본 SHA·값 라벨, ② EXIF·프레임 — 쿼드 네 모서리가 표시
프레임 안(Datumo 는 밴드 기록의 ow/oh 가 표시 크기와 같은지도 본다), ③ 크기 — 축정렬 상자 두 변이 8 px 이상.

판독 입력(전부 crop_loader_path, 원본→EXIF→휘도):
  model                 모델 top1 상자(실제 경로. 16차 A 와 크롭 텐서 SHA·stage·outcome 일치를 단언)
  gt                    사람 밴드 쿼드의 축정렬 상자 — 중심·크기 모두 사람 것 (판정의 (2))
  gt_centre_model_size  사람 중심 + 모델 크기 (판정의 (3))
  model_centre_gt_size  모델 중심 + 사람 크기 (내가 더한 2×2 의 네 번째 칸 — 중심 오류와 크기 오류를 가른다)
(4) 관점 보정: RDR_j50_2000 은 (B,1,96,144) 평면 크롭 텐서만 받고(candidate_paths_smoke.CandidateBReader.forward)
기존 보정 후보(rotation_correction_candidate)는 A 후보용 인평면 회전이라 B 리더 입력 경로에 관점 보정이 없다 —
생략하고 그 사실만 적는다.

한계 나누기(사진 하나에 하나): read = model 입력에서 raw exact · det_limited = model 은 아니지만 gt 는 raw exact
(그중 gt_centre_model_size 도 맞으면 중심 오류, model_centre_gt_size 도 맞으면 크기 오류) · reader_limited = gt
입력에서도 raw exact 가 아니다. 전부 raw 판독(검출 게이트 없음)이며 오라클 진단이다 — 16차 성적과 섞지 않는다.

사용(assets_dev/train, melotts):
  python -B -u oracle_split_real.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 \\
      --out _diag/oracle_split_20261124
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import random
import re
import time

import cv2
import numpy as np
import torch

import score_w_real as sw
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
import candidate_paths_smoke as cps
from candidate_paths_smoke import CandidateBReader, IN_SIZE, crop_loader_path, crop_pixel_range, frame_tensor, set_deterministic

HERE = Path(__file__).resolve().parent
DECIDED = 4000
X_CUT = 0.40
MIN_SIDE = 8.0
READ_CONF = cps.READ_CONF
HORIZONTAL_KEYS = ("OneTouch|UltraMini|", "이름모를 가로형모델||")
DC_SUFFIX = re.compile(r"_F_\d+_\d+( \(\d+\))?$")
VARIANTS = ("model", "gt", "gt_centre_model_size", "model_centre_gt_size")
FLAG_KEYS = ("extra_ink", "near_border", "low_contrast", "ink_high", "region_fallback")
QUEUE_SEED = 20261206


def sha_file(path):
    return d3.sha_file(path)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def stem_of(pid):
    return DC_SUFFIX.sub("", pid)


def aabb(quad):
    q = np.asarray(quad, np.float64)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def in_canvas(quad, w, h, tol=1.0):
    q = np.asarray(quad, np.float64)
    return bool(q[:, 0].min() >= -tol and q[:, 1].min() >= -tol and q[:, 0].max() <= w - 1 + tol and q[:, 1].max() <= h - 1 + tol)


def kind(text, conf, gt):
    if not text:
        return "empty"
    if text == gt:
        return "exact_conf" if conf >= READ_CONF else "exact_low"
    return "wrong_conf" if conf >= READ_CONF else "wrong_low"


def infer(rdr, crop):
    """car.run_b 의 리더 호출과 같은 식(같은 텐서·같은 디코드·같은 확신도)."""
    if crop is None:
        return dict(text="", confidence=0.0, crop_sha=None)
    with torch.no_grad():
        seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(sw.car.DEVICE))
    return dict(text=cps.greedy(seq[0].cpu().numpy()), confidence=float(cps.ctc_conf(seq[0])), crop_sha=sw.tensor_sha(crop))


def counts(rows):
    """한 변형의 결과 집계 — 모델 크롭이 없어서 정의되지 않은 사진은 n_undefined 로 따로 둔다."""
    d = [r for r in rows if r["defined"]]
    c = Counter(r["kind"] for r in d)
    return dict(n=len(d), n_undefined=len(rows) - len(d), raw_exact=c["exact_conf"] + c["exact_low"],
                exact_conf=c["exact_conf"], exact_low=c["exact_low"], wrong_conf=c["wrong_conf"], wrong_low=c["wrong_low"],
                empty=c["empty"], wrong_total=c["wrong_conf"] + c["wrong_low"])


def panel(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def strata(r):
    d = r["ruler"]
    s = {"corpus:" + r["corpus"]: True}
    if r["corpus"] == "datumo":
        s["device:horizontal"] = r["device_key"] in HORIZONTAL_KEYS
        s["device:" + (r["device_key"] or "unknown")] = True
    s["x<=0.40"] = r["x"] <= X_CUT
    s["x>0.40"] = r["x"] > X_CUT
    s["pose:" + str(r["pose"])] = True
    ang = abs(r["angle"]) if r["angle"] is not None else None
    if ang is not None:
        s["tilt:<2deg"] = ang < 2
        s["tilt:2~10deg"] = 2 <= ang < 10
        s["tilt:>=10deg(incl 90)"] = ang >= 10
    s["polarity:" + ("dark_ink" if d["ink_darker"] else "light_ink" if d["ink_darker"] is not None else "unknown")] = True
    c = abs(d["contrast"]) if d["contrast"] is not None else None
    if c is not None:
        s["contrast:<0.15"] = c < 0.15
        s["contrast:0.15~0.40"] = 0.15 <= c < 0.40
        s["contrast:>=0.40"] = c >= 0.40
    h_ = d["digit_h"]
    if h_:
        s["digit_h:<100px"] = h_ < 100
        s["digit_h:100~299px"] = 100 <= h_ < 300
        s["digit_h:>=300px"] = h_ >= 300
    w_ = d["rect_w"]
    if w_:
        s["band_long_edge(orig):<100px"] = w_ < 100
        s["band_long_edge(orig):100~199px"] = 100 <= w_ < 200
        s["band_long_edge(orig):>=200px"] = w_ >= 200
    if r["corpus"] == "dc238":
        s["small_width_21(long edge)"] = bool(r["small_21"])
        s["small_width_26(aabb)"] = bool(r["small_26"])
    s["ruler_fail"] = bool(d["fail"])
    for f in FLAG_KEYS:
        if f in d["flags"]:
            s["flag:" + f] = True
    iou = r["band_diag"]["iou"] if r["band_diag"] else None
    s["model_box:no_crop" if iou is None else "model_box_iou:=0" if iou == 0 else "model_box_iou:0~0.5" if iou < .5 else "model_box_iou:>=0.5"] = True
    return {k: v for k, v in s.items() if v}


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--three", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pool", type=Path, default=HERE / "_diag" / "scale_pool_20261123")
    ap.add_argument("--prev", type=Path, default=HERE / "_diag" / "w_real_score_20261124", help="16차 채점(A 4K 장별 기록)")
    ap.add_argument("--appr", type=Path, default=HERE / "_diag" / "digit_appearance_20261124_v4" / "rows.jsonl", help="18차 외관 행(원본 척도)")
    ap.add_argument("--geom", type=Path, default=HERE / "_diag" / "digit_centre_geometry_20261124" / "rows.jsonl", help="18차 기하 행")
    ap.add_argument("--reconcile", type=Path, default=HERE / "_diag" / "reconcile_small_band_20261124" / "reconcile.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 오라클 모집단 앞 N장(원본 SHA 전수 검사 생략)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문: 16차 단언 그대로(파일·목록·체크포인트·상수) ──
    g, ctx = sw.gate(args)
    (out / "gate.json").write_text(json.dumps(vpc.jsonable(g), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate round16={g['passed']}", flush=True)
    if not g["passed"]:
        raise SystemExit("관문 미통과 — 기존 파일 단언이 깨졌다 (gate.json 참조)")
    photos, lists, label_mismatch, missing = sw.build_lists(ctx["fz"], None)
    if missing or label_mismatch or lists["datumo_denominator"] != 2507:
        raise SystemExit(f"목록 문제 — 누락 {len(missing)}·라벨 불일치 {len(label_mismatch)}·Datumo 분모 {lists['datumo_denominator']}")
    sha_bad = [] if args.limit else sw.verify_images(photos)
    if sha_bad:
        raise SystemExit(f"원본 SHA 가 동결 목록과 다른 사진 {len(sha_bad)}장 — 멈춘다.")
    by_path = {p["id"]: p["path"] for p in photos}
    bands = {b["id"]: b for b in jsonl(sw.BAND) if b.get("source") == "human"}
    dc_all = {r["id"].split("/", 1)[1]: r for r in jsonl(sw.DC_LABELS)}
    prev = {c: {r["id"]: r for r in jsonl(args.prev / f"rows_{c}_{DECIDED}.jsonl")} for c in ("datumo", "dc238")}
    appr = {r["key"]: r for r in jsonl(args.appr) if r["corpus"] != "synthetic" and r["scale"] == "orig"}
    geom = {r["corpus"] + "|" + r["id"]: r for r in jsonl(args.geom) if r["corpus"] != "synthetic"}
    rec = json.loads(args.reconcile.read_text(encoding="utf-8"))
    small = dict(long_edge={stem_of(m["id"]) for m in rec["members"] if m["rect_w"] < rec["threshold_px"]},
                 aabb={stem_of(m["id"]) for m in rec["members"] if m["aabb_w"] < rec["threshold_px"]})

    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(ctx["reader_ck"], map_location=dev)["state"])
    sel = d3.load_sel(ctx["sels"][DECIDED])

    # ── 1) 모집단과 좌표 검증 ──
    pop, unlabeled, no_coords = [], [], Counter()
    for p in photos:
        pid = p["id"]
        if p["corpus"] == "datumo":
            b = bands.get(pid)
            if b is None:
                no_coords["datumo"] += 1
                continue                                   # 사람 좌표 없음 — 오라클 대상 아님
            quad = b["quad"]
        else:
            lab = dc_all.get(pid)
            if p["source"] != "human":                     # 값 미라벨(skipped) 31 — main 분모 밖
                unlabeled.append(p)
                continue
            if lab is None or not lab.get("quad"):
                no_coords["dc238_positive_without_quad"] += 1
                continue
            quad = lab["quad"]
        pop.append((p, quad))
    rows, excluded = [], []
    scan = pop if not args.limit else ([x for x in pop if x[0]["corpus"] == "datumo"][:args.limit]
                                       + [x for x in pop if x[0]["corpus"] == "dc238"][:args.limit])
    with torch.no_grad():
        for p, quad in scan:
            arr, meta = sw.load_display(p["path"])
            H, W = arr.shape[:2]
            gt = str(p["gt"])
            key = f"{p['corpus']}~{pid_of(p)}".replace("/", "~").replace(":", "~").replace(" ", "_")
            gx0, gy0, gx1, gy1 = aabb(quad)
            reasons = []
            if not in_canvas(quad, W, H):
                reasons.append("quad_outside_display_frame")
            if min(gx1 - gx0, gy1 - gy0) < MIN_SIDE:
                reasons.append(f"band_box_side_lt_{int(MIN_SIDE)}px")
            frame_note = None
            if p["corpus"] == "datumo":
                frame_note = ("ow_oh_equals_display_frame" if (bands[p["id"]].get("ow"), bands[p["id"]].get("oh")) == (meta["disp_w"], meta["disp_h"]) else
                              "ow_oh_equals_raw_frame" if (bands[p["id"]].get("ow"), bands[p["id"]].get("oh")) == (meta["raw_w"], meta["raw_h"]) else "neither")
                if frame_note != "ow_oh_equals_display_frame":
                    reasons.append("band_frame:" + frame_note)
            x, r, dx, dy = frame_tensor(arr)
            pb = sw.car.run_b(sel, rdr, arr, x, r, dx, dy)
            v1 = cps.classify_v2(pb["score"], pb["fraction"], pb["text"], pb["confidence"], dict(source=p["source"], value=p["gt"]))
            pv = prev[p["corpus"]][p["id"]]
            my_sha = sw.tensor_sha(pb["crop"]) if pb["crop"] is not None else None
            parity = dict(crop_sha_equal=my_sha == pv["reader_input_sha256"], stage_equal=v1["stage"] == pv["stage"],
                          outcome_equal=v1["outcome"] == pv["outcome"])
            mb = pb["orig_box"]
            mw, mh = mb[2] - mb[0], mb[3] - mb[1]
            gcx, gcy, mcx, mcy = (gx0 + gx1) / 2, (gy0 + gy1) / 2, (mb[0] + mb[2]) / 2, (mb[1] + mb[3]) / 2
            has_model_crop = pb["crop"] is not None
            boxes = dict(model=mb, gt=[gx0, gy0, gx1, gy1],
                         gt_centre_model_size=([gcx - mw / 2, gcy - mh / 2, gcx + mw / 2, gcy + mh / 2] if has_model_crop else None),
                         model_centre_gt_size=([mcx - (gx1 - gx0) / 2, mcy - (gy1 - gy0) / 2, mcx + (gx1 - gx0) / 2, mcy + (gy1 - gy0) / 2] if has_model_crop else None))
            res = {}
            for v in VARIANTS:
                crop = pb["crop"] if v == "model" else (crop_loader_path(arr, boxes[v]) if boxes[v] is not None else None)
                o = (dict(text=pb["text"], confidence=float(pb["confidence"]), crop_sha=my_sha) if v == "model" else infer(rdr, crop))
                o.update(kind=kind(o["text"], o["confidence"], gt), defined=bool(v == "model" or boxes[v] is not None),
                         crop_range=(list(crop_pixel_range(arr.shape, boxes[v])) if crop is not None else None),
                         in_range=bool(o["text"].isdigit() and cps.VLO <= int(o["text"]) <= cps.VHI))
                rng = o["crop_range"]
                o["crop_inside_frame"] = bool(rng is not None and 0 <= rng[0] < rng[2] <= W and 0 <= rng[1] < rng[3] <= H)
                if v == "gt":                               # 루프를 거듭해도 같은가
                    o2 = infer(rdr, crop)
                    o["repeat_stable"] = bool(o2["text"] == o["text"] and abs(o2["confidence"] - o["confidence"]) < 1e-9)
                res[v] = o
            m, g2 = res["model"], res["gt"]
            limit = "read" if m["text"] == gt else ("det_limited" if g2["text"] == gt else "reader_limited")
            a_ = appr.get(key) or {}
            gm = geom.get(p["corpus"] + "|" + p["id"]) or {}
            dc = p["corpus"] == "dc238"
            row = dict(key=key, corpus=p["corpus"], id=p["id"], gt=gt, digit_n=len(gt), device_key=p.get("device_key"), **meta,
                       verify=dict(reasons=reasons, band_frame=frame_note, quad_in_canvas=in_canvas(quad, W, H), band_box=[gx0, gy0, gx1, gy1],
                                   crop_ranges_inside_frame=all(o["crop_inside_frame"] for o in res.values() if o["defined"])),
                       model_box=mb, model_score=round(pb["score"], 5), model_fraction=round(pb["fraction"], 6),
                       model_gate_pass=bool(pb["gate_pass"]), model_stage=v1["stage"], model_outcome=v1["outcome"],
                       parity_16=parity,
                       band_diag=(sw.band_diag(dict(quad=quad), arr, pb) if has_model_crop else None), res=res,
                       limit=(None if reasons else limit),
                       ruler=dict(fail=a_.get("fail"), flags=list(a_.get("flags") or []), digit_h=a_.get("digit_h"), stroke_px=a_.get("stroke_px"),
                                  rect_w=a_.get("rect_w"), contrast=a_.get("contrast"), ink_darker=a_.get("ink_darker")),
                       pose=gm.get("pose"), angle=gm.get("angle"), x=((gx0 + gx1) / 2 * r + dx) / IN_SIZE,
                       small_21=(stem_of(p["id"]) in small["long_edge"]) if dc else None,
                       small_26=(stem_of(p["id"]) in small["aabb"]) if dc else None)
            (excluded if reasons else rows).append(row)
    print(f"population {len(pop)} verified {len(rows)} excluded {len(excluded)} unlabeled {len(unlabeled)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    par_bad = [r["id"] for r in rows if not all(r["parity_16"][k] for k in ("crop_sha_equal", "stage_equal", "outcome_equal"))]
    print(f"model-path parity vs round16: {len(rows) - len(par_bad)}/{len(rows)} equal; mismatches {par_bad[:10]}", flush=True)
    if rows and par_bad:
        (out / "parity_failed.json").write_text(json.dumps(dict(ids=par_bad), ensure_ascii=False, indent=2), encoding="utf-8")
        raise SystemExit("모델 top1 경로가 16차 A 기록과 다르다 — 진단을 보고하지 않는다")
    with open(out / "rows_oracle.jsonl", "w", encoding="utf-8") as f:
        for r in rows + excluded:
            f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")

    # ── 2) 집계 ──
    st = {r["key"]: strata(r) for r in rows}
    tables = {}
    for name in sorted({k for s in st.values() for k in s}):
        sub = [r for r in rows if name in st[r["key"]]]
        tables[name] = dict(n=len(sub), **{v: counts([r["res"][v] for r in sub]) for v in VARIANTS},
                            limits=dict(Counter(r["limit"] for r in sub)))
    is_exact = lambda r, v: r["res"][v]["text"] == r["gt"]
    new_at_gt = [r for r in rows if is_exact(r, "gt") and not is_exact(r, "model")]
    lost_at_gt = [r for r in rows if not is_exact(r, "gt") and is_exact(r, "model")]
    det = [r for r in rows if r["limit"] == "det_limited"]
    det_split = dict(n=len(det),
                     centre_only=sum(1 for r in det if is_exact(r, "gt_centre_model_size") and not is_exact(r, "model_centre_gt_size")),
                     size_only=sum(1 for r in det if is_exact(r, "model_centre_gt_size") and not is_exact(r, "gt_centre_model_size")),
                     both=sum(1 for r in det if is_exact(r, "gt_centre_model_size") and is_exact(r, "model_centre_gt_size")),
                     neither=sum(1 for r in det if not is_exact(r, "gt_centre_model_size") and not is_exact(r, "model_centre_gt_size")))
    rl = [r for r in rows if r["limit"] == "reader_limited"]
    reader_limited_kinds = dict(Counter(r["res"]["gt"]["kind"] for r in rl))
    res = dict(scope="실촬 오라클 진단 — 검출 한계 대 판독 한계 (고정 A 4K·고정 RDR_j50_2000, 무학습)",
               device=dev, smoke=bool(args.limit), gate_round16_passed=g["passed"],
               lists=dict(datumo_denominator=lists["datumo_denominator"], dc238_denominator=lists["dc238_denominator"]),
               population=dict(human_coords=len(pop), datumo=sum(1 for p, _ in pop if p["corpus"] == "datumo"),
                               dc238=sum(1 for p, _ in pop if p["corpus"] == "dc238"), verified=len(rows),
                               verified_by_corpus=dict(Counter(r["corpus"] for r in rows)),
                               excluded=[dict(id=r["id"], corpus=r["corpus"], reasons=r["verify"]["reasons"]) for r in excluded],
                               no_human_coords=dict(no_coords),
                               band_frame=dict(Counter(r["verify"]["band_frame"] for r in rows if r["corpus"] == "datumo")),
                               band_frame_excluded=dict(Counter(r["verify"]["band_frame"] for r in excluded if r["corpus"] == "datumo")),
                               all_crop_ranges_inside_frame=all(r["verify"]["crop_ranges_inside_frame"] for r in rows),
                               parity_model_path_vs_round16=dict(n=len(rows), equal=len(rows) - len(par_bad)),
                               gt_repeat_stable=all(r["res"]["gt"]["repeat_stable"] for r in rows),
                               ruler_in_gt_box=dict(non_fail=sum(1 for r in rows if not r["ruler"]["fail"]), fail=sum(1 for r in rows if r["ruler"]["fail"])),
                               exif_orientation=dict(Counter(str(r["exif_orientation"]) for r in rows)),
                               unlabeled_31=dict(n=len(unlabeled), with_quad=sum(1 for p in unlabeled if (dc_all.get(p["id"]) or {}).get("quad")),
                                                 model_stage=dict(Counter(prev["dc238"][p["id"]]["stage"] for p in unlabeled if p["id"] in prev["dc238"])),
                                                 model_outcome=dict(Counter(prev["dc238"][p["id"]]["outcome"] for p in unlabeled if p["id"] in prev["dc238"])),
                                                 ids=[p["id"] for p in unlabeled])),
               variants={v: counts([r["res"][v] for r in rows]) for v in VARIANTS},
               variants_by_corpus={c: {v: counts([r["res"][v] for r in rows if r["corpus"] == c]) for v in VARIANTS} for c in ("datumo", "dc238")},
               limits=dict(all=dict(Counter(r["limit"] for r in rows)),
                           by_corpus={c: dict(Counter(r["limit"] for r in rows if r["corpus"] == c)) for c in ("datumo", "dc238")},
                           det_split=det_split, reader_limited_gt_kinds=reader_limited_kinds),
               new_at_gt=dict(n=len(new_at_gt), by_corpus=dict(Counter(r["corpus"] for r in new_at_gt)),
                              datumo_horizontal=sum(1 for r in new_at_gt if r["corpus"] == "datumo" and r["device_key"] in HORIZONTAL_KEYS),
                              datumo_not_horizontal=sum(1 for r in new_at_gt if r["corpus"] == "datumo" and r["device_key"] not in HORIZONTAL_KEYS),
                              repeat_stable=all(r["res"]["gt"]["repeat_stable"] for r in new_at_gt),
                              by_model_stage=dict(Counter(r["model_stage"] for r in new_at_gt)),
                              ids=[r["id"] for r in new_at_gt]),
               lost_at_gt=dict(n=len(lost_at_gt), ids=[r["id"] for r in lost_at_gt]),
               transitions_model_to_gt=dict(Counter(f"{r['res']['model']['kind']}->{r['res']['gt']['kind']}" for r in rows)),
               strata=tables)

    # ── 3) QA 익명 큐 — 실제 모델 입력(리더에 들어가는 144×96 크롭) ──
    num = lambda r, k: (r["ruler"][k] if r["ruler"][k] is not None else float("nan"))
    picks = []

    def pick(tag, rs, n):
        picks.extend((tag, r) for r in rs[:n])
    pick("extreme:largest_digit_h", sorted(rows, key=lambda r: -num(r, "digit_h")), 8)
    pick("extreme:smallest_digit_h", sorted((r for r in rows if r["ruler"]["digit_h"]), key=lambda r: num(r, "digit_h")), 8)
    pick("extreme:lowest_contrast", sorted((r for r in rows if r["ruler"]["contrast"] is not None), key=lambda r: abs(num(r, "contrast"))), 8)
    pick("extreme:largest_tilt", sorted((r for r in rows if r["angle"] is not None), key=lambda r: -abs(r["angle"])), 8)
    pick("margin_or_reflection:flags", [r for r in rows if {"extra_ink", "ink_high", "region_fallback"} & set(r["ruler"]["flags"])], 16)
    pick("new_at_gt", new_at_gt, 24)
    pick("reader_limited:wrong_conf_at_gt", [r for r in rl if r["res"]["gt"]["kind"] == "wrong_conf"], 16)
    q = out / "queue"
    q.mkdir()
    seen, items = set(), []
    for tag, r in picks:
        if r["key"] in seen:
            continue
        seen.add(r["key"])
        arr, _meta = sw.load_display(by_path[r["id"]])
        H, W = arr.shape[:2]
        frame = panel(arr)
        sc = frame.shape[1] / W
        dc_quad = aabb_to_quad(r["verify"]["band_box"])                 # 표시용 — 사람 쿼드의 축정렬 상자
        cv2.polylines(frame, [(np.asarray(dc_quad, np.float64) * sc).astype(np.int32)], True, (0, 200, 0), 2)
        mbx = [int(round(v * sc)) for v in r["model_box"]]
        cv2.rectangle(frame, (mbx[0], mbx[1]), (mbx[2], mbx[3]), (0, 0, 255), 2)
        crops = []
        for v in ("gt", "model"):
            rng = r["res"][v]["crop_range"]
            if rng is None:
                crops.append(np.full((IN_SIZE, 624, 3), 40, np.uint8))
                continue
            cr = cv2.resize(arr[rng[1]:rng[3], rng[0]:rng[2]], (144, 96))      # 리더 입력 경로(crop_loader_path)와 같은 크기·보간
            if sw.tensor_sha(cr.astype(np.float32) / 255.0 - 0.5) != r["res"][v]["crop_sha"]:
                raise RuntimeError(f"queue crop differs from the reader input {r['id']} {v}")
            crops.append(panel(cr))
        tiles = [frame] + crops
        wmax = max(t.shape[1] for t in tiles)
        tiles = [np.pad(t, ((0, 0), ((wmax - t.shape[1]) // 2, wmax - t.shape[1] - (wmax - t.shape[1]) // 2), (0, 0)), constant_values=40) for t in tiles]
        hmax = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, (((hmax - t.shape[0]) // 2, hmax - t.shape[0] - (hmax - t.shape[0]) // 2), (0, 0), (0, 0)), constant_values=40) for t in tiles]
        sep = np.full((hmax, 4, 3), 90, np.uint8)
        items.append(dict(tag=tag, img=np.hstack([tiles[0], sep, tiles[1], sep, tiles[2]]), row=r))
    order = list(range(len(items)))
    random.Random(QUEUE_SEED).shuffle(order)
    public, sealed = [], []
    for n, j in enumerate(order, 1):
        anon = f"o{n:03d}"
        png = q / f"{anon}.png"
        if not cv2.imwrite(str(png), items[j]["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        rr = items[j]["row"]
        sealed.append(dict(anon=anon, tag=items[j]["tag"], id=rr["id"], corpus=rr["corpus"], gt=rr["gt"], device_key=rr["device_key"],
                           limit=rr["limit"], model=dict(text=rr["res"]["model"]["text"], confidence=rr["res"]["model"]["confidence"],
                                                         stage=rr["model_stage"], score=rr["model_score"], fraction=rr["model_fraction"],
                                                         band_diag=rr["band_diag"]),
                           gt_input=dict(text=rr["res"]["gt"]["text"], confidence=rr["res"]["gt"]["confidence"], kind=rr["res"]["gt"]["kind"]),
                           ruler=rr["ruler"], pose=rr["pose"], angle=rr["angle"]))
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    res["queue"] = dict(public_rows=len(public), by_tag=dict(Counter(it["tag"] for it in items)),
                        public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"),
                        note="한 판 = [표시 프레임(초록=사람 쿼드의 축정렬 상자, 빨강=모델 top1 상자) | 사람 밴드 상자 크롭 | 모델 top1 크롭]. "
                             "크롭 칸은 리더에 들어가는 144×96 입력 픽셀 그대로(4배 확대)이고 판을 만들 때 텐서 SHA 가 기록과 같은지 확인한다. "
                             "판에는 값을 적지 않는다 — 봉인 매니페스트에 있다.")
    res["rectification_variant"] = dict(included=False, reason="RDR_j50_2000 은 (B,1,96,144) 평면 크롭 텐서만 받는다(CandidateBReader.forward(x)). "
                                       "기존 보정 후보(rotation_correction_candidate.py)는 A 후보용 인평면 회전이라 B 리더 입력 경로에 관점 보정이 없다.")
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev,
                              gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else None))
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), score_w_real_sha256=sha_file(HERE / "score_w_real.py"),
                                diagnose_w_3seed_sha256=sha_file(HERE / "diagnose_w_3seed.py"), candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                                band_boxes_sha256=sha_file(sw.BAND), dc238_labels_sha256=sha_file(sw.DC_LABELS),
                                appearance_rows_sha256=sha_file(args.appr), geometry_rows_sha256=sha_file(args.geom), reconcile_sha256=sha_file(args.reconcile),
                                prev_rows={f"{c}_{DECIDED}": sha_file(args.prev / f"rows_{c}_{DECIDED}.jsonl") for c in ("datumo", "dc238")},
                                a_ckpt_sha256=sha_file(ctx["sels"][DECIDED]), reader_sha256=sha_file(ctx["reader_ck"]),
                                rows_oracle_sha256=sha_file(out / "rows_oracle.jsonl"))
    res["not_claimed"] = ["배포 성적·확신 지표(오라클 진단이다)", "실촬 99% 판정", "고정 후보 채택"]
    (out / "oracle_split.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), verified=len(rows), excluded=len(excluded),
                          variants=res["variants"], limits=res["limits"]["all"], det_split=det_split,
                          new_at_gt=dict(n=len(new_at_gt), by_corpus=res["new_at_gt"]["by_corpus"]),
                          lost_at_gt=len(lost_at_gt), queue=res["queue"]["by_tag"], sha256=sha_file(out / "oracle_split.json")), ensure_ascii=False), flush=True)


def pid_of(p):
    return p["id"]


def aabb_to_quad(b):
    return [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]


if __name__ == "__main__":
    main()
