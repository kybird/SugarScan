"""37차 — 고정 검출기(25차 B) 상위 후보 진단 (2026-11-25, 무학습·앱 변경 없음).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 16:30 지시(원문):
"37차 제안(36차 결과 인수 뒤 실행, 학습·앱 변경 없음). 11차 diagnose_selector_geometry.py의 top1/3/5, 동점 행우선·체비쇼프
거리 1 초과·셀별 크기 로더를 그대로 사용하되 25차 실촬 B 선택자에 적용. W_4K나 합성 val 277 결과를 실촬 결과로 대신하지
않는다. 단일 입력의 top1 crop을 25차 B×r5k의 고정 SHA 및 게이트와 대조. 사람 정답 상자가 있는 기존 오라클 553장만 위치
정답으로 쓰고 프레임/검수 플래그를 지킨다. 후보마다 source 원본 상자·픽셀 range·점수·면적·현재 게이트 통과 여부 저장.
top1/3/5에서 (i) 사람 밴드 상자 포함/교집합과 (ii) 같은 r5k의 raw 정답이 둘 다 성립하는 상한을 표로 나눠, 현재 top1
탈락을 후보 없음/크기 부족/순위 우선순위·검출 게이트/판독 실패로 분해. 밴드 상자 포함은 획 완전성의 근사임을 명시하고
사람이 볼 불일치 케이스만 공개/봉인 24장 이내 큐. DC238 혼합 31에서 여러 후보를 읽으면 배경/보조 숫자가 확정될 위험도
separately 고정 현재 게이트 기준으로 수를 센다. 정답 오라클로 후보를 고른 상한을 실제 정확도로 부르지 말고, 테스트 점수
튜닝·확신도만의 선택·게이트 완화는 하지 않는다. 실제 개선 후보 선택·학습은 37 결과 리뷰 이후."

하는 일(전부 측정, 학습·선택·게이트 변경 없음):
- 실촬 2,745장(Datumo 2,507·DC238 238)을 **단일 입력**으로 25차 B 선택자(SEL_rank_B_4000.pt)에 넣고 11차 후보 규칙으로
  최대 5개 후보를 낸 다음, 같은 r5k 리더(RDR_j50_5000.pt)로 후보마다 읽는다.
- top1 은 실제 경로(car.predict_box → letterbox_to_original → crop_loader_path) 그대로이고, 그 크롭 SHA·점수·면적·게이트를
  25차 B×r5k 고정 행(combo_2x2_20261125/rows_*_B_r5k.jsonl)과 대조한다.
- 위치 정답은 21차 오라클 553장의 사람 밴드 상자만 쓴다. "포함" = 후보 상자가 사람 밴드 상자를 담는다(엄격), "교집합" = IoU.
  밴드 상자 포함은 획 완전성의 근사일 뿐이다.

사용(assets_dev/train, melotts python -B -u): diag_topk_37.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123
    --rb _diag/reader_budget_20261125 --rank _diag/rank_ab_20261125 --combo _diag/combo_2x2_20261125
    --oracle _diag/oracle_split_20261124 --out <새 폴더> [--limit N]
"""
import argparse
import hashlib
import json
import random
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
import candidate_paths_smoke as cps
from candidate_paths_smoke import GATE_AREA, GATE_SCORE, IN_SIZE, READ_CONF, CandidateBReader, crop_loader_path, crop_pixel_range, frame_tensor, set_deterministic

HERE = Path(__file__).resolve().parent
TOPK = (1, 3, 5)
QUEUE_SEED = 20261125


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha(t):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()


def lines(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def candidates(obj, sz, g_lb):
    """11차 후보 규칙(dsg.scene_boxes) 그대로 — 열지도 내림차순·동점은 행 우선·이미 고른 셀과 체비쇼프 거리 1 이하는 건너뜀·
    최대 5개·셀별 예측 폭·높이. 상자 산술은 car.predict_box 와 같은 torch float32 로 계산한다(top1 이 실제 경로와 같게)."""
    _boxes, ref = dsg.scene_boxes(obj, sz, g_lb)
    heat = torch.sigmoid(obj[0, 0])
    size = torch.sigmoid(sz[0]) * IN_SIZE
    G = heat.shape[0]
    out = []
    for c in ref["candidates"]:
        xi, yi = c["cell"]
        wh = size[:, yi, xi]
        cx, cy = (xi + .5) / G * IN_SIZE, (yi + .5) / G * IN_SIZE
        lbx = [cx - wh[0] / 2, cy - wh[1] / 2, cx + wh[0] / 2, cy + wh[1] / 2]
        out.append(dict(rank=int(c["rank"]), cell=[int(xi), int(yi)], score=float(heat[yi, xi]), lbx=[float(v) for v in lbx],
                        fraction=float((lbx[2] - lbx[0]) * (lbx[3] - lbx[1]) / (IN_SIZE * IN_SIZE))))
    return out, dict(gt_cell_rank=int(ref["gt_cell_rank"]), best_rank_within_1cell=int(ref["best_rank_within_1cell"]), grid=G)


def contains(box, inner):
    """box 가 inner 을 담는다(엄격). 밴드 상자 포함은 획 완전성의 근사다."""
    return bool(box[0] <= inner[0] and box[1] <= inner[1] and box[2] >= inner[2] and box[3] >= inner[3])


def collect(args, ctx, sel, rdr, dev):
    """실촬 전량 — 장면마다 단일 입력으로 후보를 내고 후보마다 r5k 로 읽는다. top1 은 25차 B×r5k 고정 행과 대조한다."""
    photos, counts, mism, missing = sw.build_lists(ctx["fz"], None)
    assert not mism and not missing and len(photos) == 2745, (len(photos), bool(mism), bool(missing))
    assert not sw.verify_images(photos), "사진 SHA 가 기록과 다른 것이 있다"
    orow = {r["id"]: r for r in lines(args.oracle / "rows_oracle.jsonl") if r["limit"]}
    assert len(orow) == 553, len(orow)
    fixed = {c: {r["id"]: r for r in lines(args.combo / f"rows_{c}_B_r5k.jsonl")} for c in ("datumo", "dc238")}
    assert len(fixed["datumo"]) == 2507 and len(fixed["dc238"]) == 238
    faint = {r["id"].split("/", 1)[1].rsplit(".", 1)[0] for r in lines(sw.DC_LABELS) if r.get("faint")}
    if args.limit:
        photos = [p for p in photos if p["corpus"] == "datumo"][:args.limit] + [p for p in photos if p["corpus"] == "dc238"][:args.limit]
    rows, par, t0, paths = [], Counter(), time.perf_counter(), {}
    with torch.no_grad():
        for k, p in enumerate(photos, 1):
            arr, _meta = sw.load_display(p["path"])
            paths[p["id"]] = p["path"]
            x, r, dx, dy = frame_tensor(arr)
            W, H = arr.shape[1], arr.shape[0]
            obj, sz = sel(x.unsqueeze(0).to(dev))
            o = orow.get(p["id"])
            hb = [float(v) for v in o["verify"]["band_box"]] if o else None
            g_lb = [hb[0] * r + dx, hb[1] * r + dy, hb[2] * r + dx, hb[3] * r + dy] if hb else [0, 0, IN_SIZE, IN_SIZE]
            cands, ref = candidates(obj, sz, g_lb)
            pb = car.predict_box(obj, sz)
            pbo = car.letterbox_to_original(pb["lbx"], r, dx, dy)
            pc = crop_loader_path(arr, pbo)
            pcs = tensor_sha(pc) if pc is not None else None
            fx = fixed[p["corpus"]][p["id"]]
            par.update(top1_crop_sha=int(pcs == fx["reader_input_sha256"]), top1_score=int(round(pb["score"], 5) == fx["detector_score"]),
                       top1_fraction=int(round(pb["fraction"], 6) == fx["detector_fraction"]),
                       top1_gate=int((pb["score"] >= GATE_SCORE) == fx["score_pass"] and (pb["fraction"] >= GATE_AREA) == fx["area_pass"]),
                       top1_text=int((dsg.read_one(rdr, pc)[0] if pc is not None else "") == fx["reader_text"]))
            cs_ = []
            for c in cands:
                orig = car.letterbox_to_original(c["lbx"], r, dx, dy)
                rng4 = crop_pixel_range(arr.shape, orig)
                crop = crop_loader_path(arr, orig)
                text, conf = dsg.read_one(rdr, crop) if crop is not None else ("", 0.0)
                d = dict(rank=c["rank"], cell=c["cell"], score=round(c["score"], 6), fraction=round(c["fraction"], 6),
                         lbx=[round(v, 3) for v in c["lbx"]], orig_box=[round(v, 2) for v in orig],
                         inside_frame=bool(orig[0] >= 0 and orig[1] >= 0 and orig[2] <= W and orig[3] <= H),
                         crop_range=list(rng4) if rng4 else None, crop_ok=crop is not None,
                         crop_sha256=tensor_sha(crop) if crop is not None else None, text=text, confidence=round(conf, 5),
                         raw_exact=bool(text) and text == str(p["gt"]), highconf=bool(text) and conf >= READ_CONF,
                         gate_pass=bool(c["score"] >= GATE_SCORE and c["fraction"] >= GATE_AREA))
                if hb:
                    d.update(iou_human=round(float(vpc.box_iou(orig, hb)), 4), contains_human=contains(orig, hb))
                cs_.append(d)
            assert cs_ and cs_[0]["crop_sha256"] == pcs, ("top1 후보와 실제 경로 크롭이 다르다", p["id"])
            rows.append(dict(
                id=p["id"], corpus=p["corpus"], gt=p["gt"], positive=bool(fx["positive"]), faint=p["id"] in faint,
                letterbox=dict(r=r, dx=dx, dy=dy), disp=[W, H], human_band_box=hb,
                flags=None if not o else dict(crop_ranges_inside_frame=o["verify"].get("crop_ranges_inside_frame"),
                                              quad_in_canvas=o["verify"].get("quad_in_canvas"),
                                              gt_crop_inside_frame=o["res"]["gt"].get("crop_inside_frame"),
                                              gt_in_range=o["res"]["gt"].get("in_range"), pose=o.get("pose"), angle=o.get("angle"),
                                              small_21=o.get("small_21"), small_26=o.get("small_26")),
                top1_actual=dict(orig_box=[round(v, 2) for v in pbo], score=round(pb["score"], 5), fraction=round(pb["fraction"], 6),
                                 gate_pass=bool(pb["score"] >= GATE_SCORE and pb["fraction"] >= GATE_AREA), crop_ok=pc is not None,
                                 crop_sha256=pcs, text=fx["reader_text"], stage=fx["stage"], outcome=fx["outcome"]),
                ref=ref if hb else None, cands=cs_))
            if k % 500 == 0:
                print(f"  {k}/{len(photos)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    return rows, dict(parity=dict(par), n=len(rows), seconds=round(time.perf_counter() - t0, 1)), paths


def upper(rs, k, need_gate=False):
    """상한 — 오라클이 후보를 골랐다는 전제다. 실제 정확도가 아니다.
    위치 = 사람 밴드 상자 포함(엄격) 또는 IoU≥0.5, 판독 = 같은 r5k 의 raw 정답(확신 무관)."""
    ok = lambda c: c["crop_ok"] and (c["gate_pass"] if need_gate else True)
    any_ = lambda r, f: any(ok(c) and f(c) for c in r["cands"][:k])
    return dict(n=len(rs), pos=sum(any_(r, lambda c: c["contains_human"]) for r in rs),
                read=sum(any_(r, lambda c: c["raw_exact"]) for r in rs),
                both=sum(any_(r, lambda c: c["contains_human"] and c["raw_exact"]) for r in rs),
                iou50_both=sum(any_(r, lambda c: c["iou_human"] >= .5 and c["raw_exact"]) for r in rs))


def loss_category(r):
    """현재 top1 의 결과 분류 — top1 위치(밴드 포함) → 판독 → 게이트, top1 이 위치를 못 잡으면 5위 안 후보 → 밴드 중심 셀 순위."""
    t1 = r["cands"][0]
    low = [c for c in r["cands"][1:5] if c["crop_ok"]]
    if t1["crop_ok"] and t1["contains_human"]:
        if not t1["raw_exact"]:
            return "D 판독 실패: top1 은 밴드를 담는데 판독이 오답·빈 출력"
        return "A top1 성공: 위치·판독·게이트" if t1["gate_pass"] else "C 검출 게이트: top1 위치·판독은 됨, 게이트 미통과"
    hit = [c for c in low if c["contains_human"] and c["raw_exact"]]
    if hit:
        return "B 순위: 5위 안에 위치·판독 되는 후보가 있음" if any(c["gate_pass"] for c in hit) else "B 순위+게이트: 후보는 있으나 게이트 미통과"
    if any(c["contains_human"] for c in low):
        return "B 순위+판독: 5위 안에 위치는 되는 후보가 있으나 판독 실패"
    if r["ref"]["gt_cell_rank"] <= 5:
        return "E 크기 부족: 밴드 중심 셀은 5위 안인데 후보 상자가 밴드를 담지 못함"
    return "F 후보 없음: 밴드 중심 셀이 5위 밖"


def analyse(rows, meta):
    orc = [r for r in rows if r["human_band_box"]]
    dts, dcs = [r for r in orc if r["corpus"] == "datumo"], [r for r in orc if r["corpus"] == "dc238"]
    pos = [r for r in rows if r["positive"]]
    mixed = [r for r in rows if r["corpus"] == "dc238" and not r["positive"]]
    cats = {r["id"]: loss_category(r) for r in orc}
    by_cat = {}
    for name in sorted(set(cats.values())):
        rs = [r for r in orc if cats[r["id"]] == name]
        by_cat[name] = dict(n=len(rs), datumo=sum(r["corpus"] == "datumo" for r in rs), dc238=sum(r["corpus"] == "dc238" for r in rs),
                            dc238_faint=sum(r["faint"] for r in rs), ids=[r["id"] for r in rs])
    by_slot = {}
    for j in range(5):
        cs_ = [c for r in rows for c in r["cands"][j:j + 1]]
        co = [c for r in orc for c in r["cands"][j:j + 1]]
        by_slot[str(j + 1)] = dict(n=len(cs_), crop_ok=sum(c["crop_ok"] for c in cs_), inside_frame=sum(c["inside_frame"] for c in cs_),
                                   gate_pass=sum(c["gate_pass"] for c in cs_), nonblank=sum(bool(c["text"]) for c in cs_),
                                   raw_exact=sum(c["raw_exact"] for c in cs_),
                                   oracle_contains_band=sum(c["contains_human"] for c in co),
                                   oracle_contains_and_exact=sum(c["contains_human"] and c["raw_exact"] for c in co))
    read_any = lambda rs, k, gate: sum(any(c["crop_ok"] and (not gate or c["gate_pass"]) and c["raw_exact"] for c in r["cands"][:k]) for r in rs)
    risk = {}
    for k in TOPK:
        cc = [c for r in mixed for c in r["cands"][:k]]
        risk[str(k)] = dict(
            photos_with_gated_candidate=sum(any(c["crop_ok"] and c["gate_pass"] for c in r["cands"][:k]) for r in mixed),
            gated_candidates=sum(c["crop_ok"] and c["gate_pass"] for c in cc),
            gated_nonblank=sum(c["crop_ok"] and c["gate_pass"] and bool(c["text"]) for c in cc),
            gated_highconf_nonblank=sum(c["crop_ok"] and c["gate_pass"] and c["highconf"] for c in cc),
            photos_with_gated_highconf=sum(any(c["crop_ok"] and c["gate_pass"] and c["highconf"] for c in r["cands"][:k]) for r in mixed))
    fl = [r["flags"] for r in orc]
    outcome = lambda rs: dict(Counter(r["top1_actual"]["outcome"] for r in rs))
    return dict(
        scope="37차 — 고정 검출기(25차 B) 상위 후보 진단(무학습)", n_photos=meta["n"], n_oracle=len(orc), parity=meta["parity"],
        note="상한(upper)은 오라클이 후보를 고른 값으로 실제 정확도가 아니다. 밴드 상자 포함은 획 완전성의 근사다.",
        oracle=dict(n=len(orc), datumo=len(dts), dc238=len(dcs), dc238_faint=sum(r["faint"] for r in dcs),
                    frame_flags=dict(crop_ranges_inside_frame_false=sum(f["crop_ranges_inside_frame"] is False for f in fl),
                                     quad_in_canvas_false=sum(f["quad_in_canvas"] is False for f in fl),
                                     gt_crop_inside_frame_false=sum(f["gt_crop_inside_frame"] is False for f in fl),
                                     pose=dict(Counter(str(f["pose"]) for f in fl)), angle=dict(Counter(str(f["angle"]) for f in fl))),
                    top1_outcomes=dict(all=outcome(orc), datumo=outcome(dts), dc238=outcome(dcs), dc238_faint=outcome([r for r in dcs if r["faint"]])),
                    upper=dict(all={str(k): upper(orc, k) for k in TOPK}, all_gated={str(k): upper(orc, k, True) for k in TOPK},
                               datumo={str(k): upper(dts, k) for k in TOPK}, dc238={str(k): upper(dcs, k) for k in TOPK},
                               dc238_faint={str(k): upper([r for r in dcs if r["faint"]], k) for k in TOPK}),
                    top1_loss=by_cat),
        candidates_by_slot=by_slot,
        positives_reading_only=dict(
            note="위치 정답 없는 양성까지 포함한 판독 전용 상한(사람 상자가 없어 위치는 검증되지 않음)",
            datumo=dict(n=sum(r["corpus"] == "datumo" for r in pos), top1_outcome=outcome([r for r in pos if r["corpus"] == "datumo"]),
                        read_any={str(k): read_any([r for r in pos if r["corpus"] == "datumo"], k, False) for k in TOPK},
                        read_gated={str(k): read_any([r for r in pos if r["corpus"] == "datumo"], k, True) for k in TOPK}),
            dc238=dict(n=sum(r["corpus"] == "dc238" for r in pos), top1_outcome=outcome([r for r in pos if r["corpus"] == "dc238"]),
                       read_any={str(k): read_any([r for r in pos if r["corpus"] == "dc238"], k, False) for k in TOPK},
                       read_gated={str(k): read_any([r for r in pos if r["corpus"] == "dc238"], k, True) for k in TOPK})),
        dc238_mixed=dict(n=len(mixed), top1_outcome=outcome(mixed),
                         note="혼합 31장에서 여러 후보를 읽으면 배경·보조 숫자가 확정될 위험 — 고정 현재 게이트 기준으로 센다",
                         by_k=risk))


def draw_panel(r, path):
    """[사진(상자: 사람 밴드 시안·top1 빨강·5위 안 성공 후보 초록·나머지 회색) + 후보 크롭 2배 가로줄]. 글자는 ASCII만."""
    import cv2
    arr, _meta = sw.load_display(path)
    H, W = arr.shape[:2]
    img = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    best = [c for c in r["cands"][1:5] if c["crop_ok"] and c["contains_human"] and c["raw_exact"]]
    for c in r["cands"][1:5]:
        if c not in best:
            b = c["orig_box"]
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (150, 150, 150), max(2, H // 300))
    for c in best:
        b = c["orig_box"]
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), max(3, H // 200))
    b = r["cands"][0]["orig_box"]
    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), max(3, H // 200))
    hb = r["human_band_box"]
    cv2.rectangle(img, (int(hb[0]), int(hb[1])), (int(hb[2]), int(hb[3])), (230, 230, 0), max(2, H // 300))
    tw = 288 * len(r["cands"]) + 8 * (len(r["cands"]) - 1)
    pw = 600                                                   # 사진은 폭 600, 오른쪽에는 사람 밴드 확대(여백 30%)
    ph = max(1, int(round(H * pw / W)))
    if ph > 800:
        ph, pw = 800, max(1, int(round(W * 800 / H)))
    zw = tw - pw - 8
    img_small = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
    bw, bh = hb[2] - hb[0], hb[3] - hb[1]
    x0, y0 = int(max(0, hb[0] - .3 * bw)), int(max(0, hb[1] - .3 * bh))
    x1, y1 = max(x0 + 2, int(min(W, hb[2] + .3 * bw))), max(y0 + 2, int(min(H, hb[3] + .3 * bh)))
    s = min(zw / (x1 - x0), 780 / (y1 - y0))
    zoom = cv2.resize(img[y0:y1, x0:x1], (max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))), interpolation=cv2.INTER_CUBIC)
    top = np.full((800, tw, 3), 40, np.uint8)
    top[:ph, :pw] = img_small
    top[:zoom.shape[0], pw + 8:pw + 8 + zoom.shape[1]] = zoom
    cv2.putText(top, f"band zoom x{s:.1f}", (pw + 10, min(796, zoom.shape[0] + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    strip = np.full((216, tw, 3), 40, np.uint8)
    for j, c in enumerate(r["cands"]):
        x0 = j * 296
        rng4 = c["crop_range"]
        if c["crop_ok"] and rng4:
            crop = arr[rng4[1]:rng4[3], rng4[0]:rng4[2]]
            strip[24:, x0:x0 + 288] = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), (288, 192), interpolation=cv2.INTER_NEAREST)
        tag = f"c{j+1} s{c['score']:.2f} a{c['fraction']:.3f} {'G' if c['gate_pass'] else '-'}{'B' if c['contains_human'] else '-'} {(c['text'] or 'empty'):>7} {c['confidence']:.2f}"
        cv2.putText(strip, tag, (x0 + 2, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([top, strip])


def make_queue(out, rows, paths):
    """사람이 볼 불일치 케이스만 24장 이내 — D top1 판독 실패 5·X top1 은 읽었는데 밴드를 안 담음 5·B 순위 5·E 크기 부족 4·F 후보 없음 3."""
    import cv2
    orc = [r for r in rows if r["human_band_box"]]
    groups = {k: [] for k in "DXBEF"}
    for r in orc:
        t1 = r["cands"][0]
        code = "X" if (t1["crop_ok"] and t1["raw_exact"] and not t1["contains_human"]) else loss_category(r)[0]
        if code in groups:
            groups[code].append(r["id"])
    quota = dict(D=5, X=5, B=5, E=4, F=3)
    rng = random.Random(QUEUE_SEED)
    picked = []
    for k in "DXBEF":
        ids = sorted(groups[k])
        rng.shuffle(ids)
        picked += ids[:quota[k]]
    by = {r["id"]: r for r in orc}
    picked = sorted(picked, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    qdir = out / "queue"
    qdir.mkdir()
    pub, sealed = [], []
    for n, i in enumerate(picked, 1):
        r = by[i]
        anon = f"t{n:03d}"
        png = qdir / f"{anon}.png"
        if not cv2.imwrite(str(png), draw_panel(r, paths[i])):
            raise RuntimeError(f"imwrite failed: {png}")
        t1 = r["cands"][0]
        code = "X" if (t1["crop_ok"] and t1["raw_exact"] and not t1["contains_human"]) else loss_category(r)[0]
        pub.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, group=code, id=r["id"], corpus=r["corpus"], gt=r["gt"], faint=r["faint"], category=loss_category(r),
                           human_band_box=r["human_band_box"], gt_cell_rank=r["ref"]["gt_cell_rank"],
                           cands=[{k: c[k] for k in ("rank", "cell", "score", "fraction", "orig_box", "crop_range", "text", "confidence", "gate_pass", "contains_human", "iou_human", "raw_exact")} for c in r["cands"]]))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=pub), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(picked), by_group=dict(Counter(s["group"] for s in sealed)), pool={k: len(v) for k, v in groups.items()},
                public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                note="사진 상자: 시안=사람 밴드, 빨강=top1, 초록=5위 안에 밴드를 담고 r5k 가 맞게 읽은 후보, 회색=나머지 후보. "
                     "아래 크롭줄: c순서 s점수 a면적 G게이트 B밴드포함 판독 확신.")


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("three", "run", "rb", "rank", "combo", "oracle"):
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사 — 코퍼스마다 앞 N장만")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for a in ("three", "run", "rb", "rank", "combo", "oracle"):
        setattr(args, a, getattr(args, a).resolve())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dsg.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    g, ctx = sw.gate(args)
    assert g["passed"], "16차 단언 관문 미통과"
    combo = json.loads((args.combo / "combo_2x2.json").read_text(encoding="utf-8"))
    sel_path, rdr_path = args.rank / "ckpt" / "SEL_rank_B_4000.pt", args.rb / "ckpt" / "RDR_j50_5000.pt"
    gate = dict(selector_B_sha_ok=sha_file(sel_path) == combo["model"]["sels"]["B"], r5k_sha_ok=sha_file(rdr_path) == combo["model"]["readers"]["r5k"],
                oracle_rows_sha_ok=(sha_file(args.oracle / "rows_oracle.jsonl")
                                    == json.loads((args.oracle / "oracle_split.json").read_text(encoding="utf-8-sig"))["hash_bindings"]["rows_oracle_sha256"]),
                thresholds_equal=(cps.GATE_SCORE == sw.ers.CONF_GATE and cps.GATE_AREA == sw.ers.MIN_FRAC and cps.READ_CONF == sw.ers.READ_CONF))
    gate["passed"] = all(gate.values())
    write_json(out / "gate.json", dict(round16=g, assets=gate, selector_B_sha256=sha_file(sel_path), r5k_sha256=sha_file(rdr_path)))
    print(f"gate {json.dumps(gate)}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 (gate.json 참조)")
    sel = d3.load_sel(sel_path)
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(rdr_path, map_location=dev)["state"])
    rows, meta, paths = collect(args, ctx, sel, rdr, dev)
    assert all(v == meta["n"] for v in meta["parity"].values()), ("top1 이 25차 B×r5k 고정 행과 다르다", meta["parity"])
    for c in ("datumo", "dc238"):
        with open(out / f"rows_{c}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                if r["corpus"] == c:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
    res = analyse(rows, meta)
    res["queue"] = make_queue(out, rows, paths)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), diagnose_selector_geometry_sha256=sha_file(HERE / "diagnose_selector_geometry.py"),
                                selector_B_sha256=sha_file(sel_path), r5k_sha256=sha_file(rdr_path), score_w_real_sha256=sha_file(HERE / "score_w_real.py"),
                                rows_datumo_sha256=sha_file(out / "rows_datumo.jsonl"), rows_dc238_sha256=sha_file(out / "rows_dc238.jsonl"))
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "topk37.json", res)
    o = res["oracle"]
    print(json.dumps(dict(seconds=res["seconds"], n=res["n_photos"], parity=res["parity"],
                          upper_all=o["upper"]["all"], upper_all_gated=o["upper"]["all_gated"],
                          top1_loss={k: v["n"] for k, v in o["top1_loss"].items()}, mixed=res["dc238_mixed"]["by_k"],
                          queue=res["queue"]["by_group"], sha256=sha_file(out / "topk37.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

