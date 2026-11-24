"""실촬 반복 실패 원인 정량화 — 사람 밴드 기하·W 예측 상자 관계·합성 풀 대조·오버레이 큐 (2026-11-24, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다" 17차. Codex 2026-11-24 11:33 판정:
"W 고정 상태로 Datumo와 DC238 개발 실촬에서 컷 사례가 반복되는 원인을 정량화하고 합성기 현행
구현과 대조한다. 기존 사람 quad 와 촬영/기기 키·측정 자부터 사용하고 값 라벨/사람 박스 변형 금지.
기존 캔버스 규약(EXIF 표시)과 실제 프레임/letterbox 축으로만 비교. 밴드 중심 x/y, 번호줄 표시
크기 대 전체 및 LCD, 기기 몸체·날짜/시간·CODE·로고·버튼의 관계와 오선택을 분리. 보조 줄 존재나
위치는 stand-in detector 점수로 라벨링 금지. 사람이 필요한 보조 영역은 중복을 걷고 4~6기종에서
3~5장씩 원본+예측 상자/사람 밴드 상자 오버레이를 익명 큐로 제공해 Codex 가 확인. … 346장 4K
위치 미겹침은 258장, 맞는 정의는 사람 밴드 상자와 IoU=0이다. 이 수치를 날짜·시간 선택 비율로
부르지 않는다."

하는 일:
A. 사람 밴드 상자가 있는 실촬(Datumo 346·DC238 양성 207)의 숫자줄 기하를 letterbox 416 축으로
   재 합성 풀(_diag/scale_pool_20261123, 1,865행)과 나란히 둔다 — 폭·높이·면적비·중심 x/y·종횡비.
B. W(16차 채점, 고정) 예측 상자가 사람 밴드 상자와 맺는 관계 — IoU, IoU=0, 예측 상자가 밴드
   어느 쪽에 얼마나 떨어져 있는지(밴드 높이 단위), 예측 상자 크기/밴드 크기. **위치 이름은
   붙이지 않는다** — 예측 상자가 놓인 글이 날짜·시간 줄인지 버튼인지는 라벨이 없어 모른다.
C. 촬영·기기 키별 교차표 — 코퍼스·밴드 폭층·기기(Datumo)·회전 태그(Datumo 없음·DC238)·EXIF 방향.
D. 사람이 붙일 보조 범주를 명시하고, 6기종×최대 4장 오버레이(원본 + 예측 상자 + 사람 밴드 상자) 익명 큐와
   주석 양식(annotation_template.jsonl)을 만든다. DC238 은 숫자줄이 작은 층 2장·회전 태그 2장을 보조 큐로 따로 둔다.
   큐는 층화 표본이다 — 모집단 비율 추정에 쓰지 않는다.

사용(assets_dev/train, melotts):
  python -B -u analyze_real_cut_causes.py --run _diag/w_real_score_20261124 --out _diag/real_cut_causes_20261124
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageOps

from eval_real_judge import IMG as DC_IMG

HERE = Path(__file__).resolve().parent
FREEZE = HERE / "_diag" / "real_photo_groups_freeze_20261122_v2" / "groups_freeze.json"
BAND = HERE / "band_boxes.jsonl"
DC_LABELS = HERE / "dc238_labels.jsonl"
STRATA = HERE / "_diag" / "real_orientation_strata_20261122.json"
POOL = HERE / "_diag" / "scale_pool_20261123" / "pool.json"
IN_SIZE, PAD = 416, 2.0
BUDGETS = (2000, 3000, 4000)
WIDTH_BINS = (0, 60, 90, 120, 10 ** 6)          # letterbox px
AUX_CATEGORIES = [                              # 사람(Codex)이 예측 상자 위치에 붙일 보조 범주
    "G  혈당값 숫자줄 (사람 밴드 상자와 같은 글 줄)",
    "DT 날짜·시간 줄 (숫자·콜론·대시·AM/PM 이 섞인 글 줄)",
    "U  단위 표기 (mg/dL·mmol/L)",
    "M  식사/메모 표시 (비숫자 기호·한글·아이콘)",
    "B  기기 몸체 버튼 (문자·화살표·전원)",
    "L  로고·브랜드·한글 글자",
    "C  CODE·에러·설정 표시",
    "O  그 외 숫자 표시 (온도·혈압·평균 등)",
    "N  빈 배경·LCD 외 벽면",
]
QUEUE_DEVICES, QUEUE_PER_DEVICE, QUEUE_SEED = 6, 4, 20261205


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path, bom=False):
    raw = Path(path).read_bytes()
    return [json.loads(l) for l in (raw.decode("utf-8-sig") if bom else raw.decode("utf-8")).splitlines() if l.strip()]


def aabb(quad):
    q = np.asarray(quad, np.float64)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def to_letterbox(box, W, H):
    """train_band.letterbox 의 정방향 매핑 lb = orig·s + pad (s = 리사이즈 후 크기/원본 크기)."""
    r = min(IN_SIZE / H, IN_SIZE / W)
    nh, nw = int(round(H * r)), int(round(W * r))
    dy, dx = (IN_SIZE - nh) // 2, (IN_SIZE - nw) // 2
    return [box[0] * nw / W + dx, box[1] * nh / H + dy, box[2] * nw / W + dx, box[3] * nh / H + dy]


def iou(a, b):
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def geom(box):
    w, h = box[2] - box[0], box[3] - box[1]
    return dict(w=w, h=h, cx=(box[0] + box[2]) / 2 / IN_SIZE, cy=(box[1] + box[3]) / 2 / IN_SIZE,
                area_frac=w * h / (IN_SIZE * IN_SIZE), aspect=w / h if h else None)


def q(vals, ps=(5, 25, 50, 75, 95)):
    v = np.asarray([x for x in vals if x is not None], np.float64)
    return dict(n=int(len(v)), min=round(float(v.min()), 3), **{f"p{p}": round(float(np.percentile(v, p)), 3) for p in ps},
                max=round(float(v.max()), 3)) if len(v) else dict(n=0)


def outside_share(real, lo, hi):
    v = np.asarray([x for x in real if x is not None], np.float64)
    return dict(n=int(len(v)), below=int((v < lo).sum()), above=int((v > hi).sum()),
                outside=int(((v < lo) | (v > hi)).sum()), share=round(float(((v < lo) | (v > hi)).mean()), 4) if len(v) else None)


def relation(band, pred):
    """예측 상자의 밴드 대비 위치 — 이름 없는 기하만. 거리 단위는 밴드 높이."""
    g = iou(pred, band)
    bw, bh = band[2] - band[0], band[3] - band[1]
    dx = ((pred[0] + pred[2]) / 2 - (band[0] + band[2]) / 2) / bh
    dy = ((pred[1] + pred[3]) / 2 - (band[1] + band[3]) / 2) / bh
    x_overlap = min(pred[2], band[2]) - max(pred[0], band[0])
    side = ("overlap" if g > 0 else
            "below_band" if dy > 0.5 and x_overlap > 0 else
            "above_band" if dy < -0.5 and x_overlap > 0 else
            "left_of_band" if dx < 0 else "right_of_band")
    return dict(iou=round(g, 4), dx_band_h=round(dx, 3), dy_band_h=round(dy, 3), side=side,
                pred_over_band_w=round((pred[2] - pred[0]) / bw, 3) if bw else None,
                pred_over_band_h=round((pred[3] - pred[1]) / bh, 3) if bh else None,
                pred_centre_in_band=bool(band[0] <= (pred[0] + pred[2]) / 2 <= band[2] and band[1] <= (pred[1] + pred[3]) / 2 <= band[3]))


def width_class(w):
    return "<60" if w < 60 else ("60-90" if w < 90 else ("90-120" if w < 120 else ">=120"))


def tab(rows, key):
    by = defaultdict(list)
    for r in rows:
        by[key(r)].append(r)
    out = {}
    for k, v in sorted(by.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))):
        out[str(k)] = dict(n=len(v), gate_passed=sum(r["gate_passed"] for r in v),
                           iou_gt0=sum(r["iou"] > 0 for r in v), iou_ge05=sum(r["iou"] >= .5 for r in v),
                           raw_exact=sum(r["raw_exact"] for r in v),
                           correct=sum(r["correct"] for r in v), wrong=sum(r["wrong"] for r in v),
                           median_score=round(float(np.median([r["score"] for r in v])), 4),
                           median_dy_band_h=(round(float(np.median([r["dy_band_h"] for r in v])), 3) if v else None))
    return out


def split(rs):
    """검출 게이트 통과 여부 × 사람 밴드 겹침 — 점수가 숫자줄 위치를 가려내는지 보는 교차표."""
    g = dict(n=len(rs), gate_passed=sum(r["gate_passed"] for r in rs), gate_rejected=sum(not r["gate_passed"] for r in rs))
    for name, sub in (("gate_passed", [r for r in rs if r["gate_passed"]]), ("gate_rejected", [r for r in rs if not r["gate_passed"]])):
        g[name] = dict(n=len(sub), iou_gt0=sum(r["iou"] > 0 for r in sub), iou0=sum(r["iou"] == 0 for r in sub),
                       iou_ge05=sum(r["iou"] >= .5 for r in sub), raw_exact=sum(r["raw_exact"] for r in sub),
                       median_score=(round(float(np.median([r["score"] for r in sub])), 4) if sub else None),
                       median_score_iou_gt0=(round(float(np.median([r["score"] for r in sub if r["iou"] > 0])), 4)
                                             if any(r["iou"] > 0 for r in sub) else None),
                       median_score_iou0=(round(float(np.median([r["score"] for r in sub if r["iou"] == 0])), 4)
                                          if any(r["iou"] == 0 for r in sub) else None))
    return g


def overlay(path, quad, row):
    """원본(EXIF 표시 프레임, 세로 긴 변 1100 축소본) 위에 사람 밴드 쿼드(초록)·W top1 예측 상자(빨강)."""
    with Image.open(path) as im:
        arr = np.asarray(ImageOps.exif_transpose(im).convert("L"))
    s = 1100 / max(arr.shape)
    img = cv2.cvtColor(cv2.resize(arr, (int(round(arr.shape[1] * s)), int(round(arr.shape[0] * s))), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    qp = np.asarray(quad, np.float64) * s
    cv2.polylines(img, [np.round(qp).astype(np.int32)], True, (0, 200, 0), 3)                 # 사람 밴드 쿼드 = 초록
    pred = None
    if row["crop_ok"]:
        pb = row["pred_box_display"]
        pred = [pb[0] * s, pb[1] * s, pb[2] * s, pb[3] * s]
        cv2.rectangle(img, (int(pred[0]), int(pred[1])), (int(pred[2]), int(pred[3])), (0, 0, 255), 3)   # 예측 상자 = 빨강
    band = [qp[:, 0].min(), qp[:, 1].min(), qp[:, 0].max(), qp[:, 1].max()]
    return img, dict(band_box=[round(float(v), 1) for v in band], pred_box=([round(float(v), 1) for v in pred] if pred else None))


def write_queue(qdir, items, seed, prefix, sealed_extra=None):
    """오버레이 PNG + 공개 매니페스트(익명) + 봉인 매니페스트(사진·기기 열쇠) + 주석 양식. 익명 순서는 seed 로 섞는다."""
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    public, sealed, template = [], [], []
    for n, j in enumerate(order, 1):
        anon = f"{prefix}{n:03d}"
        img, gm, s = items[j]
        png = qdir / f"{anon}.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png), image_w=int(img.shape[1]), image_h=int(img.shape[0])))
        sealed.append(dict(anon=anon, **s))
        template.append(dict(anon_id=anon, image_w=int(img.shape[1]), image_h=int(img.shape[0]), band_box=gm["band_box"],
                             pred_box=gm["pred_box"], pred_box_content=[], pred_box_contains_whole_G=None, lcd_box=None, aux_rows=[]))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=public, aux_categories=AUX_CATEGORIES), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed, **(sealed_extra or {})), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "annotation_template.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in template), encoding="utf-8")
    return dict(photos=len(items), public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                template_sha256=sha_file(qdir / "annotation_template.jsonl"), png_sha256={p["anon_id"]: p["sha256"] for p in public})


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run = args.run.resolve()
    fz = {r["id"]: r for r in json.loads(FREEZE.read_text(encoding="utf-8"))["rows"]}
    bands = {}
    for b in read_jsonl(BAND):
        if b.get("source") == "human":
            bands[b["id"]] = b
    dcl = {r["id"].split("/", 1)[1]: r for r in read_jsonl(DC_LABELS, bom=True)}
    strat = {r["id"].split("/", 1)[1]: r["strata"][0] for r in json.loads(STRATA.read_text(encoding="utf-8"))["dc238_rows"]}
    pool = json.loads(POOL.read_text(encoding="utf-8"))["rows"]
    rows = {b: {c: read_jsonl(run / f"rows_{c}_{b}.jsonl") for c in ("datumo", "dc238")} for b in BUDGETS}

    # ── A. 숫자줄 기하 — 실촬(사람 밴드 상자) 대 합성 풀 ──
    real = []
    for r in rows[4000]["datumo"] + rows[4000]["dc238"]:
        pid = r["id"]
        quad = bands[pid]["quad"] if pid in bands else (dcl[pid].get("quad") if pid in dcl and r["positive"] else None)
        if quad is None:
            continue
        band = to_letterbox(aabb(quad), r["disp_w"], r["disp_h"])
        real.append(dict(corpus=r["corpus"], id=pid, band=band, **geom(band),
                        device=(fz[pid].get("device_key") if pid in fz else None),
                        session=(fz[pid].get("session_key") if pid in fz else None),
                        rotation_tag=strat.get(pid), orientation=str(r["exif_orientation"]),
                        disp_w=r["disp_w"], disp_h=r["disp_h"], gt=r["gt_value"]))
    synth = [geom(r["gt_box_letterbox"]) for r in pool]
    dims = ("w", "h", "area_frac", "cx", "cy", "aspect")
    sp = {d: q([s[d] for s in synth]) for d in dims}
    coverage = {}
    for corpus in ("datumo", "dc238"):
        sub = [x for x in real if x["corpus"] == corpus]
        coverage[corpus] = {d: outside_share([x[d] for x in sub], sp[d]["p5"], sp[d]["p95"]) for d in ("w", "h", "area_frac")}
        coverage[corpus]["outside_synthetic_min_max"] = {
            d: dict(below=int(sum(1 for x in sub if x[d] < sp[d]["min"])), above=int(sum(1 for x in sub if x[d] > sp[d]["max"])))
            for d in ("w", "h", "area_frac")}
    res = dict(scope="실촬 반복 실패 원인 정량화(무학습) — 사람 밴드 기하·W 예측 상자 관계·합성 풀 대조",
               digit_row_geometry=dict(synthetic_pool_1865=sp,
                                      datumo_346={d: q([x[d] for x in real if x["corpus"] == "datumo"]) for d in dims},
                                      dc238_207={d: q([x[d] for x in real if x["corpus"] == "dc238"]) for d in dims},
                                      real_outside_synthetic_p5_p95=coverage,
                                      note="letterbox 416 축. 합성 박스는 숫자 줄 쿼드의 외접 상자, 실촬 박스는 사람 밴드 쿼드의 외접 상자 — 주석 여유가 다를 수 있다. LCD 경계는 실촬에 라벨이 없어 'LCD 대비 크기'는 합성 쪽만 잴 수 있다(measure_synth_aux_rows.py)."))

    # ── B. W 예측 상자와 사람 밴드 상자의 관계 (이름 없는 기하) ──
    byid = {x["id"]: x for x in real}
    rel_rows = {b: [] for b in BUDGETS}
    for b in BUDGETS:
        for r in rows[b]["datumo"] + rows[b]["dc238"]:
            x = byid.get(r["id"])
            if x is None or not r["crop_ok"]:
                continue
            pred = to_letterbox(r["pred_box_display"], r["disp_w"], r["disp_h"])
            rel_rows[b].append(dict(corpus=r["corpus"], id=r["id"], device=x["device"], rotation_tag=x["rotation_tag"],
                                   orientation=x["orientation"], width_class=width_class(x["w"]), band=x["band"],
                                   gate_passed=r["stage"] != "detector_gate", score=r["detector_score"],
                                   raw_exact=r["reader_text"].isdigit() and int(r["reader_text"]) == r["gt_value"],
                                   correct=r["outcome"] == "correct", wrong=r["outcome"] == "wrong",
                                   stage=r["stage"], **relation(x["band"], pred), pred=geom(pred)))
        rr = rel_rows[b]
        zero = [r for r in rr if r["iou"] == 0.0]
        res[f"prediction_vs_band_{b}"] = dict(
            n_with_pred=len(rr), iou0=len(zero), iou_gt0=sum(r["iou"] > 0 for r in rr), iou_ge05=sum(r["iou"] >= .5 for r in rr),
            pred_centre_in_band=sum(r["pred_centre_in_band"] for r in rr),
            side_counts=dict(Counter(r["side"] for r in rr)),
            dy_band_h=q([r["dy_band_h"] for r in rr]), dx_band_h=q([r["dx_band_h"] for r in rr]),
            dy_band_h_where_iou0=q([r["dy_band_h"] for r in zero]), dx_band_h_where_iou0=q([r["dx_band_h"] for r in zero]),
            pred_over_band_w=q([r["pred_over_band_w"] for r in rr]), pred_over_band_h=q([r["pred_over_band_h"] for r in rr]),
            pred_over_band_w_where_iou0=q([r["pred_over_band_w"] for r in zero]),
            pred_over_band_h_where_iou0=q([r["pred_over_band_h"] for r in zero]),
            pred_box_w=q([r["pred"]["w"] for r in rr]), pred_box_h=q([r["pred"]["h"] for r in rr]),
            median_score_iou0=round(float(np.median([r["score"] for r in zero])), 4) if zero else None,
            median_score_iou_gt0=round(float(np.median([r["score"] for r in rr if r["iou"] > 0])), 4) if any(r["iou"] > 0 for r in rr) else None,
            by_corpus=tab(rr, lambda r: r["corpus"]), by_band_width=tab(rr, lambda r: r["width_class"]),
            by_orientation=tab(rr, lambda r: r["orientation"]), by_stage=tab(rr, lambda r: r["stage"]), gate_by_overlap=split(rr),
            iou0_pred_height_share={f"ge{t}": f"{sum(1 for r in zero if r['pred_over_band_h'] >= t)}/{len(zero)}" for t in (0.5, 0.8)},
            by_device=dict(list(tab(rr, lambda r: r["device"] or f"{r['corpus']}(no device key)").items())[:16]),
            dc238_by_rotation_tag=tab([r for r in rr if r["corpus"] == "dc238"], lambda r: r["rotation_tag"] or "unknown"),
            definition="IoU=0 = 예측 상자(원본 좌표)와 사람 밴드 상자(외접)가 전혀 겹치지 않음. side/거리는 밴드 높이 단위의 기하일 뿐 어느 글 줄인지는 라벨이 없어 모른다.")
    r4 = res["prediction_vs_band_4000"]
    print(f"[A] synthetic band w {sp['w']} | datumo w {res['digit_row_geometry']['datumo_346']['w']} | dc238 w {res['digit_row_geometry']['dc238_207']['w']}")
    print(f"[A] synthetic cx {sp['cx']} cy {sp['cy']} | datumo cx {res['digit_row_geometry']['datumo_346']['cx']} cy {res['digit_row_geometry']['datumo_346']['cy']} | dc238 cx {res['digit_row_geometry']['dc238_207']['cx']} cy {res['digit_row_geometry']['dc238_207']['cy']}")
    print(f"[A] outside p5~p95: {json.dumps(coverage, ensure_ascii=False)}")
    for b in BUDGETS:
        x = res[f"prediction_vs_band_{b}"]
        print(f"[B {b}] n {x['n_with_pred']} IoU=0 {x['iou0']} IoU>0 {x['iou_gt0']} IoU≥.5 {x['iou_ge05']} centre-in-band {x['pred_centre_in_band']} sides {x['side_counts']} "
              f"dy(band h) {x['dy_band_h']} dy|IoU0 {x['dy_band_h_where_iou0']} pred/band w {x['pred_over_band_w']} h {x['pred_over_band_h']} score IoU0/IoU>0 {x['median_score_iou0']}/{x['median_score_iou_gt0']}", flush=True)
    print("[B 4000 gate x overlap]", json.dumps(r4["gate_by_overlap"]), "IoU=0 pred height share", r4["iou0_pred_height_share"], flush=True)
    print("[B 4000 by width]", json.dumps(r4["by_band_width"], ensure_ascii=False), flush=True)
    print("[B 4000 by orientation]", json.dumps(r4["by_orientation"], ensure_ascii=False), flush=True)
    print("[B 4000 dc238 by rotation]", json.dumps(r4["dc238_by_rotation_tag"], ensure_ascii=False), flush=True)
    print("[B 4000 by device]", json.dumps(r4["by_device"], ensure_ascii=False), flush=True)

    # ── C. 전체 사진(사람 상자 불필요) 교차표 — 4K ──
    all4 = rows[4000]["datumo"] + rows[4000]["dc238"]
    def t2(rs):
        return dict(n=len(rs), gate_passed=sum(r["stage"] != "detector_gate" for r in rs),
                    raw_exact=sum(1 for r in rs if r["reader_text"].isdigit() and int(r["reader_text"]) == r["gt_value"]),
                    correct=sum(r["outcome"] == "correct" for r in rs), wrong=sum(r["outcome"] == "wrong" for r in rs),
                    median_score=round(float(np.median([r["detector_score"] for r in rs])), 4))
    res["all_photos_4000"] = dict(
        by_corpus_orientation={f"{c}|{o}": t2([r for r in all4 if r["corpus"] == c and str(r["exif_orientation"]) == o])
                               for c in ("datumo", "dc238") for o in sorted({str(r["exif_orientation"]) for r in all4 if r["corpus"] == c})},
        dc238_positive_by_rotation_tag={str(k): t2([r for r in all4 if r["corpus"] == "dc238" and r["positive"] and strat.get(r["id"]) == k])
                                        for k in sorted({strat.get(r["id"]) for r in all4 if r["corpus"] == "dc238" and r["positive"]})},
        pred_fraction_gate_passed=q([r["detector_fraction"] for r in all4 if r["stage"] != "detector_gate"]),
        synth_val_4000_gate_passed_fraction_note="합성 보호 val 의 예측 면적비는 compare_scale_2k/sel_wide 기록 참조 — 여기서는 실촬만 잰다")

    # ── D. 오버레이 익명 큐 — Datumo 6기종×최대 4장 (+ DC238 보조 4장) ──
    dt = [x for x in real if x["corpus"] == "datumo"]
    dev_count = Counter(x["device"] for x in dt)
    devices = [d for d, _n in dev_count.most_common(QUEUE_DEVICES)]
    rng = random.Random(QUEUE_SEED)
    rel4 = {r["id"]: r for r in rel_rows[4000]}
    datumo_rows = {y["id"]: y for y in rows[4000]["datumo"]}
    picks = []
    for d in devices:
        cand = [x for x in dt if x["device"] == d]
        rng.shuffle(cand)
        chosen, used_session, used_value = [], Counter(), set()
        def take(pred_, k):
            got = 0
            for x in cand:
                if x in chosen or got >= k:
                    continue
                s = str(x["session"])
                if used_session[s] >= 2 or x["gt"] in used_value:
                    continue
                if pred_(x):
                    chosen.append(x); used_session[s] += 1; used_value.add(x["gt"]); got += 1
        take(lambda x: x["id"] in rel4 and rel4[x["id"]]["iou"] == 0.0 and rel4[x["id"]]["wrong"], 1)      # 어려운 반례: 오답 확정 + 위치 불일치
        take(lambda x: x["id"] in rel4 and rel4[x["id"]]["iou"] == 0.0 and rel4[x["id"]]["gate_passed"], 1)
        take(lambda x: x["id"] in rel4 and rel4[x["id"]]["iou"] > 0, 1)
        take(lambda x: True, QUEUE_PER_DEVICE - len(chosen))
        picks += chosen

    def sealed_of(x, r):
        return dict(corpus=x["corpus"], id=x["id"], device_key=x["device"], session_key=x["session"], rotation_tag=x["rotation_tag"],
                    gt_value=x["gt"], detector_score=r["detector_score"], detector_fraction=r["detector_fraction"],
                    stage=r["stage"], outcome=r["outcome"], reader_text=r["reader_text"], confidence=r["reader_confidence"],
                    iou=rel4.get(x["id"], {}).get("iou"), side=rel4.get(x["id"], {}).get("side"),
                    band_letterbox_w_h=[round(x["w"], 1), round(x["h"], 1)])

    qdir = out / "queue"
    qdir.mkdir()
    items = []
    for x in picks:
        r = datumo_rows[x["id"]]
        img, gm = overlay(HERE.parent / "upstream" / "datumo" / "extracted" / "TILDE" / f"{x['id']}.jpg", bands[x["id"]]["quad"], r)
        items.append((img, gm, sealed_of(x, r)))
    main_q = write_queue(qdir, items, QUEUE_SEED + 1, "o", dict(devices=devices, per_device=QUEUE_PER_DEVICE))

    # DC238 보조 큐(선택): 숫자줄이 작은 층(폭 < 60 px) 2장 + 회전 태그(~45·~90) 1장씩. 기기 열쇠는 없다.
    dc_real = [x for x in real if x["corpus"] == "dc238"]
    dc_rows = {y["id"]: y for y in rows[4000]["dc238"]}
    rng_d = random.Random(QUEUE_SEED + 7)
    small = [x for x in dc_real if x["w"] < WIDTH_BINS[1]]
    rng_d.shuffle(small)
    picks_d = small[:2]
    for tag in ("tag~45", "tag~90"):
        cand = [x for x in dc_real if x["rotation_tag"] == tag and x not in picks_d]
        rng_d.shuffle(cand)
        picks_d += cand[:1]
    dq = out / "queue_dc238"
    dq.mkdir()
    items_d = []
    for x in picks_d:
        r = dc_rows[x["id"]]
        img, gm = overlay(DC_IMG / f"{x['id']}.jpg", dcl[x["id"]]["quad"], r)
        items_d.append((img, gm, sealed_of(x, r)))
    dc_q = write_queue(dq, items_d, QUEUE_SEED + 8, "d")
    res["overlay_queue"] = dict(
        main=main_q, dc238_supplement=dc_q,
        legend="초록 사각형 = 사람 밴드 쿼드(표시 프레임), 빨강 사각형 = W 4K top1 예측 상자(게이트 통과 여부와 무관하게 표시). 사진은 축소본(긴 변 1100).",
        aux_categories_to_attach=AUX_CATEGORIES,
        annotation="각 큐 폴더의 annotation_template.jsonl 한 줄 = 사진 한 장. pred_box_content = 빨강 상자가 놓인 글의 보조 범주 코드(겹치면 둘 다), pred_box_contains_whole_G = 빨강 상자가 혈당값 숫자줄을 통째로 담는지, lcd_box = LCD 유리 사각형 [x0,y0,x1,y1](이미지 px, 대략), aux_rows = 혈당값 숫자줄 밖에 보이는 글 줄마다 {category, box}. 좌표는 모두 오버레이 이미지 px.",
        ask="각 사진에서 빨강 상자가 놓인 글이 위 보조 범주 중 무엇인지, 그리고 빨강 상자가 혈당값 숫자줄(G)을 통째로 담는지를 표시. 상자가 두 범주에 걸치면 둘 다 적는다. LCD 유리 사각형의 위치(대략)와 숫자줄 밖 글 줄의 위치도 적어 주면 합성 쪽 '숫자 높이 대비 인쇄물 크기·위치'와 대조할 수 있다.")
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), run=str(run.relative_to(HERE)),
                                score_rows={f"{c}_{b}": sha_file(run / f"rows_{c}_{b}.jsonl") for c in ("datumo", "dc238") for b in BUDGETS},
                                freeze_sha256=sha_file(FREEZE), band_boxes_sha256=sha_file(BAND), dc238_labels_sha256=sha_file(DC_LABELS),
                                pool_json_sha256=sha_file(POOL), strata_sha256=sha_file(STRATA),
                                train_band_sha256=sha_file(HERE / "train_band.py"))
    res["not_claimed"] = ["예측 상자가 놓인 글 줄의 이름(사람 라벨 필요)", "실촬 LCD 대비 숫자줄 크기(LCD 라벨 없음)", "원인 확정",
                          "예측 상자의 크기는 크기 머리의 가설이지 그 자리에 있는 글자의 크기가 아니다"]
    (out / "real_cut_causes.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(dict(queue=dict(devices=devices, photos=len(picks), public=main_q["public_sha256"][:16]),
                          dc238_supplement=dict(photos=dc_q["photos"], public=dc_q["public_sha256"][:16]),
                          all_by_orientation=res["all_photos_4000"]["by_corpus_orientation"],
                          dc238_rotation=res["all_photos_4000"]["dc238_positive_by_rotation_tag"],
                          sha256=sha_file(out / "real_cut_causes.json")), ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()
