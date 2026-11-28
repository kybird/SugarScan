"""41차 — 416 전역 축소에서 잃는 원본 영상 정보: 짝진 진단 (2026-11-25, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 23:01 지시(원문):
"41차 한 축은 416 전역 축소에서 잃는 원본 영상 정보다. … 무학습 소규모 짝진 진단으로 제한한다. 37차 고정 REF의 사람 밴드 553장에서
최대 64장, 기존 위치 실패 및 성공과 원본→416 밴드 크기를 층으로 사전 고정한다. 프레임 전체를 쓰는 REF top1을 고정 행과 대조한다.
같은 확대 창에 대해 A=416 letterbox에서 얻을 수 있는 정보로 원본 크기 복원 뒤 잘라서 기존 416 모델 입력을 생성, B=원본 픽셀에서
동일 창을 잘라 같은 416 입력을 생성한다. 창 위치·크기·회색 변환·정규화·가로세로 비율·리사이즈 정책·좌표 역변환을 두 팔 같게
한다. 원본 EXIF 경로·padding 역변환을 표시해 경계 fixture로 확인한다. … 실제 입력 A/B의 차이, 밴드 픽셀 높이/획 가독성, 같은
REF의 raw 점수 순위·실제 크롭 전체 포함·현재 게이트 통과 위치를 비교한다. 혼동 영역 배제를 주장하지 않는다. 결정적 표본 규칙과
분석 예상 반례를 실행 전에 남기고 조건에 맞는 패널 최대 8장으로 handoff. 단순 리사이즈만 하고 그림이 보였다는 것으로 개선
판정하지 않는다."

규칙은 사전 등록 파일(--prereg, 실행 전 작성)그대로다. 요지 — 표본: 사람 밴드 553장을 고정 REF top1 위치 성공(IoU≥0.5)/실패 ×
밴드 짧은 변의 416 letterbox px 3분위수로 가른 6층, 성공 층은 크기층마다 id 오름차순 최대 6장·실패 층은 비례 배분(≤64).
창: 사람 밴드 중심 정사각(한 변 = max(폭, 높이)×3, 프레임 안으로 자름) — **위치를 아는 조건부 진단**이다.
A = 표시 프레임 → letterbox 416 → 내용 영역을 원래 크기로 복원(INTER_CUBIC) → 창 → 416.
B = 표시 프레임 원본 픽셀에서 같은 창 → 416. 두 팔 같은 리사이즈 정책(창 변 ≥416 INTER_AREA, 아니면 INTER_CUBIC).
REF = 24차 rank B 4K 고정, 리더 없음. 실촬은 진단 입력으로만 쓴다(학습 0).

사용(assets_dev/train, melotts python -B -u): diag_resolution_pair_41.py --oracle _diag/oracle_split_20261124
    --combo _diag/combo_2x2_20261125 --rank _diag/rank_ab_20261125 --prereg _diag/resol_41_prereg_20261125/prereg41.json
    --out <새 폴더> [--n 64] [--panels 8]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import compare_ab_real_path as car
import diag_topk_37 as tk
import diagnose_bn_stats as dbn
import diagnose_w_3seed as d3
import measure_digit_appearance as mda
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import GATE_AREA, GATE_SCORE, IN_SIZE, crop_pixel_range, frame_tensor, set_deterministic
from train_band import letterbox

HERE = Path(__file__).resolve().parent
WIN_K = 3.0
SIZE_NAMES = ("small", "mid", "large")
T0 = time.perf_counter()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def lb_content(display):
    """train_band.letterbox 결과에서 내용 영역 크기와 패딩(같은 식: nh, nw = round(h·r), round(w·r))."""
    h, w = display.shape[:2]
    lb, r, dx, dy = letterbox(display, IN_SIZE)
    return lb, r, dx, dy, int(round(h * r)), int(round(w * r))


def window(hb, W, H):
    """사람 밴드 外접 상자 중심 정사각 창(사전 등록) — 한 변 = max(폭, 높이)×3, 프레임 안으로 자름."""
    x0, y0, x1, y1 = hb
    side = min(max(x1 - x0, y1 - y0) * WIN_K, float(min(W, H)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    wx = min(max(0.0, cx - side / 2), W - side)
    wy = min(max(0.0, cy - side / 2), H - side)
    return (float(wx), float(wy), float(side),
            dict(clamped_x=bool(abs(wx - (cx - side / 2)) > 0.5), clamped_y=bool(abs(wy - (cy - side / 2)) > 0.5),
                 side_capped=bool(side >= min(W, H) - 1e-6)))


def arm_inputs(display, wx, wy, side):
    """두 팔의 416 입력 — A 는 letterbox 에서 복원한 정보, B 는 원본 픽셀. 창·리사이즈 정책은 같다."""
    lb, r, dx, dy, nh, nw = lb_content(display)
    restored = cv2.resize(lb[dy:dy + nh, dx:dx + nw], (display.shape[1], display.shape[0]), interpolation=cv2.INTER_CUBIC)
    ix0, iy0, s = int(round(wx)), int(round(wy)), int(round(side))
    crop_a = restored[iy0:iy0 + s, ix0:ix0 + s]
    crop_b = display[iy0:iy0 + s, ix0:ix0 + s]
    interp = cv2.INTER_AREA if s >= IN_SIZE else cv2.INTER_CUBIC
    a = cv2.resize(crop_a, (IN_SIZE, IN_SIZE), interpolation=interp)
    b = cv2.resize(crop_b, (IN_SIZE, IN_SIZE), interpolation=interp)
    return a, b, dict(r=r, dx=dx, dy=dy, nh=nh, nw=nw, interp=("INTER_AREA" if s >= IN_SIZE else "INTER_CUBIC"),
                      ix0=ix0, iy0=iy0, s=s, padding=("x" if dx > 0 else ("y" if dy > 0 else "none")))


def fixture():
    """경계 fixture — 세로·가로 캔버스에 계단 모서리(가로·세로 75% 지점)를 두고 표시→letterbox→복원 뒤 모서리 위치 오차(≤1.5px),
    두 팔 창 입력 안의 모서리 위치 일치, letterbox 좌표 역변환 왕복을 본다. 창은 프레임 전체(한 변 = 최短변)다."""
    out = {}
    for name, (W, H) in (("portrait_3024x4032", (3024, 4032)), ("landscape_4032x3024", (4032, 3024))):
        img = np.zeros((H, W), np.uint8)
        X = Y = int(min(W, H) * 0.75)                           # 밝은 사각형이 창(최短변 정사각)의 가로·세로 75% 지점에서 끝난다 — 중앙 열·행이 모서리를 가로지른다
        img[:Y, :X] = 200                                  # 좌상단 밝은 사각형 — 오른쪽·아래 모서리가 계단
        a, b, meta = arm_inputs(img, 0.0, 0.0, float(min(W, H)))
        def edges(im):
            col = im[im.shape[0] // 2].astype(np.float32)
            row = im[:, im.shape[1] // 2].astype(np.float32)
            cross = lambda v: float(np.argmax(v < 100))
            return cross(col), cross(row)
        ea, eb = edges(a), edges(b)
        scale = IN_SIZE / min(W, H)
        exp = (X * scale, Y * scale)
        lb, r, dx, dy, nh, nw = lb_content(img)
        pts = [(321.5, 1234.5), (W - 10.25, H - 3.75)]
        fwd = [(x * r + dx, y * r + dy) for x, y in pts]
        back = [((u - dx) / r, (v - dy) / r) for u, v in fwd]
        out[name] = dict(shape=[W, H], r=r, dx=dx, dy=dy, content_hw=[nh, nw], padding=meta["padding"],
                         edge_in_416=dict(expected=[round(v, 2) for v in exp], A=[round(v, 1) for v in ea], B=[round(v, 1) for v in eb]),
                         err_A_px=[round(ea[k] - exp[k], 2) for k in range(2)], err_B_px=[round(eb[k] - exp[k], 2) for k in range(2)],
                         A_minus_B_px=[round(ea[k] - eb[k], 2) for k in range(2)],
                         inverse_roundtrip_err_px=[round(abs(back[i][k] - pts[i][k]), 6) for i in range(2) for k in range(2)])
        out[name]["passed"] = bool(all(abs(v) <= 1.5 for v in out[name]["err_A_px"] + out[name]["err_B_px"] + out[name]["A_minus_B_px"])
                                   and max(out[name]["inverse_roundtrip_err_px"]) <= 1e-6 and a.shape == b.shape == (IN_SIZE, IN_SIZE))
    out["passed"] = bool(all(v["passed"] for v in out.values()))
    return out


def stratum_of(short416, cuts, iou):
    size = "small" if short416 < cuts[0] else ("mid" if short416 < cuts[1] else "large")
    pos = "success" if (iou is not None and iou >= 0.5) else "failure"
    return f"{pos}:{size}"


def sample_ids(pop, n):
    """사전 등록 표본 규칙 — 성공 층: 크기층마다 id 오름차순 최대 6장. 실패 층: 남은 수를 층 크기에 비례 배분(최대 잔여법, 최소 8)."""
    by = defaultdict(list)
    for p in pop:
        by[p["stratum"]].append(p["id"])
    for k in by:
        by[k].sort()
    picked = {}
    for size in SIZE_NAMES:
        ids = by.get(f"success:{size}", [])
        picked[f"success:{size}"] = ids[:min(6, len(ids))]
    rest = n - sum(len(v) for v in picked.values())
    fail = {size: len(by.get(f"failure:{size}", [])) for size in SIZE_NAMES}
    tot = sum(fail.values())
    quota = {size: min(fail[size], max(8, int(rest * fail[size] / tot))) for size in SIZE_NAMES}
    remain = {size: rest * fail[size] / tot - int(rest * fail[size] / tot) for size in SIZE_NAMES}
    order = sorted(SIZE_NAMES, key=lambda s: (-remain[s], s))
    k = 0
    while sum(quota.values()) < rest and k < 1000:
        size = order[k % 3]
        if quota[size] < fail[size]:
            quota[size] += 1
        k += 1
    while sum(quota.values()) > rest:
        size = max(SIZE_NAMES, key=lambda s: (quota[s], s))
        if quota[size] > 8:
            quota[size] -= 1
        else:
            break
    for size in SIZE_NAMES:
        ids = by.get(f"failure:{size}", [])
        picked[f"failure:{size}"] = ids[:quota[size]]
    return picked, dict(success_cap=6, failure_quota=quota, failure_pool=fail, rest=rest)


def top1(sel, im_u8, dev):
    x = torch.from_numpy(np.ascontiguousarray(im_u8)[None]).float().div(255).unsqueeze(1).to(dev)
    with torch.no_grad():
        obj, sz = sel(x)
    return car.predict_box(obj, sz), obj[0, 0].float().cpu().numpy()


def position(disp_box, hb, shape):
    rng4 = crop_pixel_range(shape, disp_box)
    return dict(nominal=tk.contains(disp_box, hb), iou=round(float(vpc.box_iou(disp_box, hb)), 4),
                actual=bool(rng4 and rng4[0] <= hb[0] and rng4[1] <= hb[1] and rng4[2] >= hb[2] and rng4[3] >= hb[3]))


def heat(im_u8, sel, dev):
    _pb, log = top1(sel, im_u8, dev)
    return cv2.cvtColor(cv2.resize((np.clip((log + 12.0) / 12.0, 0, 1) * 255).astype(np.uint8), (IN_SIZE, IN_SIZE), interpolation=cv2.INTER_NEAREST),
                        cv2.COLOR_GRAY2BGR)


def strip(text, w, h=18):
    s = np.full((h, int(w), 3), 40, np.uint8)
    cv2.putText(s, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return s


def overlay(im_u8, rec, arm):
    im = cv2.cvtColor(im_u8, cv2.COLOR_GRAY2BGR)
    k = IN_SIZE / rec["window"]["side"]
    hb = rec["hb"]
    cv2.rectangle(im, (int((hb[0] - rec["window"]["x0"]) * k), int((hb[1] - rec["window"]["y0"]) * k)),
                  (int((hb[2] - rec["window"]["x0"]) * k), int((hb[3] - rec["window"]["y0"]) * k)), (230, 230, 0), 1)
    b = [(v - rec["window"]["x0"]) * k if j % 2 == 0 else (v - rec["window"]["y0"]) * k for j, v in enumerate(rec["arms"][arm]["disp_box"])]
    cv2.rectangle(im, (max(0, int(b[0])), max(0, int(b[1]))), (min(IN_SIZE - 1, int(b[2])), min(IN_SIZE - 1, int(b[3]))), (0, 0, 255), 1)
    return im


def make_panels(out, picks, keep, sel, dev):
    q = out / "queue"
    q.mkdir()
    public, sealed = [], []
    rows = []
    for tag, r in picks:
        a, b = keep[r["id"]]
        tiles = [overlay(a, r, "A"), overlay(b, r, "B"),
                 cv2.cvtColor(np.clip(np.abs(a.astype(np.int16) - b.astype(np.int16)) * 8, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                 heat(a, sel, dev), heat(b, sel, dev)]
        A, B = r["arms"]["A"], r["arms"]["B"]
        labels = [f"{r['id'][-9:]} gt={r['gt']} {r['stratum']} band short {r['band_short_in_window']:.0f}px gain x{r['gain']:.2f} {r['window']['side']:.0f}px | A (letterbox-restored): score {A['score']:.3f} iou {A['iou']:.2f}",
                  f"B (original pixels): score {B['score']:.3f} iou {B['iou']:.2f} | cyan human band, red top1",
                  "|A-B| x8", f"REF logits on A: gt-band iou {A['iou']:.2f} gate {A['gate']}", f"REF logits on B: iou {B['iou']:.2f} gate {B['gate']} (scale -12..0)"]
        rows.append((np.hstack(sum([[np.vstack([strip(labels[k], IN_SIZE), tiles[k]]), np.full((IN_SIZE + 18, 6, 3), 40, np.uint8)] for k in range(4)], [])
                               + [np.vstack([strip(labels[4], IN_SIZE), tiles[4]])]), tag, r))
    for n in range(0, len(rows), 4):
        img = np.vstack(sum([[rw[0], np.full((8, rw[0].shape[1], 3), 40, np.uint8)] for rw in rows[n:n + 4][:-1]], []) + [rows[n:n + 4][-1][0]])
        png = q / f"q{n // 4 + 1:02d}.png"
        if not cv2.imwrite(str(png), img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(png=png.name, sha256=sha_file(png), shape=list(img.shape)))
    sealed = [dict(png=f"q{k // 4 + 1:02d}.png", tag=tag, id=r["id"], corpus=r["corpus"], gt=r["gt"], stratum=r["stratum"], window=r["window"],
                   exif=r["exif"], A={k: r["arms"]["A"][k] for k in ("score", "fraction", "gate", "nominal", "iou", "actual")},
                   B={k: r["arms"]["B"][k] for k in ("score", "fraction", "gate", "nominal", "iou", "actual")}) for k, (_img, tag, r) in enumerate(rows)]
    (q / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (q / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(rows), by_tag=dict(Counter(t for _i, t, _r in rows)), public_sha256=sha_file(q / "manifest_public.json"), sealed_sha256=sha_file(q / "manifest_sealed.json"))


def ranks(v):
    order = np.argsort(np.argsort(v))
    return order.astype(np.float64)


def run(args, out, dev):
    rank = json.loads((args.rank.resolve() / "rank_ab.json").read_text(encoding="utf-8"))
    sel_path = args.rank.resolve() / "ckpt" / "SEL_rank_B_4000.pt"
    gate = dict(ref_sha_ok=sha_file(sel_path) == rank["arms"]["B"]["checkpoint_sha256"]["4000"], ref_sha256=sha_file(sel_path),
                prereg_sha256=sha_file(args.prereg), fixture=fixture())
    gate["passed"] = bool(gate["ref_sha_ok"] and gate["fixture"]["passed"])
    dump(out / "gate.json", gate)
    fx_ = gate["fixture"]
    print("gate", json.dumps(dict(ref_sha_ok=gate["ref_sha_ok"], fixture={k: v["passed"] for k, v in fx_.items() if isinstance(v, dict)}, err_A=fx_["portrait_3024x4032"]["err_A_px"], err_B=fx_["portrait_3024x4032"]["err_B_px"])), flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — gate.json 참조")
    sel = d3.load_sel(sel_path)
    orow = {r["id"]: r for r in jsonl(args.oracle / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
    fixed = {c: {r["id"]: r for r in jsonl(args.combo / f"rows_{c}_B_r5k.jsonl")} for c in ("datumo", "dc238")}
    photos, _l, mism, missing = sw.build_lists(json.loads(sw.FREEZE.read_text(encoding="utf-8")), None)
    assert not mism and not missing
    by_id = {p["id"]: p for p in photos}
    quads = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            bq = json.loads(l)
            if bq.get("source") == "human":
                quads[bq["id"]] = [[float(x), float(y)] for x, y in bq["quad"]]
    pop = []
    for i, r in orow.items():
        p, fx = by_id[i], fixed[by_id[i]["corpus"]][i]
        hb = [float(v) for v in r["verify"]["band_box"]]
        W, H = fx["disp_w"], fx["disp_h"]
        rfull = min(IN_SIZE / H, IN_SIZE / W)
        iou = float(vpc.box_iou(fx["pred_box_display"], hb)) if fx.get("pred_box_display") else 0.0
        pop.append(dict(id=i, corpus=p["corpus"], gt=p["gt"], hb=hb, disp=[W, H], r_full=rfull, short416=min(hb[2] - hb[0], hb[3] - hb[1]) * rfull, iou=iou))
    cuts = [float(np.quantile([q["short416"] for q in pop], 1 / 3)), float(np.quantile([q["short416"] for q in pop], 2 / 3))]
    for q in pop:
        q["stratum"] = stratum_of(q["short416"], cuts, q["iou"])
    picked, rule = sample_ids(pop, args.n)
    pop_by = {q["id"]: q for q in pop}
    sample = [i for _s, ids in picked.items() for i in ids]
    print(f"population {len(pop)} cuts {[round(c, 2) for c in cuts]} strata {dict(Counter(q['stratum'] for q in pop))} sample {len(sample)} {rule['failure_quota']}", flush=True)

    recs, keep = [], {}
    for k, i in enumerate(sample, 1):
        q, p = pop_by[i], by_id[i]
        display, meta = sw.load_display(p["path"])
        H, W = display.shape
        hb = q["hb"]
        wx, wy, side, winfo = window(hb, W, H)
        a, b, m = arm_inputs(display, wx, wy, side)
        s, k4 = m["s"], IN_SIZE / m["s"]
        rec = dict(id=i, corpus=q["corpus"], gt=p["gt"], stratum=q["stratum"], short416=round(q["short416"], 2), r_full=round(q["r_full"], 5), hb=hb,
                   raw=[meta["raw_w"], meta["raw_h"]], exif=meta["exif_orientation"], disp=[W, H],
                   letterbox={kk: m[kk] for kk in ("r", "dx", "dy", "nh", "nw", "padding")}, window=dict(x0=m["ix0"], y0=m["iy0"], side=s, **winfo),
                   interp=m["interp"], gain=round(k4 / m["r"], 4),
                   band_short_in_window=round(min(hb[2] - hb[0], hb[3] - hb[1]) * k4, 2),
                   band_in_input=bool(0 <= (hb[0] - m["ix0"]) * k4 and (hb[2] - m["ix0"]) * k4 <= IN_SIZE and 0 <= (hb[1] - m["iy0"]) * k4 and (hb[3] - m["iy0"]) * k4 <= IN_SIZE),
                   arms={})
        pf, _lg = top1(sel, letterbox(display, IN_SIZE)[0], dev)
        fx = fixed[q["corpus"]][i]
        rec["parity_full_frame"] = dict(score=bool(round(pf["score"], 5) == fx["detector_score"]), fraction=bool(round(pf["fraction"], 6) == fx["detector_fraction"]))
        quad = quads.get(i) or [[hb[0], hb[1]], [hb[2], hb[1]], [hb[2], hb[3]], [hb[0], hb[3]]]
        quad_in = np.float32([[(x - m["ix0"]) * k4, (y - m["iy0"]) * k4] for x, y in quad])
        for arm, im in (("A", a), ("B", b)):
            pb, _lg = top1(sel, im, dev)
            box = [m["ix0"] + pb["lbx"][0] * s / IN_SIZE, m["iy0"] + pb["lbx"][1] * s / IN_SIZE, m["ix0"] + pb["lbx"][2] * s / IN_SIZE, m["iy0"] + pb["lbx"][3] * s / IN_SIZE]
            try:
                mm = mda.measure(im, quad_in, str(p["gt"]))
                row = mm.get("row") or {}
                ruler = dict(digit_h=row.get("digit_h"), stroke_px=row.get("stroke_px"), stroke_ratio=row.get("stroke_ratio"), contrast=row.get("contrast"),
                             ruler_stroke=row.get("ruler_stroke"), flags=list(mm.get("flags", [])), info=list(mm.get("info", [])))
            except Exception as e:                                   # 자가 실패하면 기록으로 남기고 멈추지 않는다
                ruler = dict(error=f"{type(e).__name__}: {e}")
            rec["arms"][arm] = dict(score=round(pb["score"], 5), fraction=round(pb["fraction"], 6), gate=bool(pb["score"] >= GATE_SCORE and pb["fraction"] >= GATE_AREA),
                                    cell=[int(pb["cell"][0]), int(pb["cell"][1])], disp_box=[round(v, 2) for v in box], **position(box, hb, display.shape), ruler=ruler)
        recs.append(rec)
        keep[i] = (a, b)
        if k % 8 == 0 or k == len(sample):
            print(f"  pair {k}/{len(sample)} {round(time.perf_counter() - T0, 1)}s", flush=True)

    def summ(rs):
        if not rs:
            return dict(n=0)
        md = lambda vals: (float(np.median(vals)) if len(vals) else None)
        A = [r["arms"]["A"] for r in rs]
        B = [r["arms"]["B"] for r in rs]
        rz = lambda arm, key: [x["ruler"][key] for x in arm if x["ruler"].get(key) is not None]
        return dict(
            n=len(rs), corpus=dict(Counter(r["corpus"] for r in rs)),
            reach=dict(iou50=[sum(x["iou"] >= .5 for x in A), sum(x["iou"] >= .5 for x in B)], nominal=[sum(x["nominal"] for x in A), sum(x["nominal"] for x in B)],
                       actual=[sum(x["actual"] for x in A), sum(x["actual"] for x in B)],
                       gated_iou50=[sum(x["iou"] >= .5 and x["gate"] for x in A), sum(x["iou"] >= .5 and x["gate"] for x in B)],
                       gated_nominal=[sum(x["nominal"] and x["gate"] for x in A), sum(x["nominal"] and x["gate"] for x in B)],
                       gate_pass=[sum(x["gate"] for x in A), sum(x["gate"] for x in B)]),
            pair_iou50=dict(b_only=sum(b_["iou"] >= .5 and a_["iou"] < .5 for a_, b_ in zip(A, B)), a_only=sum(a_["iou"] >= .5 and b_["iou"] < .5 for a_, b_ in zip(A, B)),
                            both=sum(a_["iou"] >= .5 and b_["iou"] >= .5 for a_, b_ in zip(A, B)), neither=sum(a_["iou"] < .5 and b_["iou"] < .5 for a_, b_ in zip(A, B))),
            score=dict(median_A=round(md([x["score"] for x in A]), 4), median_B=round(md([x["score"] for x in B]), 4), median_B_minus_A=round(md([b_["score"] - a_["score"] for a_, b_ in zip(A, B)]), 4),
                       b_gt_a=sum(b_["score"] > a_["score"] for a_, b_ in zip(A, B)), a_gt_b=sum(a_["score"] > b_["score"] for a_, b_ in zip(A, B))),
            ruler=dict(digit_h=[md(rz(A, "digit_h")), md(rz(B, "digit_h"))], stroke_px=[md(rz(A, "stroke_px")), md(rz(B, "stroke_px"))],
                       contrast=[md(rz(A, "contrast")), md(rz(B, "contrast"))], ruler_stroke=[md(rz(A, "ruler_stroke")), md(rz(B, "ruler_stroke"))],
                       measured=[len(rz(A, "digit_h")), len(rz(B, "digit_h"))], stroke_B_gt_A=sum(1 for a_, b_ in zip(A, B) if a_["ruler"].get("stroke_px") and b_["ruler"].get("stroke_px") and b_["ruler"]["stroke_px"] > a_["ruler"]["stroke_px"])),
            band_short_in_window_median=round(md([r["band_short_in_window"] for r in rs]), 2), gain_median=round(md([r["gain"] for r in rs]), 4), gain_max=round(max(r["gain"] for r in rs), 4))
    bys = defaultdict(list)
    for r in recs:
        bys[r["stratum"]].append(r)
    sa, sb = [r["arms"]["A"]["score"] for r in recs], [r["arms"]["B"]["score"] for r in recs]
    res = dict(
        gate=gate, prereg_sha256=gate["prereg_sha256"], population=dict(n=len(pop), cuts_416px=[round(c, 2) for c in cuts], strata=dict(Counter(q["stratum"] for q in pop))),
        sampling=dict(rule="사전 등록 그대로", picked={k: v for k, v in picked.items()}, failure_quota=rule["failure_quota"], n=len(sample)),
        checks=dict(parity_full_frame=f"{sum(r['parity_full_frame']['score'] and r['parity_full_frame']['fraction'] for r in recs)}/{len(recs)}", band_in_input=f"{sum(r['band_in_input'] for r in recs)}/{len(recs)}",
                    clamped_windows=sum(r["window"]["clamped_x"] or r["window"]["clamped_y"] for r in recs), side_capped=sum(r["window"]["side_capped"] for r in recs),
                    exif=dict(Counter(str(r["exif"]) for r in recs)), padding=dict(Counter(r["letterbox"]["padding"] for r in recs)), interp=dict(Counter(r["interp"] for r in recs)),
                    input_absdiff_px_median=float(np.median([float(np.abs(keep[r["id"]][0].astype(np.int16) - keep[r["id"]][1].astype(np.int16)).mean()) for r in recs]))),
        overall=summ(recs), by_stratum={k: summ(v) for k, v in sorted(bys.items())},
        score_rank_spearman=(float(np.corrcoef(ranks(sa), ranks(sb))[0, 1]) if len(recs) > 2 else None),
        rows=recs)
    cells = {"b_only": lambda r: r["arms"]["B"]["iou"] >= .5 and r["arms"]["A"]["iou"] < .5, "a_only": lambda r: r["arms"]["A"]["iou"] >= .5 and r["arms"]["B"]["iou"] < .5,
             "both": lambda r: r["arms"]["A"]["iou"] >= .5 and r["arms"]["B"]["iou"] >= .5, "neither": lambda r: r["arms"]["A"]["iou"] < .5 and r["arms"]["B"]["iou"] < .5}
    picks, seen = [], set()
    for tag, pred in cells.items():
        got = 0
        for r in sorted(recs, key=lambda r: (not (r["window"]["clamped_x"] or r["window"]["clamped_y"]), r["exif"] != 6, r["id"])):
            if got >= 2 or len(picks) >= args.panels:
                break
            if r["id"] in seen or not pred(r):
                continue
            seen.add(r["id"])
            picks.append((tag, r))
            got += 1
        if len(picks) >= args.panels:
            break
    res["queue"] = make_panels(out, picks[:args.panels], keep, sel, dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), prereg_sha256=sha_file(args.prereg), rank_ab_json_sha256=sha_file(args.rank / "rank_ab.json"),
                                measure_digit_appearance_sha256=sha_file(Path(mda.__file__)), train_band_sha256=sha_file(HERE / "train_band.py"),
                                combo_rows={c: sha_file(args.combo / f"rows_{c}_B_r5k.jsonl") for c in ("datumo", "dc238")}, oracle_rows_sha256=sha_file(args.oracle / "rows_oracle.jsonl"))
    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["not_claimed"] = prereg_not_claimed(args.prereg)
    res["seconds"] = round(time.perf_counter() - T0, 1)
    dump(out / "res41.json", res)
    return res


def prereg_not_claimed(path):
    return json.loads(Path(path).read_text(encoding="utf-8")).get("not_claimed", [])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--combo", type=Path, required=True)
    ap.add_argument("--rank", type=Path, required=True)
    ap.add_argument("--prereg", type=Path, required=True, help="실행 전 작성한 사전 등록 JSON")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--panels", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    import compare_scale_2k as cs
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    res = run(args, out, dev)
    o = res["overall"]
    print(json.dumps(dict(checks=res["checks"], overall={k: v for k, v in o.items() if k != "corpus"}, spearman=res["score_rank_spearman"],
                          by_stratum={k: dict(n=v["n"], reach_iou50=v["reach"]["iou50"], gated=v["reach"]["gated_iou50"], pair=v["pair_iou50"], score=v["score"]["median_B_minus_A"], band=v["band_short_in_window_median"], gain=v["gain_median"]) for k, v in res["by_stratum"].items()},
                          queue=res["queue"], seconds=res["seconds"], sha256=sha_file(out / "res41.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
