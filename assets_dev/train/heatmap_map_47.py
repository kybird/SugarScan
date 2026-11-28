"""47차 — 열지도 전체로 '후보 목록에 혈당 영역이 없는' 원인 분리 (2026-11-26, 무학습 — 고정 553장 1회 추론).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 12:06 RESUMED(원문):
"47차는 제안 ②. 339장의 혈당 위치가 후보 목록에 못 들어오는 원인을 전체 열지도·상자에서 확인한다. 25차 REF 검출기와 37차와 동일한
EXIF→회색→416 입력·단일 이미지 추론·셀별 상자 디코드·기존 점수/면적 게이트를 사용한다. 데이터는 고정 553장 한 번만 추론하고 339장이
본표, 82장·132장은 비교군으로만 보고한다. 553장 모두의 top1 실제 크롭 SHA·점수·면적과 37차 상위 5 목록 셀·점수·IoU 동치 확인 후
결론을 낸다. 동치가 깨지면 원인을 고쳐 재시도하고 불가능한 경우에만 handoff.
2,704개 셀별 원시 점수·예측 상자와 표시 좌표계의 사람 밴드를 사용한다. 밴드 안 최고 점수와 전역 최고 점수·각 순위, 그리고 중심 위치와
무관하게 IoU>=0.50인 상자의 수와 최고 점수·순위를 구분한다. 339장을 (a) 전체 맵에 IoU>=0.50 상자 0, (b) 그런 상자는 있으나 모두 현재
score/area 게이트 탈락, (c) 게이트까지 통과한 상자가 있으나 기존 상위 5에서 누락으로 나눈다. (c)는 기존 NMS를 정확히 적용해 억제와
목록 제한을 별도로 기록한다. 적용 가능한 경우 (b)의 score/area 사유도 분리. 순위를 고른 가정의 상한으로만 해석, 실제 성능으로 보고
금지. 큰 혈당 숫자와 작은 날짜·시간이 함께 보이는 기존 눈검 사례는 교차 대상에 남기되, 밴드 아래 좌표만으로 날짜로 이름 붙이지
않는다. 예측 크롭의 엄격 포함은 보조로만. 코퍼스별 분모와 결과, 원시/복원 행 해시와 재현 명령, 상태별 대표 이미지 최대 8판이면
된다. 새 학습·전체 2,745장 재추론·리더/앱/게이트 변경·추가 라벨·커밋·푸시 없이 실행. 착수 및 30분 진행은 한 줄 카드 note,
최종 결과 note와 handoff 1회."

하는 일(전부 측정 — 학습·리더·게이트·앱 변경 없음):
- 37차(diag_topk_37.py)와 같은 관문·목록·전처리·선택자(SEL_rank_B_4000.pt)·후보 규칙으로 사람 밴드가 있는 553장만 단일 입력으로 한 번
  추론한다. 셀별 원시 출력(obj·sz 로짓, 열지도·크기)을 npz 로 저장한다.
- 요약 행은 npz 에 든 것만으로 summarize() 가 만든다 — 복원 패스(--restore)가 같은 함수로 다시 만든 행이 원시 행과 글자 단위로
  같아야 한다.
- 동치(553장 전부): top1 실제 크롭 SHA·점수·면적·게이트·원본 상자, 37차 상위 5 목록의 셀·점수·면적·IoU, 중심 순위, 그리고 전체
  셀 산술이 37차 후보 상자와 같은지. 깨지면 결론을 내지 않는다.
- 상태: (a) 전체 맵에 IoU≥0.50 상자 0 / (b) 있으나 모두 게이트 탈락(score 미달만·area 미달만·둘 다·셀마다 다름) / (c) 게이트를
  통과한 상자가 있으나 상위 5 에 없음 — 11차 후보 규칙(열지도 순서·동점 행 우선·체비쇼프 거리 1 이하 건너뜀)을 목록 상한 없이
  그대로 적용해 '억제'(어떤 셀에게) 와 '목록 제한'(몇 번째로 골라지는지) 를 가른다.
- IoU≥0.50 은 37차 저장 행과 같게 4자리 반올림값 기준이다. 모든 '고르면' 수치는 혈당 상자를 고른다는 가정의 상한이다.

사용(assets_dev/train, melotts python -B -u):
  heatmap_map_47.py --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 --rb _diag/reader_budget_20261125
      --rank _diag/rank_ab_20261125 --combo _diag/combo_2x2_20261125 --oracle _diag/oracle_split_20261124
      --topk37 _diag/topk_37_20261125 --out <새 폴더> [--limit N]
  heatmap_map_47.py --restore <그 폴더>      # npz → 요약 행 복원, 원시 행 대조
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import compare_ab_real_path as car
import diagnose_selector_geometry as dsg
import diag_topk_37 as tk
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import GATE_AREA, GATE_SCORE, IN_SIZE, crop_loader_path, crop_pixel_range, frame_tensor, set_deterministic

HERE = Path(__file__).resolve().parent
IOU50 = 0.50
GROUP_ON, GROUP_OUT, GROUP_NONE = "top1 이 혈당 영역", "혈당 후보가 목록 2~5번째(점수에 밀림)", "목록 5개 안에 혈당 영역 후보 없음"
E39, E43, E45 = (HERE / "_diag" / n for n in ("confuse_39_eval_b_20261125", "zoom_43_eval_20261126", "zoom_45_eval_20261126"))


def lines(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def q(vals):
    v = sorted(float(x) for x in vals)
    if not v:
        return dict(n=0)
    return dict(n=len(v), min=round(v[0], 4), p50=round(v[len(v) // 2], 4), p90=round(v[int(round(0.9 * (len(v) - 1)))], 4), max=round(v[-1], 4))


# ── npz 에 든 것만으로 요약을 만드는 순수 함수 — 원시 패스와 복원 패스가 같이 쓴다 ──────────────────────────
def centers(G):
    """셀 중심(letterbox px) — diag_topk_37.candidates 의 (xi + .5) / G * IN_SIZE 를 float32 로."""
    return np.array([(xi + .5) / G * IN_SIZE for xi in range(G)], dtype=np.float32)


def cell_boxes(size, G):
    """전체 셀의 예측 상자(letterbox px)·면적비 — diag_topk_37.candidates 와 같은 float32 산술(cx ∓ w/2).
    면적비는 37차 경로(CUDA 텐서 ÷ 파이썬 정수)와 같게 **역수 곱셈**으로 한다 — PyTorch CUDA 나눗셈은 피제수가 CPU 스칼라면
    역수를 곱하고, numpy 1.26 은 float32 배열 / 173116 을 float64 로 승격한다. 그냥 나누면 6자리 반올림이 후보 2,765칸 중
    2칸에서 37차 저장 값과 어긋났다(2026-11-26 첫 전량 실행의 동치 미통과 원인)."""
    c = centers(G)
    x0, x1 = c[None, :] - size[0] / 2, c[None, :] + size[0] / 2
    y0, y1 = c[:, None] - size[1] / 2, c[:, None] + size[1] / 2
    return x0, y0, x1, y1, (x1 - x0) * (y1 - y0) * (np.float32(1.0) / np.float32(IN_SIZE * IN_SIZE))


def iou_all(X0, Y0, X1, Y1, hb):
    """verify_path_contract_32.box_iou 와 같은 식을 전체 셀에."""
    ix = np.maximum(0.0, np.minimum(X1, hb[2]) - np.maximum(X0, hb[0]))
    iy = np.maximum(0.0, np.minimum(Y1, hb[3]) - np.maximum(Y0, hb[1]))
    inter = ix * iy
    union = (X1 - X0) * (Y1 - Y0) + (hb[2] - hb[0]) * (hb[3] - hb[1]) - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def ranks(heat):
    """diagnose_selector_geometry.scene_boxes 와 같은 순위 — 내림차순·동점은 행 우선."""
    G = heat.shape[0]
    order = np.argsort(-heat.ravel(), kind="stable")
    rank = np.empty(G * G, int)
    rank[order] = np.arange(1, G * G + 1)
    return rank.reshape(G, G), order


def nms_fates(order, rank, G, interest):
    """11차 후보 규칙 그대로 — 열지도 순서로 훑고 이미 고른 셀과 체비쇼프 거리 1 이하인 셀은 건너뜀다. 목록 상한(5) 없이 훈다.
    interest 셀마다 억제되면 억제한 셀(몇 번째로 골란 것·순위), 골라지면 몇 번째인지 남긴다."""
    fates, picked, left = {}, [], set(interest)
    for c in order:
        c = int(c)
        if not left:
            break
        yi, xi = divmod(c, G)
        sup = next((k for k, (px, py) in enumerate(picked, 1) if max(abs(xi - px), abs(yi - py)) <= 1), None)
        if sup is None:
            picked.append((xi, yi))
            if c in left:
                fates[c] = dict(kind="picked", nms_pos=len(picked))
        elif c in left:
            fates[c] = dict(kind="suppressed", by_nms_pos=sup, by_cell=[int(picked[sup - 1][0]), int(picked[sup - 1][1])],
                            by_rank=int(rank[picked[sup - 1][1], picked[sup - 1][0]]))
        left.discard(c)
    return fates


def cell_maps(heat, size, lb, hb):
    """전체 셀의 상자(letterbox·원본 좌표)·면적비·IoU·순위. 원시 패스의 동치 검사와 summarize 가 같이 쓴다."""
    G = heat.shape[0]
    x0, y0, x1, y1, frac = cell_boxes(size, G)
    X0, Y0 = (x0.astype(np.float64) - lb["dx"]) / lb["r"], (y0.astype(np.float64) - lb["dy"]) / lb["r"]
    X1, Y1 = (x1.astype(np.float64) - lb["dx"]) / lb["r"], (y1.astype(np.float64) - lb["dy"]) / lb["r"]
    iou = iou_all(X0, Y0, X1, Y1, hb)
    rank, order = ranks(heat)
    return dict(x0=x0, y0=y0, x1=x1, y1=y1, frac=frac, X0=X0, Y0=Y0, X1=X1, Y1=Y1,
                iou4=np.array([[round(float(v), 4) for v in row] for row in iou]), rank=rank, order=order)   # iou4 = 37차 저장 행의 iou_human 과 같은 4자리


def summarize(heat, size, lb, hb, disp, mp=None):
    """한 장의 요약. heat=(G,G) 열지도, size=(2,G,G) px, lb={r,dx,dy}, hb=사람 밴드(원본 좌표), disp=(H,W)."""
    G = heat.shape[0]
    mp = mp or cell_maps(heat, size, lb, hb)
    x0, y0, x1, y1, frac, iou4, rank, order = mp["x0"], mp["y0"], mp["x1"], mp["y1"], mp["frac"], mp["iou4"], mp["rank"], mp["order"]
    X0, Y0, X1, Y1 = mp["X0"], mp["Y0"], mp["X1"], mp["Y1"]
    r, dx, dy = lb["r"], lb["dx"], lb["dy"]
    hd, fd = heat.astype(np.float64), frac.astype(np.float64)                 # 게이트는 반올림 전 값으로 본다(37차 와 같다)
    s_pass, a_pass = hd >= GATE_SCORE, fd >= GATE_AREA
    gate = s_pass & a_pass
    c = centers(G)
    bx0, by0, bx1, by1 = hb[0] * r + dx, hb[1] * r + dy, hb[2] * r + dx, hb[3] * r + dy
    inside = (c[None, :] >= bx0) & (c[None, :] < bx1) & (c[:, None] >= by0) & (c[:, None] < by1)
    m = iou4 >= IOU50
    flat_heat = heat.ravel()
    gy, gx = divmod(int(order[0]), G)
    out = dict(
        global_best=dict(score=float(heat[gy, gx]), cell=[gx, gy], iou=float(iou4[gy, gx]), fraction=float(frac[gy, gx]), gate=bool(gate[gy, gx])),
        band_cells=dict(n=int(inside.sum()), best_score=None, best_rank=None, best_cell=None, best_iou=None),
        iou50=dict(n=int(m.sum()), n_gate=int((m & gate).sum()), any_score_pass=bool((m & s_pass).any()), any_area_pass=bool((m & a_pass).any()),
                   best_score=None, best_rank=None, best_cell=None, fraction=None, score_pass=None, area_pass=None, gate=None,
                   box_contains_band=None, strict_crop_contains_band=None),
        state=None, b_reason=None, c=None)
    if inside.any():
        idx = np.flatnonzero(inside.ravel())
        b = int(idx[np.argmax(flat_heat[idx])])
        by, bx = divmod(b, G)
        out["band_cells"].update(best_score=float(heat[by, bx]), best_rank=int(rank[by, bx]), best_cell=[bx, by], best_iou=float(iou4[by, bx]))
    if not m.any():
        out["state"] = "a"
        return out
    idx = np.flatnonzero(m.ravel())
    b = int(idx[np.argmax(flat_heat[idx])])
    by, bx = divmod(b, G)
    out["iou50"].update(best_score=float(heat[by, bx]), best_rank=int(rank[by, bx]), best_cell=[bx, by], fraction=float(frac[by, bx]),
                        score_pass=bool(s_pass[by, bx]), area_pass=bool(a_pass[by, bx]), gate=bool(gate[by, bx]),
                        box_contains_band=bool(X0[by, bx] <= hb[0] and Y0[by, bx] <= hb[1] and X1[by, bx] >= hb[2] and Y1[by, bx] >= hb[3]))
    rng = crop_pixel_range(tuple(disp), [float(X0[by, bx]), float(Y0[by, bx]), float(X1[by, bx]), float(Y1[by, bx])])
    out["iou50"]["strict_crop_contains_band"] = bool(rng and rng[0] <= hb[0] and rng[1] <= hb[1] and rng[2] >= hb[2] and rng[3] >= hb[3])
    if out["iou50"]["n_gate"] == 0:
        ps, pa = out["iou50"]["any_score_pass"], out["iou50"]["any_area_pass"]
        out["state"] = "b"
        out["b_reason"] = ("score 미달만" if pa and not ps else "area 미달만" if ps and not pa
                           else "score·area 둘 다 미달" if not ps and not pa else "score·area 통과 셀이 서로 다름")
        return out
    interest = [int(v) for v in np.flatnonzero((m & gate).ravel())]
    fates = nms_fates(order, rank, G, interest)
    kinds = {c_: ("목록 안(1~5번째)" if fates[c_]["kind"] == "picked" and fates[c_]["nms_pos"] <= 5
                  else "목록 제한(6번째 이후)" if fates[c_]["kind"] == "picked" else "억제") for c_ in interest}
    best = min(interest, key=lambda c_: int(rank.ravel()[c_]))       # 점수가 가장 높은 것(동점은 행 우선)
    by, bx = divmod(best, G)
    f = fates[best]
    if f["kind"] == "suppressed":
        f.update(by_score=float(heat[f["by_cell"][1], f["by_cell"][0]]), by_iou=float(iou4[f["by_cell"][1], f["by_cell"][0]]))
    out["state"] = "c"
    out["c"] = dict(cell=[bx, by], score=float(heat[by, bx]), rank=int(rank[by, bx]), fraction=float(frac[by, bx]), kind=kinds[best], n_interest=len(interest),
                    n_by_kind=dict(Counter(kinds.values())), fate=f)
    return out


def restore(out):
    """복원 패스 — npz 에 든 것만으로 요약 행을 다시 만들어 원시 행과 글자 단위로 대조한다(모델을 불러오지 않는다)."""
    out = out.resolve()
    z = np.load(out / "heat_raw.npz", allow_pickle=False)
    raw = lines(out / "rows_raw.jsonl")
    assert len(raw) == len(z["ids"]), (len(raw), len(z["ids"]))
    restored, bad = [], []
    for k, i in enumerate(z["ids"]):
        s = summarize(z["heat"][k], z["size"][k], dict(r=float(z["r"][k]), dx=float(z["dx"][k]), dy=float(z["dy"][k])),
                      [float(v) for v in z["hb"][k]], tuple(int(v) for v in z["disp"][k]))
        line = json.dumps(vpc.jsonable(dict(id=str(i), corpus=str(z["corpus"][k]), letterbox=dict(r=float(z["r"][k]), dx=float(z["dx"][k]), dy=float(z["dy"][k])),
                                           disp=[int(v) for v in z["disp"][k]], hb=[float(v) for v in z["hb"][k]], **s)), ensure_ascii=False)
        restored.append(line)
        if line != json.dumps(raw[k], ensure_ascii=False):
            bad.append(str(i))
    with open(out / "rows_restored.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(restored) + "\n")
    res = dict(n=len(restored), mismatches=bad, passed=not bad, raw_npz_sha256=sha_file(out / "heat_raw.npz"),
               rows_raw_sha256=sha_file(out / "rows_raw.jsonl"), rows_restored_sha256=sha_file(out / "rows_restored.jsonl"))
    write_json(out / "restore.json", res)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res


def selftest():
    """summarize 의 분기 전부를 합성 입력으로 점검한다(모델 없음). G=52, 밴드 셀 (20,20), 기본 셀 상자는 8×8(면적 미달)."""
    G = 52
    lb = dict(r=0.5, dx=100.0, dy=50.0)
    hb = [float(v) for v in ((124 - 100) / 0.5, (140 - 50) / 0.5, (204 - 100) / 0.5, (188 - 50) / 0.5)]

    def mk(peaks, sizes):
        heat = np.zeros((G, G), dtype=np.float32)
        size = np.full((2, G, G), 8.0, dtype=np.float32)
        for (y, x), v in peaks.items():
            heat[y, x] = v
        for (y, x), (w, h) in sizes.items():
            size[0, y, x], size[1, y, x] = w, h
        return heat, size

    big, small = {(20, 20): (80.0, 48.0)}, {(20, 20): (64.0, 32.0)}       # 80×48=0.0222(면적 통과)·64×32=0.0118(면적 미달)·둘 다 IoU≥0.5
    cases = dict(
        on=(mk({(20, 20): 0.9}, big), "c", "목록 안(1~5번째)"),
        limit=(mk({(2, 2): 0.9, (2, 48): 0.8, (48, 2): 0.7, (48, 48): 0.6, (2, 25): 0.5, (20, 20): 0.4}, big), "c", "목록 제한(6번째 이후)"),
        supp=(mk({(19, 19): 0.9, (20, 20): 0.4}, big), "c", "억제"),
        area=(mk({(20, 20): 0.9}, small), "b", "area 미달만"),
        score_only=(mk({(20, 20): 0.1}, big), "b", "score 미달만"),
        both=(mk({(20, 20): 0.1}, small), "b", "score·area 둘 다 미달"),
        diff=(mk({(20, 20): 0.3, (22, 20): 0.2}, {(20, 20): (64.0, 32.0), (22, 20): (80.0, 48.0)}), "b", "score·area 통과 셀이 서로 다름"),
        none=(mk({(5, 5): 0.9}, {}), "a", None))
    res = {}
    for name, ((heat, size), st, lab) in cases.items():
        s = summarize(heat, size, lb, hb, (1000, 1000))
        got = [s["state"], s["c"]["kind"] if s["c"] else s["b_reason"]]
        assert got == [st, lab], (name, got, st, lab)
        res[name] = got
    s = summarize(*cases["supp"][0], lb, hb, (1000, 1000))
    assert s["c"]["fate"]["by_nms_pos"] == 1 and s["c"]["fate"]["by_cell"] == [19, 19] and 0 < s["c"]["fate"]["by_iou"] < 0.5, s["c"]
    assert summarize(*cases["limit"][0], lb, hb, (1000, 1000))["c"]["fate"]["nms_pos"] == 6
    assert summarize(*cases["on"][0], lb, hb, (1000, 1000))["iou50"]["strict_crop_contains_band"] is True
    print("selftest", json.dumps(res, ensure_ascii=False), flush=True)
    return res


def analyse(rows, groups):
    """세 군(82·132·339) × 코퍼스 — 상태 분포·점수·순위. (c) 의 억제/목록 제한은 셀 단위와 사진 단위 둘 다 적는다."""
    res = {}
    for g in (GROUP_ON, GROUP_OUT, GROUP_NONE):
        rs = [r for r in rows if groups[r["id"]]["group"] == g]
        cs = [r for r in rs if r["state"] == "c"]
        nb = lambda v: sum(r["iou50"][v] is True for r in rs)
        res[g] = dict(
            n=len(rs), by_corpus=dict(Counter(r["corpus"] for r in rs)),
            state=dict(Counter(r["state"] for r in rs)),
            state_by_corpus={c: dict(sorted(Counter(r["state"] for r in rs if r["corpus"] == c).items())) for c in ("datumo", "dc238")},
            state_label={k: v for k, v in sorted(Counter((r["state"] + ("" if r["state"] != "b" else ":" + r["b_reason"]) if r["state"] != "c" else "c:" + r["c"]["kind"]) for r in rs).items())},
            band_cells_n=q([r["band_cells"]["n"] for r in rs]),
            band_best_score=q([r["band_cells"]["best_score"] for r in rs if r["band_cells"]["best_score"] is not None]),
            band_best_rank=q([r["band_cells"]["best_rank"] for r in rs if r["band_cells"]["best_rank"] is not None]),
            global_best_score=q([r["global_best"]["score"] for r in rs]),
            ratio_band_over_global=q([r["band_cells"]["best_score"] / max(1e-12, r["global_best"]["score"]) for r in rs if r["band_cells"]["best_score"] is not None]),
            iou50_n=dict(sorted(Counter("0" if r["iou50"]["n"] == 0 else "1" if r["iou50"]["n"] == 1 else "2~5" if r["iou50"]["n"] <= 5
                                        else "6~20" if r["iou50"]["n"] <= 20 else "21~100" if r["iou50"]["n"] <= 100 else "101+" for r in rs).items())),
            iou50_best_score=q([r["iou50"]["best_score"] for r in rs if r["iou50"]["best_score"] is not None]),
            iou50_best_rank=q([r["iou50"]["best_rank"] for r in rs if r["iou50"]["best_rank"] is not None]),
            iou50_best_fraction=q([r["iou50"]["fraction"] for r in rs if r["iou50"]["fraction"] is not None]),
            iou50_n_gate=dict(sorted(Counter(str(min(r["iou50"]["n_gate"], 6)) + ("+" if r["iou50"]["n_gate"] >= 6 else "") for r in rs).items())),
            aux_box_contains_band=nb("box_contains_band"), aux_strict_crop_contains_band=nb("strict_crop_contains_band"),
            b_reason=dict(sorted(Counter(r["b_reason"] for r in rs if r["state"] == "b").items())),
            b_best_score=q([r["iou50"]["best_score"] for r in rs if r["state"] == "b"]),
            b_best_fraction=q([r["iou50"]["fraction"] for r in rs if r["state"] == "b"]),
            c=dict(n=len(cs), by_kind=dict(sorted(Counter(r["c"]["kind"] for r in cs).items())),
                   cell_level_kinds=dict(sum((Counter(r["c"]["n_by_kind"]) for r in cs), Counter())),
                   picked_nms_pos=dict(sorted(Counter(r["c"]["fate"]["nms_pos"] for r in cs if r["c"]["fate"]["kind"] == "picked").items())),
                   suppressed_by_nms_pos=dict(sorted(Counter(r["c"]["fate"]["by_nms_pos"] for r in cs if r["c"]["fate"]["kind"] == "suppressed").items())),
                   suppressed_by_iou=dict(sorted(Counter(("0" if r["c"]["fate"]["by_iou"] == 0 else "0<IoU<0.5" if r["c"]["fate"]["by_iou"] < 0.5 else "IoU≥0.5") for r in cs if r["c"]["fate"]["kind"] == "suppressed").items())),
                   suppressed_by_score=q([r["c"]["fate"]["by_score"] for r in cs if r["c"]["fate"]["kind"] == "suppressed"]),
                   c_best_score=q([r["c"]["score"] for r in cs]), c_best_rank=q([r["c"]["rank"] for r in cs]), n_interest=q([r["c"]["n_interest"] for r in cs]),
                   ids=[r["id"] for r in cs]))
    return res


def eye_check_cross(rows, groups):
    """39/43/45차 봉인된 눈검 큐 중 사람 밴드가 있는 사진 — REF 553 기준 군·상태(교차 대상). 위치 이름은 좌표 이름만 쓴다."""
    by = {r["id"]: r for r in rows}
    out = {}
    for tag, folder in (("39", E39), ("43", E43), ("45", E45)):
        p = folder / "queue" / "manifest_sealed.json"
        if not p.exists():
            continue
        ids = [x["id"] for x in json.loads(p.read_text(encoding="utf-8"))["rows"] if x["id"] in by]
        out[tag] = dict(n_with_band=len(ids), by_group_state=dict(sorted(Counter(
            groups[i]["group"][:6] + "·" + (by[i]["state"] + (":" + by[i]["b_reason"] if by[i]["state"] == "b" else ":" + by[i]["c"]["kind"] if by[i]["state"] == "c" else "")) for i in ids).items())),
            rows=[dict(id=i, group=groups[i]["group"], state=by[i]["state"], b_reason=by[i]["b_reason"], c_kind=by[i]["c"]["kind"] if by[i]["c"] else None) for i in ids])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("three", "run", "rb", "rank", "combo", "oracle", "topk37", "out"):
        ap.add_argument(f"--{a}", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사 — 코퍼스마다 앞 N장만")
    ap.add_argument("--restore", type=Path, help="npz → 요약 행 복원·원시 행 대조(다른 인자 없이)")
    ap.add_argument("--selftest", action="store_true", help="summarize 분기 전부를 합성 입력으로 점검(다른 인자 없이)")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.restore:
        restore(args.restore)
        return
    for a in ("three", "run", "rb", "rank", "combo", "oracle", "topk37", "out"):
        if getattr(args, a) is None:
            ap.error(f"--{a} 이 필요하다")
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
    sel_path = args.rank / "ckpt" / "SEL_rank_B_4000.pt"
    t37 = json.loads((args.topk37 / "topk37.json").read_text(encoding="utf-8"))["hash_bindings"]
    same = dict(selector_B_sha256=sha_file(sel_path) == t37["selector_B_sha256"],
                rows_datumo_sha256=sha_file(args.topk37 / "rows_datumo.jsonl") == t37["rows_datumo_sha256"],
                rows_dc238_sha256=sha_file(args.topk37 / "rows_dc238.jsonl") == t37["rows_dc238_sha256"],
                diag_topk_37_sha256=sha_file(HERE / "diag_topk_37.py") == t37["script_sha256"],
                diagnose_selector_geometry_sha256=sha_file(HERE / "diagnose_selector_geometry.py") == t37["diagnose_selector_geometry_sha256"],
                score_w_real_sha256=sha_file(HERE / "score_w_real.py") == t37["score_w_real_sha256"])
    gate = dict(selector_B_sha_ok=sha_file(sel_path) == combo["model"]["sels"]["B"],
                oracle_rows_sha_ok=(sha_file(args.oracle / "rows_oracle.jsonl")
                                    == json.loads((args.oracle / "oracle_split.json").read_text(encoding="utf-8-sig"))["hash_bindings"]["rows_oracle_sha256"]),
                thresholds_equal=(GATE_SCORE == sw.ers.CONF_GATE and GATE_AREA == sw.ers.MIN_FRAC),
                same_as_37=same)
    gate["passed"] = bool(gate["selector_B_sha_ok"] and gate["oracle_rows_sha_ok"] and gate["thresholds_equal"]
                          and same["selector_B_sha256"] and same["rows_datumo_sha256"] and same["rows_dc238_sha256"])
    write_json(out / "gate.json", dict(round16=g, assets=gate, selector_B_sha256=sha_file(sel_path), device=dev))
    print(f"gate {json.dumps(dict(passed=gate['passed'], same_as_37=same, device=dev), ensure_ascii=False)}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 (gate.json 참조)")
    sel = sw.d3.load_sel(sel_path)
    photos, counts, mism, missing = sw.build_lists(ctx["fz"], None)
    assert not mism and not missing and len(photos) == 2745, (len(photos), bool(mism), bool(missing))
    orow = {r["id"]: r for r in lines(args.oracle / "rows_oracle.jsonl") if r["limit"]}
    assert len(orow) == 553, len(orow)
    photos = [p for p in photos if p["id"] in orow]
    assert len(photos) == 553, len(photos)
    if args.limit:
        photos = [p for p in photos if p["corpus"] == "datumo"][:args.limit] + [p for p in photos if p["corpus"] == "dc238"][:args.limit]
    assert not sw.verify_images(photos), "사진 SHA 가 기록과 다른 것이 있다"
    r37 = {r["id"]: r for c in ("datumo", "dc238") for r in lines(args.topk37 / f"rows_{c}.jsonl")}
    groups, rows, bad = {}, [], []
    raw = dict(obj=[], sz=[], heat=[], size=[], r=[], dx=[], dy=[], hb=[], disp=[], ids=[], corpus=[])
    with torch.no_grad():
        for k, p in enumerate(photos, 1):
            arr, _meta = sw.load_display(p["path"])
            x, r, dx, dy = frame_tensor(arr)
            H, W = arr.shape[:2]
            obj, sz = sel(x.unsqueeze(0).to(dev))
            row = r37[p["id"]]
            hb = [float(v) for v in row["human_band_box"]]
            g_lb = [hb[0] * r + dx, hb[1] * r + dy, hb[2] * r + dx, hb[3] * r + dy]
            pb = car.predict_box(obj, sz)                               # 실제 경로 그대로(37차 collect 와 같은 호출)
            pbo = car.letterbox_to_original(pb["lbx"], r, dx, dy)
            pc = crop_loader_path(arr, pbo)
            pcs = tk.tensor_sha(pc) if pc is not None else None
            cands, ref = tk.candidates(obj, sz, g_lb)                   # 37차 후보 규칙 그대로
            heat = torch.sigmoid(obj[0, 0]).cpu().numpy()
            size = (torch.sigmoid(sz[0]).cpu().numpy() * IN_SIZE).astype(np.float32)
            lb = dict(r=float(r), dx=float(dx), dy=float(dy))
            mp = cell_maps(heat, size, lb, hb)
            A4 = (mp["x0"], mp["y0"], mp["x1"], mp["y1"])

            def o(yi, xi):                                              # 전체 셀 산술로 만든 원본 좌표 상자(letterbox_to_original 과 같은 식)
                return [(float(A4[0][yi, xi]) - dx) / r, (float(A4[1][yi, xi]) - dy) / r, (float(A4[2][yi, xi]) - dx) / r, (float(A4[3][yi, xi]) - dy) / r]
            ok = dict(
                top1_crop_sha=pcs == row["top1_actual"]["crop_sha256"],
                top1_score=round(pb["score"], 5) == row["top1_actual"]["score"],
                top1_fraction=round(pb["fraction"], 6) == row["top1_actual"]["fraction"],
                top1_gate=bool(pb["score"] >= GATE_SCORE and pb["fraction"] >= GATE_AREA) == row["top1_actual"]["gate_pass"],
                top1_box=[round(v, 2) for v in pbo] == row["top1_actual"]["orig_box"],
                top1_is_first_cand=list(pb["cell"]) == list(cands[0]["cell"]),
                list_cells=[list(c["cell"]) for c in cands] == [list(c["cell"]) for c in row["cands"]],
                list_score=[round(c["score"], 6) for c in cands] == [c["score"] for c in row["cands"]],
                list_fraction=[round(c["fraction"], 6) for c in cands] == [c["fraction"] for c in row["cands"]],
                list_iou=[round(float(vpc.box_iou(car.letterbox_to_original(c["lbx"], r, dx, dy), hb)), 4) for c in cands] == [c["iou_human"] for c in row["cands"]],
                ref_ranks=[ref["gt_cell_rank"], ref["best_rank_within_1cell"]] == [row["ref"]["gt_cell_rank"], row["ref"]["best_rank_within_1cell"]],
                allcell_box=all([float(a[c["cell"][1], c["cell"][0]]) for a in A4] == c["lbx"] for c in cands),
                allcell_heat=all(float(heat[c["cell"][1], c["cell"][0]]) == c["score"] for c in cands),
                allcell_fraction=all(round(float(mp["frac"][c["cell"][1], c["cell"][0]]), 6) == rc["fraction"] for c, rc in zip(cands, row["cands"])),
                allcell_orig=all([round(v, 2) for v in o(c["cell"][1], c["cell"][0])] == rc["orig_box"] for c, rc in zip(cands, row["cands"])),
                allcell_iou=all(float(mp["iou4"][c["cell"][1], c["cell"][0]]) == rc["iou_human"] for c, rc in zip(cands, row["cands"])))
            if not all(ok.values()):
                bad.append(dict(id=p["id"], failed=sorted(k2 for k2, v in ok.items() if not v)))
            s = summarize(heat, size, lb, hb, (H, W), mp)
            groups[p["id"]] = dict(group=(GROUP_ON if row["cands"][0]["iou_human"] >= IOU50 else
                                          GROUP_OUT if any(c["iou_human"] >= IOU50 for c in row["cands"][1:]) else GROUP_NONE),
                                   gt=row["gt"], corpus=p["corpus"], outcome=row["top1_actual"]["outcome"])
            rows.append(dict(id=p["id"], corpus=p["corpus"], letterbox=lb, disp=[int(H), int(W)], hb=hb, **s))
            raw["obj"].append(obj[0].float().cpu().numpy())
            raw["sz"].append(sz[0].float().cpu().numpy())
            raw["heat"].append(heat)
            raw["size"].append(size)
            for a in ("r", "dx", "dy"):
                raw[a].append(float({"r": r, "dx": dx, "dy": dy}[a]))
            raw["hb"].append(hb)
            raw["disp"].append([int(H), int(W)])
            raw["ids"].append(p["id"])
            raw["corpus"].append(p["corpus"])
            if k % 100 == 0:
                print(f"  {k}/{len(photos)} {round(time.perf_counter() - t0, 1)}s", flush=True)
    np.savez(out / "heat_raw.npz", obj=np.array(raw["obj"], dtype=np.float32), sz=np.array(raw["sz"], dtype=np.float32),
             heat=np.array(raw["heat"], dtype=np.float32), size=np.array(raw["size"], dtype=np.float32),
             r=np.array(raw["r"], dtype=np.float64), dx=np.array(raw["dx"], dtype=np.float64), dy=np.array(raw["dy"], dtype=np.float64),
             hb=np.array(raw["hb"], dtype=np.float64), disp=np.array(raw["disp"], dtype=np.int64), ids=np.array(raw["ids"]), corpus=np.array(raw["corpus"]))
    with open(out / "rows_raw.jsonl", "w", encoding="utf-8") as f:
        for r_ in rows:
            f.write(json.dumps(vpc.jsonable(r_), ensure_ascii=False) + "\n")
    parity = dict(n=len(rows), failed=bad, passed=not bad and (len(rows) == 553 or args.limit > 0), smoke=bool(args.limit),
                  groups=dict(Counter(v["group"] for v in groups.values())))
    write_json(out / "parity.json", parity)
    write_json(out / "groups.json", groups)
    print("parity", json.dumps(dict(n=parity["n"], passed=parity["passed"], failed=bad[:5], groups=parity["groups"]), ensure_ascii=False), flush=True)
    if bad:
        raise SystemExit(2)
    res = dict(
        scope="47차 — 열지도 전체로 '후보 목록에 혈당 영역이 없는' 원인 분리(고정 553장 1회 추론, 무학습)", n=len(rows), smoke=bool(args.limit),
        groups=dict(Counter(v["group"] for v in groups.values())), gate_passed=True, parity=dict(n=len(rows), failed=0, passed=True),
        analysis=analyse(rows, groups), eye_check_cross=eye_check_cross(rows, groups),
        limits=["게이트를 통과한 혈당 상자의 수·순위는 혈당 상자를 고른다는 가정의 상한이다 — 실제 성능이 아니다.",
                "본표는 37차 저장 행의 목록 분리로 '목록 5개 안에 혈당 영역 후보 없음' 인 339장이고, 82장·132장은 비교군이다 — 오확정 전체의 원인 분포가 아니다.",
                "사람 밴드가 있는 553장(Datumo 346·DC238 207)만이다.",
                "IoU≥0.50 은 37차 저장 행과 같게 4자리 반올림값 기준이고, '밴드 안 셀' 은 셀 중심이 사람 밴드에 드는 셀이다 — 두 지표는 다르다.",
                "'억제' 는 11차 후보 규칙(열지도 순서·동점 행 우선·체비쇼프 거리 1 이하 건너뜀)을 목록 상한 없이 적용한 결과이고, '목록 제한' 은 그 규칙대로 골라지는 순서가 6번째 이후인 것이다.",
                "top1 상자의 위치를 날짜·시간 줄로 이름 붙이지 않았다 — 이 자는 좌표·점수만 본다.",
                "상자가 사람 밴드를 담는지·실제 크롭이 사람 밴드를 엄격히 담는지는 보조 지표다."],
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), raw_npz_sha256=sha_file(out / "heat_raw.npz"), rows_raw_sha256=sha_file(out / "rows_raw.jsonl"),
                           groups_sha256=sha_file(out / "groups.json"), selector_B_sha256=sha_file(sel_path),
                           t37_rows_datumo_sha256=sha_file(args.topk37 / "rows_datumo.jsonl"), t37_rows_dc238_sha256=sha_file(args.topk37 / "rows_dc238.jsonl"),
                           oracle_rows_sha256=sha_file(args.oracle / "rows_oracle.jsonl")),
        seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "heatmap47.json", res)
    a = res["analysis"]
    for gname in (GROUP_NONE, GROUP_OUT, GROUP_ON):
        v = a[gname]
        print(f"== {gname}: n {v['n']} {v['by_corpus']} | 상태 {v['state']} | 코퍼스별 {v['state_by_corpus']}")
        print(f"   라벨 {v['state_label']}")
        print(f"   밴드 안 셀 수 {v['band_cells_n']} | 밴드 안 최고 점수 {v['band_best_score']} | 밴드 안 최고 순위 {v['band_best_rank']} | 전역 최고 {v['global_best_score']} | 비 {v['ratio_band_over_global']}")
        print(f"   IoU≥0.50 상자 수 {v['iou50_n']} | 최고 점수 {v['iou50_best_score']} | 최고 순위 {v['iou50_best_rank']} | 면적 {v['iou50_best_fraction']} | 게이트 통과 수 {v['iou50_n_gate']} | 보조(상자 포함 {v['aux_box_contains_band']}·크롭 엄격 포함 {v['aux_strict_crop_contains_band']})")
        print(f"   b 사유 {v['b_reason']} | (b 최고 점수 {v['b_best_score']}·면적 {v['b_best_fraction']}) | c {json.dumps(v['c'], ensure_ascii=False)[:600]}")
    print("eye", json.dumps({k: v["by_group_state"] for k, v in res["eye_check_cross"].items()}, ensure_ascii=False))
    print("seconds", res["seconds"], "| out", out / "heatmap47.json", sha_file(out / "heatmap47.json")[:16])


if __name__ == "__main__":
    main()
