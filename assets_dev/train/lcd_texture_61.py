"""61차 — 합성기 LCD 평탄부의 공간적으로 상관된 미세 질감이 실촬보다 약한가를 잰다 (2026-11-27, 1단계: 학습 없음).

지시(Codex 2026-11-27 08:39:59 RESUMED — 10:16 RESUMED 가 그대로 재확인, 원문은 카드): 57차 공통 기하 칸의 실촬과 보호 합성을 고정
진단 표본으로 쓴다. 무채색 검출 입력 416 을 같은 절차로 복원하고(실촬: sw.load_display→letterbox, 합성: pool.gray→letterbox ==
pool.frames_u8), 밴드 안에서 8×8 타일을 고정 격자로 뽑아 로컬 평면을 제거한 잔차 RMS 와 한 픽셀 수평·수직 지연 상관을 잰다.
타일 중 로컬 평면 제거 전 밝기 p90−p10 이 낮은 순서 하위 25% 를 같은 규칙으로 써서 획·강한 경계 영향을 줄인다. 표본 키·타일
규칙·중복 제외·짝 구간·적격 n·판정 규칙은 숫자를 보기 전에 봉인한다(prereg61.json). 색상 자체나 이진화로 인한 디더링이라고
단정하지 않는다. 원본 회색의 밴드 영역과 416 결과를 함께 보존해 어느 해상도에서 관찰한 값인지 명시한다.

순서: --selftest → --seal → (--smoke 연기 검사: --seal --smoke → --run --smoke, 별도 폴더) → --run.
모델 추론 0, 학습 0 — 실촬 픽셀은 측정·보존에만 쓴다(학습 입력으로 만들지 않는다).

사용(assets_dev/train):
  melotts python -B -u lcd_texture_61.py --selftest
  melotts python -B -u lcd_texture_61.py --seal --scoregap57 _diag/scoregap57_20261126 --pool _diag/scale_pool_20261123 --out <폴더>
  melotts python -B -u lcd_texture_61.py --run  --scoregap57 _diag/scoregap57_20261126 --heat47 _diag/heatmap_47_b_20261126 --pool _diag/scale_pool_20261123 --out <폴더>
"""
import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
TILE = 8                                                  # 타일 한 변(px) — 지시값
KEEP_FRAC = 0.25                                          # p90−p10 하위 25% — 지시값
DOMAINS = ("datumo", "dc238", "synth")
METRICS = ("rms", "acx", "acy")
MIN_DOMAIN_N = 16                                         # 도메인별 적격 최소 장면 수 — 지시값
MIN_CELL_SIDE = 3                                         # 칸 평가에 필요한 각 변 장면 수
MIN_EVALUABLE_CELLS = 4                                   # '과반'이 의미 있으려면 평가 칸 수
BOOT_N = 2000
BOOT_SEED = 20261127
NATIVE_MARGIN_PX = 16
MAX_PANELS = 6
PANELS_PER_DOMAIN = 2
CYAN, GREEN, GRAY = (0, 255, 255), (0, 255, 0), (150, 150, 150)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_u8(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


def jsonable(v):
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return jsonable(v.tolist())
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def h61(tag, domain, key):
    return hashlib.sha256(f"61|{tag}|{domain}|{key}".encode("utf-8")).hexdigest()


# ── 타일·지표 ───────────────────────────────────────────────────────────────
_U = np.tile(np.arange(TILE, dtype=np.float64) - (TILE - 1) / 2, (TILE, 1))
_V = _U.T.copy()
_UU = float((_U ** 2).sum())


def inner_box(rect):
    """실수 사각형 안에 온전히 드는 픽셀 범위 [x0,x1)×[y0,y1) — 시작 올림·끝 내림. 타일 하나도 안 들면 None."""
    x0, y0, x1, y1 = math.ceil(rect[0]), math.ceil(rect[1]), math.floor(rect[2]), math.floor(rect[3])
    return (x0, y0, x1, y1) if x1 - x0 >= TILE and y1 - y0 >= TILE else None


def tile_origins(box):
    """고정 격자 — 밴드 안쪽 픽셀 범위의 좌상단 모서리에 맞춘 8px 격자. 밴드 밖으로 나가거나 겹치는 타일은 없다."""
    x0, y0, x1, y1 = box
    return [(x0 + TILE * i, y0 + TILE * j) for j in range((y1 - y0) // TILE) for i in range((x1 - x0) // TILE)]


def tile_metrics(t):
    """t=(8,8). 로컬 평면(최소제곱 a+b·x+c·y)을 빼고 — 잔차 RMS, 1px 지연 상관(수평·수직, 잔차 제곱합으로 정규화), 원값 통계."""
    a = float(t.mean())
    b = float((t * _U).sum() / _UU)
    c = float((t * _V).sum() / _UU)
    r = t - a - b * _U - c * _V
    ss = float((r ** 2).sum())
    p90, p10 = np.percentile(t, [90, 10])
    d = dict(rng10=float(p90 - p10), mean=a, plane_grad=float(math.hypot(b, c)), rms=float(math.sqrt(ss / t.size)))
    d["acx"] = float((r[:, :-1] * r[:, 1:]).sum() / ss) if ss > 0 else None
    d["acy"] = float((r[:-1, :] * r[1:, :]).sum() / ss) if ss > 0 else None
    z = t - a
    sz = float((z ** 2).sum())
    d["acx_raw"] = float((z[:, :-1] * z[:, 1:]).sum() / sz) if sz > 0 else None
    d["acy_raw"] = float((z[:-1, :] * z[1:, :]).sum() / sz) if sz > 0 else None
    return d


def tile_table(gray, box):
    """밴드 안쪽 픽셀 범위의 8×8 타일 전부를 한 번에 계산한다 — 행 우선 순서는 tile_origins 와 같다. 지표 정의는 tile_metrics 와 같다."""
    x0, y0, x1, y1 = box
    nx, ny = (x1 - x0) // TILE, (y1 - y0) // TILE
    t = gray[y0:y0 + ny * TILE, x0:x0 + nx * TILE].astype(np.float64).reshape(ny, TILE, nx, TILE).transpose(0, 2, 1, 3).reshape(ny * nx, TILE, TILE)
    mean = t.mean(axis=(1, 2))
    b = np.einsum("kij,ij->k", t, _U) / _UU
    c = np.einsum("kij,ij->k", t, _V) / _UU
    r = t - mean[:, None, None] - b[:, None, None] * _U[None] - c[:, None, None] * _V[None]
    z = t - mean[:, None, None]
    ss, sz = (r ** 2).sum(axis=(1, 2)), (z ** 2).sum(axis=(1, 2))
    safe = lambda num, den: np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    p90, p10 = np.percentile(t, 90, axis=(1, 2)), np.percentile(t, 10, axis=(1, 2))
    return dict(x=x0 + np.tile(np.arange(nx) * TILE, ny), y=y0 + np.repeat(np.arange(ny) * TILE, nx), rng10=p90 - p10, mean=mean,
                plane_grad=np.hypot(b, c), rms=np.sqrt(ss / (TILE * TILE)),
                acx=safe((r[:, :, :-1] * r[:, :, 1:]).sum(axis=(1, 2)), ss), acy=safe((r[:, :-1, :] * r[:, 1:, :]).sum(axis=(1, 2)), ss),
                acx_raw=safe((z[:, :, :-1] * z[:, :, 1:]).sum(axis=(1, 2)), sz), acy_raw=safe((z[:, :-1, :] * z[:, 1:, :]).sum(axis=(1, 2)), sz))


def scene_metrics(gray, rect, keep_tiles=False):
    """gray=u8 2차원, rect=그 회색 좌표계의 밴드 사각형. 타일별 지표 + 하위 25% 선택 + 장면 요약(유지 타일의 중앙값·사분위)."""
    box = inner_box(rect)
    if box is not None:                                     # 밴드가 회색 밖으로 삐져나온 부분은 자른다(음수 slice 방지)
        h, w = gray.shape
        box = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
        if box[2] - box[0] < TILE or box[3] - box[1] < TILE:
            box = None
    if box is None:
        return dict(box=None, n_tiles=0, n_kept=0, thr_rng10=None,
                    summary={**{k + sfx: (0 if sfx == "_n" else None) for k in METRICS for sfx in ("_median", "_p25", "_p75", "_n")}, "flat_kept": False}, tiles=[])
    tb = tile_table(gray, box)
    thr = float(np.quantile(tb["rng10"], KEEP_FRAC))
    kept = tb["rng10"] <= thr
    s = {}
    for k in METRICS:
        v = tb[k][kept]
        v = v[np.isfinite(v)]
        s[k + "_median"] = float(np.median(v)) if v.size else None
        s[k + "_p25"], s[k + "_p75"] = (float(np.percentile(v, 25)), float(np.percentile(v, 75))) if v.size else (None, None)
        s[k + "_n"] = int(v.size)
    s["flat_kept"] = bool(s["rms_n"] and s["acx_n"] == 0 and s["rms_median"] == 0.0)
    if s["flat_kept"]:                                      # 유지 타일 잔차가 전부 0 이면 상관은 0/0 — 값 대신 0 으로 둔다(봉인 규칙, 양 도메인 공통)
        for k in ("acx", "acy"):
            s[k + "_median"], s[k + "_p25"], s[k + "_p75"] = 0.0, 0.0, 0.0
    out = dict(box=list(box), n_tiles=int(kept.size), n_kept=int(kept.sum()), thr_rng10=thr, summary=s)
    out["tiles"] = ([dict(x=int(tb["x"][k]), y=int(tb["y"][k]), kept=bool(kept[k]), **{f: (None if f in ("acx", "acy", "acx_raw", "acy_raw") and not np.isfinite(tb[f][k]) else float(tb[f][k]))
                                                                                     for f in ("rng10", "mean", "plane_grad", "rms", "acx", "acy", "acx_raw", "acy_raw")})
                     for k in range(kept.size)] if keep_tiles else [])
    return out


def boot_gap(a, b, seed):
    """a=실촬 장면 값, b=합성 장면 값(None 제거). 격차 = median(a) − median(b), 장면 단위 재표본 2.5·97.5 백분율 구간과 방향 분류."""
    a = np.array([v for v in a if v is not None], dtype=np.float64)
    b = np.array([v for v in b if v is not None], dtype=np.float64)
    if a.size < MIN_CELL_SIDE or b.size < MIN_CELL_SIDE:
        return None
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, a.size, (BOOT_N, a.size))
    ib = rng.integers(0, b.size, (BOOT_N, b.size))
    gaps = np.median(a[ia], axis=1) - np.median(b[ib], axis=1)
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    cls = "support" if lo > 0 else "oppose" if hi < 0 else "inconclusive"
    return dict(n_real=int(a.size), n_synth=int(b.size), gap=float(np.median(a) - np.median(b)), lo=float(lo), hi=float(hi),
                p_real_higher=float((gaps > 0).mean()), cls=cls, median_real=float(np.median(a)), median_synth=float(np.median(b)))


def boot_seed(domain, cell, metric, res):
    return BOOT_SEED + int(hashlib.sha256(f"61b|{domain}|{cell}|{metric}|{res}".encode("utf-8")).hexdigest()[:8], 16) % (2 ** 30)


# ── 셀프테스트 ─────────────────────────────────────────────────────────────
def decide(cells, n_gate_passed):
    """봉인된 판정 규칙 그대로. cells = 칸별 행(domain·metric·res·boot). 416 지표만 판정에 쓴다."""
    verdict = {}
    for d in ("datumo", "dc238"):
        ev = {m: [c for c in cells if c["domain"] == d and c["metric"] == m and c["res"] == "416" and c["boot"] is not None] for m in METRICS}
        n = {m: len(ev[m]) for m in METRICS}
        cnt = {m: dict(support=sum(c["boot"]["cls"] == "support" for c in ev[m]), oppose=sum(c["boot"]["cls"] == "oppose" for c in ev[m]),
                       inconclusive=sum(c["boot"]["cls"] == "inconclusive" for c in ev[m])) for m in METRICS}
        enough = all(v >= MIN_EVALUABLE_CELLS for v in n.values())
        verdict[d] = dict(n_evaluable=n, counts=cnt, enough_cells=enough,
                          rms_majority_support_no_oppose=bool(enough and n["rms"] and cnt["rms"]["support"] > n["rms"] / 2 and cnt["rms"]["oppose"] == 0),
                          lag_majority_support=bool(enough and any(n[m] and cnt[m]["support"] > n[m] / 2 for m in ("acx", "acy"))),
                          rms_majority_oppose=bool(enough and n["rms"] and cnt["rms"]["oppose"] > n["rms"] / 2))
    if not n_gate_passed:
        return "insufficient_n", verdict
    if all(verdict[d]["rms_majority_support_no_oppose"] and verdict[d]["lag_majority_support"] for d in verdict):
        return "learn", verdict
    if any(verdict[d]["rms_majority_oppose"] for d in verdict):
        return "other_direction", verdict
    return "insufficient_evidence", verdict


def selftest():
    """규칙 fixture — 측정 전에 전부 참이어야 한다."""
    res = {}
    # (1) 안쪽 픽셀 범위·고정 격자
    box = inner_box([10.3, 20.6, 50.3, 76.9])
    assert box == (11, 21, 50, 76), box
    org = tile_origins(box)
    assert len(org) == 4 * 6 and all(ox + TILE <= 50 and oy + TILE <= 76 and ox >= 11 and oy >= 21 for ox, oy in org)
    assert org[0] == (11, 21) and org[1] == (19, 21) and org[4] == (11, 29), org[:5]
    assert inner_box([0, 0, 40, 7]) is None and inner_box([0, 0, 7, 40]) is None and inner_box([0, 0, 40, 40]) == (0, 0, 40, 40)
    assert len(tile_origins((0, 0, 40, 40))) == 25 and len(tile_origins((0, 0, 40, 39))) == 5 * 4      # 39px 높이의 남는 7px 은 버린다
    res["grid"] = "ok"
    # (2) 평탄 타일 — RMS 0, 지연 상관 없음(None)
    m = tile_metrics(np.full((TILE, TILE), 97.0))
    assert m["rms"] == 0 and m["acx"] is None and m["acy"] is None and m["rng10"] == 0 and m["plane_grad"] == 0
    sc = scene_metrics(np.full((60, 60), 97, np.uint8), [2.4, 3.2, 50.7, 52.1])
    assert sc["n_tiles"] > 0 and sc["n_kept"] == sc["n_tiles"] and sc["summary"]["rms_median"] == 0
    assert sc["summary"]["acx_median"] == 0.0 and sc["summary"]["acy_median"] == 0.0 and sc["summary"]["flat_kept"] is True    # 잔차 전부 0 → 상관은 0 으로
    assert scene_metrics(np.full((60, 60), 97, np.uint8), [2.4, 3.2, 30.7, 9.1])["box"] is None     # 안쪽 높이 5px — 타일 없음
    res["flat"] = "ok"
    # (3) 평면 + 독립 잡음 — 기울기 복원, 평면을 더해도 잔차 지표 불변, 지연 상관≈0
    rng = np.random.default_rng(61)
    noise = rng.normal(0, 5.0, (TILE, TILE))
    m1, m2, mp = tile_metrics(noise), tile_metrics(noise + 120.0), tile_metrics(noise + 3.0 * _U - 2.0 * _V)
    pure = tile_metrics(3.0 * _U - 2.0 * _V + 120.0)
    assert abs(pure["plane_grad"] - math.hypot(3.0, 2.0)) < 1e-9 and pure["rms"] == 0          # 순수 평면 — 기울기 복원·잔차 0
    assert all(abs(m1[k] - mp[k]) < 1e-9 and abs(m1[k] - m2[k]) < 1e-9 for k in ("rms", "acx", "acy")), "평면/평균을 더했는데 잔차 지표가 바뀌었다"
    assert abs(m1["rms"] - 5.0) < 1.0 and abs(m1["acx"]) < 0.35 and abs(m1["acy"]) < 0.35, m1
    res["iid"] = "ok"
    # (4) 가로로 상관된 잡음(두 열씩 같은 값)·세로로 상관된 잡음(두 행씩)
    mh = tile_metrics(np.repeat(rng.normal(0, 4.0, (TILE, TILE // 2)), 2, axis=1))
    mv = tile_metrics(np.repeat(rng.normal(0, 4.0, (TILE // 2, TILE)), 2, axis=0))
    assert mh["acx"] > 0.35 and mv["acy"] > 0.35 and mh["acx"] > mh["acy"] and mv["acy"] > mv["acx"], (mh["acx"], mh["acy"], mv["acx"], mv["acy"])
    res["correlated"] = "ok"
    # (5) 선택 규칙 — 밝은 띠가 지나는 타일은 p90−p10 이 커서 제외, 64타일 중 하위 25% = 16개만 남고 전부 띠 왼쪽
    img = rng.integers(0, 56, (64, 64)).astype(np.uint8)
    img[:, 40:44] = (img[:, 40:44].astype(np.int32) + 150).astype(np.uint8)
    sc = scene_metrics(img, [0.0, 0.0, 64.0, 64.0], keep_tiles=True)
    kept = [t for t in sc["tiles"] if t["kept"]]
    band_tiles = [t for t in sc["tiles"] if t["x"] == 40]
    assert sc["n_tiles"] == 64 and sc["box"] == [0, 0, 64, 64] and len(band_tiles) == 8, sc["n_tiles"]
    assert all(not t["kept"] and t["rng10"] > 100 for t in band_tiles) and all(t["rng10"] < 60 for t in kept)   # 띠 타일 8개는 모두 제외
    assert 16 <= sc["n_kept"] <= 24 and sc["n_kept"] == sum(t["rng10"] <= sc["thr_rng10"] for t in sc["tiles"]), (sc["n_kept"], sc["thr_rng10"])
    res["selection"] = "ok"
    # (5b) 벡터화 타일표 == 타일 하나씩 계산(좌표·지표 전부) ; 밴드가 이미지 밖으로 나온 부분은 잘린다
    g = rng.integers(0, 256, (80, 100)).astype(np.uint8)
    g[20:50, 30:70] = (g[20:50, 30:70].astype(np.int32) // 3 + 40).astype(np.uint8)
    sc = scene_metrics(g, [12.7, 9.2, 77.3, 61.8], keep_tiles=True)
    bx0, by0, bx1, by1 = sc["box"]
    for t in sc["tiles"]:
        m = tile_metrics(g[t["y"]:t["y"] + TILE, t["x"]:t["x"] + TILE].astype(np.float64))
        assert all((t[k] is None and m[k] is None) or abs(t[k] - m[k]) < 1e-9 for k in ("rng10", "mean", "plane_grad", "rms", "acx", "acy", "acx_raw", "acy_raw")), (t, m)
        assert bx0 <= t["x"] and t["x"] + TILE <= bx1 and by0 <= t["y"] and t["y"] + TILE <= by1
    assert sc["n_tiles"] == ((bx1 - bx0) // TILE) * ((by1 - by0) // TILE) and sc["n_kept"] >= 1 and sc["summary"]["flat_kept"] is False
    assert [(t["x"], t["y"]) for t in sc["tiles"]] == tile_origins(sc["box"])
    assert all(set(t) >= {"x", "y", "kept", "rng10", "rms", "acx", "acy"} for t in sc["tiles"])
    sc2 = scene_metrics(g, [-30.5, -20.5, 40.3, 30.9])                 # 좌상단이 이미지 밖 — 안쪽 0..40 × 0..30
    assert sc2["box"] == [0, 0, 40, 30] and sc2["n_tiles"] == 5 * 3 and sc2["tiles"] == []
    assert scene_metrics(g, [94.5, 70.5, 130.0, 90.0])["box"] is None      # 잘라낸 뒤 폭 5px — 타일 없음
    res["vectorized"] = "ok"
    # (6) 부트스트랩 구간·방향 분류·최소 장면 수
    g = boot_gap([2.0] * 5, [2.0] * 5, 1)
    assert g["gap"] == 0 and g["lo"] == 0 and g["hi"] == 0 and g["cls"] == "inconclusive"
    assert boot_gap([3.0] * 5, [2.0] * 5, 1)["cls"] == "support" and boot_gap([3.0] * 5, [2.0] * 5, 1)["p_real_higher"] == 1
    assert boot_gap([1.0] * 5, [2.0] * 5, 1)["cls"] == "oppose"
    g = boot_gap(list(np.random.default_rng(0).normal(1.0, 0.1, 20)), list(np.random.default_rng(1).normal(0.0, 0.1, 20)), 7)
    assert g["cls"] == "support" and g["lo"] <= g["gap"] <= g["hi"] and g["n_real"] == g["n_synth"] == 20
    assert boot_gap([1.0] * 2, [1.0] * 5, 1) is None and boot_gap([1.0, None, None, None], [1.0] * 3, 1) is None
    res["bootstrap"] = "ok"
    # (7) 판정 규칙 — 가짜 칸 표
    fake = lambda cls: dict(n_real=5, n_synth=5, gap=0.0, lo=0.0, hi=0.0, p_real_higher=0.5, cls=cls, median_real=0.0, median_synth=0.0)

    def table(spec):
        return [dict(domain=d, cell=f"c{i}", metric=m, res="416", boot=fake(spec(d, m, i))) for d in ("datumo", "dc238") for i in range(5) for m in METRICS]
    allsup = table(lambda d, m, i: "support")
    assert decide(allsup, True)[0] == "learn" and decide(allsup, False)[0] == "insufficient_n"
    assert decide(table(lambda d, m, i: "oppose"), True)[0] == "other_direction"
    assert decide(table(lambda d, m, i: "inconclusive"), True)[0] == "insufficient_evidence"
    assert decide(table(lambda d, m, i: "support" if m != "rms" else "inconclusive"), True)[0] == "insufficient_evidence"
    assert decide(table(lambda d, m, i: "oppose" if (d == "dc238" and i == 0) else "support"), True)[0] == "insufficient_evidence"   # rms oppose 1칸 → 불충분
    few = [c for c in allsup if c["cell"] in ("c0", "c1", "c2")]
    assert decide(few, True)[0] == "insufficient_evidence"
    nat = [dict(c, res="native") for c in allsup]
    assert decide(nat, True)[0] == "insufficient_evidence"                                      # 원본 해상도만으로는 판정하지 않는다
    res["decision"] = "ok"
    print("selftest", json.dumps(res, ensure_ascii=False), flush=True)
    return res


# ── 표본·봉인 ───────────────────────────────────────────────────────────────
def geometry_only(rows):
    """점수 필드를 떼고 기하·키만 남긴다 — 표본 규칙에는 이것만 넘어간다(58차 와 같은 식)."""
    return [dict(id=r.get("id"), seed=r.get("seed"), corpus=r.get("corpus"), short416=r["short416"], ar=r["ar"]) for r in rows]


def dedup_key(domain, r, fz_by_id, pool_by_seed):
    """같은 판독 사건 묶음 키 — Datumo: reading_run, DC238: session_key+gt_value, 합성: near_group."""
    if domain == "synth":
        return f"near:{pool_by_seed[r['seed']]['near_group']}"
    f = fz_by_id[r["id"]]
    if domain == "datumo":
        return f"run:{f['reading_run']}" if f.get("reading_run") is not None else f"run:None|{f['sha256'][:16]}"
    return f"sess:{f.get('session_key')}|val:{f.get('gt_value')}" if f.get("session_key") is not None else f"sess:None|{f['sha256'][:16]}"


def build_sample(args, smoke):
    """57차 행 중 57차 봉인 짝 칸 안 장면 → 중복 제외 → 도메인별 표본. 점수·픽셀은 읽지 않는다."""
    import score_w_real as sw
    import contour_outside_58 as c58
    pre57 = json.loads((args.scoregap57 / "prereg_pairs.json").read_text(encoding="utf-8"))
    short_bins, ar_bins = tuple(pre57["short_edges_px"]), tuple(pre57["ar_edges"])
    paired = list(pre57["paired_cells"])
    real = geometry_only(json.loads((args.scoregap57 / "rows_real.json").read_text(encoding="utf-8")))
    syn = geometry_only(json.loads((args.scoregap57 / "rows_synth.json").read_text(encoding="utf-8")))
    fz_by_id = {r["id"]: r for r in json.loads(sw.FREEZE.read_text(encoding="utf-8"))["rows"]}
    pool_by_seed = {r["seed"]: r for r in json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]}
    pops = {"datumo": [r for r in real if r["corpus"] == "datumo"], "dc238": [r for r in real if r["corpus"] == "dc238"], "synth": syn}
    dom = {}
    for d in DOMAINS:
        n_in_cells, seen, kept, dup = 0, set(), [], 0
        for r in pops[d]:                                    # 57차 저장 행 순서 — 묶음마다 처음 장면만 남는다
            cell = c58.cell_of(r, short_bins, ar_bins)
            if cell not in paired:
                continue
            n_in_cells += 1
            k = dedup_key(d, r, fz_by_id, pool_by_seed)
            if k in seen:
                dup += 1
                continue
            seen.add(k)
            kept.append((r, cell))
        official = [dict(key=(r["id"] if d != "synth" else str(r["seed"])), cell=c, short416=round(float(r["short416"]), 4), ar=round(float(r["ar"]), 4))
                    for r, c in kept]
        selected = sorted(official, key=lambda x: h61("smoke", d, x["key"]))[:args.n_smoke] if smoke else official
        for x in selected:
            x["hash16"] = h61("sample", d, x["key"])[:16]
        dom[d] = dict(n_in_domain=len(pops[d]), n_in_paired_cells=n_in_cells, n_duplicates_removed=dup, n_eligible=len(official),
                      min_domain_n=MIN_DOMAIN_N, eligible_ok=len(official) >= MIN_DOMAIN_N,
                      cell_counts=dict(sorted(Counter(x["cell"] for x in official).items())), n_selected=len(selected), selected=selected)
    return dom, dict(short_edges_px=list(short_bins), ar_edges=list(ar_bins), paired_cells=paired, source="57차 봉인 prereg_pairs.json")


def seal(args):
    """실행 전 봉인 — 표본 키·타일 규칙·중복 제외·짝 구간·적격 n·판정 규칙. 픽셀을 읽지 않고 지표를 계산하지 않는다."""
    for a in ("scoregap57", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "prereg61.json").exists(), "이미 봉인이 있는 폴더다 — 다른 폴더를 쓴다"
    import score_w_real as sw
    dom, geo = build_sample(args, bool(args.smoke))
    seal_ = dict(
        round="61차", sealed_at=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.smoke), measurement_done_before_seal=False,
        inputs=dict(prereg57_sha256=sha_file(args.scoregap57 / "prereg_pairs.json"), rows_real_sha256=sha_file(args.scoregap57 / "rows_real.json"),
                    rows_synth_sha256=sha_file(args.scoregap57 / "rows_synth.json"), pool_json_sha256=sha_file(args.pool / "pool.json"),
                    real_freeze_sha256=sha_file(sw.FREEZE)),
        geometry=geo,
        sample=dict(rule="57차 저장 행(실촬 553·보호 합성 120) 중 57차 봉인 짝 칸 안 장면 전부(점수·기종·값 미참조) → 중복 제외",
                    scene_key="실촬=사진 id, 합성=seed",
                    dedup="같은 판독 사건 묶음당 처음 장면만 — Datumo: reading_run 같음, DC238: session_key(EXIF 시각의 시간 단위)와 gt_value 가 모두 같음, "
                          "합성: near_group(풀 빌드의 32×32 썸네일 상관 근접 그룹) 같음. 순서는 57차 저장 행 순서.",
                    smoke_rule="연기 검사 — 적격 장면을 sha256('61|smoke|도메인|장면키') 오름차순으로 도메인별 n_smoke 장" if args.smoke else None),
        restore=dict(res416="실제 detector 입력 416 uint8 — train_band.letterbox(원본 회색, 416). 실촬 원본 회색 = sw.load_display(사진)(EXIF 적용 전체 해상도), "
                            "합성 원본 회색 = pool.gray(i). 합성은 letterbox 결과 == pool.frames_u8[i], 실촬은 letterbox 파라미터 == 47차 저장 값을 단언한다."),
        tiles=dict(size_px=TILE,
                   grid="밴드 안쪽 픽셀 범위(시작 올림·끝 내림)의 좌상단 모서리에 맞춘 8px 격자 — 밴드 밖으로 나가거나 겹치는 타일은 없고, 남는 가장자리는 버린다",
                   band="사람 밴드 상자(실촬 47차 저장 hb)·gt_box_orig(합성). 416 좌표 = x·r+dx, y·r+dy / 원본 좌표 = 그대로",
                   keep="타일 밝기 p90−p10 이 그 장면의 타일 중 하위 25%(np.quantile 선형, 이하)인 타일만 — 장면별이며 두 도메인에 같은 규칙",
                   metrics=dict(rms="로컬 평면(최소제곱 a+b·x+c·y)을 뺀 잔차의 RMS (gray level)",
                                acx="잔차의 1px 수평 지연 상관 Σ r[i,j]·r[i,j+1] / Σ r² (타일 안 7열쌍)", acy="세로 — Σ r[i,j]·r[i+1,j] / Σ r²",
                                flat="타일 잔차가 전부 0 이면 상관은 값 없음(NaN)으로 두고 상관 통계에서 뺀다. 유지 타일 전체가 그런 장면(질감 없음)은 상관 값을 0 으로 둔다(flat_kept) — 양 도메인 공통, 봉인 뒤 바꾸지 않는다",
                                raw="참고용 acx_raw·acy_raw(평균만 뺀 값) — 판정에 쓰지 않는다"),
                   scene_summary="유지 타일의 중앙값(rms·acx·acy 각각) — 독립 단위는 장면",
                   resolutions=dict(res416="실제 detector 입력 416 — 판정에 쓰는 해상도",
                                   native="원본 회색의 밴드 안쪽 8×8 타일 — 같은 규칙으로 함께 재고 보고만 한다(판정에 쓰지 않는다)")),
        pair_intervals=dict(cell="57차 봉인 짝 칸(11)별로 실촬 도메인(Datumo·DC238 각각) 대 합성: 격차 = median(실촬 장면 값) − median(합성 장면 값)",
                            bootstrap=f"장면 단위 재표본 {BOOT_N}회(양쪽 각자, 시드 = {BOOT_SEED} + sha256('61b|도메인|칸|지표|해상도') 앞 8자) → 2.5·97.5 백분율",
                            evaluable=f"양쪽 각 {MIN_CELL_SIDE}장 이상인 칸만 평가",
                            support="구간 하한 > 0 — 실촬 질감이 더 강함", oppose="구간 상한 < 0 — 실촬 질감이 더 약함", inconclusive="구간이 0을 품는다",
                            pooled="도메인 전체(칸 무시) 장면 단위 부트스트랩도 함께 둔다 — 보조"),
        decision=dict(min_domain_n=MIN_DOMAIN_N, min_evaluable_cells=MIN_EVALUABLE_CELLS,
                      learn_if="416 지표로 두 실촬 도메인(Datumo·DC238) 모두에서 — rms: 평가 칸의 과반 support 이고 oppose 0 ; acx·acy 중 하나: 과반 support ; 평가 칸 수 ≥ 4",
                      other_direction="어느 실촬 도메인에서 rms 과반이 oppose", insufficient_evidence="그 밖(과반 미달· oppose 섞임 · 평가 칸 부족)",
                      insufficient_n="도메인 적격 장면 수 < 16 — 측정하지 않고 저장 행 없이 사유만 인계",
                      native="원본 해상도 값은 어느 해상도에서 격차가 보이는지 적는 데만 쓴다",
                      claim_limit="색상 자체나 이진화로 인한 디더링이라고 단정하지 않는다 — 관측은 수치로만, 학습 진행은 위 규칙의 기계적 결과"),
        preservation=dict(res416="frames416/<도메인>__<키>.png — 416×416 uint8 그대로",
                          native="band_native/<도메인>__<키>.png — 원본 회색의 밴드 안쪽 픽셀 범위 + 각 방향 16px(이미지 밖은 클립) 크롭, 좌표는 행에 기록",
                          real="실촬 사진은 freeze sha256 과 파일을 대조(전 장면)",
                          tile_rows="tiles.npz — 416 타일 행만(장면 인덱스·좌표·지표·유지 여부). 원본 해상도는 장면당 타일 수가 수만 개라 장면 요약만 rows_*.jsonl 에 둔다"),
        panels=dict(rule="도메인별 sha256('61|panel|도메인|장면키') 오름차순 2장 → 최대 6판. 한 장면 = [416 입력 ×2 + 밴드 상자(청록) | 416 밴드 안쪽 ×6 — 유지 타일 초록·제외 타일 회색 테두리 | 원본 밴드 크롭]. "
                            "GLM 은 열지 않는다 — 파일·sha·크기·테두리 픽셀 자동 검사만, 눈검은 Codex", per_domain=PANELS_PER_DOMAIN, max=MAX_PANELS),
        domains=dom)
    txt = json.dumps(seal_, ensure_ascii=False, indent=2)
    for bad in ("_median", "best_valid_score", "global_best", "cls", "p_real_higher"):
        assert bad not in txt, f"봉인 파일에 결과 필드가 들어갔다: {bad}"
    (out / "prereg61.json").write_text(txt, encoding="utf-8")
    print("sealed", out / "prereg61.json", sha_file(out / "prereg61.json")[:16], "| smoke", bool(args.smoke), "|", seal_["sealed_at"], flush=True)
    for d in DOMAINS:
        v = dom[d]
        print(f"  {d}: in-domain {v['n_in_domain']} | 짝 칸 안 {v['n_in_paired_cells']} | 중복 제외 {v['n_duplicates_removed']} | 적격 {v['n_eligible']} (≥{MIN_DOMAIN_N}: {v['eligible_ok']}) | 선택 {v['n_selected']} | 칸 {v['cell_counts']}", flush=True)


# ── 실행 ───────────────────────────────────────────────────────────────────
def safe_name(s):
    return str(s).replace("/", "__").replace("\\", "__")


def native_crop(gray, rect):
    """원본 회색에서 밴드 안쪽 픽셀 범위 + 각 방향 여백(이미지 밖은 클립) 크롭과 그 [x0,y0,x1,y1]. 비거나 거꾸로면 None."""
    h, w = gray.shape
    x0, y0, x1, y1 = math.ceil(rect[0]), math.ceil(rect[1]), math.floor(rect[2]), math.floor(rect[3])
    x0, y0, x1, y1 = max(0, x0 - NATIVE_MARGIN_PX), max(0, y0 - NATIVE_MARGIN_PX), min(w, x1 + NATIVE_MARGIN_PX), min(h, y1 + NATIVE_MARGIN_PX)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        return None, None
    return gray[y0:y1, x0:x1], [x0, y0, x1, y1]


def run(args):
    for a in ("scoregap57", "heat47", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    seal_path = out / "prereg61.json"
    assert seal_path.is_file(), "봉인(prereg61.json)이 있는 폴더를 --out 으로 준다 — 봉인 없이는 측정하지 않는다"
    pre = json.loads(seal_path.read_text(encoding="utf-8"))
    assert pre["measurement_done_before_seal"] is False and bool(pre["smoke"]) == bool(args.smoke), "봉인의 연기 검사 표시와 --smoke 이 같아야 한다"
    for sub in ("frames416", "band_native", "panels"):
        (out / sub).mkdir(exist_ok=True)
    t0 = time.perf_counter()
    import compare_scale_2k as cs
    import heatmap_map_47 as h47
    import score_w_real as sw
    from train_band import letterbox
    from candidate_paths_smoke import IN_SIZE
    scope = ("61차(연기 검사 — 정본 아님) " if args.smoke else "61차 ") + "합성 LCD 평탄부 미세 질감이 실촬보다 약한가 — 밴드 안 8×8 타일 잔차 RMS·1px 지연 상관(학습 없음, 모델 추론 0)"

    # ── 0) 파일 관문 ──
    inp = pre["inputs"]
    gate = dict(prereg57_sha_ok=sha_file(args.scoregap57 / "prereg_pairs.json") == inp["prereg57_sha256"],
                rows_real_sha_ok=sha_file(args.scoregap57 / "rows_real.json") == inp["rows_real_sha256"],
                rows_synth_sha_ok=sha_file(args.scoregap57 / "rows_synth.json") == inp["rows_synth_sha256"],
                pool_json_sha_ok=sha_file(args.pool / "pool.json") == inp["pool_json_sha256"],
                real_freeze_sha_ok=sha_file(sw.FREEZE) == inp["real_freeze_sha256"], seal_sha256=sha_file(seal_path))
    gate["passed"] = all(v for k, v in gate.items() if k.endswith("_ok"))
    write_json(out / "gate.json", gate)
    assert gate["passed"], gate

    # ── 1) 적격 n 관문(연기 검사는 건너뛴다 — 표본이 몇 장 안 된다) ──
    n_gate = {d: dict(n_eligible=pre["domains"][d]["n_eligible"], ok=pre["domains"][d]["eligible_ok"]) for d in DOMAINS}
    n_gate_passed = all(v["ok"] for v in n_gate.values())
    if not args.smoke and not n_gate_passed:
        write_json(out / "texture61.json", dict(scope=scope, gate=gate, n_gate=n_gate, decision="insufficient_n", reason="도메인 적격 장면 수 < 16 — 측정하지 않았다"))
        print("insufficient_n", n_gate, flush=True)
        return

    # ── 2) 입력 복원(실제 detector 416 과 같은 절차) + 원본 회색 보존 + 측정 ──
    rows47 = h47.lines(args.heat47 / "rows_raw.jsonl")
    k47 = {r["id"]: r for r in rows47}
    assert len(rows47) == 553, len(rows47)
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _c, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745, (len(photos), bool(mism), bool(missing))
    by_id = {p["id"]: p for p in photos}
    pool = cs.Pool(args.pool)
    by_seed = {r["seed"]: r for r in pool.rows}
    real_keys = [s["key"] for d in ("datumo", "dc238") for s in pre["domains"][d]["selected"]]
    assert not sw.verify_images([by_id[k] for k in real_keys]), "사진 SHA 불일치"
    print("photo sha ok", len(real_keys), f"| {time.perf_counter() - t0:.0f}s", flush=True)
    rows, tiles = {d: [] for d in DOMAINS}, []
    for d in DOMAINS:
        sel = pre["domains"][d]["selected"]
        for n, s in enumerate(sel, 1):
            if d == "synth":
                pr = by_seed[int(s["key"])]
                gray = np.ascontiguousarray(pool.gray(pr["i"]))                 # 원본 합성 회색
                u8, r_, dx_, dy_ = letterbox(gray, IN_SIZE)
                assert np.array_equal(u8, np.ascontiguousarray(pool.frames_u8[pr["i"]])), ("letterbox 와 풀 프레임이 다름", s["key"])
                lb = {a_: pr["letterbox"][a_] for a_ in ("r", "dx", "dy")}
                assert (r_, dx_, dy_) == (lb["r"], lb["dx"], lb["dy"]), ("letterbox 파라미터가 풀 행과 다름", s["key"])
                hb = [float(v) for v in pr["gt_box_orig"]]
                src = dict(seed=int(s["key"]), i=int(pr["i"]))
            else:
                r47, p = k47[s["key"]], by_id[s["key"]]
                gray, _meta = sw.load_display(p["path"])                          # 원본 회색(EXIF 적용 전체 해상도)
                u8, r_, dx_, dy_ = letterbox(gray, IN_SIZE)
                assert dict(r=r_, dx=dx_, dy=dy_) == r47["letterbox"], ("letterbox 파라미터가 47차와 다름", s["key"])
                assert tuple(int(v) for v in gray.shape) == tuple(r47["disp"]), ("원본 회색 크기가 47차와 다름", s["key"])
                lb, hb = r47["letterbox"], [float(v) for v in r47["hb"]]
                src = dict(photo_sha256=p["sha256"])
            g_lb = [hb[0] * lb["r"] + lb["dx"], hb[1] * lb["r"] + lb["dy"], hb[2] * lb["r"] + lb["dx"], hb[3] * lb["r"] + lb["dy"]]
            m416, mnat = scene_metrics(u8, g_lb, keep_tiles=True), scene_metrics(gray, hb)
            name = f"{d}__{safe_name(s['key'])}"
            Image.fromarray(u8).save(out / "frames416" / f"{name}.png")
            crop, crect = native_crop(gray, hb)
            if crop is not None:
                Image.fromarray(np.ascontiguousarray(crop)).save(out / "band_native" / f"{name}.png")
            src.update(gray_hw=[int(gray.shape[0]), int(gray.shape[1])], gray_sha256=sha_u8(gray), frame_u8_sha256=sha_u8(u8))
            for t in m416["tiles"]:                           # 타일 행은 416 만 저장한다(원본 해상도는 장면 요약만 — 타일 수가 수만 개다)
                tiles.append((d, s["key"], "416", t["x"], t["y"], t["rng10"], t["plane_grad"], t["rms"],
                              np.nan if t["acx"] is None else t["acx"], np.nan if t["acy"] is None else t["acy"], t["kept"]))
            rows[d].append(dict(domain=d, key=s["key"], cell=s["cell"], short416=s["short416"], ar=s["ar"], lb=lb, hb=hb, g_lb=g_lb, src=src,
                                files=dict(f416=f"frames416/{name}.png", fnat=(f"band_native/{name}.png" if crop is not None else None), fnat_rect=crect),
                                res416={k: v for k, v in m416.items() if k != "tiles"}, native={k: v for k, v in mnat.items() if k != "tiles"}))
            if n % 50 == 0 or n == len(sel):
                print(f"  {d} {n}/{len(sel)} {time.perf_counter() - t0:.0f}s", flush=True)

    # ── 3) 요약·짝 구간·판정(봉인 규칙 그대로) ──
    def vals(d, rn, m):
        return [r[rn]["summary"][m + "_median"] for r in rows[d]]

    def q(v):
        v = np.array([x for x in v if x is not None], dtype=np.float64)
        return dict(n=int(v.size), median=float(np.median(v)) if v.size else None, p25=float(np.percentile(v, 25)) if v.size else None,
                    p75=float(np.percentile(v, 75)) if v.size else None)
    summary = {d: {rn: {m: q(vals(d, rn, m)) for m in METRICS} for rn in ("res416", "native")} for d in DOMAINS}
    tiles_n = {d: dict(scenes=len(rows[d]), res416_scenes_without_box=sum(r["res416"]["box"] is None for r in rows[d]),
                       res416_tiles=sum(r["res416"]["n_tiles"] for r in rows[d]), res416_kept=sum(r["res416"]["n_kept"] for r in rows[d]),
                       native_scenes_without_box=sum(r["native"]["box"] is None for r in rows[d]), native_tiles=sum(r["native"]["n_tiles"] for r in rows[d]),
                       native_kept=sum(r["native"]["n_kept"] for r in rows[d])) for d in DOMAINS}
    cells = []
    for res, rn in (("416", "res416"), ("native", "native")):
        for d in ("datumo", "dc238"):
            for c in pre["geometry"]["paired_cells"]:
                for m in METRICS:
                    a = [r[rn]["summary"][m + "_median"] for r in rows[d] if r["cell"] == c]
                    b = [r[rn]["summary"][m + "_median"] for r in rows["synth"] if r["cell"] == c]
                    cells.append(dict(domain=d, cell=c, metric=m, res=res, n_real_scenes=len(a), n_synth_scenes=len(b), boot=boot_gap(a, b, boot_seed(d, c, m, res))))
    pooled = [dict(domain=d, metric=m, res=res, boot=boot_gap(vals(d, rn, m), vals("synth", rn, m), boot_seed(d, "pooled", m, res)))
              for res, rn in (("416", "res416"), ("native", "native")) for d in ("datumo", "dc238") for m in METRICS]
    decision, verdict = decide(cells, n_gate_passed)
    counts = {res: {d: {m: dict(Counter(c["boot"]["cls"] for c in cells if c["domain"] == d and c["metric"] == m and c["res"] == res and c["boot"] is not None))
                           for m in METRICS} for d in ("datumo", "dc238")} for res in ("416", "native")}
    for k in ("support", "oppose", "inconclusive"):
        for res in counts:
            for d in counts[res]:
                for m in counts[res][d]:
                    counts[res][d][m][k] = counts[res][d][m].get(k, 0)

    # ── 4) 저장 ──
    for d in DOMAINS:
        (out / f"rows_{d}.jsonl").write_text("".join(json.dumps(jsonable(r), ensure_ascii=False) + "\n" for r in rows[d]), encoding="utf-8")
    dmap = {d: i for i, d in enumerate(DOMAINS)}
    scene_index = [dict(domain=r["domain"], key=r["key"]) for d in DOMAINS for r in rows[d]]
    sidx = {(x["domain"], x["key"]): i for i, x in enumerate(scene_index)}
    np.savez_compressed(out / "tiles.npz", domain=np.array([dmap[t[0]] for t in tiles], np.int8), native=np.zeros(len(tiles), bool),
                        scene=np.array([sidx[(t[0], t[1])] for t in tiles], np.int32), x=np.array([t[3] for t in tiles], np.int32), y=np.array([t[4] for t in tiles], np.int32),
                        rng10=np.array([t[5] for t in tiles], np.float32), plane_grad=np.array([t[6] for t in tiles], np.float32), rms=np.array([t[7] for t in tiles], np.float32),
                        acx=np.array([t[8] for t in tiles], np.float32), acy=np.array([t[9] for t in tiles], np.float32), kept=np.array([t[10] for t in tiles], bool),
                        domains=np.array(DOMAINS))
    write_json(out / "scene_index.json", scene_index)
    panels = make_panels(out, rows, pre)
    res = dict(scope=scope, smoke=bool(args.smoke), sealed_at=pre["sealed_at"], gate=gate, n_gate=n_gate, decision=decision, verdict=verdict,
               cell_class_counts=counts, domains=dict(summary=summary, tiles=tiles_n), cells=cells, pooled=pooled, panels=panels,
               seconds=round(time.perf_counter() - t0, 1),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), prereg61_sha256=gate["seal_sha256"], rows_datumo_sha256=sha_file(out / "rows_datumo.jsonl"),
                                  rows_dc238_sha256=sha_file(out / "rows_dc238.jsonl"), rows_synth_sha256=sha_file(out / "rows_synth.jsonl"),
                                  tiles_npz_sha256=sha_file(out / "tiles.npz")),
               environment=dict(python=platform.python_version(), numpy=np.__version__, cv2=cv2.__version__, platform=platform.platform()))
    write_json(out / "texture61.json", jsonable(res))
    print("decision", decision, "| cells", {res: {d: counts[res][d]["rms"] for d in counts[res]} for res in counts}, f"| {res['seconds']}s", flush=True)


# ── 판 ─────────────────────────────────────────────────────────────────────
def make_panels(out, rows, pre):
    """도메인별 해시 순서 2장(416 타일이 있는 장면만) → 최대 6판. 숫자는 저장 행에서만. GLM 은 열지 않는다 — 크기·테두리 픽셀 자동 검사."""
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()
    S, GAP, HEAD = 6, 12, 64
    picks = []
    for d in DOMAINS:
        picks += [(d, r) for r in sorted([r for r in rows[d] if r["res416"]["box"] is not None and r["files"]["fnat"]], key=lambda r: h61("panel", d, r["key"]))[:PANELS_PER_DOMAIN]]
    manifest, checks = [], []
    fmt = lambda v: "na" if v is None else f"{v:.3f}"
    for n, (d, r) in enumerate(picks[:MAX_PANELS], 1):
        u8 = np.asarray(Image.open(out / r["files"]["f416"]))
        crop = np.asarray(Image.open(out / r["files"]["fnat"]))
        left = Image.fromarray(u8).convert("RGB").resize((u8.shape[1] * 2, u8.shape[0] * 2), Image.NEAREST)
        x0, y0, x1, y1 = r["g_lb"]
        ImageDraw.Draw(left).rectangle([x0 * 2, y0 * 2, x1 * 2, y1 * 2], outline=CYAN, width=2)
        bx0, by0, bx1, by1 = r["res416"]["box"]
        cx0, cy0, cx1, cy1 = max(0, bx0 - 8), max(0, by0 - 8), min(u8.shape[1], bx1 + 8), min(u8.shape[0], by1 + 8)
        mid = Image.fromarray(u8[cy0:cy1, cx0:cx1]).convert("RGB").resize(((cx1 - cx0) * S, (cy1 - cy0) * S), Image.NEAREST)
        dm = ImageDraw.Draw(mid)
        tl = scene_metrics(u8, r["g_lb"], keep_tiles=True)["tiles"]
        for t in tl:
            tx, ty = (t["x"] - cx0) * S, (t["y"] - cy0) * S
            dm.rectangle([tx, ty, tx + TILE * S - 1, ty + TILE * S - 1], outline=GREEN if t["kept"] else GRAY, width=1)
        right = Image.fromarray(crop).convert("RGB").resize((max(1, int(round(crop.shape[1] * mid.height / crop.shape[0]))), mid.height), Image.BILINEAR)
        W = left.width + GAP + mid.width + GAP + right.width
        H = HEAD + max(left.height, mid.height, right.height)
        canvas = Image.new("RGB", (W, H), (30, 30, 30))
        ox, oy = left.width + GAP, HEAD
        canvas.paste(left, (0, HEAD))
        canvas.paste(mid, (ox, oy))
        canvas.paste(right, (ox + mid.width + GAP, oy))
        s4, sn = r["res416"]["summary"], r["native"]["summary"]
        h1 = f"{d} {r['key'][:60]} cell {r['cell']} short416 {r['short416']} ar {r['ar']}"
        h2 = (f"416 tiles {r['res416']['n_tiles']}/{r['res416']['n_kept']} rms {fmt(s4['rms_median'])} acx {fmt(s4['acx_median'])} acy {fmt(s4['acy_median'])} | "
              f"native tiles {r['native']['n_tiles']}/{r['native']['n_kept']} rms {fmt(sn['rms_median'])} acx {fmt(sn['acx_median'])} acy {fmt(sn['acy_median'])}")
        dc = ImageDraw.Draw(canvas)
        dc.text((6, 4), h1, fill=(255, 255, 255), font=font)
        dc.text((6, 26), h2, fill=(255, 255, 255), font=font)
        # 자동 검사 — 크기, 밴드 상자 네 변의 청록 픽셀, 유지·제외 타일 모서리 색
        near = lambda p, col: any(canvas.getpixel((p[0] + i, p[1] + j)) == col for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2))
        xm, ym = int(round(x0 + x1)), int(round(y0 + y1))
        edges = dict(top=near((xm, int(round(y0 * 2)) + HEAD), CYAN), bottom=near((xm, int(round(y1 * 2)) + HEAD), CYAN),
                     left=near((int(round(x0 * 2)), ym + HEAD), CYAN), right=near((int(round(x1 * 2)), ym + HEAD), CYAN))
        corn = lambda t, col: sum(canvas.getpixel((ox + (t["x"] - cx0) * S + i, oy + (t["y"] - cy0) * S + j)) == col for i, j in ((0, 0), (TILE * S - 1, 0), (0, TILE * S - 1), (TILE * S - 1, TILE * S - 1)))
        kept = [t for t in tl if t["kept"]]
        drop = [t for t in tl if not t["kept"]]
        chk = dict(size_ok=canvas.size == (W, H), size=[W, H], band_edges_cyan=edges, all_edges_cyan=all(edges.values()),
                   kept_corner_pixels=f"{sum(corn(t, GREEN) for t in kept)}/{4 * len(kept)}", dropped_corner_pixels=f"{sum(corn(t, GRAY) for t in drop)}/{4 * len(drop)}")
        png = f"p{n:02d}_{d}.png"
        canvas.save(out / "panels" / png)
        manifest.append(dict(n=n, png=png, sha256=sha_file(out / "panels" / png), domain=d, key=r["key"], cell=r["cell"], size=[W, H],
                             header=[h1, h2], mid_crop_416=[cx0, cy0, cx1, cy1], native_crop=r["files"]["fnat_rect"]))
        checks.append(dict(png=png, **chk))
    write_json(out / "panels" / "manifest_public.json", dict(note=pre["panels"]["rule"], rows=manifest))
    return dict(n=len(manifest), note=pre["panels"]["rule"], checks=checks,
                all_pass=all(c["size_ok"] and c["all_edges_cyan"] and c["kept_corner_pixels"].split("/")[0] == c["kept_corner_pixels"].split("/")[1] for c in checks))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-smoke", type=int, default=3)
    for a in ("scoregap57", "heat47", "pool", "out"):
        ap.add_argument(f"--{a}", type=Path)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    assert args.seal != args.run, "--seal 또는 --run 중 하나만"
    if args.seal:
        assert args.scoregap57 and args.pool and args.out, "--seal 에는 --scoregap57 --pool --out"
        seal(args)
    else:
        assert args.scoregap57 and args.heat47 and args.pool and args.out, "--run 에는 --scoregap57 --heat47 --pool --out"
        run(args)


if __name__ == "__main__":
    main()
