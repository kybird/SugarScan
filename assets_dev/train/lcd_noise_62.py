"""62차 — 416 입력의 LCD 내부 미세 명암 변동 진폭 축: 봉인·변형 프레임·자동 검사 (2026-11-27).

Codex 2026-11-27 10:52 RESUMED(원문은 카드): "416 입력의 LCD 내부 미세 명암 변동 진폭만 추가한다. … 가장 낮은 실촬 도메인 Datumo RMS 2.25와
합성 1.00의 분산 차에 해당하는 약 2 gray levels를 선택하고, 416에서 LCD 전체의 픽셀별 평균 0 독립 Gaussian(σ=2.0)을 기존 장면별 25%에
한 번 고정 적용한다. 60차 검증된 glass_quad를 416에 투영하고 LCD 바깥·패딩 비트 동일, 경계 안 4px 블렌드, 동일 시드 같은 변형,
라벨/기하/휘도 평균/숫자 획 인증을 자동 검사한다. 기존 렌더 기본값과 보호 입력은 건드리지 않는다. 실촬 픽셀은 학습에 넣지 않는다.
61차 자로 변형 합성의 RMS가 원하는 방향으로 움직이는지 샘플에서 확인하고, 모양/획 계약 미달은 재조정 없이 인계한다."

변형(한 장면): v = clip(rint(u8 + w·N(0, σ²)), 0, 255), u8 = 실제 detector 입력 416(pool.frames_u8). w = LCD 다각형(60차 glass_quad 를
letterbox 로 416 에 투영) 안쪽에서 경계까지의 거리 d 에 대해 clip((d−1)/4, 0, 1) — 경계 픽셀 0, 4px 안쪽부터 1. w=0 인 픽셀(LCD 바깥·패딩)은
비트 그대로. 장면별 시드 = sha256('62|noise-seed|<seed>') 앞 8자 — 한 번 만들면 고정.

자동 검사(변형 장면 전부, 임곗값은 숫자를 보기 전에 봉인):
  ① LCD 바깥·패딩 비트 동일  ② 라벨·기하 불변(풀 행은 읽기만 — 파일 해시로 증명)  ③ LCD 안 휘도 평균 변화 |Δmean| ≤ 0.25
  ④ 숫자 획(416 에 투영한 획 픽셀): 밴드 영역 Otsu 이진화의 변형 전·후 IoU ≥ 0.80, 획·배경 평균 대비 감소 ≤ 10 gray level,
     LCD 안 클리핑 비율 ≤ 5%   ⑤ 61차 자(lcd_texture_61.scene_metrics) 로 잰 416 잔차 RMS 가 오르는 장면 ≥ 95% 이고 중앙값도 오른다
계약(①~⑤) 미달이면 σ 를 다시 맞추지 않고 그 근거로 인계한다.

사용(assets_dev/train, melotts python -B -u):
  lcd_noise_62.py --selftest
  lcd_noise_62.py --seal --pool _diag/scale_pool_20261123 --labels _diag/lcd60_20261127/labels/lcd_labels.json --out <폴더> [--smoke --n-smoke 12]
  lcd_noise_62.py --run  --pool _diag/scale_pool_20261123 --labels _diag/lcd60_20261127/labels/lcd_labels.json --out <폴더> [--smoke]
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SIGMA = 2.0                                             # gray level — 지시값
SHARE = 0.25                                            # train 장면 중 변형 비율 — 지시값
BLEND_PX = 4.0                                          # LCD 경계 안 블렌드 폭(px) — 지시값
MEAN_SHIFT_MAX = 0.25                                   # ③ 임곗값 — 봉인
OTSU_IOU_MIN, SEP_DROP_MAX, CLIP_FRAC_MAX = 0.80, 10.0, 0.05   # ④ 임곗값 — 봉인
RMS_UP_FRAC_MIN = 0.95                                  # ⑤ 임곗값 — 봉인
RING = 5                                                # 획 대비 배경 고리 폭(px, 416)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def h62(tag, seed):
    return hashlib.sha256(f"62|{tag}|{seed}".encode("utf-8")).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda o: f"<{type(o).__name__}>"), encoding="utf-8")


# ── 변형 ───────────────────────────────────────────────────────────────────
def lcd_weight(quad416, size=416):
    """LCD 다각형(416 좌표, (4,2)) 안쪽 가중치 — 경계 픽셀 0, BLEND_PX 안쪽부터 1. 바깥은 0."""
    m = np.zeros((size, size), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(quad416, np.float64)).astype(np.int32)], 255)
    if not m.any():
        return np.zeros((size, size), np.float64)
    d = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)     # 0 인 픽셀까지의 거리 — 안쪽 픽셀만 양수
    return np.clip((d - 1.0) / BLEND_PX, 0.0, 1.0)


def noise_frame(u8, w, seed):
    """v = clip(rint(u8 + w·N(0,σ²)), 0, 255) — w=0 인 픽셀은 u8 비트 그대로."""
    rng = np.random.default_rng(seed)
    z = u8.astype(np.float64) + w * rng.normal(0.0, SIGMA, u8.shape)
    v = np.clip(np.rint(z), 0, 255).astype(np.uint8)
    v[w == 0] = u8[w == 0]
    return v, z


def stroke_mask416(pool, i, r, dx, dy):
    """장면의 획 픽셀(pool.strokes(i), 원본 좌표)을 416 로 옮긴 불리언 마스크."""
    xs, ys = pool.strokes(i)
    px = np.rint(np.asarray(xs, np.float64) * r + dx).astype(int)
    py = np.rint(np.asarray(ys, np.float64) * r + dy).astype(int)
    ok = (px >= 0) & (px < 416) & (py >= 0) & (py < 416)
    s = np.zeros((416, 416), bool)
    s[py[ok], px[ok]] = True
    return s


def scene_checks(u8, v, w, z, box, strokes):
    """한 장면의 ①③④ 검사 값. box = 밴드 안쪽 정수 범위(416) 또는 None, strokes = 획 마스크."""
    inside = w > 0
    out = dict(outside_identical=bool(np.array_equal(v[~inside], u8[~inside])), n_inside=int(inside.sum()), n_outside=int((~inside).sum()),
               n_changed_inside=int((v[inside] != u8[inside]).sum()),
               mean_shift=abs(float(v[inside].mean()) - float(u8[inside].mean())) if inside.any() else None,
               clip_frac=float(((z[inside] < 0) | (z[inside] > 255)).mean()) if inside.any() else None)
    if box is None:                                       # 밴드 안에 8×8 타일이 없는 장면 — ④ 는 건너뛴다
        return dict(out, otsu_iou=None, sep_before=None, sep_after=None, stroke_px=0)
    x0, y0, x1, y1 = box
    cb, ca = u8[y0:y1, x0:x1], v[y0:y1, x0:x1]
    sb = strokes[y0:y1, x0:x1]
    if not sb.any():
        return dict(out, otsu_iou=None, sep_before=None, sep_after=None, stroke_px=0)
    ring = (cv2.dilate(sb.astype(np.uint8), np.ones((RING, RING), np.uint8)) > 0) & ~sb
    sep = lambda c: abs(float(c[sb].mean()) - float(c[ring].mean())) if ring.any() else 0.0
    dark = float(u8[y0:y1, x0:x1][sb].mean()) < float(cb.mean())
    otsu = lambda c: cv2.threshold(c, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]      # OpenCV Otsu 는 '낮은 클래스 ≤ 임곗값' 을 반환한다
    mb = (cb <= otsu(cb)) if dark else (cb > otsu(cb))
    ma = (ca <= otsu(ca)) if dark else (ca > otsu(ca))
    inter, union = int((mb & ma).sum()), int((mb | ma).sum())
    return dict(out, otsu_iou=(inter / union if union else None), sep_before=sep(cb), sep_after=sep(ca), stroke_px=int(sb.sum()),
                stroke_covered_by_otsu_before=float((mb & sb).sum() / sb.sum()), stroke_covered_by_otsu_after=float((ma & sb).sum() / sb.sum()))


def contract(row):
    """봉인된 계약 ①③④ — 한 장면 판정."""
    o = row
    return bool(o["outside_identical"] and o["mean_shift"] is not None and o["mean_shift"] <= MEAN_SHIFT_MAX
                and o["clip_frac"] is not None and o["clip_frac"] <= CLIP_FRAC_MAX
                and (o["stroke_px"] == 0 or (o["otsu_iou"] is not None and o["otsu_iou"] >= OTSU_IOU_MIN and (o["sep_before"] - o["sep_after"]) <= SEP_DROP_MAX)))


# ── 셀프테스트 ─────────────────────────────────────────────────────────────
def selftest():
    res = {}
    # (1) LCD 가중치 — 정사각형 다각형: 경계 픽셀 0, 4px 안쪽부터 1, 바깥 0
    w = lcd_weight([[100, 100], [200, 100], [200, 200], [100, 200]])
    assert w.shape == (416, 416) and w[99, 150] == 0 and w[201, 150] == 0 and w[100, 150] == 0 and w[101, 150] == 0.25 and w[102, 150] == 0.5 and w[104, 150] == 1 and w[150, 150] == 1
    assert w.min() == 0 and w.max() == 1 and (w[:100] == 0).all() and (w[201:] == 0).all()
    assert lcd_weight([[10, 10], [11, 10], [11, 11], [10, 11]]).max() == 0            # 2×2 다각형은 모든 픽셀이 경계 — 가중치 0
    assert abs(lcd_weight([[10, 10], [12, 10], [12, 12], [10, 12]]).max() - 0.25) < 1e-12      # 3×3 중심: 가장 가까운 바깥 픽셀까지 2px → (2−1)/4
    res["weight"] = "ok"
    # (2) 잡음 — 같은 시드 같은 결과, w=0 비트 동일, w=1 표준편차≈σ
    u8 = np.full((416, 416), 128, np.uint8)
    v1, z1 = noise_frame(u8, w, 12345)
    v2, _ = noise_frame(u8, w, 12345)
    v3, _ = noise_frame(u8, w, 54321)
    assert np.array_equal(v1, v2) and not np.array_equal(v1[w > 0], v3[w > 0]) and np.array_equal(v1[w == 0], u8[w == 0]) and (v1[w == 0] == 128).all()
    sd = float(v1[w == 1].astype(np.float64).std())
    assert abs(sd - SIGMA) < 0.05 and abs(float(v1[w == 1].astype(np.float64).mean()) - 128) < 0.05, sd
    assert v1.dtype == np.uint8 and v1.min() >= 0 and v1.max() <= 255
    v0, _ = noise_frame(u8, np.zeros((416, 416)), 7)
    assert np.array_equal(v0, u8)                                                   # w 전부 0 → 원본 비트 그대로
    res["noise"] = "ok"
    # (3) 클리핑 — 255 가득한 영역에 양의 잡음은 255 에서 잘린다
    hi = np.full((416, 416), 255, np.uint8)
    vh, zh = noise_frame(hi, w, 1)
    assert vh.max() == 255 and float(((zh[w > 0] < 0) | (zh[w > 0] > 255)).mean()) > 0
    res["clip"] = "ok"
    # (4) 검사 함수·계약 — 어두운 획 두 개가 있는 밴드: 잡음 뒤에도 Otsu 모양이 유지된다
    img = np.full((416, 416), 140, np.uint8)
    img[120:150, 130:134] = 40
    img[120:150, 146:150] = 40
    ww = np.zeros((416, 416))
    ww[100:200, 100:200] = 1
    vv, zz = noise_frame(img, ww, 99)
    st = np.zeros((416, 416), bool)
    st[120:150, 130:134] = True
    st[120:150, 146:150] = True
    chk = scene_checks(img, vv, ww, zz, (120, 110, 160, 160), st)
    assert chk["outside_identical"] and chk["otsu_iou"] >= OTSU_IOU_MIN and (chk["sep_before"] - chk["sep_after"]) <= SEP_DROP_MAX, chk
    assert chk["otsu_iou"] <= 1 and chk["sep_after"] > 60 and chk["stroke_px"] == 2 * 30 * 4 and chk["n_changed_inside"] > 0
    assert chk["stroke_covered_by_otsu_before"] == 1.0 and chk["stroke_covered_by_otsu_after"] >= 0.95, chk
    assert chk["mean_shift"] <= MEAN_SHIFT_MAX and chk["clip_frac"] == 0 and contract(chk)
    res["checks"] = "ok"
    # (5) 계약 실패 분기 — 평균 밀림·모양 붕괴
    assert not contract(dict(chk, mean_shift=0.5)) and not contract(dict(chk, otsu_iou=0.5)) and not contract(dict(chk, outside_identical=False))
    assert not contract(dict(chk, sep_before=100.0, sep_after=50.0)) and not contract(dict(chk, clip_frac=0.2))
    assert contract(dict(chk, stroke_px=0, otsu_iou=None, sep_before=None, sep_after=None))      # 획 픽셀이 없는 장면은 ④ 를 건너뛴다
    res["contract"] = "ok"
    print("selftest", json.dumps(res, ensure_ascii=False), flush=True)
    return res


# ── 봉인 ───────────────────────────────────────────────────────────────────
def seal(args):
    """변형 전 봉인 — 장면 선택·시드·규칙·계약 임곗값·평가 기준. 프레임 픽셀을 읽지 않는다(pool.json 과 라벨만)."""
    for a in ("pool", "labels", "texture61", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "prereg62.json").exists(), "이미 봉인이 있는 폴더다 — 다른 폴더를 쓴다"
    lj = json.loads(args.labels.read_text(encoding="utf-8"))
    lab = {r["i"]: r for r in lj["rows"]}
    pool_rows = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    t61 = json.loads(args.texture61.read_text(encoding="utf-8"))
    tr = [r for r in pool_rows if r["split"] == "train"]
    ok = [r for r in tr if lab[r["i"]]["verified"] and lab[r["i"]]["seed"] == r["seed"]]
    n_sel = int(np.floor(SHARE * len(ok)))
    official = sorted(ok, key=lambda r: h62("noise", r["seed"]))[:n_sel]
    chosen = sorted(official, key=lambda r: h62("smoke", r["seed"]))[:args.n_smoke] if args.smoke else official
    s61 = t61["domains"]["summary"]
    seal_ = dict(
        round="62차", sealed_at=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.smoke), transform_done_before_seal=False,
        inputs=dict(pool_json_sha256=sha_file(args.pool / "pool.json"), labels_json_sha256=sha_file(args.labels), texture61_json_sha256=sha_file(args.texture61)),
        transform=dict(sigma=SIGMA, share=SHARE, blend_px=BLEND_PX,
                       formula="v = clip(rint(u8 + w·N(0, σ²)), 0, 255), u8 = pool.frames_u8[i](실제 detector 입력 416 uint8)",
                       lcd="60차 lcd_labels.json 의 glass_quad(원본 좌표)를 letterbox(r,dx,dy) 로 416 에 투영한 다각형",
                       weight="w = clip((d−1)/4, 0, 1), d = 다각형 안 픽셀에서 가장 가까운 바깥 픽셀까지의 거리 — 경계 픽셀 0, 4px 안쪽부터 1, LCD 바깥·패딩 0(비트 동일)",
                       noise="픽셀별 독립 정규분포, 장면별 시드 = sha256('62|noise-seed|<장면 seed>') 앞 8자 — 한 번 만들면 고정(같은 시드 같은 변형)",
                       scope="train split 장면만. 보호(val) 입력·기존 렌더 기본값은 건드리지 않는다. 실촬 픽셀은 쓰지 않는다.",
                       sigma_basis=f"61차 416 잔차 RMS 중앙값 Datumo {s61['datumo']['res416']['rms']['median']:.4f}·합성 {s61['synth']['res416']['rms']['median']:.4f} 의 분산 차의 제곱근 "
                                   f"{np.sqrt(s61['datumo']['res416']['rms']['median'] ** 2 - s61['synth']['res416']['rms']['median'] ** 2):.3f} → σ 2.0(지시값)"),
        selection=dict(rule="train split 의 LCD 라벨 검증 장면을 sha256('62|noise|<장면 seed>') 오름차순으로 늘어놓고 앞 floor(25%)장 — 점수·기종·값 미참조",
                       n_train=len(tr), n_labelled=len(ok), n_selected=len(official),
                       smoke_rule="연기 검사 — 정본 선택 장면을 sha256('62|smoke|<seed>') 오름차순 n_smoke 장" if args.smoke else None,
                       selected=[dict(i=r["i"], seed=r["seed"], noise_seed=int(h62("noise-seed", r["seed"])[:8], 16)) for r in chosen],
                       n_official=len(official)),
        contract=dict(
            c1="LCD 바깥·패딩(w=0) 픽셀 비트 동일 — 변형 장면 전부", c2="라벨·기하 불변 — 풀 행은 읽기만 한다(pool.json 해시 변화 없음)",
            c3=dict(rule="LCD 안(w>0) 휘도 평균 변화 |Δmean| ≤", max=MEAN_SHIFT_MAX),
            c4=dict(rule="숫자 획(원본 획 좌표를 416 로 옮긴 픽셀): 밴드 안쪽 정수 범위의 Otsu 이진화(변형 전·후 각자 임곗값, 극성은 획이 어두운지로 정함 — 어두운 획은 픽셀 ≤ 임곗값, 밝은 획은 > 임곗값) IoU ≥, "
                         "획·배경(고리) 평균 대비 감소 ≤ gray level, LCD 안 클리핑 비율 ≤. 획 픽셀이 없으면 ④ 는 건너뛴다",
                    otsu_iou_min=OTSU_IOU_MIN, sep_drop_max=SEP_DROP_MAX, clip_frac_max=CLIP_FRAC_MAX),
            c5=dict(rule="61차 자(lcd_texture_61.scene_metrics, 416, 밴드=gt_box_orig 을 416 로) 잔차 RMS 가 오르는 장면 비율 ≥ 그리고 중앙값도 오름",
                    rms_up_frac_min=RMS_UP_FRAC_MIN),
            pass_rule="변형 장면 전부가 ①③④ 를 만족하고 ⑤ 를 만족하면 통과. 미달이면 σ 를 다시 맞추지 않고 그 근거로 인계한다."),
        eval_criteria=dict(
            source="Codex 10:52 RESUMED: 채택 후보는 실촬 위치 IoU≥.50 게이트 및 값 정답의 순증, 양성 오답 확정·함정 통과 증가 없음, 보호 합성 정답 비열화",
            c1="실촬 위치: 사람 밴드 553장 top1 IoU≥.50 게이트 통과 수 B > REF",
            c2="값 정답: Datumo 정답 확정 B > REF 이고 DC238 양성 정답 확정 B ≥ REF",
            c3="양성 오답 확정 증가 없음: Datumo 오답 확정 B ≤ REF, DC238 양성 오답 확정 B ≤ REF",
            c4="함정 통과 증가 없음: 보호 음성 288(no_meter·off_lcd·code) 검출 관문 통과 수 각각 B ≤ REF, 음성 확정 수 B ≤ REF",
            c5="보호 합성 정답 비열화: val280 정답 확정 B ≥ REF",
            rule="c1~c5 전부 참이면 채택 후보, 하나라도 거짓이면 미충족 — 조건을 스스로 완화하지 않는다. REF = 25차 B 4K×r5k 의 43차 저장 행."))
    txt = json.dumps(seal_, ensure_ascii=False, indent=2)
    for bad in ("rms_before", "rms_after", "otsu_iou\"", "outside_identical"):
        assert bad not in txt, f"봉인 파일에 결과 필드가 들어갔다: {bad}"
    write_json(out / "prereg62.json", seal_)
    print("sealed", out / "prereg62.json", sha_file(out / "prereg62.json")[:16], "| smoke", bool(args.smoke), "|", seal_["sealed_at"], flush=True)
    print(f"  train {len(tr)} | LCD 라벨 검증 {len(ok)} | 정본 선택 {len(official)}(25%) | 이번 실행 {len(chosen)}장", flush=True)


# ── 실행 ───────────────────────────────────────────────────────────────────
def run(args):
    for a in ("pool", "labels", "texture61", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    pre = json.loads((out / "prereg62.json").read_text(encoding="utf-8"))
    assert pre["transform_done_before_seal"] is False and bool(pre["smoke"]) == bool(args.smoke), "봉인의 연기 검사 표시와 --smoke 이 같아야 한다"
    t0 = time.perf_counter()
    import compare_scale_2k as cs
    import lcd_texture_61 as t61
    pool = cs.Pool(args.pool)
    lab = {r["i"]: r for r in json.loads(args.labels.read_text(encoding="utf-8"))["rows"]}
    gate = dict(pool_json_sha_ok=sha_file(args.pool / "pool.json") == pre["inputs"]["pool_json_sha256"],
                labels_json_sha_ok=sha_file(args.labels) == pre["inputs"]["labels_json_sha256"],
                texture61_sha_ok=sha_file(args.texture61) == pre["inputs"]["texture61_json_sha256"], prereg62_sha256=sha_file(out / "prereg62.json"))
    gate["passed"] = all(v for k, v in gate.items() if k.endswith("_ok"))
    write_json(out / "gate.json", gate)
    assert gate["passed"], gate
    sel = pre["selection"]["selected"]
    frames, rows = [], []
    for n, s in enumerate(sel, 1):
        i = s["i"]
        pr = pool.rows[i]
        assert pr["seed"] == s["seed"] and pr["split"] == "train", ("선택 장면이 풀의 train 행과 다르다", i)
        lb = pr["letterbox"]
        gq = np.asarray(lab[i]["glass_quad"], np.float64)
        quad416 = np.stack([gq[:, 0] * lb["r"] + lb["dx"], gq[:, 1] * lb["r"] + lb["dy"]], axis=1)
        w = lcd_weight(quad416)
        u8 = np.ascontiguousarray(pool.frames_u8[i])                      # 실제 detector 입력 416
        v, z = noise_frame(u8, w, s["noise_seed"])
        g_lb = [b * lb["r"] + o for b, o in zip(pr["gt_box_orig"], (lb["dx"], lb["dy"], lb["dx"], lb["dy"]))]
        box = t61.inner_box(g_lb)
        if box is not None and (box[2] > 416 or box[3] > 416 or box[0] < 0 or box[1] < 0):
            box = (max(0, box[0]), max(0, box[1]), min(416, box[2]), min(416, box[3]))
        chk = scene_checks(u8, v, w, z, box, stroke_mask416(pool, i, lb["r"], lb["dx"], lb["dy"]))
        rms_b, rms_a = t61.scene_metrics(u8, g_lb)["summary"]["rms_median"], t61.scene_metrics(v, g_lb)["summary"]["rms_median"]
        rows.append(dict(i=i, seed=s["seed"], noise_seed=s["noise_seed"], profile=pr["profile"], value=pr["value"], glass_frac416=lab[i]["glass_frac416"],
                         weight_full_frac=float((w == 1).mean()), **chk, rms_before=rms_b, rms_after=rms_a, contract=contract(chk)))
        frames.append(v)
        if n % 50 == 0 or n == len(sel):
            print(f"  noise {n}/{len(sel)} {time.perf_counter() - t0:.0f}s", flush=True)
    frames = np.stack(frames)
    np.savez_compressed(out / "noise_frames.npz", idx=np.array([r["i"] for r in rows], np.int32), frames=frames,
                        noise_seed=np.array([r["noise_seed"] for r in rows], np.int64), sigma=np.float64(SIGMA))

    # ── 요약·계약(봉인 규칙 그대로) ──
    rb = np.array([r["rms_before"] for r in rows if r["rms_before"] is not None], dtype=np.float64)
    ra = np.array([r["rms_after"] for r in rows if r["rms_before"] is not None and r["rms_after"] is not None], dtype=np.float64)
    m_ = min(rb.size, ra.size)
    rb, ra = rb[:m_], ra[:m_]
    up = float((ra > rb).mean()) if m_ else None
    hs = [r for r in rows if r["stroke_px"] > 0]
    med = lambda v: float(np.median(v)) if len(v) else None
    summ = dict(n=len(rows), rms_before_median=med(rb), rms_after_median=med(ra), rms_up_frac=up, rms_delta_median=(med(ra - rb) if m_ else None),
                mean_shift_max=max(r["mean_shift"] for r in rows if r["mean_shift"] is not None),
                otsu_iou_min=min((r["otsu_iou"] for r in hs if r["otsu_iou"] is not None), default=None), otsu_iou_median=med([r["otsu_iou"] for r in hs if r["otsu_iou"] is not None]),
                sep_drop_max=max((r["sep_before"] - r["sep_after"] for r in hs if r["sep_before"] is not None), default=None),
                clip_frac_max=max(r["clip_frac"] for r in rows if r["clip_frac"] is not None),
                n_changed_inside_total=int(sum(r["n_changed_inside"] for r in rows)), n_inside_total=int(sum(r["n_inside"] for r in rows)),
                n_outside_total=int(sum(r["n_outside"] for r in rows)), n_without_stroke=len(rows) - len(hs),
                n_contract_fail=sum(not r["contract"] for r in rows), weight_full_frac_median=med([r["weight_full_frac"] for r in rows]))
    c14 = bool(summ["n_contract_fail"] == 0 and all(r["outside_identical"] for r in rows))
    c5 = bool(up is not None and up >= pre["contract"]["c5"]["rms_up_frac_min"] and summ["rms_after_median"] > summ["rms_before_median"])
    gate.update(outside_identical_all=bool(all(r["outside_identical"] for r in rows)),
                labels_unchanged_ok=sha_file(args.pool / "pool.json") == pre["inputs"]["pool_json_sha256"],
                contract_c1_c4=c14, contract_c5_rms_direction=c5)
    gate["passed"] = bool(gate["passed"] and gate["outside_identical_all"] and gate["labels_unchanged_ok"] and c14 and c5)
    res = dict(scope=("62차(연기 검사 — 정본 아님) " if args.smoke else "62차 ") + "416 입력 LCD 내부 미세 명암 진폭 변형(평균 0 독립 Gaussian σ=2.0, train 25%) — 프레임 생성·자동 검사",
               smoke=bool(args.smoke), sealed_at=pre["sealed_at"], gate=gate, transform=pre["transform"], contract=pre["contract"], summary=summ, rows=rows,
               files=dict(noise_frames="noise_frames.npz", n_frames=int(frames.shape[0]), frame_shape=list(frames.shape[1:]), dtype=str(frames.dtype), noise_frames_sha256=sha_file(out / "noise_frames.npz")),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), texture61_py_sha256=sha_file(HERE / "lcd_texture_61.py"), prereg62_sha256=gate["prereg62_sha256"],
                                  noise_frames_npz_sha256=sha_file(out / "noise_frames.npz")),
               environment=dict(python=platform.python_version(), numpy=np.__version__, cv2=cv2.__version__), seconds=round(time.perf_counter() - t0, 1))
    write_json(out / "noise62.json", res)
    print(json.dumps(dict(passed=gate["passed"], c1_c4=c14, c5=c5, summary=summ, seconds=res["seconds"]), ensure_ascii=False), flush=True)
    print("out", out / "noise62.json", sha_file(out / "noise62.json")[:16], "| frames", sha_file(out / "noise_frames.npz")[:16], flush=True)
    if not gate["passed"]:
        raise SystemExit("계약 미달 — σ 를 다시 맞추지 않고 noise62.json 으로 인계한다.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-smoke", type=int, default=12)
    for a in ("pool", "labels", "texture61", "out"):
        ap.add_argument(f"--{a}", type=Path)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    assert args.seal != args.run, "--seal 또는 --run 중 하나만"
    assert args.pool and args.labels and args.texture61 and args.out, "--pool --labels --texture61 --out 이 필요하다"
    (seal if args.seal else run)(args)


if __name__ == "__main__":
    main()
