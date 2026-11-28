"""58차 — 혈당 영역 바깥 고주파 윤곽이 검출 우선순위·유효 위치 점수에 미치는 영향 (2026-11-26, 무학습 A/B).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 23:19 RESUMED(원문):
"58차 단일 축은 혈당 영역 바깥의 고주파 윤곽이 검출 우선순위와 유효 위치 점수에 미치는 영향. 57차 판에서는 글자/버튼/프레임
윤곽이 함께 보였지만 별개의 장면이라 인과 확인 불가. 기존 위키/보고서에서 같은 고정 REF로 혈당 픽셀 보존·기하 고정·장면 바깥
윤곽 제거 짝 비교가 있으면 재사용. 없으면 기존 57차 실촬 짝 칸에서 Datumo/DC238 각각 최대 12장, 57차 보호 합성 짝 칸에서 최대
12장을 각 도메인별 같은 기하 구간 안에서 hash 오름차순 선택. 점수로 선택하지 말고, 장면 키·구간·수집 규약을 먼저 봉인한다.
A는 57/47차 저장 행. B만 같은 416 입력에 변형하고 25차 REF 고정으로 한 번 추론. 실제 detector 416 uint8 입력에서 GT 밴드 + 밴드
짧은 변의 10%(최소 4px, 올림) 바깥으로만 Gaussian 저역 통과(sigma=8px)를 적용한다. 경계 이음새를 막으려면 가드 바깥 8px에서
0→1로 블렌드. 바깥 블러 계산에 GT 패딩이나 letterbox가 번지지 않게 실제 영상 영역 안의 정규화 컨볼루션을 사용하고, letterbox
픽셀은 원본 유지. GT 밴드+가드 및 letterbox 영역 비트 동일을 모두 검증하고, 달라지면 관문 실패. GT는 분석용 개입 마스크 및
채점에만 쓰인다. 배포 방법으로 해석하지 않는다."
"A/B에서 유효 셀 존재·최고 유효 점수·잘못된 상자 최고 점수·순위·IoU≥.5 및 기존 관문을 저장하고, 최상위가 잘못된 위치에서
혈당 영역으로 바뀐 것과 점수만 바뀐 것을 분리한다. 영역 바깥 고주파 감소량을 입력 픽셀로 확인한다. 좌우 착시 및 가드 이음새
확인용 최대 6판에 A/B 실제 입력과 A/B 상자, 코퍼스별 대표를 포함한다. 판독기·문턱·학습·사진 추가·앱·커밋·푸시 없음.
관찰이 없다면 효과가 없는 범위를 기록한다. 착수 note 및 최종 handoff."

재사용 판정(2026-11-26 23:30): 같은 고정 REF 로 '혈당 픽셀 보존·기하 고정·장면 바깥 윤곽 제거' 짝 비교는 없다 —
probe_preprocess.py(옛 GEN9 리더 크롭 전처리)·prepare_axis_single_change_pairs.py(합성 리더 축)·analyze_score_bins.py(23차 손실 설계).
→ 없음 분기: 57차 짝 칸에서 도메인별 선택.

선택 규칙(봉인 파일에 글자 그대로 남는다): 57차 봉인 짝 칸(11칸)에 든 장면을 칸별로 sha256("58|도메인|장면키") 오름차순으로
늘어놓고, 칸은 57차 봉인 순서대로 차례로 한 장씩 뽑아 도메인당 12장을 채운다(점수 필드는 읽지 않는다).
실촬 장면키 = 사진 id, 합성 장면키 = seed.

입력 동일성 관문: A 값은 57/47차 저장 행만 쓴다. 변형 전 416 입력을 REF 에 넣은 결과가 저장 열지도와 같은지는 **관문 전용**
재추론으로 확인한다(그 결과를 A 값으로 쓰지 않는다) — 같은 입력임을 측정 없이 '코드가 같으니 같다'로 넘기지 않기 위해서다.

사용(assets_dev/train, melotts python -B -u):
  contour_outside_58.py --selftest
  contour_outside_58.py --seal --scoregap57 _diag/scoregap57_20261126 --out <새 폴더> [--smoke --smoke-n 2]
  contour_outside_58.py --run  --heat47 _diag/heatmap_47_b_20261126 --rank25 _diag/rank_ab_20261125 --pool _diag/scale_pool_20261123
      --oracle21 _diag/oracle_split_20261124 --scoregap57 _diag/scoregap57_20261126 --out <봉인 파일이 있는 그 폴더> [--smoke]
"""
import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import score_gap_57 as s57
from candidate_paths_smoke import IN_SIZE, frame_tensor, set_deterministic
from score_gap_57 import sha_file, write_json
from train_band import PAD, letterbox

HERE = Path(__file__).resolve().parent
SIGMA, BLEND_PX, GUARD_FRAC, GUARD_MIN = 8.0, 8.0, 0.10, 4      # 지시값 — 고정
RADIUS = int(np.ceil(4.0 * SIGMA))                             # 커널 반경 32px (4σ)
EPS = 1e-3                                                     # 정규화 컨변루션 분모 바닥 — 이보다 작으면 원본
IOU50, GATE_SCORE, GATE_AREA = s57.IOU50, s57.GATE_SCORE, s57.GATE_AREA
MAX_PER_DOMAIN, PANELS_PER_DOMAIN, MAX_PANELS = 12, 2, 6
DOMAINS = ("datumo", "dc238", "synth")
A_TOL_HEAT, A_TOL_SIZE = 1e-6, 1e-3                            # 입력 동일성 관문 허용오차 (점수·px)


# ── 변형 ──────────────────────────────────────────────────────────────────
def gauss_kernel(sigma, radius):
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1, dtype=np.float64) / sigma) ** 2)
    return k / k.sum()


def conv_axis(a, k, axis):
    """한 축 방향 'same' 컨변루션(0 패딩). 대칭 커널이라 상관=컨변루션. numpy 만 쓴다 — 라이브러리별 알고리즘 차이가 없게."""
    r = k.size // 2
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    ap = np.pad(a, pad)
    out = np.zeros(a.shape, dtype=np.float64)
    sl = [slice(None)] * a.ndim
    for i, kv in enumerate(k):
        sl[axis] = slice(i, i + a.shape[axis])
        out += kv * ap[tuple(sl)]
    return out


def sep_conv(a, k):
    return conv_axis(conv_axis(a, k, 0), k, 1)


def guard_of(g_lb):
    """가드 px = max(4, ceil(밴드 짧은 변 × 0.10)) — 실수 오차로 올림이 한 칸 튀지 않게 9자리에서 반올림 뒤 올린다."""
    short = float(min(g_lb[2] - g_lb[0], g_lb[3] - g_lb[1]))
    g = max(GUARD_MIN, int(np.ceil(round(GUARD_FRAC * short, 9))))
    return [g_lb[0] - g, g_lb[1] - g, g_lb[2] + g, g_lb[3] + g], g


def image_mask(img_rect, shape):
    dx0, dy0, nw, nh = img_rect
    m = np.zeros(shape, dtype=bool)
    m[dy0:dy0 + nh, dx0:dx0 + nw] = True
    return m


def outside_transform(u8, guard, img_rect):
    """B 입력을 만든다. u8=(416,416) uint8 실제 입력, guard=가드 사각형(416 좌표), img_rect=(dx,dy,nw,nh) 실제 영상 영역.
    가드 사각형이 닿는 픽셀(floor~ceil)과 letterbox 는 원본 비트 그대로. 그 바깥의 영상 픽셀만, 영상 영역∧가드 바깥 픽셀을
    유효로 하는 정규화 컨볼루션 (K*(M·u))/(K*M) (바깥은 0) 로 저역 통과하고 가드 바깥 8px 에서 0→1 로 원본과 섞는다."""
    yy, xx = np.mgrid[0:u8.shape[0], 0:u8.shape[1]]
    px0, py0 = int(np.floor(guard[0])), int(np.floor(guard[1]))
    px1, py1 = int(np.ceil(guard[2])), int(np.ceil(guard[3]))
    protect = (xx >= px0) & (xx <= px1) & (yy >= py0) & (yy <= py1)
    in_img = image_mask(img_rect, u8.shape)
    outside = in_img & ~protect
    d = np.maximum(np.maximum(np.maximum(guard[0] - xx, xx - guard[2]), np.maximum(guard[1] - yy, yy - guard[3])), 0.0)
    w = np.clip(d / BLEND_PX, 0.0, 1.0) * outside
    M = outside.astype(np.float64)
    k = gauss_kernel(SIGMA, RADIUS)
    u = u8.astype(np.float64)
    num, den = sep_conv(M * u, k), sep_conv(M, k)
    ok = den > EPS
    blur = np.where(ok, num / np.where(ok, den, 1.0), u)
    b = np.rint((1.0 - w) * u + w * blur).astype(np.uint8)
    b[~outside] = u8[~outside]                                    # 가드+밴드·letterbox 는 원본 비트 그대로
    return b, dict(protect=protect, outside=outside, w=w, den=den, in_img=in_img)


def hf_maps(u8, img_rect):
    """|이산 라플라시안| (픽셀 단위) 과 네 이웃이 영상 안인 픽셀 표시 — 고주파 감소량을 입력 픽셀로 재는 자."""
    u = u8.astype(np.float64)
    lap = np.zeros_like(u)
    lap[1:-1, 1:-1] = np.abs(4.0 * u[1:-1, 1:-1] - u[:-2, 1:-1] - u[2:, 1:-1] - u[1:-1, :-2] - u[1:-1, 2:])
    dx0, dy0, nw, nh = img_rect
    valid = np.zeros(u.shape, dtype=bool)
    valid[dy0 + 1:dy0 + nh - 1, dx0 + 1:dx0 + nw - 1] = True
    return lap, valid


def selftest():
    """변형의 분기 전부를 합성 배열로 점검한다(모델 없음)."""
    from scipy.signal import convolve2d
    rng = np.random.default_rng(5801)
    res = {}
    # (1) 컨변루션 구현 — 축별 np.correlate(대칭 커널이라 상관=컨변루션, 여기서는 비대칭 커널로 상관임을 확인)·2차원 scipy 와 같은지
    a, k5 = rng.normal(size=(9, 7)), rng.normal(size=5)
    got = conv_axis(a, k5, 0)
    assert not np.allclose(got[:, 3], np.convolve(np.pad(a[:, 3], 2), k5, mode="valid"))      # 커널을 뒤집으면 다르다
    for x in range(7):
        assert np.allclose(got[:, x], np.correlate(np.pad(a[:, x], 2), k5, mode="valid"), atol=1e-12)
    K = gauss_kernel(SIGMA, RADIUS)
    img = rng.integers(0, 256, (96, 96), dtype=np.uint8).astype(np.float64)
    assert np.allclose(sep_conv(img, K), convolve2d(np.pad(img, RADIUS), np.outer(K, K), mode="valid"), atol=1e-9)
    assert abs(K.sum() - 1.0) < 1e-12 and K.size == 65
    res["conv"] = "ok"
    # (2) 가드 규칙 — 최소 4·10% 올림
    assert [guard_of(b)[1] for b in ([0, 0, 26.8, 40], [0, 0, 40, 40], [0, 0, 95, 120], [0, 0, 120, 200], [0, 0, 104.3, 300])] == [4, 4, 10, 12, 11]
    res["guard"] = "ok"
    S = 96
    rect = (12, 10, S - 24, S - 20)
    guard = [30.0, 30.0, 60.0, 60.0]

    def frame(inner):
        u = inner.copy()
        u[:10] = PAD
        u[-10:] = PAD
        u[:, :12] = PAD
        u[:, -12:] = PAD
        return u
    # (3) 상수 영상 — 변화 0
    u = frame(np.full((S, S), 100, np.uint8))
    b, st = outside_transform(u, guard, rect)
    assert st["outside"].any() and np.array_equal(b, u)              # 바깥이 있어도 상수면 블러 값=원본
    res["constant"] = "ok"
    # (4) 무작위 영상 — 가드·letterbox 비트 동일, 바깥만 변화, 완전 블렌드(w=1) 영역은 블러 값, 이음새(0<w<1)는 원본·블러 사이값
    u = frame(rng.integers(0, 256, (S, S), dtype=np.uint8))
    b, st = outside_transform(u, guard, rect)
    assert np.array_equal(b[~st["outside"]], u[~st["outside"]]) and not st["outside"][~st["in_img"]].any()
    full = st["w"] == 1.0
    assert full.any() and (b[full] != u[full]).mean() > 0.9 and not st["protect"][st["outside"]].any()
    M = st["outside"].astype(np.float64)
    num, den = sep_conv(M * u.astype(np.float64), K), sep_conv(M, K)
    assert np.array_equal(b[full], np.rint(num[full] / den[full]).astype(np.uint8)) and (st["den"][st["outside"]] > EPS).all()
    zone = st["outside"] & (st["w"] > 0) & (st["w"] < 1)              # 이음새: 원본과 블러 사이값(반올림 ±1)
    lo = np.minimum(u[zone].astype(np.int16), num[zone] / den[zone]).astype(np.int16)
    hi = np.maximum(u[zone].astype(np.int16), num[zone] / den[zone] + 1).astype(np.int16)
    assert zone.any() and ((b[zone].astype(np.int16) >= lo - 1) & (b[zone].astype(np.int16) <= hi + 1)).all()
    assert (st["w"][st["outside"]] > 0).all()                          # 바깥 픽셀은 모두 가중치가 0보다 크다
    res["random"] = dict(outside_px=int(st["outside"].sum()), full_px=int(full.sum()), zone_px=int(zone.sum()), changed_frac_full=float((b[full] != u[full]).mean()))
    # (5) GT 가 번지지 않는다 — 보호 집합(30..60, guard 그 자체) 안 255·바깥 0: 바깥은 전부 0 그대로 (정규화하지 않으면 번진다)
    u = frame(np.zeros((S, S), np.uint8))
    u[30:61, 30:61] = 255
    b, st = outside_transform(u, guard, rect)
    naive = sep_conv(u.astype(np.float64), K)
    assert np.array_equal(b[st["outside"]], u[st["outside"]]) and (naive[st["outside"]] > 0).any()
    res["no_bleed_gt"] = f"naive max {naive[st['outside']].max():.2f} → 0"
    # (6) letterbox 가 번지지 않는다 — 영상 0·letterbox 114: 영상 테두리도 0 그대로
    u = frame(np.zeros((S, S), np.uint8))
    b, st = outside_transform(u, guard, rect)
    naive = sep_conv(u.astype(np.float64), K)
    assert np.array_equal(b, u) and (naive[st["outside"]] > 0).any()
    res["no_bleed_letterbox"] = f"naive max {naive[st['outside']].max():.2f} → 0"
    # (7) 블렌드 가중치 — 보호 픽셀(x=60) 0, 그 바깥 1px 0.125, 4px 0.5, 8px 부터 1 (축별 최대 거리)
    _, st = outside_transform(frame(np.zeros((S, S), np.uint8)), guard, rect)
    assert st["protect"][45, 60] and st["w"][45, 60] == 0.0 and abs(st["w"][45, 61] - 0.125) < 1e-12
    assert abs(st["w"][45, 64] - 0.5) < 1e-12 and st["w"][45, 68] == 1.0 and st["w"][45, 70] == 1.0
    assert st["w"][20, 45] == 1.0 and st["w"][75, 45] == 1.0            # 가드 위·아래 먼 곳
    res["blend"] = "ok"
    # (8) 밴드가 영상 테두리에 닿는 경우 — 바깥이 한쪽만 있어도 돈다
    b, st = outside_transform(frame(np.zeros((S, S), np.uint8)), [12.0, 10.0, 40.0, 40.0], rect)
    assert st["outside"].any() and np.array_equal(b[st["outside"]], np.zeros(int(st["outside"].sum()), np.uint8))
    res["band_at_border"] = "ok"
    # (9) 고주파 자 — 흐린 쪽이 작게 나온다
    la, va = hf_maps(frame(rng.integers(0, 256, (S, S), dtype=np.uint8)), rect)
    lb_, vb = hf_maps(frame(np.full((S, S), 7, np.uint8)), rect)
    assert la[va].mean() > 100 and lb_[vb].mean() == 0 and np.array_equal(va, vb)
    res["hf"] = "ok"
    print("selftest", json.dumps(res, ensure_ascii=False), flush=True)
    return res


# ── 선택·봉인 ─────────────────────────────────────────────────────────────
def scene_key(domain, r):
    return r["id"] if domain != "synth" else str(r["seed"])


def h58(domain, key):
    return hashlib.sha256(f"58|{domain}|{key}".encode("utf-8")).hexdigest()


def cell_of(r, short_bins, ar_bins):
    """57차 봉인 구간(아래 포함·위 미만)의 칸 — 짝 칸 밖·격자 밖이면 None."""
    for i in range(len(short_bins) - 1):
        for j in range(len(ar_bins) - 1):
            if short_bins[i] <= r["short416"] < short_bins[i + 1] and ar_bins[j] <= r["ar"] < ar_bins[j + 1]:
                return f"s{i}a{j}"
    return None


def geometry_only(rows):
    """점수 필드를 떼고 기하·키만 남긴다 — 선택 함수에는 이것만 넘어간다."""
    return [dict(id=r.get("id"), seed=r.get("seed"), corpus=r.get("corpus"), short416=r["short416"], ar=r["ar"]) for r in rows]


def select_domain(domain, rows, short_bins, ar_bins, paired, limit, exclude=frozenset(), reverse=False):
    """짝 칸 안 장면을 칸별로 hash 오름차순으로 늘어놓고, 칸은 봉인 순서대로 차례로 한 장씩 뽑아 limit 장을 채운다(점수는 없다).
    reverse 는 연기 검사 전용 — 정본 선택과 먼 장면을 고르기 위해 칸·hash 순서를 뒤집는다."""
    buck = {c: [] for c in paired}
    for r in rows:
        c = cell_of(r, short_bins, ar_bins)
        key = scene_key(domain, r)
        if c in buck and key not in exclude:
            buck[c].append((h58(domain, key), key, c, float(r["short416"]), float(r["ar"])))
    for c in buck:
        buck[c].sort(reverse=reverse)
    order = list(reversed(paired)) if reverse else list(paired)
    chosen, t = [], 0
    while len(chosen) < limit:
        took = False
        for c in order:
            if t < len(buck[c]) and len(chosen) < limit:
                chosen.append(buck[c][t])
                took = True
        if not took:
            break
        t += 1
    return chosen, {c: len(buck[c]) for c in paired}


def seal(args):
    """실행 전 봉인 — 장면 키·구간·수집 규약. 모델을 부르지 않고 점수를 읽지 않는다."""
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    pre57 = json.loads((args.scoregap57 / "prereg_pairs.json").read_text(encoding="utf-8"))
    short_bins, ar_bins = tuple(pre57["short_edges_px"]), tuple(pre57["ar_edges"])
    paired = list(pre57["paired_cells"])
    real = geometry_only(json.loads((args.scoregap57 / "rows_real.json").read_text(encoding="utf-8")))
    syn = geometry_only(json.loads((args.scoregap57 / "rows_synth.json").read_text(encoding="utf-8")))
    pops = {"datumo": [r for r in real if r["corpus"] == "datumo"], "dc238": [r for r in real if r["corpus"] == "dc238"], "synth": syn}
    official = {d: select_domain(d, pops[d], short_bins, ar_bins, paired, MAX_PER_DOMAIN)[0] for d in DOMAINS}
    limit = args.smoke_n if args.smoke else MAX_PER_DOMAIN
    dom = {}
    for d in DOMAINS:
        if args.smoke:
            chosen, counts = select_domain(d, pops[d], short_bins, ar_bins, paired, limit, exclude={x[1] for x in official[d]}, reverse=True)
        else:
            chosen, counts = official[d], select_domain(d, pops[d], short_bins, ar_bins, paired, MAX_PER_DOMAIN)[1]
        dom[d] = dict(n_in_domain=len(pops[d]), n_eligible=int(sum(counts.values())), cell_counts=counts,
                      selected=[dict(key=k, cell=c, short416=round(s, 4), ar=round(a, 4), hash16=h[:16]) for h, k, c, s, a in chosen])
    seal_ = dict(
        round="58차", sealed_at=time.strftime("%Y-%m-%d %H:%M:%S"), smoke=bool(args.smoke),
        inference_done_before_seal=False,
        inputs=dict(prereg57_sha256=sha_file(args.scoregap57 / "prereg_pairs.json"), scoregap57_sha256=sha_file(args.scoregap57 / "scoregap57.json"),
                    rows_real_sha256=sha_file(args.scoregap57 / "rows_real.json"), rows_synth_sha256=sha_file(args.scoregap57 / "rows_synth.json")),
        geometry=dict(short_edges_px=list(short_bins), ar_edges=list(ar_bins), paired_cells=paired, source="57차 봉인 prereg_pairs.json"),
        selection=dict(rule="57차 봉인 짝 칸 안 장면을 칸별로 sha256('58|도메인|장면키') 오름차순으로 늘어놓고, 칸은 57차 봉인 순서대로 차례로 한 장씩 "
                            "뽑아 도메인당 최대 12장. 점수·기종·값 미참조 — 선택 함수에는 기하·키만 넘긴다.",
                       scene_key="실촬=사진 id, 합성=seed", max_per_domain=limit,
                       smoke_rule=("연기 검사 — 정본 선택 장면을 빼고 칸·hash 순서를 뒤집어 도메인별 %d장" % limit) if args.smoke else None),
        transform=dict(
            input="실제 detector 416 uint8 입력(letterbox 출력 그대로) — 텐서는 u8/255",
            guard_px="max(4, ceil(밴드 짧은 변(416 px) × 0.10)) — 밴드는 사람/합성 GT 를 letterbox 좌표로 옮긴 사각형",
            protect="가드 사각형이 닿는 픽셀(각 변 floor~ceil)과 letterbox(영상 영역 밖)은 원본 비트 그대로 — 어긋나면 관문 실패",
            blur="가우시안 저역 통과 sigma=8px, 커널 반경 32px(4σ), 합 1",
            normalization="정규화 컨변루션 (K*(M*u))/(K*M), M=영상 영역∧가드 바깥, 격자 밖 0 — GT 밴드+가드·letterbox 가 블러 값에 들어오지 않는다",
            blend="가드 바깥 거리(축별 최대) 0→8px 에 블러 가중치 0→1, 원본과 선형 혼합 뒤 반올림",
            sigma_px=SIGMA, blend_px=BLEND_PX, guard_frac=GUARD_FRAC, guard_min_px=GUARD_MIN, radius_px=RADIUS, eps=EPS,
            use="분석용 개입 — 배포 방법으로 해석하지 않는다. GT 는 개입 마스크·채점에만 쓴다."),
        collection=dict(
            per_arm="유효(IoU≥.50) 셀 존재·최고 유효 점수·그 순위·잘못된 상자(IoU<.50) 최고 점수·그 순위·최상위 셀(점수·IoU·유효 여부)·"
                    "기존 관문(0.25/0.02) 유효 셀 통과·잘못된 위치 점수가 더 높음 — score_gap_57.scene_metrics + heatmap_map_47.cell_maps 그대로",
            change_classes={
                "top1_wrong_to_valid": "최상위가 잘못된 위치→혈당 영역",
                "top1_valid_to_wrong": "최상위가 혈당 영역→잘못된 위치",
                "top1_valid_kept": "최상위 혈당 영역 유지(점수만 변화 가능; 같은 셀인지 따로 기록)",
                "top1_wrong_kept": "최상위 잘못된 위치 유지·같은 셀(점수만)",
                "top1_wrong_to_other_wrong": "최상위 잘못된 위치→다른 잘못된 위치"},
            flips="유효 셀 생김/사라짐·유효 셀 관문 켜짐/꺼짐·잘못된 위치가 더 높음 켜짐/꺼짐",
            hf="영역 바깥(영상 영역∧가드 바깥, 네 이웃 영상 안) |이산 라플라시안| 평균 — A/B, 완전 블렌드(w=1)·이음새(0<w<1) 구분, 바깥 픽셀 중 바뀐 비율",
            primary="도메인별(Datumo·DC238·합성) A 대 B"),
        a_identity_gate=dict(rule="변형 전 416 입력을 REF 에 넣어 47차 heat/size·57차 heat_synth obj/sz 와 비교 — max|Δ점수|≤1e-6·max|Δ상자 px|≤1e-3. "
                                  "관문 전용(그 결과를 A 값으로 쓰지 않는다), 하나라도 어긋나면 B 를 추론하지 않는다",
                             tol_heat=A_TOL_HEAT, tol_size=A_TOL_SIZE),
        panels=dict(rule="도메인별 봉인 선택 순서 앞 2장 → 최대 6판. 왼쪽 A·가운데 B·오른쪽 |A−B|×8, 아래 가드 주변 확대. "
                         "상자 색은 판 머리글에 적고 위치에 이름을 붙이지 않는다", per_domain=PANELS_PER_DOMAIN, max=MAX_PANELS),
        domains=dom)
    txt = json.dumps(seal_, ensure_ascii=False, indent=2)
    for bad in ("best_valid_score", "global_best", "iou50_cells", "gate_pass", "wrong_location"):
        assert bad not in txt, f"봉인 파일에 점수 필드가 들어갔다: {bad}"
    (out / "prereg58.json").write_text(txt, encoding="utf-8")
    print("sealed", out / "prereg58.json", sha_file(out / "prereg58.json")[:16], "| smoke", bool(args.smoke), "|", seal_["sealed_at"], flush=True)
    for d in DOMAINS:
        v = dom[d]
        print(f"  {d}: in-domain {v['n_in_domain']} | eligible(짝 칸) {v['n_eligible']} | cells {v['cell_counts']}", flush=True)
        print("    selected", [(x["cell"], x["key"][-10:], x["short416"], x["ar"]) for x in v["selected"]], flush=True)


# ── 실행 ─────────────────────────────────────────────────────────────────
def u8_to_x(u8):
    """u8 → (1,1,416,416) float32/255. candidate_paths_smoke.frame_tensor 와 같은 산술(u8→float32→/255) 에 배치 차원까지 —
    letterbox 를 다시 거치지 않는다(47차는 frame_tensor(arr)[0].unsqueeze(0))."""
    return torch.from_numpy(np.ascontiguousarray(u8)).float().div(255).unsqueeze(0).unsqueeze(0)


def full_metrics(heat, size, lb, hb):
    """57차 scene_metrics 그대로 + 이 차가 더 저장하는 것(최상위 유효 여부, 유효·잘못된 상자 최고 점수의 순위·셀·상자)."""
    import heatmap_map_47 as h47
    m = s57.scene_metrics(heat, size, lb, hb)
    mp = h47.cell_maps(heat, size, lb, hb)
    G = heat.shape[0]
    flat, rank, iou4 = heat.ravel(), mp["rank"].ravel(), np.asarray(mp["iou4"]).ravel()
    X0, Y0, X1, Y1 = mp["X0"].ravel(), mp["Y0"].ravel(), mp["X1"].ravel(), mp["Y1"].ravel()
    top = int(flat.argmax())
    out = dict(m, top1_valid=bool(iou4[top] >= IOU50), top1_index=top, top1_iou4=float(iou4[top]))
    for name, mask in (("valid", iou4 >= IOU50), ("wrong", iou4 < IOU50)):
        idx = np.flatnonzero(mask)
        if idx.size:
            b = int(idx[np.argmax(flat[idx])])
            out.update({f"best_{name}_score": float(flat[b]), f"best_{name}_rank": int(rank[b]), f"best_{name}_cell": [b % G, b // G],
                        f"best_{name}_box": [float(X0[b]), float(Y0[b]), float(X1[b]), float(Y1[b])]})
        else:
            out.update({f"best_{name}_score": None, f"best_{name}_rank": None, f"best_{name}_cell": None, f"best_{name}_box": None})
    return out


def classify(a, b):
    """최상위가 잘못된 위치→혈당 영역으로 바뀐 것과 점수만 바뀐 것을 가른다(봉인 collection.change_classes)."""
    same = a["top1_index"] == b["top1_index"]
    if not a["top1_valid"] and b["top1_valid"]:
        c = "top1_wrong_to_valid"
    elif a["top1_valid"] and not b["top1_valid"]:
        c = "top1_valid_to_wrong"
    elif a["top1_valid"] and b["top1_valid"]:
        c = "top1_valid_kept"
    else:
        c = "top1_wrong_kept" if same else "top1_wrong_to_other_wrong"
    flips = dict(top1_cell_same=bool(same),
                 valid_appears=bool(a["iou50_cells"] == 0 and b["iou50_cells"] > 0),
                 valid_lost=bool(a["iou50_cells"] > 0 and b["iou50_cells"] == 0),
                 gate_on=bool((not a["gate_pass_valid"]) and b["gate_pass_valid"]),
                 gate_off=bool(a["gate_pass_valid"] and (not b["gate_pass_valid"])),
                 wrong_higher_on=bool((not a["wrong_location_higher"]) and b["wrong_location_higher"]),
                 wrong_higher_off=bool(a["wrong_location_higher"] and (not b["wrong_location_higher"])))
    return c, flips


def hf_facts(u_a, u_b, st, img_rect):
    """영역 바깥 고주파 감소량을 입력 픽셀로 잰다."""
    la, va = hf_maps(u_a, img_rect)
    lb_, _ = hf_maps(u_b, img_rect)
    out = st["outside"]
    full, zone = out & (st["w"] == 1.0), out & (st["w"] > 0) & (st["w"] < 1)
    prot = st["protect"] & st["in_img"]
    mean = lambda m, x: float(x[m].mean()) if m.any() else None
    return dict(outside_px=int(out.sum()), full_px=int(full.sum()), zone_px=int(zone.sum()), guard_px=int(prot.sum()),
                outside_valid_px=int((out & va).sum()), outside_changed_px=int(np.count_nonzero(u_b[out] != u_a[out])),
                mean_abs_change_outside=float(np.abs(u_b[out].astype(np.int16) - u_a[out].astype(np.int16)).mean()),
                hf_outside_a=mean(out & va, la), hf_outside_b=mean(out & va, lb_),
                hf_full_a=mean(full & va, la), hf_full_b=mean(full & va, lb_),
                hf_zone_a=mean(zone & va, la), hf_zone_b=mean(zone & va, lb_),
                hf_guard_a=mean(prot & va, la))


def domain_summary(rows):
    has_a = [r for r in rows if r["a"]["iou50_cells"] > 0]
    has_b = [r for r in rows if r["b"]["iou50_cells"] > 0]
    med = lambda v: float(np.median(v)) if len(v) else None

    def sign(v):
        return dict(up=sum(1 for x in v if x > 0), down=sum(1 for x in v if x < 0), same=sum(1 for x in v if x == 0),
                    median=med(v), min=min(v) if v else None, max=max(v) if v else None, max_abs=max(abs(x) for x in v) if v else None)

    def ratio(key):
        v = [r["hf"][key + "_b"] / r["hf"][key + "_a"] for r in rows if r["hf"].get(key + "_a") and r["hf"].get(key + "_b") is not None]
        return dict(n=len(v), median=med(v), max=max(v) if v else None) if v else None
    n_out = [r["hf"]["outside_px"] for r in rows]
    return dict(
        n=len(rows), cells=dict(sorted(Counter(r["cell"] for r in rows).items())),
        short416=[round(min(r["short416"] for r in rows), 1), round(max(r["short416"] for r in rows), 1)],
        ar=[round(min(r["ar"] for r in rows), 2), round(max(r["ar"] for r in rows), 2)],
        has_valid=dict(a=len(has_a), b=len(has_b)),
        best_valid_median=dict(a=med([r["a"]["best_valid_score"] for r in has_a]), b=med([r["b"]["best_valid_score"] for r in has_b])),
        best_valid_rank_median=dict(a=med([r["a"]["best_valid_rank"] for r in has_a]), b=med([r["b"]["best_valid_rank"] for r in has_b])),
        top1_valid=dict(a=sum(r["a"]["top1_valid"] for r in rows), b=sum(r["b"]["top1_valid"] for r in rows)),
        gate_pass_valid=dict(a=sum(r["a"]["gate_pass_valid"] for r in rows), b=sum(r["b"]["gate_pass_valid"] for r in rows)),
        any_gate=dict(a=sum(r["a"]["any_gate"] for r in rows), b=sum(r["b"]["any_gate"] for r in rows)),
        wrong_location_higher=dict(a=sum(r["a"]["wrong_location_higher"] for r in has_a), b=sum(r["b"]["wrong_location_higher"] for r in has_b)),
        change=dict(sorted(Counter(r["change"] for r in rows).items())),
        top1_cell_same=sum(r["flips"]["top1_cell_same"] for r in rows),
        flips={k: sum(r["flips"][k] for r in rows) for k in ("valid_appears", "valid_lost", "gate_on", "gate_off", "wrong_higher_on", "wrong_higher_off")},
        delta=dict(best_valid=sign([r["delta"]["best_valid"] for r in rows if r["delta"]["best_valid"] is not None]),
                   best_wrong=sign([r["delta"]["best_wrong"] for r in rows if r["delta"]["best_wrong"] is not None]),
                   top1=sign([r["delta"]["top1"] for r in rows]),
                   best_valid_rank=dict(up=sum(1 for r in rows if r["delta"]["best_valid_rank"] is not None and r["delta"]["best_valid_rank"] > 0),
                                        down=sum(1 for r in rows if r["delta"]["best_valid_rank"] is not None and r["delta"]["best_valid_rank"] < 0),
                                        same=sum(1 for r in rows if r["delta"]["best_valid_rank"] == 0))),
        hf=dict(outside_a=med([r["hf"]["hf_outside_a"] for r in rows if r["hf"]["hf_outside_a"] is not None]),
                outside_b=med([r["hf"]["hf_outside_b"] for r in rows if r["hf"]["hf_outside_b"] is not None]),
                ratio_outside=ratio("hf_outside"), ratio_full=ratio("hf_full"), ratio_zone=ratio("hf_zone"),
                scenes_outside_hf_increased=sum(1 for r in rows if r["hf"]["hf_outside_a"] is not None and r["hf"]["hf_outside_b"] is not None and r["hf"]["hf_outside_b"] > r["hf"]["hf_outside_a"]),
                guard_a=med([r["hf"]["hf_guard_a"] for r in rows if r["hf"]["hf_guard_a"] is not None])),
        pixels=dict(outside_px=dict(min=min(n_out), median=med(n_out), max=max(n_out)) if n_out else None,
                    changed_outside_frac=med([r["hf"]["outside_changed_px"] / r["hf"]["outside_px"] for r in rows if r["hf"]["outside_px"]]),
                    full_frac_of_outside=med([r["hf"]["full_px"] / r["hf"]["outside_px"] for r in rows if r["hf"]["outside_px"]]),
                    mean_abs_change_outside=med([r["hf"]["mean_abs_change_outside"] for r in rows if r["hf"]["outside_px"]]),
                    guard_px=med([r["guard_px"] for r in rows])))


def make_panel(n, sc, row, out, smoke):
    """한 장판: 왼쪽 A·가운데 B·오른쪽 |A−B|×8, 아래 가드 주변 확대. 위치에 이름을 붙이지 않는다(ASCII 라벨만)."""
    S, GAP, HEAD, ZH = 2, 8, 132, 200
    W = IN_SIZE * S
    f_big, f_small = s57.font(18), s57.font(13)
    WHITE, GREY, CYAN, RED, GREEN, YELLOW = (255, 255, 255), (170, 170, 170), (0, 230, 255), (255, 60, 60), (60, 255, 90), (255, 230, 0)
    r_, dx_, dy_ = sc["lb"]["r"], sc["lb"]["dx"], sc["lb"]["dy"]
    hb = [sc["hb"][0] * r_ + dx_, sc["hb"][1] * r_ + dy_, sc["hb"][2] * r_ + dx_, sc["hb"][3] * r_ + dy_]
    BL = lambda b: [b[0] * S, b[1] * S, b[2] * S, b[3] * S]                       # 이미 416 좌표인 사각형(가드·사람 밴드)

    def BO(b):                                                                     # 원본 좌표 상자(global_best.box·cell_maps 의 X0..Y1) → 416 → 판 배율
        """좌표계 결함 막기: 416 로 옮긴 상자는 그 셀 중심 ((x+.5)/G·416, (y+.5)/G·416) 을 담아야 한다 — 57차 판과 같은 변환."""
        return [(b[0] * r_ + dx_) * S, (b[1] * r_ + dy_) * S, (b[2] * r_ + dx_) * S, (b[3] * r_ + dy_) * S]
    G = sc["heat_a"].shape[0]

    def check(m):
        """그림을 기록에 묶는다 — 판에 그릴 상자(원본 좌표 → 416)는 그 셀 중심 ((x+.5)/G·416, (y+.5)/G·416) 을 담아야 한다."""
        gb = m["global_best"]
        pairs = [(gb["cell"], gb["box"])] + ([(m["best_valid_cell"], m["best_valid_box"])] if m["best_valid_box"] is not None else [])
        for cell, box in pairs:
            cx, cy = (cell[0] + .5) / G * IN_SIZE, (cell[1] + .5) / G * IN_SIZE
            x0, y0, x1, y1 = box[0] * r_ + dx_, box[1] * r_ + dy_, box[2] * r_ + dx_, box[3] * r_ + dy_
            assert x0 <= cx <= x1 and y0 <= cy <= y1, ("상자가 자기 셀 중심을 담지 않는다 — 좌표계 오류", cell, box)
        return True

    def tile(u8, m):
        im = Image.fromarray(u8).convert("RGB").resize((W, W), Image.NEAREST)
        d = ImageDraw.Draw(im)
        d.rectangle(BL(sc["guard"]), outline=YELLOW, width=1)
        d.rectangle(BL(hb), outline=CYAN, width=2)
        d.rectangle(BO(m["global_best"]["box"]), outline=RED, width=2)
        if m["best_valid_box"] is not None:
            d.rectangle(BO(m["best_valid_box"]), outline=GREEN, width=2)
        return im
    diff = np.clip(np.abs(sc["u8_b"].astype(np.int16) - sc["u8"].astype(np.int16)) * 8, 0, 255).astype(np.uint8)
    imd = Image.fromarray(diff).convert("RGB").resize((W, W), Image.NEAREST)
    dd = ImageDraw.Draw(imd)
    dd.rectangle(BL(sc["guard"]), outline=YELLOW, width=1)
    dx0, dy0, nw, nh = sc["img_rect"]
    dd.rectangle([dx0 * S, dy0 * S, (dx0 + nw) * S, (dy0 + nh) * S], outline=GREY, width=1)
    check(row["a"]) and check(row["b"])
    gx0, gy0, gx1, gy1 = sc["guard"]
    win = [int(max(0, np.floor(gx0) - 40)), int(max(0, np.floor(gy0) - 40)), int(min(IN_SIZE, np.ceil(gx1) + 40)), int(min(IN_SIZE, np.ceil(gy1) + 40))]

    def zoom(arr):
        c = arr[win[1]:win[3], win[0]:win[2]]
        f = ZH / c.shape[0]
        return Image.fromarray(c).convert("RGB").resize((max(1, int(round(c.shape[1] * f))), ZH), Image.NEAREST)
    za, zb, zd = zoom(sc["u8"]), zoom(sc["u8_b"]), zoom(diff)
    cw, zw = 3 * W + 2 * GAP, za.width + zb.width + zd.width + 2 * GAP
    zy = HEAD + W + GAP
    canvas = Image.new("RGB", (max(cw, zw), zy + ZH + 24), (16, 16, 16))
    canvas.paste(tile(sc["u8"], row["a"]), (0, HEAD))
    canvas.paste(tile(sc["u8_b"], row["b"]), (W + GAP, HEAD))
    canvas.paste(imd, (2 * (W + GAP), HEAD))
    canvas.paste(za, (0, zy))
    canvas.paste(zb, (za.width + GAP, zy))
    canvas.paste(zd, (za.width + zb.width + 2 * GAP, zy))
    d = ImageDraw.Draw(canvas)
    a, b, hf, fl = row["a"], row["b"], row["hf"], row["flips"]
    tf = lambda v: "T" if v else "F"
    arm = lambda m: f"top1 score {m['global_best']['score']:.4f} IoU {m['global_best']['iou']:.2f} valid {tf(m['top1_valid'])} | best valid " \
                    f"{'n/a' if m['best_valid_score'] is None else format(m['best_valid_score'], '.4f')} rank {m['best_valid_rank']} | gate on a valid cell {tf(m['gate_pass_valid'])} | wrong location higher {tf(m['wrong_location_higher'])}"
    dv = row["delta"]["best_valid"]
    ha, hb_ = hf["hf_outside_a"], hf["hf_outside_b"]
    ratio = "n/a" if (ha is None or hb_ is None or ha == 0) else f"{hb_ / ha:.3f}"
    outside = hf["outside_px"]
    d.text((10, 4), f"58 {'SMOKE ' if smoke else ''}p{n}  {row['domain']}  key ...{row['key'][-10:]}  | band short {row['short416']:.1f}px(416) aspect {row['ar']:.2f} cell {row['cell']} guard {row['guard_px']}px", fill=WHITE, font=f_big)
    d.text((10, 30), f"outside |lap| mean: A {'n/a' if ha is None else format(ha, '.2f')} -> B {'n/a' if hb_ is None else format(hb_, '.2f')} (x{ratio}) | outside px {outside}, changed {hf['outside_changed_px'] / outside:.3f} | full-blend px {hf['full_px']}, seam px {hf['zone_px']}", fill=WHITE, font=f_small)
    d.text((10, 52), f"A  {arm(a)}", fill=WHITE, font=f_small)
    d.text((10, 72), f"B  {arm(b)}", fill=WHITE, font=f_small)
    d.text((10, 92), f"change: {row['change']} | top1 cell same {tf(fl['top1_cell_same'])} | delta top1 {row['delta']['top1']:+.3e} | delta best valid {'n/a' if dv is None else format(dv, '+.3e')}", fill=WHITE, font=f_small)
    d.text((10, 112), "A  actual input  (LEFT)", fill=CYAN, font=f_small)
    d.text((W + GAP + 10, 112), "B  outside low-pass  (MIDDLE)", fill=CYAN, font=f_small)
    d.text((2 * (W + GAP) + 10, 112), "|A-B| x8  (RIGHT)", fill=CYAN, font=f_small)
    d.text((10, zy + ZH + 4), "boxes: cyan human band | yellow guard | red top-1 box | green best valid-cell box | bottom row: zoom around the guard, unannotated (A | B | |A-B| x8)", fill=GREY, font=f_small)
    Image.fromarray(sc["u8"]).save(out / "panels" / f"p{n}_A_input_416.png")
    Image.fromarray(sc["u8_b"]).save(out / "panels" / f"p{n}_B_input_416.png")
    png = out / "panels" / f"p{n}_{row['domain']}.png"
    canvas.save(png)
    return dict(panel=png.name, png_sha256=sha_file(png), domain=row["domain"], key=row["key"], cell=row["cell"], change=row["change"],
                A_input=f"p{n}_A_input_416.png", A_input_sha256=sha_file(out / "panels" / f"p{n}_A_input_416.png"),
                B_input=f"p{n}_B_input_416.png", B_input_sha256=sha_file(out / "panels" / f"p{n}_B_input_416.png"),
                A_input_sha256_bytes=hashlib.sha256(sc["u8"].tobytes()).hexdigest(), B_input_sha256_bytes=hashlib.sha256(sc["u8_b"].tobytes()).hexdigest())


def run(args):
    for a in ("heat47", "rank25", "pool", "scoregap57", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    seal_path = out / "prereg58.json"
    assert seal_path.is_file(), "봉인(prereg58.json)이 있는 폴더를 --out 으로 준다 — 봉인 없이는 추론하지 않는다"
    pre = json.loads(seal_path.read_text(encoding="utf-8"))
    assert pre["inference_done_before_seal"] is False
    assert bool(pre["smoke"]) == bool(args.smoke), "봉인의 연기 검사 표시와 --smoke 이 같아야 한다"
    smoke = bool(args.smoke)
    seal_sha = sha_file(seal_path)
    (out / "panels").mkdir(exist_ok=True)
    t0 = time.perf_counter()
    import verify_path_contract_32 as vpc
    import diagnose_w_3seed as d3
    import score_w_real as sw
    import compare_scale_2k as cs
    import heatmap_map_47 as h47
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d3.DEVICE = dev
    sel_path = args.rank25 / "ckpt" / "SEL_rank_B_4000.pt"

    # ── 0) 파일 관문 ──
    h47j = json.loads((args.heat47 / "heatmap47.json").read_text(encoding="utf-8"))
    g57 = json.loads((args.scoregap57 / "scoregap57.json").read_text(encoding="utf-8"))
    hb57 = g57["hash_bindings"]
    gate = dict(
        heat47_rows_sha_ok=sha_file(args.heat47 / "rows_raw.jsonl") == h47j["hash_bindings"]["rows_raw_sha256"],
        heat47_npz_sha_ok=sha_file(args.heat47 / "heat_raw.npz") == h47j["hash_bindings"]["raw_npz_sha256"],
        scoregap57_json_sha_prefix_ok=sha_file(args.scoregap57 / "scoregap57.json").startswith("e148e740c9e0fdb0"),
        scoregap57_json_sha_ok=sha_file(args.scoregap57 / "scoregap57.json") == pre["inputs"]["scoregap57_sha256"],
        prereg57_sha_ok=sha_file(args.scoregap57 / "prereg_pairs.json") == hb57["prereg_sha256"] == pre["inputs"]["prereg57_sha256"],
        heat_synth_sha_ok=sha_file(args.scoregap57 / "heat_synth.npz") == hb57["heat_synth_sha256"],
        rows_real_sha_ok=sha_file(args.scoregap57 / "rows_real.json") == pre["inputs"]["rows_real_sha256"],
        rows_synth_sha_ok=sha_file(args.scoregap57 / "rows_synth.json") == pre["inputs"]["rows_synth_sha256"],
        pool_json_sha_ok=sha_file(args.pool / "pool.json") == hb57["pool_json_sha256"],
        ref_ckpt_sha256=sha_file(sel_path))
    gate["ref_ckpt_sha_ok"] = gate["ref_ckpt_sha256"].startswith("7310365c")
    write_json(out / "gate.json", gate)

    # ── 1) 저장 행 적재 + A 행 동일성(추론 0): npz → scene_metrics → 57차 행 ──
    rows47 = h47.lines(args.heat47 / "rows_raw.jsonl")
    z = np.load(args.heat47 / "heat_raw.npz")
    assert len(rows47) == 553 and [str(v) for v in z["ids"]] == [r["id"] for r in rows47]
    k47 = {str(i): k for k, i in enumerate(z["ids"])}
    real57 = json.loads((args.scoregap57 / "rows_real.json").read_text(encoding="utf-8"))
    syn57 = json.loads((args.scoregap57 / "rows_synth.json").read_text(encoding="utf-8"))
    zs = np.load(args.scoregap57 / "heat_synth.npz")
    seeds_s = [int(v) for v in zs["seeds"]]
    assert seeds_s == [r["seed"] for r in syn57] and [r["id"] for r in real57] == [r["id"] for r in rows47]
    pool = cs.Pool(args.pool)
    by_seed = {r["seed"]: r for r in pool.rows}
    FIELDS = ("best_valid_score", "iou50_cells", "gate_pass_valid", "wrong_location_higher", "any_gate")

    def same_row(m, s):
        return all(m[f] == s[f] for f in FIELDS) and m["global_best"] == s["global_best"]
    n_eq = dict(real=0, synth=0)
    for k, r in enumerate(rows47):
        n_eq["real"] += same_row(s57.scene_metrics(z["heat"][k], z["size"][k], r["letterbox"], r["hb"]), real57[k])
    for k, s in enumerate(syn57):
        pr = by_seed[s["seed"]]
        n_eq["synth"] += same_row(s57.scene_metrics(np.asarray(zs["obj"][k], dtype=np.float32), zs["sz"][k].astype(np.float32),
                                                    {a_: pr["letterbox"][a_] for a_ in ("r", "dx", "dy")}, [float(v) for v in pr["gt_box_orig"]]), syn57[k])
    gate["a_rows_identity"] = dict(n_eq, passed=n_eq["real"] == 553 and n_eq["synth"] == 120)
    print("A rows from npz == 57 rows:", n_eq, flush=True)

    # ── 2) 선택 장면의 실제 416 uint8 입력(변형 전) ──
    fz = json.loads(sw.FREEZE.read_text(encoding="utf-8"))
    photos, _c, mism, missing = sw.build_lists(fz, None)
    assert not mism and not missing and len(photos) == 2745, (len(photos), bool(mism), bool(missing))
    by_id = {p["id"]: p for p in photos}
    scenes = []
    for d_ in DOMAINS:
        for s in pre["domains"][d_]["selected"]:
            if d_ == "synth":
                pr = by_seed[int(s["key"])]
                u8 = np.ascontiguousarray(pool.frames_u8[pr["i"]])
                lb_img, r_, dx_, dy_ = letterbox(pool.gray(pr["i"]), IN_SIZE)
                assert np.array_equal(lb_img, u8), ("풀 프레임과 letterbox(회색) 이 다름", s["key"])
                lb = {a_: pr["letterbox"][a_] for a_ in ("r", "dx", "dy")}
                assert (r_, dx_, dy_) == (lb["r"], lb["dx"], lb["dy"])
                hb = [float(v) for v in pr["gt_box_orig"]]
                disp = pool.gray(pr["i"]).shape[:2]
                heat_a, size_a, k = np.asarray(zs["obj"][seeds_s.index(int(s["key"]))], dtype=np.float32), zs["sz"][seeds_s.index(int(s["key"]))].astype(np.float32), seeds_s.index(int(s["key"]))
            else:
                r47, p = rows47[k47[s["key"]]], by_id[s["key"]]
                arr, _meta = sw.load_display(p["path"])
                u8, r_, dx_, dy_ = letterbox(arr, IN_SIZE)
                assert dict(r=r_, dx=dx_, dy=dy_) == r47["letterbox"], ("letterbox 파라미터가 47차와 다름", s["key"])
                assert tuple(int(v) for v in arr.shape[:2]) == tuple(r47["disp"])
                lb, hb, disp, k = r47["letterbox"], [float(v) for v in r47["hb"]], arr.shape[:2], k47[s["key"]]
                heat_a, size_a = z["heat"][k], z["size"][k]
            nw, nh = int(round(disp[1] * lb["r"])), int(round(disp[0] * lb["r"]))
            g_lb = [hb[0] * lb["r"] + lb["dx"], hb[1] * lb["r"] + lb["dy"], hb[2] * lb["r"] + lb["dx"], hb[3] * lb["r"] + lb["dy"]]
            guard, gpx = guard_of(g_lb)
            scenes.append(dict(domain=d_, key=s["key"], cell=s["cell"], k=k, u8=u8, lb=lb, hb=hb, img_rect=(int(lb["dx"]), int(lb["dy"]), nw, nh),
                               g_lb=g_lb, guard=guard, guard_px=gpx, heat_a=heat_a, size_a=size_a))
    assert not sw.verify_images([by_id[sc["key"]] for sc in scenes if sc["domain"] != "synth"]), "사진 SHA 불일치"
    print("inputs built", len(scenes), {d_: sum(1 for sc in scenes if sc["domain"] == d_) for d_ in DOMAINS}, flush=True)

    # ── 3) 입력 동일성 관문(관문 전용 재추론 — A 값으로 쓰지 않는다) ──
    sel = d3.load_sel(sel_path)
    ident_path = out / "a_identity.json"
    if ident_path.is_file():
        ident = json.loads(ident_path.read_text(encoding="utf-8"))
        reuse = ident.get("seal_sha256") == seal_sha and [x["key"] for x in ident["rows"]] == [sc["key"] for sc in scenes]
    else:
        reuse = False
    if not reuse:
        rows_i = []
        with torch.no_grad():
            for sc in scenes:
                o, s_ = sel(u8_to_x(sc["u8"]).to(dev))                       # 변형 전 입력 — 47/57차 와 같은 단일 이미지 추론
                heat = torch.sigmoid(o[0, 0]).cpu().numpy().astype(np.float32)
                size = (torch.sigmoid(s_[0]).cpu().numpy() * IN_SIZE).astype(np.float32)
                rows_i.append(dict(domain=sc["domain"], key=sc["key"], max_abs_d_heat=float(np.abs(heat - sc["heat_a"]).max()),
                                   max_abs_d_size=float(np.abs(size - sc["size_a"]).max()),
                                   exact=bool(np.array_equal(heat, sc["heat_a"]) and np.array_equal(size, sc["size_a"]))))
        ident = dict(seal_sha256=seal_sha, n=len(rows_i), rows=rows_i, rule=pre["a_identity_gate"]["rule"])
        write_json(ident_path, ident)
    ident.update(ran_this_execution=not reuse, passed=all(x["max_abs_d_heat"] <= A_TOL_HEAT and x["max_abs_d_size"] <= A_TOL_SIZE for x in ident["rows"]),
                 exact=sum(x["exact"] for x in ident["rows"]), max_abs_d_heat=max(x["max_abs_d_heat"] for x in ident["rows"]),
                 max_abs_d_size=max(x["max_abs_d_size"] for x in ident["rows"]))
    gate["a_input_identity"] = dict(passed=ident["passed"], n=ident["n"], exact=ident["exact"], max_abs_d_heat=ident["max_abs_d_heat"], max_abs_d_size=ident["max_abs_d_size"])
    gate["passed"] = all(v for k_, v in gate.items() if k_.endswith("_ok")) and gate["a_rows_identity"]["passed"] and ident["passed"]
    write_json(out / "gate.json", gate)
    print("A input identity:", {k_: ident[k_] for k_ in ("n", "exact", "max_abs_d_heat", "max_abs_d_size", "passed")}, "| ran", not reuse, flush=True)
    assert gate["passed"], ("관문 미통과 — B 를 추론하지 않는다", gate)

    # ── 4) B 변형 + 비트 동일 관문 ──
    for sc in scenes:
        b, st = outside_transform(sc["u8"], sc["guard"], sc["img_rect"])
        sc.update(u8_b=b, st=st, bit_protect=bool(np.array_equal(b[~st["outside"]], sc["u8"][~st["outside"]])),
                  bit_letterbox=bool(np.array_equal(b[~st["in_img"]], sc["u8"][~st["in_img"]])), hf=hf_facts(sc["u8"], b, st, sc["img_rect"]))
    gate["bit_identity"] = dict(n=len(scenes), protect_all=all(sc["bit_protect"] for sc in scenes), letterbox_all=all(sc["bit_letterbox"] for sc in scenes),
                                protect_px_total=int(sum(sc["st"]["protect"].sum() for sc in scenes)), outside_px_total=int(sum(sc["st"]["outside"].sum() for sc in scenes)),
                                outside_changed_scenes=sum(1 for sc in scenes if sc["hf"]["outside_changed_px"] > 0))
    gate["passed"] = gate["passed"] and gate["bit_identity"]["protect_all"] and gate["bit_identity"]["letterbox_all"]
    write_json(out / "gate.json", gate)
    print("bit identity:", gate["bit_identity"], flush=True)
    assert gate["passed"], ("비트 동일 관문 미통과", gate["bit_identity"])

    # ── 5) B 추론 — 한 번(같은 봉인·같은 REF 의 앞선 결과가 있으면 모델을 부르지 않는다) ──
    heat_path = out / "heat_b.npz"
    if heat_path.is_file():
        zb = np.load(heat_path)
        assert [str(v) for v in zb["keys"]] == [sc["key"] for sc in scenes] and str(zb["seal_sha"][()]) == seal_sha, "저장된 B 열지도가 봉인과 다르다"
        heats, sizes = list(zb["heat"]), list(zb["size"])
        b_inf = dict(ran_this_execution=False, reused=heat_path.name, n=len(scenes), sha256=sha_file(heat_path))
    else:
        heats, sizes = [], []
        try:
            with torch.no_grad():
                for sc in scenes:
                    o, s_ = sel(u8_to_x(sc["u8_b"]).to(dev))
                    heats.append(torch.sigmoid(o[0, 0]).cpu().numpy().astype(np.float32))
                    sizes.append((torch.sigmoid(s_[0]).cpu().numpy() * IN_SIZE).astype(np.float32))
        finally:
            if len(heats) == len(scenes):
                np.savez_compressed(heat_path, heat=np.stack(heats), size=np.stack(sizes), keys=np.array([sc["key"] for sc in scenes]), seal_sha=np.array(seal_sha))
        b_inf = dict(ran_this_execution=True, n=len(scenes), sha256=sha_file(heat_path))
    print("B inference:", b_inf, flush=True)

    # ── 6) A/B 행 ──
    rows = []
    for j, sc in enumerate(scenes):
        a = full_metrics(sc["heat_a"], sc["size_a"], sc["lb"], sc["hb"])
        b = full_metrics(heats[j], sizes[j], sc["lb"], sc["hb"])
        stored = syn57[sc["k"]] if sc["domain"] == "synth" else real57[sc["k"]]
        assert same_row(a, stored), ("A 값이 57차 저장 행과 다름", sc["key"])
        cls, flips = classify(a, b)
        dd = lambda x, y: None if x is None or y is None else y - x
        rows.append(dict(domain=sc["domain"], key=sc["key"], cell=sc["cell"], guard_px=sc["guard_px"], short416=a["short416"], ar=a["ar"],
                         img_rect=list(sc["img_rect"]), g_lb416=[round(v, 3) for v in sc["g_lb"]], guard416=[round(v, 3) for v in sc["guard"]],
                         change=cls, flips=flips, hf=sc["hf"], bit=dict(protect=sc["bit_protect"], letterbox=sc["bit_letterbox"]),
                         delta=dict(best_valid=dd(a["best_valid_score"], b["best_valid_score"]), best_wrong=dd(a["best_wrong_score"], b["best_wrong_score"]),
                                    top1=b["global_best"]["score"] - a["global_best"]["score"],
                                    best_valid_rank=None if a["best_valid_rank"] is None or b["best_valid_rank"] is None else b["best_valid_rank"] - a["best_valid_rank"]),
                         a=a, b=b))
    with open(out / "rows_ab.jsonl", "w", encoding="utf-8") as f:
        for r_ in rows:
            f.write(json.dumps(vpc.jsonable(r_), ensure_ascii=False) + "\n")

    # ── 7) 판 ≤6 — 도메인별 봉인 선택 순서 앞 2장 ──
    man, n = [], 0
    for d_ in DOMAINS:
        for r_ in [r_ for r_ in rows if r_["domain"] == d_][:PANELS_PER_DOMAIN]:
            if n >= MAX_PANELS:
                break
            n += 1
            man.append(make_panel(n, scenes[[sc["key"] for sc in scenes].index(r_["key"])], r_, out, smoke))
    (out / "panels" / "manifest.json").write_text(json.dumps(dict(n=len(man), rows=man), ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 8) 요약 ──
    doms = {d_: domain_summary([r_ for r_ in rows if r_["domain"] == d_]) for d_ in DOMAINS}
    relocated = sum(v["change"].get(c_, 0) for v in doms.values() for c_ in ("top1_wrong_to_valid", "top1_valid_to_wrong", "top1_wrong_to_other_wrong"))
    flips_n = sum(sum(v["flips"].values()) for v in doms.values())
    allr = domain_summary(rows)
    res = dict(
        scope="58차 — 혈당 영역 바깥 고주파 윤곽(가드 바깥 저역 통과)이 25차 REF 의 검출 우선순위·유효 위치 점수에 미치는 영향. 무학습 A/B — A 는 57/47차 저장 행, "
              "B 는 같은 416 입력의 가드 바깥만 변형해 1회 추론. 분석용 개입 — 배포 방법이 아니다.",
        smoke=smoke, device=dev,
        seal=dict(path="prereg58.json", sha256=seal_sha, sealed_at=pre["sealed_at"], selection=pre["selection"], transform=pre["transform"], collection=pre["collection"]),
        gate=gate, a_input_identity={k_: v for k_, v in ident.items() if k_ != "rows"},
        b_inference=b_inf, model_calls=dict(a_identity=0 if reuse else ident["n"], b=0 if not b_inf["ran_this_execution"] else b_inf["n"]),
        domains=doms, all=allr,
        observation=dict(top1_relocated=relocated, top1_relocated_to_valid=sum(v["change"].get("top1_wrong_to_valid", 0) for v in doms.values()),
                         flips_total=flips_n, any_change=relocated + flips_n > 0,
                         no_effect_scope=None if relocated + flips_n > 0 else dict(
                             domains=list(DOMAINS), n=len(rows), cells=sorted({r_["cell"] for r_ in rows}),
                             short416=allr["short416"], ar=allr["ar"], guard_px=allr["pixels"]["guard_px"],
                             max_abs_delta_top1=allr["delta"]["top1"]["max_abs"], max_abs_delta_best_valid=allr["delta"]["best_valid"]["max_abs"],
                             max_abs_delta_best_wrong=allr["delta"]["best_wrong"]["max_abs"],
                             hf_outside_ratio_max=allr["hf"]["ratio_outside"]["max"] if allr["hf"]["ratio_outside"] else None)),
        panels=dict(n=len(man), manifest=man, rule=pre["panels"]["rule"]),
        limits=["표본은 도메인당 최대 12장(hash 오름차순·기하 층화)이다 — 도메인 전체 분포가 아니다.",
                "GT 밴드로 가드를 정했다 — 실경로에서는 GT 를 모른다. 배포 방법이 아니라 개입 효과의 관측이다.",
                "최상위·점수는 모두 25차 REF 단일 모델의 것이다(판독기·문턱 변경 없음).",
                "순위는 전체 2,704 셀 열지도 순서(동점은 행 우선)다.",
                "IoU≥0.50 은 4자리 반올림값 기준(37·47·57차와 같다)."],
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), prereg58_sha256=seal_sha, heat_b_sha256=sha_file(heat_path),
                           heat47_rows_sha256=sha_file(args.heat47 / "rows_raw.jsonl"), heat47_npz_sha256=sha_file(args.heat47 / "heat_raw.npz"),
                           heat_synth_sha256=sha_file(args.scoregap57 / "heat_synth.npz"), ref_ckpt_sha256=gate["ref_ckpt_sha256"],
                           pool_json_sha256=sha_file(args.pool / "pool.json"), rows_ab_sha256=sha_file(out / "rows_ab.jsonl"),
                           score_gap_57_py_sha256=sha_file(HERE / "score_gap_57.py"), heatmap_map_47_py_sha256=sha_file(HERE / "heatmap_map_47.py"),
                           train_band_py_sha256=sha_file(HERE / "train_band.py"), candidate_paths_smoke_py_sha256=sha_file(HERE / "candidate_paths_smoke.py")),
        environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__), seconds=None)
    # 자기 검사
    assert len(rows) == sum(len(pre["domains"][d_]["selected"]) for d_ in DOMAINS) == len(scenes)
    for d_, v in doms.items():
        assert sum(v["change"].values()) == v["n"] and v["has_valid"]["a"] + sum(1 for r_ in rows if r_["domain"] == d_ and r_["a"]["iou50_cells"] == 0) == v["n"]
    assert all(r_["bit"]["protect"] and r_["bit"]["letterbox"] for r_ in rows)
    assert all(r_["hf"]["outside_px"] > 0 for r_ in rows), "영역 바깥 픽셀이 없는 장면이 있다"
    res["seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / ("contour58_smoke.json" if smoke else "contour58.json"), res)
    for d_, v in doms.items():
        print(f"== {d_}: n {v['n']} cells {v['cells']} | short416 {v['short416']} ar {v['ar']}")
        print(f"   has_valid A/B {v['has_valid']['a']}/{v['has_valid']['b']} | best valid median A/B {v['best_valid_median']['a']}/{v['best_valid_median']['b']} | top1 valid A/B {v['top1_valid']['a']}/{v['top1_valid']['b']} | gate(valid) A/B {v['gate_pass_valid']['a']}/{v['gate_pass_valid']['b']} | wrong-higher A/B {v['wrong_location_higher']['a']}/{v['wrong_location_higher']['b']}")
        print(f"   change {v['change']} | flips {v['flips']} | top1 cell same {v['top1_cell_same']}")
        print(f"   delta best_valid {v['delta']['best_valid']}")
        print(f"   delta best_wrong {v['delta']['best_wrong']}")
        print(f"   delta top1 {v['delta']['top1']}")
        print(f"   hf outside median A/B {v['hf']['outside_a']}/{v['hf']['outside_b']} ratio {v['hf']['ratio_outside']} | full {v['hf']['ratio_full']} | zone {v['hf']['ratio_zone']} | increased {v['hf']['scenes_outside_hf_increased']}")
        print(f"   pixels {v['pixels']}")
    print("observation", json.dumps(res["observation"], ensure_ascii=False), flush=True)
    print("panels", [(m["panel"], m["domain"], m["change"]) for m in man], flush=True)
    print("out", out / ("contour58_smoke.json" if smoke else "contour58.json"), sha_file(out / ("contour58_smoke.json" if smoke else "contour58.json"))[:16], "| seconds", res["seconds"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true", help="변형·자 셀프테스트(모델 없음)")
    ap.add_argument("--seal", action="store_true", help="실행 전 봉인 — 장면 키·구간·수집 규약(점수를 읽지 않는다)")
    ap.add_argument("--run", action="store_true", help="봉인된 폴더에서 관문→입력 동일성→변형→B 1회 추론→저장·판")
    ap.add_argument("--smoke", action="store_true", help="연기 검사(정본 선택 장면을 뺀 장면, 결과 파일 이름이 다르다)")
    ap.add_argument("--smoke-n", type=int, default=2)
    for a in ("heat47", "rank25", "pool", "scoregap57", "out"):
        ap.add_argument(f"--{a}", type=Path)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    assert args.out is not None and args.scoregap57 is not None, "--out·--scoregap57 이 필요하다"
    args.scoregap57 = args.scoregap57.resolve()
    if args.seal:
        seal(args)
        return
    if args.run:
        for a in ("heat47", "rank25", "pool"):
            assert getattr(args, a) is not None, f"--{a} 이 필요하다"
        run(args)
        return
    ap.error("--selftest | --seal | --run 중 하나를 고른다")


if __name__ == "__main__":
    main()
