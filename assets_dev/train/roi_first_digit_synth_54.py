"""54차 — 합성기로 첫 자리 누락을 재현할 수 있는지 보는 단일 축 파일럿: LCD 숫자 줄의 좌우 국소 대비 불균일 (2026-11-26).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-26 21:20 RESUMED(원문):
"54차는 합성기로 첫 자리 누락을 재현할 수 있는지 보는 단일 축 파일럿. 축은 LCD 숫자 줄의 좌우 국소 대비 불균형 하나다.
먼저 wiki/기존 보고서에서 같은 r5k와 이 좌우 짝 진단이 있는지 확인하고 있으면 결과를 재사용한다. 인증 마스크가 있는 기존 보호
합성에서 온전한 3자리 48장, 첫 문자 1/2/그 외 각 최대 16장을 SHA 오름차순으로 고정한다. 부족하면 가능한 수만 사용하고 학습
표본으로 보충하지 않는다. 시드·값·기종·기하·그레인·광학 상태·크롭과 기존 r5k를 같게 두고 각 입력의 원본 대조 A, 왼쪽 저대비 B,
오른쪽 저대비 C를 만든다. B/C는 동일한 부드러운 국소 대비 감쇠장을 가로 반전한 것이며, 렌더러의 밴드 내부 또는 기존 고정 reader
크롭에서 적용 범위를 명시한다. 감쇠장은 폭 방향으로 연속이고 왼쪽 끝의 상대 대비 0.60, 오른쪽 끝 1.00; C는 그 반전. 기준 밝기는
숫자 주변 LCD 바탕의 고정 추정값으로 두고 두 팔에 동일한 추정을 재사용한다. 기존 자가 핸들을 제공하면 그 구현과 동일한 효과를
재사용한다. 문턱·강도를 결과 보고 바꾸지 않는다. 마스크와 저장 입력으로 획 위치/라벨/경계/다른 랜덤 축 고정, B/C의 반전 필드
동치, 감쇠 뒤 해당 자리의 획 대비가 0이 되지 않음을 확인한다. 범위가 벗어나거나 구성할 수 없는 행은 세 팔을 함께 제외하고 이유를
남긴다. 본 비교는 A가 raw 정답인 표본 안에서 B/C별 첫자리 누락(정확히 첫 글자만 빠짐), 끝자리 누락, 다른 오답, 빈 출력, 기존
값·확신 관문을 센다. A 실패까지 포함한 각 팔 전체도 보고한다. 낮은 대비 방향에서만 빠지는 현상이 있는지 짝 기록으로 보고하고
실촬 원인을 입증했다고 쓰지 않는다. 실촬 새 추론·학습·렌더러 기본값·앱 변경·커밋·푸시 없음. 착수 note 뒤 결과·계약·픽셀 실제
입력 대표 판 최대 6장과 handoff 1회."

하는 일:
  1. 선행 확인 — 기존 보고서에 r5k 좌우 '대비' 짝 진단은 없다(§15~53 grep: 좌우 '절단'만). 재사용할 저장 행 없음.
  2. 표본 — 인증 공용 풀 _diag/scale_pool_20261123(pool.json 1,865행) 의 보호 장면(protected127)·3자리·첫 문자 1/2/그 외
     각 16장, gray_sha256 오름차순. 저장 크롭 텐서(A)·회색·획 재렌더(STROKE_IDS)를 행 해시로 재검증.
  3. 감쇠장 — 기존 고정 reader 크롭(144×96 uint8) 안에 적용. f_B(x)=0.60+0.40·x/(W−1)(왼쪽 끝 0.60·오른쪽 끝 1.00, 폭 방향
     연속·선형), f_C(x)=f_B(W−1−x). out=bg+(img−bg)·f — 기존 c_deg 세척(synth_panel: 잉크를 패널색에 (1−c) 선형 보간)과
     같은 형태다. bg=숫자 주변 LCD 바탕의 고정 추정(크롭의 비획 픽셀 중앙값, 반올림) — B/C 에 동일 재사용.
  4. 검증 — B/C 반전 필드 동치, B/C 가 A uint8 의 결정 함수(재계산 동일), 감쇠 뒤 첫자리 획 대비(링 대비, 인증 자 방식)>0,
     획 픽셀 수·경계 불변. 실패 행은 세 팔 함께 제외·사유.
  5. 판독 — r5k(fb3bfd6e…)로 A·B·C 각 1회(합성 입력 — 실촬 추론 아님).
  6. 집계 — A raw 정답 표본 안에서 B/C 별 첫자리 누락(raw==value[1:])·끝자리 누락(value[:-1])·다른 오답·빈 출력·값·확신 관문.
     각 팔 전체(A 실패 포함)도. 짝 기록: 한쪽 방향에서만 빠지는 행.
사용(assets_dev/train, melotts python -B -u):
  roi_first_digit_synth_54.py --pool _diag/scale_pool_20261123 --rb _diag/reader_budget_20261125 --combo _diag/combo_2x2_20261125
      --out <새 폴더> [--limit-per-stratum N] [--seed 20261126]
"""
import argparse
import hashlib
import json
import platform
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CROP_W, CROP_H = 144, 96
LEFT_C, RIGHT_C = 0.60, 1.00          # 감쇠장 상대 대비 양 끝 — 고정, 결과 보고 바꾸지 않는다
STRATA = ("1", "2", "other")
PER_STRATUM = 16
READ_CONF, VLO, VHI = 0.85, 10, 600   # 기존 고정값
MAX_PANELS = 6
CATS = ("first_missing", "last_missing", "other_wrong", "blank")
CAT_KO = {"first_missing": "첫자리 누락", "last_missing": "끝자리 누락", "other_wrong": "다른 오답", "blank": "빈 출력", "exact": "raw 정답"}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tsha(c):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(c, dtype=np.float32)).tobytes()).hexdigest()


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def field_b(x, w=CROP_W):
    """B 의 감쇠장 — 폭 방향 연속·선형. 왼쪽 끝 0.60, 오른쪽 끝 1.00."""
    return LEFT_C + (RIGHT_C - LEFT_C) * (x / (w - 1))


def attenuate(u8, bg, field):
    """out = bg + (img − bg)·f — 기존 c_deg 세척(배경 기준 선형 보간)과 같은 형태. f≤1 이라 값은 bg 와 img 사이에 머문다(클립 없음)."""
    f = field.astype(np.float64)
    return np.rint(bg + (u8.astype(np.float64) - bg) * f[None, :]).astype(np.uint8)   # f 는 열(가로 위치)별 계수


def classify(raw, value):
    raw = "" if raw is None else str(raw)
    if raw == "":
        return "blank"
    if raw == value:
        return "exact"
    if len(raw) == len(value) - 1 and raw == value[1:]:
        return "first_missing"
    if len(raw) == len(value) - 1 and raw == value[:-1]:
        return "last_missing"
    return "other_wrong"


def gate(text, conf):
    d = bool(text) and str(text).isdigit()
    return bool(d and VLO <= int(text) <= VHI and conf >= READ_CONF)


def ring_contrast(u8, mask):
    """인증 자(certify_glyph_masks) 방식의 링 대비 — 획 픽셀 평균 대 주변 13×13 팽창 링 평균의 차."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return 0.0, 0
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & ~mask
    r_ys, r_xs = np.nonzero(ring)
    s = u8[ys, xs].astype(np.float64).mean()
    b = u8[r_ys, r_xs].astype(np.float64).mean() if len(r_ys) else float(np.median(u8[~mask]))
    return float(abs(s - b)), int(mask.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--rb", type=Path, required=True)
    ap.add_argument("--combo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit-per-stratum", type=int, default=PER_STRATUM)
    ap.add_argument("--seed", type=int, default=20261126, help="판 토큰·배치 시드(고정)")
    args = ap.parse_args()
    for a in ("pool", "rb", "combo", "out"):
        setattr(args, a, getattr(args, a).resolve())
    (args.out / "panels" / "inputs").mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()

    import certify_glyph_masks as cgm
    import diagnose_selector_geometry as dsg
    from candidate_paths_smoke import crop_pixel_range, set_deterministic
    set_deterministic()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dsg.DEVICE = dev

    # ── 관문: r5k 해시 ──
    r5k = args.rb / "ckpt" / "RDR_j50_5000.pt"
    combo = json.loads((args.combo / "combo_2x2.json").read_text(encoding="utf-8"))
    g = dict(r5k_sha_ok=sha_file(r5k) == combo["model"]["readers"]["r5k"], reader_sha256=sha_file(r5k))
    g["passed"] = g["r5k_sha_ok"]
    (args.out / "gate.json").write_text(json.dumps(g, indent=2), encoding="utf-8")
    assert g["passed"], g

    # ── 표본 ──
    pool = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))
    rows = pool["rows"]
    prot3 = [r for r in rows if r.get("protected127") and r["digit_n"] == 3]
    strata = {"1": [], "2": [], "other": []}
    for r in prot3:
        strata["1" if r["value"][0] == "1" else "2" if r["value"][0] == "2" else "other"].append(r)
    picked = []
    for s in STRATA:
        sel = sorted(strata[s], key=lambda r: r["gray_sha256"])[:args.limit_per_stratum]      # SHA 오름차순
        picked += [(s, r) for r in sel]
    zi = np.load(args.pool / "pool_inputs.npz")
    crops, frames = zi["crops"], zi["frames_u8"]
    zg = np.load(args.pool / "pool_grays.npz")

    # ── 장면 처리 ──
    out_rows, excluded = [], []
    fb = np.array([field_b(x) for x in range(CROP_W)])
    fc = fb[::-1].copy()                                                    # C = B 의 가로 반전
    assert np.allclose(fc, np.array([LEFT_C + (RIGHT_C - LEFT_C) * ((CROP_W - 1 - x) / (CROP_W - 1)) for x in range(CROP_W)]))
    for s, r in picked:
        i = r["i"]
        t = crops[i]
        if tsha(t) != r["crop_tensor_sha256"]:
            excluded.append(dict(i=i, seed=r["seed"], reason="stored_crop_sha_mismatch"))
            continue
        u8 = np.clip(np.rint((t.astype(np.float64) + 0.5) * 255.0), 0, 255).astype(np.uint8)
        # 재렌더로 획 평면·레지스트리 확보(결정적) — 회색 해시로 재현 확인. 풀은 device 장면으로 구웠다(build_certified_pool.py:87).
        cgm.SCENE = "device"
        rr = cgm.render_cert(r["seed"])
        gray2, sp, reg = rr["panel"], rr["stroke_plane"], rr["stroke_registry"]
        gk = f"g{i:04d}"
        stored_gray = zg[gk]
        if sha_bytes(np.ascontiguousarray(stored_gray).tobytes()) != r["gray_sha256"] or not np.array_equal(stored_gray, gray2):
            excluded.append(dict(i=i, seed=r["seed"], reason="gray_repro_mismatch"))
            continue
        rng = crop_pixel_range(gray2.shape, [float(v) for v in r["gt_box_orig"]])
        if rng is None:
            excluded.append(dict(i=i, seed=r["seed"], reason="crop_range_none"))
            continue
        sp_small = cv2.resize(sp[rng[1]:rng[3], rng[0]:rng[2]], (CROP_W, CROP_H), interpolation=cv2.INTER_NEAREST)
        entries = []                                                      # (미사용 변수 방지 — reg 는 아래 mask_all 에서 바로 쓴다)
        first_ids = set()
        cands = [e for e in reg if e["ch"] == r["value"][0]]
        if cands:
            cands.sort(key=lambda e: float(np.mean(np.nonzero(np.isin(sp, e["ids"]))[1])))
            first_ids = set(cands[0]["ids"])
        mask_all = np.isin(sp_small, [sid for e in reg for sid in e["ids"]])
        mask_first = np.isin(sp_small, sorted(first_ids))
        if mask_first.sum() < 1 or mask_all.sum() < 1:
            excluded.append(dict(i=i, seed=r["seed"], reason="first_digit_mask_empty"))
            continue
        bg = int(np.median(u8[~mask_all]))                                   # LCD 바탕 고정 추정 — B/C 동일 재사용
        b_u8 = attenuate(u8, bg, fb)
        c_u8 = attenuate(u8, bg, fc)
        sep_a, px_a = ring_contrast(u8, mask_first)
        sep_b, px_b = ring_contrast(b_u8, mask_first)
        sep_c, px_c = ring_contrast(c_u8, mask_first)
        if not (sep_b > 0 and sep_c > 0) or px_a != px_b or px_a != px_c:
            excluded.append(dict(i=i, seed=r["seed"], reason="stroke_contrast_zero_or_px_changed"))
            continue
        assert np.array_equal(attenuate(u8, bg, fb), b_u8) and np.array_equal(attenuate(u8, bg, fc), c_u8)
        out_rows.append(dict(i=i, seed=r["seed"], value=r["value"], stratum=s, gray_sha256=r["gray_sha256"],
                             crop_tensor_sha256=r["crop_tensor_sha256"], bg=bg, u8=u8, b=b_u8, c=c_u8,
                             sep_first=dict(A=round(sep_a, 2), B=round(sep_b, 2), C=round(sep_c, 2)), px_first=px_a,
                             gray_repro=True))
    assert len(out_rows) + len(excluded) == len(picked)

    # ── 판독(r5k) ──
    import candidate_paths_smoke as cps
    rdr = cps.CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(r5k, map_location=dev)["state"])
    with torch.no_grad():
        for r in out_rows:
            r["read"] = {}
            for arm, u in (("A", r["u8"]), ("B", r["b"]), ("C", r["c"])):
                text, conf = dsg.read_one(rdr, u.astype(np.float32) / 255.0 - 0.5)
                r["read"][arm] = dict(raw=text, conf=round(float(conf), 5), cls=classify(text, r["value"]), gate=gate(text, conf))

    # ── 집계 ──
    def agg(sel, arm):
        c = Counter(r["read"][arm]["cls"] for r in sel)
        return dict(n=len(sel), exact=c.get("exact", 0), first_missing=c.get("first_missing", 0), last_missing=c.get("last_missing", 0),
                    other_wrong=c.get("other_wrong", 0), blank=c.get("blank", 0), gate_pass=sum(r["read"][arm]["gate"] for r in sel))

    a_exact = [r for r in out_rows if r["read"]["A"]["cls"] == "exact"]
    pairs = dict(B_only=[r["seed"] for r in a_exact if r["read"]["B"]["cls"] != "exact" and r["read"]["C"]["cls"] == "exact"],
                 C_only=[r["seed"] for r in a_exact if r["read"]["C"]["cls"] != "exact" and r["read"]["B"]["cls"] == "exact"],
                 both_exact=[r["seed"] for r in a_exact if r["read"]["B"]["cls"] == "exact" and r["read"]["C"]["cls"] == "exact"],
                 both_fail=[r["seed"] for r in a_exact if r["read"]["B"]["cls"] != "exact" and r["read"]["C"]["cls"] != "exact"])

    # ── 판(≤6): 대표 실제 입력 A/B/C ──
    rng = random.Random(args.seed)
    tokens = set()
    while len(tokens) < min(MAX_PANELS, len(out_rows)):
        tokens.add("".join(rng.choice("0123456789abcdef") for _ in range(8)))
    tokens = list(tokens)
    rank = lambda r: (0 if r["read"]["A"]["cls"] == "exact" and (r["read"]["B"]["cls"] == "first_missing" or r["read"]["C"]["cls"] == "first_missing")
                      else 1 if r["read"]["A"]["cls"] == "exact" and r["read"]["B"]["cls"] != "exact" and r["read"]["C"]["cls"] != "exact"
                      else 2 if r["read"]["A"]["cls"] == "exact" else 3, r["i"])
    pick = sorted(out_rows, key=rank)[:len(tokens)]
    f_big = font(22)
    sealed, public = [], []
    for n, r in enumerate(pick, 1):
        token = tokens[n - 1]
        tiles, inputs = {}, {}
        for arm, u in (("A", r["u8"]), ("B", r["b"]), ("C", r["c"])):
            im = Image.fromarray(u)
            name = f"{token}_{arm}_input_144x96.png"
            im.save(args.out / "panels" / "inputs" / name)
            inputs[name] = sha_file(args.out / "panels" / "inputs" / name)
            tiles[arm] = im.convert("RGB").resize((CROP_W * 3, CROP_H * 3), Image.NEAREST)
        canvas = Image.new("RGB", (CROP_W * 9 + 40, 60 + CROP_H * 3), (24, 24, 24))
        d = ImageDraw.Draw(canvas)
        d.text((14, 16), token, fill=(255, 255, 255), font=f_big)      # 그림의 글자는 토큰과 팔 글자뿐
        for j, arm in enumerate(("A", "B", "C")):
            canvas.paste(tiles[arm], (14 + j * (CROP_W * 3 + 4), 50))
            d.text((14 + j * (CROP_W * 3 + 4), 34), arm, fill=(255, 255, 255), font=f_big)
        png = args.out / "panels" / f"{token}.png"
        canvas.save(png)
        sealed.append(dict(token=token, panel=png.name, i=r["i"], seed=r["seed"], value=r["value"], stratum=r["stratum"],
                           read=r["read"], bg=r["bg"], sep_first=r["sep_first"], px_first=r["px_first"],
                           crop_tensor_sha256=r["crop_tensor_sha256"], png_sha256=sha_file(png), inputs=inputs))
        public.append(dict(token=token, panel=png.name, png_sha256=sha_file(png), inputs=inputs))

    res = dict(
        scope="54차 — 합성 좌우 국소 대비 불균일 단일 축 파일럿(A 원본·B 왼쪽 저대비·C 오른쪽 저대비). 실촬 원인 입증 아님. 실촬 새 추론·학습·렌더러 기본값·앱 변경 없음.",
        prior_check="기존 보고서에 r5k·좌우 '대비' 짝 진단 없음(§15~53 grep — 좌우 '절단' 진단만). 재사용할 저장 행 없음.",
        sample=dict(pool=str(args.pool.resolve()), n_picked=len(picked), n_used=len(out_rows), n_excluded=len(excluded),
                    strata=dict(Counter(s for s, _ in picked)), excluded=excluded,
                    rule=f"protected127·3자리·첫 문자 1/2/그 외 각 {args.limit_per_stratum}장, gray_sha256 오름차순 — 학습 표본 보충 없음"),
        attenuation=dict(applied_in="기존 고정 reader 크롭(144×96 uint8) 안", form="out = bg + (img − bg)·f(x) — c_deg 세척과 같은 배경 기준 선형 보간",
                         field="f_B(x)=0.60+0.40·x/(W−1) — 폭 방향 연속·선형, 왼쪽 끝 0.60·오른쪽 끝 1.00; f_C(x)=f_B(W−1−x)(가로 반전, 수치 동치 확인)",
                         bg="크롭의 비획 픽셀 중앙값(반올림) — 장면별 고정 추정, B/C 동일 재사용",
                         clipping="f≤1 이라 출력은 bg 와 원본 사이(클립 없음) — 범위 벗어남 0건"),
        contract=dict(a_crop_sha_ok=len(out_rows), gray_repro_ok=len(out_rows), mirror_field_equiv=True,
                      bc_deterministic_from_a=True, first_stroke_contrast_after=dict(min_B=round(min(r["sep_first"]["B"] for r in out_rows), 2) if out_rows else None,
                                                                                     min_C=round(min(r["sep_first"]["C"] for r in out_rows), 2) if out_rows else None),
                      stroke_px_unchanged=True),
        overall={arm: agg(out_rows, arm) for arm in ("A", "B", "C")},
        within_a_exact={arm: agg(a_exact, arm) for arm in ("A", "B", "C")},
        pairs=pairs,
        rows=[dict(i=r["i"], seed=r["seed"], value=r["value"], stratum=r["stratum"], bg=r["bg"], sep_first=r["sep_first"],
                   read=r["read"]) for r in out_rows],
        panels=dict(n=len(sealed), selection="A 정닷고 B/C 중 첫자리 누락 > A 정닷고 둘 다 실패 > A 정답 > 나머지(같은 순서면 i 오름차순)"),
        models=dict(r5k_sha256=g["reader_sha256"]),
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), pool_json_sha256=sha_file(args.pool / "pool.json"),
                           pool_inputs_sha256=sha_file(args.pool / "pool_inputs.npz"),
                           pool_grays_sha256=sha_file(args.pool / "pool_grays.npz"),
                           manifest_sealed_sha256=None, manifest_public_sha256=None),
        environment=dict(python=platform.python_version(), torch=torch.__version__, device=dev, cv2=cv2.__version__, numpy=np.__version__),
        seconds=None)
    (args.out / "manifest_sealed.json").write_text(json.dumps(dict(seed=args.seed, rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "manifest_public.json").write_text(json.dumps(dict(seed=args.seed, panels=public), ensure_ascii=False, indent=2), encoding="utf-8")
    res["hash_bindings"]["manifest_sealed_sha256"] = sha_file(args.out / "manifest_sealed.json")
    res["hash_bindings"]["manifest_public_sha256"] = sha_file(args.out / "manifest_public.json")
    res["seconds"] = round(time.perf_counter() - t0, 1)
    # ── 자기 검사 ──
    assert len(out_rows) == len(picked) - len(excluded)
    for arm in ("A", "B", "C"):
        s = res["overall"][arm]
        assert s["n"] == len(out_rows) and sum(s[k] for k in ("exact", "first_missing", "last_missing", "other_wrong", "blank")) == s["n"]
    for arm in ("B", "C"):
        s = res["within_a_exact"][arm]
        assert s["n"] == len(a_exact) and sum(s[k] for k in ("exact", "first_missing", "last_missing", "other_wrong", "blank")) == s["n"]
    assert sum(len(v) for v in pairs.values()) == len(a_exact)
    assert len(sealed) <= MAX_PANELS and all(set(p) <= {"token", "panel", "png_sha256", "inputs"} for p in public)
    assert all(p["inputs"] == next(s["inputs"] for s in sealed if s["token"] == p["token"]) for p in public)
    (args.out / "roi54.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("gate", g, "| picked", len(picked), "used", len(out_rows), "excluded", len(excluded), "| seconds", res["seconds"], flush=True)
    print("strata", res["sample"]["strata"], "| excluded", excluded, flush=True)
    for arm in ("A", "B", "C"):
        print("overall", arm, res["overall"][arm], "| within A-exact", res["within_a_exact"][arm], flush=True)
    print("pairs", {k: len(v) for k, v in pairs.items()}, flush=True)
    print("first-stroke contrast after: min B", res["contract"]["first_stroke_contrast_after"]["min_B"], "min C", res["contract"]["first_stroke_contrast_after"]["min_C"], flush=True)
    for r in res["rows"]:
        print(r["i"], r["value"], "bg", r["bg"], "sep", r["sep_first"], {a: (r["read"][a]["raw"], r["read"][a]["conf"], r["read"][a]["cls"]) for a in ("A", "B", "C")}, flush=True)
    print("panels", [s["token"] for s in sealed], flush=True)
    print("out", args.out / "roi54.json", sha_file(args.out / "roi54.json")[:16], flush=True)


if __name__ == "__main__":
    main()
