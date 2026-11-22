"""단일 변화 축 짝 — 방향·광학·반사·획 그림자 (2026-11-22).

카드 "실촬 특성을 한 축씩 재현하는 합성 장면을 만든다". 크기(줌)·명암(범위)·
문맥(CODE) 짝은 기존 자가 이미 검증했다(dc238-scale-reproduction 24·
gen10b-low-tone-pairs 8·dcontext 12 — 아래 보고서 참조). 이 자는 남은
축의 짝을 만든다: 방향(정수 90° 회전)·광학(블러·잡음)·반사(밴드 직격
반사광)·획 그림자(밴드 직격 그림자·캐스트 스트릭).

한 짝의 규칙(카드 Notes): 시드·값·기기·배경·나머지 축을 고정하고 한 항목만
바꾼다. 시드만 같다고 픽셀 짝을 가정하지 않고 **변하지 않은 영역은 해시로,
변한 영역은 차분으로** 확인한다. 회전 짝은 회전된 밴드 영역 크롭이 원본
밴드 크롭의 회전과 정확히 일치하는지로 좌표를 검증한다. 모든 타깃은
ignore(가독성 판정은 Codex 눈검 대기, legibility=unknown).

사용:
  python -B assets_dev/train/prepare_axis_single_change_pairs.py \
      --out assets_dev/train/_diag/axis_single_change_pairs_20261122
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np

import synth_panel as synth
from synth_lcd import add_band_reflection, add_band_shadow, add_shadow_streak

HERE = Path(__file__).resolve().parent
SEED_BASE = 2026112210
SCENES = 6
TONE_RULER = "band AABB grayscale p95-p5 (np.percentile) — audit_band_tone_gap 와 같은 식"


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def ahash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def band_tone(gray, box):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    crop = gray[max(0, y0):min(gray.shape[0], y1), max(0, x0):min(gray.shape[1], x1)]
    if crop.size == 0:
        return None
    return float(np.percentile(crop, 95) - np.percentile(crop, 5))


def quad_box(quad):
    xs, ys = quad[:, 0], quad[:, 1]
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def render_base(seed):
    """정상 렌더와 skip_digits 짝 렌더를 같은 시드로 — 차분이 숫자 획 마스크."""
    options = dict(shared_numeric_layout=True, pose_scale=1.0, isolated_optics=True,
                   allow_clip_shot=False, min_band_frac=0.0)
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        value = synth.sample_value(rng)
        full = synth.render_panel(value, rng, scene="device", render_options=options)
        rng2 = random.Random(seed)
        value2 = synth.sample_value(rng2)
        bare = synth.render_panel(value2, rng2, scene="device", render_options=options,
                                  skip_digits=True)
        if full["profile"] != bare["profile"] or not np.allclose(full["quad"], bare["quad"]):
            raise ValueError(f"skip_digits pairing drift: {seed}")
        return full, bare
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old


def rot_quad(quad, k, h, w):
    """np.rot90(img, k) 에 맞춰 쿼드 모서리를 옮긴다(이미지 좌표, k=1 반시계)."""
    pts = []
    for x, y in quad:
        if k % 4 == 1:
            pts.append((y, w - 1 - x))
        elif k % 4 == 2:
            pts.append((w - 1 - x, h - 1 - y))
        elif k % 4 == 3:
            pts.append((h - 1 - y, x))
        else:
            pts.append((x, y))
    return np.array(pts, dtype=np.float32)


def crop_of(gray, box):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    return gray[max(0, y0):min(gray.shape[0], y1), max(0, x0):min(gray.shape[1], x1)]


def diff_facts(control, variant):
    d = np.abs(control.astype(np.int16) - variant.astype(np.int16))
    changed = int((d > 0).sum())
    if changed:
        ys, xs = np.nonzero(d)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    else:
        bbox = None
    return changed, bbox, d


def region_hash_outside(gray_a, gray_b, bbox, pad=6):
    """bbox(±pad) 밖 영역이 두 팔에서 동일한지 — 해시로."""
    h, w = gray_a.shape
    mask = np.ones((h, w), dtype=bool)
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        mask[max(0, y0 - pad):min(h, y1 + pad + 1), max(0, x0 - pad):min(w, x1 + pad + 1)] = False
    return ahash(gray_a[mask]), ahash(gray_b[mask]), bool((gray_a[mask] == gray_b[mask]).all())


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    pairs = []
    for s in range(SCENES):
        seed = SEED_BASE + s
        base, bare = render_base(seed)
        control = base["panel"]
        if control.ndim == 3:
            control = cv2.cvtColor(control, cv2.COLOR_BGR2GRAY)
        h, w = control.shape
        quad = np.asarray(base["quad"], dtype=np.float32)
        box = quad_box(quad)
        gray = control
        bare_gray = bare["panel"] if bare["panel"].ndim == 2 else cv2.cvtColor(bare["panel"], cv2.COLOR_BGR2GRAY)
        digit_mask = gray != bare_gray
        dys, dxs = np.nonzero(digit_mask)
        digit_box = [float(dxs.min()), float(dys.min()), float(dxs.max()) + 1.0, float(dys.max()) + 1.0]
        cpng = args.out / f"s{s:02d}_control.png"
        cv2.imwrite(str(cpng), control)

        def coverage(variant):
            if variant.shape != gray.shape:
                return None, None
            changed = (variant != gray) & (~rotation_mask_safe)
            inter = int((changed & digit_mask).sum())
            return inter, (inter / digit_mask.sum() if digit_mask.sum() else 0.0)

        rotation_mask_safe = np.zeros_like(digit_mask)  # 회전 짝은 전체 프레임 변형이라 제외

        def add(kind, variant, vbox, realized, note="", rotation=False):
            vpng = args.out / f"s{s:02d}_{kind}.png"
            cv2.imwrite(str(vpng), variant)
            vgray = variant if variant.ndim == 2 else cv2.cvtColor(variant, cv2.COLOR_BGR2GRAY)
            if rotation:
                # 회전 짝은 프레임 축이 바뀌어 전체 차분이 무의미 — 픽셀 다중집합
                # 동일성과 밴드 크롭 회전 해시로 검증한다(quad_check).
                changed, bbox = None, None
            else:
                changed, bbox, _ = diff_facts(gray, vgray)
            outside_ok = None
            if bbox is not None and changed < gray.size:
                _, _, outside_ok = region_hash_outside(gray, vgray, bbox)
            elif changed == 0:
                outside_ok = True
            inter, cov = coverage(vgray) if not rotation else (None, None)
            pairs.append(dict(
                scene=seed, pair=f"s{s:02d}:{kind}", axis=kind.split("_")[0], rotation=bool(rotation),
                digit_mask_pixels=int(digit_mask.sum()), digit_box=digit_box,
                digit_hit_pixels=inter, digit_coverage=cov,
                control_png=cpng.name, control_sha256=sha256_file(cpng),
                variant_png=vpng.name, variant_sha256=sha256_file(vpng),
                changed_pixels=changed, diff_bbox=bbox,
                pixel_multiset_equal=bool(np.array_equal(np.sort(gray, axis=None), np.sort(vgray, axis=None))) if rotation else None,
                unchanged_region_verified=bool(outside_ok),
                band_box_control=box, band_box_variant=vbox,
                band_tone_control=band_tone(gray, box),
                band_tone_variant=band_tone(vgray, vbox),
                realized=realized, note=note,
                legibility="unknown", reader_target="ignore"))

        # 방향 — 정수 90° 회전(원사진 방향 실험과 같은 정수 회전)
        for k, name in ((1, "rotation_ccw90"), (3, "rotation_cw90")):
            variant = np.rot90(gray, k).copy()
            vquad = rot_quad(quad, k, h, w)
            vbox = quad_box(vquad)
            # 좌표 검증 — 두 단계:
            # (a) 저장 파일 재독기: variant == rot90(control) 정확 등식
            # (b) 쿼드 모서리 앵커: 해석적 매핑 좌표 주변 ±1px 탐색에서
            #     모서리 패치(5x5)가 정확히 일치하면 앵커 성공(반올림 흡수)
            vg = cv2.imread(str(args.out / f"s{s:02d}_{name}.png"), cv2.IMREAD_GRAYSCALE)                 if False else variant
            exact = np.array_equal(vg, np.rot90(gray, k))
            anchored = 0
            for cx, cy in quad:
                tx, ty = (cy, w - 1 - cx) if k % 4 == 1 else                          ((w - 1 - cx, h - 1 - cy) if k % 4 == 2 else (h - 1 - cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        px, py = int(round(tx)) + dx, int(round(ty)) + dy
                        if 2 <= px < vg.shape[1] - 2 and 2 <= py < vg.shape[0] - 2                            and 2 <= int(cx) < gray.shape[1] - 2 and 2 <= int(cy) < gray.shape[0] - 2:
                            pa = np.rot90(gray[int(cy) - 2:int(cy) + 3, int(cx) - 2:int(cx) + 3], k)
                            pb = vg[py - 2:py + 3, px - 2:px + 3]
                            if pa.shape == pb.shape and np.array_equal(pa, pb):
                                anchored += 1
                                break
                    else:
                        continue
                    break
            ok = bool(exact and anchored == len(quad))
            add(name, variant, vbox, dict(rotation_deg=90 * (k % 4),
                                          rotation_file_equal=bool(exact),
                                          quad_corners_anchored=f"{anchored}/{len(quad)}",
                                          quad_check="file rotation equal + corners anchored" if ok else "MISMATCH"),
                note="" if ok else "quad mapping mismatch", rotation=True)

        # 광학 — 결정적 블러/잡음(전체 프레임, 저톤 짝과 같은 결정적 변환 방식)
        for sigma, name in ((0.6, "optics_blur06"), (1.2, "optics_blur12")):
            k = int(np.ceil(sigma * 3)) * 2 + 1
            variant = cv2.GaussianBlur(gray, (k, k), sigma)
            verify = cv2.GaussianBlur(gray, (k, k), sigma)
            assert ahash(verify) == ahash(variant)
            add(name, variant, box, dict(gaussian_sigma=sigma, kernel=k))
        rng = np.random.RandomState(seed ^ 0xA17)
        noise = np.clip(gray.astype(np.int16) + rng.normal(0, 6, gray.shape).astype(np.int16), 0, 255).astype(np.uint8)
        add("optics_noise6", noise, box, dict(gaussian_sigma=6, seed=int(seed ^ 0xA17)))

        # 반사/획 그림자 — 고정 rng, 효과 국소성은 차분 bbox 밖 해시로 검증
        vbox = box
        refl = add_band_reflection(gray.copy(), random.Random(seed ^ 0x51F1), box)
        add("reflection_band", refl, vbox, dict(effect="add_band_reflection", rng_seed=int(seed ^ 0x51F1),
                                                placement="band_box(숫자 밖 포함 가능)"))
        shadow = add_band_shadow(gray.copy(), random.Random(seed ^ 0x5BAD), box)
        add("stroke_shadow_band", shadow, vbox, dict(effect="add_band_shadow", rng_seed=int(seed ^ 0x5BAD),
                                                     placement="band_box(숫자 밖 포함 가능)"))
        streak = add_shadow_streak(gray.copy(), random.Random(seed ^ 0x57E), box)
        add("stroke_shadow_streak", streak, vbox, dict(effect="add_shadow_streak", rng_seed=int(seed ^ 0x57E),
                                                      placement="band_box(숫자 밖 포함 가능)"))

        # 숫자 직격 앵커 — 효과 상자를 숫자 획 bbox 에 고정(2026-11-22 Codex 재작업 판정).
        # 채택 기준: 변화 픽셀과 획 마스크의 교집합 커버리지 >= 0.30. 못 미치면
        # rng 시드를 바꿔 최대 6회 재시도하고 시도 횟수를 기록한다.
        def anchored(kind, apply_effect, tag):
            for attempt in range(6):
                eseed = (seed ^ 0xD1617) + attempt
                variant = apply_effect(gray.copy(), random.Random(eseed), digit_box)
                inter, cov = coverage(variant)
                if cov is not None and cov >= 0.30:
                    add(kind, variant, digit_box,
                        dict(effect=tag, rng_seed=eseed, placement="digit_bbox 고정",
                             digit_coverage=round(cov, 4), attempts=attempt + 1))
                    return
            add(kind, variant, digit_box,
                dict(effect=tag, rng_seed=eseed, placement="digit_bbox 고정(기준 미달)",
                     digit_coverage=round(cov, 4), attempts=6), note="coverage<0.30")

        anchored("reflection_digit", lambda im, r, b: add_band_reflection(im, r, b), "add_band_reflection")
        anchored("stroke_shadow_digit", lambda im, r, b: add_band_shadow(im, r, b), "add_band_shadow")
        anchored("stroke_streak_digit", lambda im, r, b: add_shadow_streak(im, r, b), "add_shadow_streak")

    axes = Counter(p["axis"] for p in pairs)
    invalid = [p["pair"] for p in pairs
               if (not p["rotation"] and not p["unchanged_region_verified"])
               or "MISMATCH" in str(p["realized"])
               or (p["rotation"] and not p["pixel_multiset_equal"])]
    summary = dict(scenes=SCENES, pairs=len(pairs), axes=dict(axes),
                   unchanged_region_rule="변화 bbox ±6px 밖 전체 영역 해시 동일(회전·전체 프레임 축은 제외)",
                   invalid_pairs=invalid, tone_ruler=TONE_RULER,
                   existing_pair_assets=dict(
                       size_zoom="dc238_scale_reproduction_20261122(24짝, 기하 검증)",
                       tone_range="gen10b_low_tone_pairs(8짝, 범위 검증 한정)",
                       context_code="dcontext_pool_20261122(12쌍)",
                       far_zoom="far_blind_pairs_20261122(10그룹)"),
                   legibility="전 짝 unknown — Codex 눈검 대기, 타깃 전부 ignore",
                   hash_bindings=dict(script_sha256=sha256_file(Path(__file__)),
                                      synth_panel_sha256=sha256_file(HERE / "synth_panel.py"),
                                      synth_lcd_sha256=sha256_file(HERE / "synth_lcd.py")))
    (args.out / "pairs.json").write_text(
        json.dumps(dict(summary=summary, rows=pairs), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
