"""36차 1단계 — 저대비 × 그레인 단일축 판독 A/B: 픽셀 증거와 고정 실험 계약 확인 (2026-11-25, 학습 없음).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 12:09 판정(원문):
"36차 우선은 사용자 질문인 저대비-잡음 단일축 판독 A/B. 35차 쌍을 학습시키는 일과 분리한다. 기존 합성 전용 r5k
리더 경로(동일 구조·초기화·시드·5000 스텝·배치·노출계획·지터)를 재사용. A 기존 LOWC_GRAIN OFF, B 같은 합성
원천/contrast/프로필/라벨/좌표의 c_deg<0.40 행만 기존 LOWC_GRAIN ON. 기존 풀과 체크포인트에 덮어쓰지 말고 설정
복구. 정상 대비 행은 A/B 입력 SHA 동치, B ON 행은 렌더/최종 144×96 텐서의 차이와 획/픽셀 범위·라벨 동치 검증.
합성 저대비 유효 원천 수와 각 팔 노출 n을 실행 전 기록하고 과소 표본이면 더 굽되 양팔에 같은 신규 시드·라벨·
노출을 붙인다. A 입력/학습 정본이 기존 r5k와 같을 때만 기존 ckpt 재사용. 바꿔야 하는 필수 조건이 있으면 두
팔 모두 같은 조건으로 변경하고 명시. 공개 합성 큐 12판 이하: 원본/실제 모델 크롭, 저대비 OFF/ON과 정상 대비
대조. 앱에 Otsu·CLAHE·노이즈 제거 추가 없음. 먼저 픽셀 증거와 고정 실험 계약 확인, 정보가 남는 변형으로 비교
실행."

이 파일(1단계)은 학습하지 않는다 — 계약을 관문으로 확인하고, 저대비 행을 LOWC_GRAIN OFF/ON 으로 다시 렌더해
A/B 입력의 동치·차이를 재고, 고정 r5k 리더(RDR_j50_5000.pt)가 두 입력을 어떻게 읽는지 본다(선택 아님).
기존 풀·체크포인트는 읽기만 한다. ON 렌더는 새 폴더에 저장한다(2단계 학습이 쓴다).

그레인(synth_panel.py "저대비 × 센서 노이즈" 블록): c_deg < 0.40 인 장면에만
    sigma = 5.0 + (0.40 - c_deg) * 38.0,  img += N(0, sigma^2)   (픽셀 단위, 별도 난수흐름)
을 더한다. 게이트가 꺼져 있으면 난수를 소비하지 않으므로 정상 대비 행은 해시가 바뀌지 않는다(여기서 직접 재본다).

"정보가 남는가"는 숫자 획과 배경의 밝기 차(대비)를 그레인이 더한 밝기 표준편차로 나눈 값(신호대잡음)으로 잰다 —
원본 해상도 크롭과 리더 실제 입력(144×96) 둘 다에서.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np
import torch

import synth_panel as synth
import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_bn_stats as dbn
import diagnose_w_3seed as d3
import pilot_two_view_v3_32 as v3
import pilot_two_view_xexp_33 as p33
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CROP_H, CROP_W, READ_CONF, CandidateBReader, crop_loader_path, crop_pixel_range, set_deterministic

HERE = Path(__file__).resolve().parent
LOWC = 0.40
GRAIN_FORMULA = "_sigma = 5.0 + (0.40 - c_deg) * 38.0"      # synth_panel.py 의 식 — 관문이 소스에 있는지 본다
STEPS = 5000
NORMAL_SAMPLE = 40                                         # 정상 대비 행의 OFF/ON 픽셀 동치를 직접 재볼 표본
QUEUE_LOWC_TRAIN, QUEUE_LOWC_VAL, QUEUE_NORMAL = 4, 4, 4
SPLITS = ("train", "val")
METRIC_KEYS = ("n", "exact", "confirmed", "exact_lowconf", "blank", "wrong_nonblank", "wrong_confirmed")


def sha_file(path):
    return d3.sha_file(path)


def gray_sha(gray):
    return hashlib.sha256(np.ascontiguousarray(gray).tobytes()).hexdigest()


def grain_sigma(c_deg):
    return 5.0 + (0.40 - c_deg) * 38.0


def render_pool_scene(seed, grain):
    """풀 장면 조리(34차 render_scene 과 같다) + LOWC_GRAIN 만 일시 설정하고 복원. 기본값은 돌려놓는다."""
    old = (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY, synth.LOWC_GRAIN)
    try:
        synth.STROKE_IDS = True
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        synth.LOWC_GRAIN = bool(grain)
        rng = random.Random(seed)
        o = synth.render_panel(synth.sample_value(rng), rng, scene="device")
    finally:
        (synth.STROKE_IDS, synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY, synth.LOWC_GRAIN) = old
    return o


def gates(args, plan):
    """고정 실험 계약 — 기존 r5k 실행 기록과 풀·체크포인트·설계 상수·계획·소스가 같은지."""
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    tj = json.loads((args.three / "w_3seed.json").read_text(encoding="utf-8"))
    r5 = json.loads((args.r5k / "reader_budget.json").read_text(encoding="utf-8"))
    hb = prev["hash_bindings"]
    g = dict(
        pool_files_ok=all(sha_file(args.pool / n) == hb[k] for n, k in (("pool.json", "pool_json_sha256"),
                                                                        ("pool_inputs.npz", "pool_inputs_sha256"),
                                                                        ("pool_grays.npz", "pool_grays_sha256"))),
        reader_2k_sha_ok=sha_file(args.run / "ckpt" / "RDR_j50_2000.pt") == prev["reader"]["j50"]["checkpoint_sha256"]["2000"],
        sel_2000_sha_ok=sha_file(args.run / "ckpt" / "SEL_2000.pt") == prev["selector"]["checkpoint_sha256"]["2000"],
        w4_selector_sha_ok=(sha_file(args.three / "seed_20261123" / "ckpt" / "SEL_w_4000.pt")
                            == tj["seeds"]["20261123"]["checkpoint_sha256"]["4000"]),
        r5k_ckpt_sha_ok=sha_file(args.r5k / "ckpt" / "RDR_j50_5000.pt") == r5["training"]["checkpoint_sha256"]["5000"],
        design_constants_ok=(cs.SEED == prev["design"]["seed"] and cs.PLAN_SEED == prev["design"]["plan_seed"]
                             and cs.JITTER_SEED == prev["design"]["jitter_seed"] and cs.LR == prev["design"]["lr"]
                             and cs.BATCH == prev["design"]["batch"] and cs.JIT_SLOTS == 4
                             and cs.READOUT_N == prev["design"]["readout_n"]),
        plan_sha_ok=hashlib.sha256(json.dumps(plan).encode()).hexdigest() == r5["repro"]["plan_sha256_full"],
        compare_scale_2k_sha_ok=sha_file(HERE / "compare_scale_2k.py") == r5["hash_bindings"]["compare_scale_2k_sha256"],
        grain_formula_in_source=GRAIN_FORMULA in (HERE / "synth_panel.py").read_text(encoding="utf-8"),
        lowc_grain_default_off=synth.LOWC_GRAIN is False)
    g["passed"] = all(v is True for k, v in g.items() if k != "passed")
    info = r5["training"]["info"]
    contract = dict(steps=r5["design"]["steps"], seed=cs.SEED, plan_seed=cs.PLAN_SEED, jitter_seed=cs.JITTER_SEED, lr=cs.LR,
                    batch=cs.BATCH, jit_slots=cs.JIT_SLOTS, readout_n=cs.READOUT_N, read_conf=READ_CONF,
                    plan_sha256=r5["repro"]["plan_sha256_full"], r5k_ckpt_sha256=r5["training"]["checkpoint_sha256"]["5000"],
                    r5k_exposures=info["exposures"], r5k_updates=info["updates"],
                    reader_training=r5["design"]["reader_training"], selector_eval=r5["design"]["selector_eval"],
                    note=r5["design"]["note"])
    return g, r5, contract


def counts(pool, plan):
    """합성 저대비 유효 원천 수와 각 팔 노출 n — 계획의 슬롯 위치로 GT 슬롯/지터 슬롯을 가른다."""
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    lowc = {sp: [i for i in idx if pool.rows[i]["c_deg"] < LOWC] for sp, idx in (("train", tr_idx), ("val", va_idx))}
    per_row = {i: Counter() for i in lowc["train"]}
    for batch in plan:
        for slot, i in enumerate(batch):
            if i in per_row:
                per_row[i]["gt_slot" if slot < cs.BATCH - cs.JIT_SLOTS else "jitter_slot"] += 1
    exp = Counter()
    for c in per_row.values():
        exp.update(c)
    total = len(plan) * cs.BATCH
    c_all = [pool.rows[i]["c_deg"] for i in lowc["train"] + lowc["val"]]
    by = lambda idx: dict(Counter(str(pool.rows[i]["digit_n"]) for i in idx))
    return dict(pool_rows=len(pool.rows), train=len(tr_idx), val=len(va_idx),
                lowc_sources=dict(train=len(lowc["train"]), val=len(lowc["val"]), train_by_digits=by(lowc["train"]),
                                  val_by_digits=by(lowc["val"]), train_share=round(len(lowc["train"]) / len(tr_idx), 4)),
                normal_sources=dict(train=len(tr_idx) - len(lowc["train"]), val=len(va_idx) - len(lowc["val"])),
                c_deg=dict(min=round(min(c_all), 4), median=round(float(np.median(c_all)), 4), max=round(max(c_all), 4)),
                grain_sigma=dict(min=round(grain_sigma(max(c_all)), 2), median=round(grain_sigma(float(np.median(c_all))), 2),
                                 max=round(grain_sigma(min(c_all)), 2)),
                exposures_per_arm=dict(steps=len(plan), batch=cs.BATCH, total=total, lowc_gt_slot=exp["gt_slot"],
                                      lowc_jitter_slot=exp["jitter_slot"], lowc_total=sum(exp.values()),
                                      normal_total=total - sum(exp.values()), lowc_share=round(sum(exp.values()) / total, 4)),
                lowc_train_rows=[dict(i=i, value=pool.rows[i]["value"], c_deg=round(pool.rows[i]["c_deg"], 4),
                                      sigma=round(grain_sigma(pool.rows[i]["c_deg"]), 2), gt=per_row[i]["gt_slot"],
                                      jitter=per_row[i]["jitter_slot"]) for i in lowc["train"]]), lowc


def crop_stats(gray, mask, rng4):
    """원본 해상도 크롭의 잉크·배경 밝기 — 배경은 획이 있는 행의 획 아닌 픽셀 중앙값."""
    PX0, PY0, PX1, PY1 = rng4
    m = mask[PY0:PY1, PX0:PX1]
    g = gray[PY0:PY1, PX0:PX1].astype(np.float64)
    bg = m.any(axis=1)[:, None] & ~m
    return g, m, bg, float(g[m].mean()), float(np.median(g[bg]))


def sat_counts(img, rng4, mask=None):
    """크롭 안에서 0·255 에 닿은(그레인이 잘라 낸) 픽셀 수 — mask 를 주면 획 픽셀만 센다(획이 잘리면 정보가 사라진다)."""
    PX0, PY0, PX1, PY1 = rng4
    c = img[PY0:PY1, PX0:PX1]
    hit = (c == 0) | (c == 255)
    if mask is not None:
        hit = hit & mask[PY0:PY1, PX0:PX1]
    return [int((c[hit] == 0).sum()), int((c[hit] == 255).sum())]


def lowc_evidence(pool, i, off, on):
    """저대비 행 한 개의 OFF/ON 검증과 픽셀 증거 (원료)."""
    row = pool.rows[i]
    g_off, g_on = np.ascontiguousarray(off["panel"]), np.ascontiguousarray(on["panel"])
    xs, ys = pool.strokes(i)
    mask = np.zeros(g_off.shape, bool)
    mask[ys, xs] = True
    gbox = row["gt_box_orig"]
    nr_off, nr_on = crop_pixel_range(g_off.shape, gbox), crop_pixel_range(g_on.shape, gbox)
    assert nr_off is not None and nr_on is not None, ("저대비 행의 GT 크롭 범위가 비어 있다", i)
    c_off, c_on = crop_loader_path(g_off, gbox), crop_loader_path(g_on, gbox)
    box = lambda o: np.asarray(o["digit_box"], np.float64).reshape(-1)
    checks = dict(
        off_reproduces_pool=gray_sha(g_off) == row["gray_sha256"] == gray_sha(pool.gray(i)),
        off_crop_reproduces_pool=p33.tensor_sha(c_off) == row["crop_tensor_sha256"] == p33.tensor_sha(pool.crops[i]),
        gray_differs=gray_sha(g_on) != gray_sha(g_off), crop_differs=p33.tensor_sha(c_on) != p33.tensor_sha(c_off),
        strokes_same=bool(np.array_equal(mask, off["stroke_plane"] > 0) and int(mask.sum()) == row["stroke_px"]
                          and np.array_equal(off["stroke_plane"], on["stroke_plane"])),
        slots_same=v3.ordered_slots(off) == v3.ordered_slots(on),
        range_same=nr_off == nr_on, quad_same=bool(np.array_equal(off["quad"], on["quad"])),
        digit_box_same=bool(np.array_equal(box(off), box(on))),
        label_same=(off["label"] == on["label"] == row["value"]), c_deg_same=(abs(off["c_deg"] - on["c_deg"]) < 1e-12),
        profile_same=(off["profile"] == on["profile"] == row["profile"]),
        inverted_same=(bool(off["inverted"]) == bool(on["inverted"]) == bool(row["inverted"])))
    a, m, bg, ink, bgm = crop_stats(g_off, mask, nr_off)
    b = g_on[nr_off[1]:nr_off[3], nr_off[0]:nr_off[2]].astype(np.float64)
    sigma_src = float((b - a).std())
    t_off, t_on = v3.denorm(c_off).astype(np.float64), v3.denorm(c_on).astype(np.float64)
    mt = cv2.resize(m.astype(np.float32), (CROP_W, CROP_H), interpolation=cv2.INTER_AREA) > 0.5
    bt = cv2.resize(bg.astype(np.float32), (CROP_W, CROP_H), interpolation=cv2.INTER_AREA) > 0.5
    contrast_fin = abs(float(t_off[mt].mean()) - float(np.median(t_off[bt])))
    sigma_fin = float((t_on - t_off).std())
    return dict(i=i, seed=row["seed"], value=row["value"], split=row["split"], digit_n=row["digit_n"], profile=row["profile"],
                inverted=bool(row["inverted"]), c_deg=round(float(row["c_deg"]), 4), sigma_formula=round(grain_sigma(row["c_deg"]), 2),
                sigma_measured=round(sigma_src, 2), contrast_off_src=round(abs(ink - bgm), 2), snr_src=round(abs(ink - bgm) / sigma_src, 2),
                contrast_off_final=round(contrast_fin, 2), noise_final=round(sigma_fin, 2), snr_final=round(contrast_fin / sigma_fin, 2),
                crop_rng=list(nr_off), crop_px=[nr_off[3] - nr_off[1], nr_off[2] - nr_off[0]],
                value_range_src=dict(off=[int(a.min()), int(a.max())], on=[int(b.min()), int(b.max())]),
                saturated_px=dict(all=dict(off=sat_counts(g_off, nr_off), on=sat_counts(g_on, nr_on)),
                                  stroke=dict(off=sat_counts(g_off, nr_off, mask), on=sat_counts(g_on, nr_on, mask))),
                crop_sha_off=row["crop_tensor_sha256"], crop_sha_on=p33.tensor_sha(c_on), gray_sha_on=gray_sha(g_on),
                checks=checks), g_on, c_on


def normal_sample_check(pool, idxs):
    """정상 대비 행은 ON 렌더가 OFF 렌더(=풀)와 픽셀 단위로 같아야 한다 — 표본에서 직접 재본다."""
    ok, bad = 0, []
    for i in idxs:
        off, on = render_pool_scene(pool.rows[i]["seed"], False), render_pool_scene(pool.rows[i]["seed"], True)
        same = gray_sha(np.ascontiguousarray(off["panel"])) == gray_sha(np.ascontiguousarray(on["panel"])) == pool.rows[i]["gray_sha256"]
        if same:
            ok += 1
        else:
            bad.append(i)
    return dict(sampled=len(idxs), pixel_identical=ok, differing_rows=bad)


def dec_list(texts, confs, pool, idxs):
    """확신은 반올림하지 않는다 — 중앙값을 기록(전체 자리)과 글자 단위로 맞춰야 한다."""
    return [dict(text=t, conf=float(c), exact=t == pool.rows[i]["value"]) for t, c, i in zip(texts, confs, idxs)]


def decode_summary(pool, idxs, dec):
    return dbn.text_metrics([d["text"] for d in dec], [d["conf"] for d in dec], [pool.rows[i]["value"] for i in idxs], keep_texts=False)


def flips(pool, idxs, off, on):
    """고정 리더가 OFF 에서 ON 으로 바뀔 때의 짝변화 — 정답 상실·정답 회복·오답↔오답."""
    kinds, rows = Counter(), {}
    for i, a, b in zip(idxs, off, on):
        if a["text"] == b["text"]:
            kinds["same_text"] += 1
            continue
        v = pool.rows[i]["value"]
        k = "lost_exact" if a["text"] == v else "gained_exact" if b["text"] == v else "wrong_to_wrong"
        kinds[k] += 1
        rows.setdefault(k, []).append(dict(i=i, value=v, off=a["text"], on=b["text"], conf_off=a["conf"], conf_on=b["conf"]))
    return dict(counts=dict(kinds), rows=rows)


def panel(gray, gbox, c_off, c_on, thumb_h=CROP_H):
    """[원본(GT 상자 영역) | 실제 모델 크롭 OFF | 실제 모델 크롭 ON] — 모두 높이 96."""
    PX0, PY0, PX1, PY1 = crop_pixel_range(gray.shape, gbox)
    tiles = [v3.panel_img(gray[PY0:PY1, PX0:PX1], thumb_h), v3.panel_img(v3.denorm(c_off), thumb_h), v3.panel_img(v3.denorm(c_on), thumb_h)]
    sep = np.full((thumb_h, 4, 3), 90, np.uint8)
    img = tiles[0]
    for t in tiles[1:]:
        img = np.hstack([img, sep, t])
    return img


def make_queue(out, pool, items):
    """items: [dict(kind, i, c_off, c_on, decode_off, decode_on)] — 익명 순서는 해시, 봉인 파일에 시드·값·c_deg·판독."""
    qdir, zdir = out / "queue", out / "queue" / "zoom4x"
    qdir.mkdir()
    zdir.mkdir()
    items = sorted(items, key=lambda it: hashlib.sha256(f"{it['i']}:{it['kind']}".encode()).hexdigest())
    pub, sealed = [], []
    for n, it in enumerate(items, 1):
        anon = f"t{n:03d}"
        img = panel(pool.gray(it["i"]), pool.rows[it["i"]]["gt_box_orig"], it["c_off"], it["c_on"])
        big = cv2.resize(img, (img.shape[1] * 4, img.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
        for png, im in ((qdir / f"{anon}.png", img), (zdir / f"{anon}.png", big)):
            if not cv2.imwrite(str(png), im):
                raise RuntimeError(f"imwrite failed: {png}")
        row = pool.rows[it["i"]]
        pub.append(dict(anon_id=anon, png=f"{anon}.png", zoom_png=f"zoom4x/{anon}.png", sha256=sha_file(qdir / f"{anon}.png"),
                        zoom_sha256=sha_file(zdir / f"{anon}.png")))
        sealed.append(dict(anon=anon, kind=it["kind"], seed=row["seed"], value=row["value"], split=row["split"], digit_n=row["digit_n"],
                           profile=row["profile"], inverted=bool(row["inverted"]), c_deg=round(float(row["c_deg"]), 4),
                           crop_sha_off=row["crop_tensor_sha256"], crop_sha_on=p33.tensor_sha(it["c_on"]),
                           decode_off=it["decode_off"], decode_on=it["decode_on"]))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=pub), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(items), by_kind=dict(Counter(it["kind"] for it in items)), public_sha256=sha_file(qdir / "manifest_public.json"),
                sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                note="한 줄 = [원본(GT 상자 영역, 높이 96 으로 축소) | 실제 모델 크롭 OFF | 실제 모델 크롭 ON] — 크롭은 리더 실제 144×96.")


def queue_rows(pool, evidence, ctl_idx):
    """저대비 8(train 은 c_deg 사분위수마다 1, val 은 앞 4) + 정상 대비 대조 4(val 2·train 2)."""
    tr_ev = sorted([ev for ev in evidence if ev["split"] == "train"], key=lambda ev: ev["c_deg"])
    pick = [tr_ev[int(round(x * (len(tr_ev) - 1)))]["i"] for x in (0.0, 1 / 3, 2 / 3, 1.0)][:QUEUE_LOWC_TRAIN] if tr_ev else []
    pick += [ev["i"] for ev in evidence if ev["split"] == "val"][:QUEUE_LOWC_VAL]
    n_val = sum(1 for i in ctl_idx if pool.rows[i]["split"] == "val")
    ctl_pick = list(dict.fromkeys(ctl_idx[:2] + ctl_idx[n_val:n_val + 2]))[:QUEUE_NORMAL]
    return list(dict.fromkeys(pick)), ctl_pick


def control_idx(pool, tr_idx, va_idx):
    """대조군 — 정상 대비 행만: val 전체 + train 앞 256 슬라이스(r5k 평가의 train_slice 와 같은 자름)."""
    return ([i for i in va_idx if pool.rows[i]["c_deg"] >= LOWC]
            + [i for i in tr_idx[:cs.READOUT_N] if pool.rows[i]["c_deg"] >= LOWC])


def lowc_rows(pool, lowc, limit):
    """저대비 행을 OFF/ON 으로 렌더해 검증·픽셀 증거를 남기고 ON 입력(원본 회색·144×96 크롭)을 돌린다."""
    idx = (lowc["train"] + lowc["val"])[: limit or None]
    crops_on, grays_on, evidence = pool.crops.copy(), {}, []
    t = time.perf_counter()
    for i in idx:
        off, on = render_pool_scene(pool.rows[i]["seed"], False), render_pool_scene(pool.rows[i]["seed"], True)
        ev, g_on, c_on = lowc_evidence(pool, i, off, on)
        # 그레인은 장면 시드로 고정되는가 — 같은 장면을 두 번 렌더해 노이즈가 같으면 노열 독립 표본 수 = 저대비 원천 수다
        ev["grain_repeat_same"] = gray_sha(np.ascontiguousarray(render_pool_scene(pool.rows[i]["seed"], True)["panel"])) == ev["gray_sha_on"]
        grays_on[i], crops_on[i] = g_on, c_on
        evidence.append(ev)
    checks = Counter()
    for ev in evidence:
        for k, v in ev["checks"].items():
            checks[f"{k}:{v}"] += 1
        checks[f"grain_repeat_same:{ev['grain_repeat_same']}"] += 1
    bad = {k: v for k, v in checks.items() if k.endswith(":False")}
    assert not bad, ("저대비 행 OFF/ON 검증 실패", bad)
    return idx, crops_on, grays_on, evidence, dict(counts=dict(sorted(checks.items())),
                                                    render_seconds_each=round((time.perf_counter() - t) / max(1, 3 * len(idx)), 3))


def normal_rows(pool):
    """정상 대비 행 표본: ON 렌더 == OFF 렌더 == 풀."""
    idx = [r["i"] for r in pool.rows if r["c_deg"] >= LOWC]
    step = max(1, len(idx) // NORMAL_SAMPLE)
    res = normal_sample_check(pool, idx[::step][:NORMAL_SAMPLE])
    assert res["pixel_identical"] == res["sampled"], res
    return res


def by_split(pool, evidence, dec):
    out = {}
    for sp in SPLITS:
        ks = [k for k, ev in enumerate(evidence) if ev["split"] == sp]
        idxs = [evidence[k]["i"] for k in ks]
        off, on = [dec["off"][k] for k in ks], [dec["on"][k] for k in ks]
        out[sp] = dict(off=decode_summary(pool, idxs, off), on=decode_summary(pool, idxs, on), flips=flips(pool, idxs, off, on))
    return out


def read_with_r5k(args, pool, dev, lowc_idx, crops_on, evidence, va_idx, ctl_idx, ctl_pick, r5):
    """고정 r5k 리더로 저대비 OFF/ON·대조군·val 280 을 읽는다(선택 아님). val 280 은 r5k 기록과 글자 단위로 맞춘다."""
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(args.r5k.resolve() / "ckpt" / "RDR_j50_5000.pt", map_location=dev)["state"])
    read = lambda arr, idxs: dec_list(*dbn.decode(rdr, arr, idxs, 1, dbn.fe_r), pool, idxs)
    dec = dict(off=read(pool.crops, lowc_idx), on=read(crops_on, lowc_idx))
    for ev, a, b in zip(evidence, dec["off"], dec["on"]):
        ev["decode_off"], ev["decode_on"] = a, b
    mine = decode_summary(pool, va_idx, read(pool.crops, va_idx))
    rec = r5["eval"]["5000"]["gt_val280"]
    diff = {k: [mine.get(k), rec.get(k)] for k in METRIC_KEYS if mine.get(k) != rec.get(k)}
    med_ok = abs(float(mine["median_conf_correct"]) - float(rec["median_conf_correct"])) < 1e-9
    parity = dict(recorded={k: rec.get(k) for k in METRIC_KEYS}, mine={k: mine.get(k) for k in METRIC_KEYS}, differing=diff,
                  median_conf_correct=[mine["median_conf_correct"], rec["median_conf_correct"]], passed=not diff and med_ok)
    ctl = read(pool.crops, ctl_idx)
    n_val = sum(1 for i in ctl_idx if pool.rows[i]["split"] == "val")
    control = dict(val_normal=decode_summary(pool, ctl_idx[:n_val], ctl[:n_val]),
                   train_slice_normal=decode_summary(pool, ctl_idx[n_val:], ctl[n_val:]), n_val=n_val, n_train_slice=len(ctl_idx) - n_val)
    # 큐에 들어가는 정상 대비 행은 ON 렌더가 풀과 픽셀 단위로 같고 판독도 같은지 직접 재본다
    pos = {i: k for k, i in enumerate(ctl_idx)}
    c_on, same = [], []
    for i in ctl_pick:
        g_on = np.ascontiguousarray(render_pool_scene(pool.rows[i]["seed"], True)["panel"])
        c_on.append(crop_loader_path(g_on, pool.rows[i]["gt_box_orig"]))
        same.append(gray_sha(g_on) == pool.rows[i]["gray_sha256"] and p33.tensor_sha(c_on[-1]) == pool.rows[i]["crop_tensor_sha256"])
    d_on = dec_list(*dbn.decode(rdr, np.stack(c_on), list(range(len(ctl_pick))), 1, dbn.fe_r), pool, ctl_pick)
    nq = [dict(kind="normal", i=i, c_off=pool.crops[i], c_on=c_on[k], decode_off=ctl[pos[i]], decode_on=d_on[k],
               on_identical=bool(same[k] and d_on[k] == ctl[pos[i]])) for k, i in enumerate(ctl_pick)]
    return dec, parity, control, nq


def queue(out, pool, evidence, crops_on, pick, normal_items):
    """공개 합성 큐 — 저대비(pick) + 정상 대비 대조(normal_items). 정상 행의 ON 일치는 전부 참이어야 한다."""
    assert all(it["on_identical"] for it in normal_items), [it["i"] for it in normal_items if not it["on_identical"]]
    ev_by = {ev["i"]: ev for ev in evidence}
    items = [dict(kind="lowc", i=ev["i"], c_off=pool.crops[ev["i"]], c_on=crops_on[ev["i"]], decode_off=ev["decode_off"], decode_on=ev["decode_on"])
             for ev in (ev_by[i] for i in pick)] + normal_items
    return make_queue(out, pool, items)


def funnel(args, out):
    """저대비 원천 깔때기 — 인증 기록의 전 시드를 OFF 로 렌더해 c_deg<0.40 장면이 어디서 빠지는지 센다 (학습 무관)."""
    cert = json.loads((args.cert / "cert.json").read_text(encoding="utf-8"))
    poolj = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))
    split = {r["seed"]: r["split"] for r in poolj["rows"]}
    damaged, held = set(poolj["ignored"]["damaged"]), set(poolj["ignored"]["held"])
    tab, c_low, fail = Counter(), [], Counter()
    for k, row in enumerate(cert["rows"], 1):
        c = float(render_pool_scene(row["seed"], False)["c_deg"])
        low = "lowc" if c < LOWC else "normal"
        seed = row["seed"]
        st = (f"pool_{split[seed]}" if seed in split else "damaged_ignored" if seed in damaged else "held_ignored" if seed in held
              else "certified_unused" if row["certified"] else "cert_failed")
        tab[f"{low}:{st}"] += 1
        if low == "lowc":
            c_low.append(c)
            if not row["certified"]:
                for fr in row["fail_reasons"]:
                    fail[str(fr)] += 1
        if k % 500 == 0:
            print(f"funnel {k}/{len(cert['rows'])}", flush=True)
    res = dict(scope="36차 1단계 부속 — 저대비 합성 원천 깔때기 (인증 기록 전 시드 렌더)", n=len(cert["rows"]),
               table=dict(sorted(tab.items())), lowc_c_deg=spread(c_low), lowc_cert_fail_reasons=dict(fail.most_common()),
               cert_summary={k: cert["summary"][k] for k in ("n", "certified", "failed")}, pool_counts=poolj["summary"]["counts"],
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), cert_json_sha256=sha_file(args.cert / "cert.json"),
                                  pool_json_sha256=sha_file(args.pool / "pool.json")))
    write_json(out / "funnel.json", res)
    print(json.dumps(res, ensure_ascii=False), flush=True)


def spread(vals):
    v = [float(x) for x in vals]
    return dict(median=round(float(np.median(v)), 2), min=round(min(v), 2), max=round(max(v), 2))


def write_json(path, value):
    path.write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def result(args, out, dev, t0, gate, contract, cnt, lowc_checks, normal, parity, control, bysp, evidence, queue_info):
    parts = ("all", "stroke")
    return dict(
        scope="36차 1단계 — 저대비 × 그레인 단일축 판독 A/B: 픽셀 증거·고정 실험 계약 확인 (학습 없음)", device=dev,
        gate=gate, contract=contract, counts=cnt, lowc_checks=lowc_checks, normal_rows_sample=normal,
        grain=dict(repeat_same_rows=int(sum(ev["grain_repeat_same"] for ev in evidence)), rows=len(evidence),
                   note="같은 장면을 두 번 렌더했을 때 ON 회색 SHA 가 같은 행 수 — 노열 독립 노이즈 표본은 저대비 원천 수만큼이다"),
        r5k_val280_parity=parity, r5k_lowc_by_split=bysp, r5k_control_off_input=control,
        snr=dict(src=spread([ev["snr_src"] for ev in evidence]), final=spread([ev["snr_final"] for ev in evidence])),
        noise=dict(formula=spread([ev["sigma_formula"] for ev in evidence]), measured_src=spread([ev["sigma_measured"] for ev in evidence]),
                   final_144x96=spread([ev["noise_final"] for ev in evidence])),
        saturated_px=dict({f"{arm}_{part}": sum(sum(ev["saturated_px"][part][arm]) for ev in evidence) for part in parts for arm in ("off", "on")},
                          rows_with_sat_on_stroke=[ev["i"] for ev in evidence if sum(ev["saturated_px"]["stroke"]["on"]) > 0]),
        rows=evidence, queue=queue_info,
        hash_bindings=dict(script_sha256=sha_file(Path(__file__)), compare_scale_2k_sha256=sha_file(HERE / "compare_scale_2k.py"),
                           synth_panel_sha256=sha_file(HERE / "synth_panel.py"), candidate_paths_smoke_sha256=sha_file(HERE / "candidate_paths_smoke.py"),
                           r5k_ckpt_sha256=contract["r5k_ckpt_sha256"], r5k_json_sha256=sha_file(args.r5k / "reader_budget.json"),
                           lowc_on_npz_sha256=sha_file(out / "lowc_on.npz")),
        environment=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None, seconds=round(time.perf_counter() - t0, 1)),
        not_claimed=["학습", "변형·체크포인트·게이트 선택", "실촬", "앱"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="9차 2K 실행(scale_2k.json·ckpt/SEL_2000.pt)")
    ap.add_argument("--three", type=Path, required=True, help="15차 실행(W_4K 선택자)")
    ap.add_argument("--r5k", type=Path, required=True, help="22차 실행(ckpt/RDR_j50_5000.pt·reader_budget.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="저대비 행 앞 N개만(연기 검사)")
    ap.add_argument("--funnel", action="store_true", help="저대비 원천 깔때기만 (인증 기록 전 시드 렌더, --cert 필요)")
    ap.add_argument("--cert", type=Path, help="인증 기록 폴더(cert.json)")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dbn.DEVICE = car.DEVICE = vpc.DEVICE = cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()
    for p in ("pool", "run", "three", "r5k", "cert"):
        if getattr(args, p) is not None:
            setattr(args, p, getattr(args, p).resolve())
    if args.funnel:
        assert args.cert is not None, "--funnel 에는 --cert 이 필요하다"
        funnel(args, out)
        return
    pool = cs.Pool(args.pool)
    tr_idx = [r["i"] for r in pool.rows if r["split"] == "train"]
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    plan = cs.make_plan(tr_idx, STEPS)
    gate, r5, contract = gates(args, plan)
    write_json(out / "gate.json", gate)
    print(f"gate {json.dumps(gate, ensure_ascii=False)}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과 — 고정 실험 계약이 기존 r5k 기록과 다르다 (gate.json 참조)")
    cnt, lowc = counts(pool, plan)
    print(f"counts {json.dumps(dict(lowc=cnt['lowc_sources'], exposures=cnt['exposures_per_arm']), ensure_ascii=False)}", flush=True)
    lowc_idx, crops_on, grays_on, evidence, lowc_checks = lowc_rows(pool, lowc, args.limit)
    print(f"lowc rows {len(lowc_idx)} checks {json.dumps(lowc_checks['counts'], ensure_ascii=False)}", flush=True)
    normal = normal_rows(pool)
    ctl_idx = control_idx(pool, tr_idx, va_idx)
    pick, ctl_pick = queue_rows(pool, evidence, ctl_idx)
    dec, parity, control, normal_items = read_with_r5k(args, pool, dev, lowc_idx, crops_on, evidence, va_idx, ctl_idx, ctl_pick, r5)
    write_json(out / "r5k_parity.json", parity)
    print(f"parity {json.dumps(parity, ensure_ascii=False)}", flush=True)
    if not parity["passed"]:
        raise SystemExit("r5k val 280 재현 실패 — 같은 리더·같은 입력인데 기록과 판독이 다르다 (r5k_parity.json 참조)")
    np.savez_compressed(out / "lowc_on.npz", **{f"g{i}": grays_on[i] for i in lowc_idx}, **{f"c{i}": crops_on[i] for i in lowc_idx})
    queue_info = queue(out, pool, evidence, crops_on, pick, normal_items)
    bysp = by_split(pool, evidence, dec)
    res = result(args, out, dev, t0, gate, contract, cnt, lowc_checks, normal, parity, control, bysp, evidence, queue_info)
    write_json(out / "evidence.json", res)
    print(json.dumps(dict(seconds=res["environment"]["seconds"], lowc_rows=len(lowc_idx), normal=normal,
                          lowc_by_split={sp: dict(off=bysp[sp]["off"], on=bysp[sp]["on"], flips=bysp[sp]["flips"]["counts"]) for sp in bysp},
                          control={k: control[k] for k in ("val_normal", "train_slice_normal")}, snr=res["snr"], noise=res["noise"],
                          saturated=res["saturated_px"], queue=queue_info["n"], sha256=sha_file(out / "evidence.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
