"""60차 — LCD→혈당 숫자 줄 2단계 후보 B 본평가 (2026-11-27).

Codex 2026-11-27 00:43 RESUMED(원문):
"B 추론: LCD 분기의 가장 높은 상자 하나가 .25 score와 프레임 기준 면적비 .02를 통과할 때만 사용한다. 복원한 LCD AABB를 각 방향에서
해당 가로/세로 길이의 10%만큼 늘리고 클립한다. 중심이 확장 LCD 안이고 박스 면적의 80% 이상이 그 안에 들어간 혈당 후보 중 최고점
하나를 기존 .25/.02 게이트로 판정한다. 크롭은 기존 원본 회색→r5k 144×96 그대로다. LCD 거절·범위 밖·혈당 거절을 별도로 기록한다.
LCD를 못 찾으면 전체 프레임 폴백하지 않는다. 추론에서 사람·합성 GT, 사용자 가이드, 실제 단위나 값 정답을 입력으로 쓰지 않는다.
같은 B 출력에서 LCD 제약을 빼고 A식으로 고른 참고 결과를 저장해 보조 감독 효과와 제약 효과를 나눈다(재추론 불필요, 별도 후보 없음).
원근 보정·질감·해상도·리더·학습 예산 변경 없음."
"스모크 관문: … fixture로 통과. B 본평가 1회: 보호 양성/음성, IoU≥.50 검출 위치 553장, Datumo 2,507·DC238 238 양성/함정 전체에서
같은 데이터와 r5k. 우선 판정은 실촬 위치 관문 통과와 정답 확정의 순증, 각 코퍼스 오확정 및 함정 통과 증가 없음. 화면 1단계가 놓친
수(혈당 GT와 화면 제약의 겹침은 평가)와 2단계 점수/자르기 실패를 분리. 새 이득과 손실 각각 대표 최대 6판, 숫자·좌표는 저장 행 사용.
실촬 학습·신규 라벨·문턱 튜닝·앱·커밋·푸시 없음. 00:32 사용자 지시대로 GLM 비전 확인 금지."

팔: A = REF(25차 B 4K×r5k) — 43차 저장 행(`zoom_43_eval_20261126`)을 그대로 쓰고 다시 추론하지 않는다(48차 평가와 같은 경로).
B2 = 2단계(LCD 제약), B1 = 같은 B 출력을 A 식(predict_box 전체 프레임 top1)으로 고른 참고 — 보조 감독 효과(B1 대 A)와 제약 효과(B2 대 B1)를 가른다.
장면마다 B 순전파는 한 번이다. 평가 코드는 eval_confuse_39·eval_zoom_43·eval_zoom_45·diagnose_selector_wide_ab·diagnose_selector_loss_ab 의 함수를 쓴다.

사용(assets_dev/train, melotts python -B -u):
  lcd_eval_60.py --train60 _diag/lcd60_20261127/train --labels _diag/lcd60_20261127/labels/lcd_labels.json --eval43 _diag/zoom_43_eval_20261126
      --three _diag/w_3seed_20261124 --run _diag/scale_2k_20261123 --rank _diag/rank_ab_20261125 --rb _diag/reader_budget_20261125 --out <새 폴더> [--limit N]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import compare_ab_real_path as car
import compare_scale_2k as cs
import diagnose_selector_loss_ab as dab
import diagnose_selector_wide_ab as dw
import diag_topk_37 as tk
import diagnose_w_3seed as d3
import eval_confuse_39 as e39
import eval_zoom_43 as e43
import eval_zoom_45 as e45
import score_w_real as sw
import verify_path_contract_32 as vpc
from candidate_paths_smoke import CandidateBReader, CandidateBSelector, classify_v2, crop_loader_path, crop_pixel_range, frame_tensor, set_deterministic, IN_SIZE, GATE_SCORE, GATE_AREA
from lcd_rule_60 import select_two_stage, expand_lcd, STATES
from lcd_train_60 import SelectorLCD, glucose_sha

HERE = Path(__file__).resolve().parent
REF, B1, B2 = "REF", "B1", "B2"                       # A / 같은 B 출력의 A 식 참고 / 2단계
ARMS = (REF, B1, B2)
GAINS_MAX, LOSSES_MAX = 6, 6
T0 = time.perf_counter()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(vpc.jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def load_b(path):
    torch.manual_seed(0)                               # 생성자의 난수 소비를 고정 — 가중치는 바로 덮어써서 결과와 무관
    m = SelectorLCD(CandidateBSelector().to(car.DEVICE).eval()).to(car.DEVICE)
    m.load_state_dict(torch.load(path, map_location=car.DEVICE)["state"])
    return m.eval()


def read_crop(im, r, dx, dy, lbx, rdr):
    """car.run_b 의 뒷부분 그대로 — 원본 상자 → crop_loader_path(144×96) → 리더 greedy·확신."""
    orig = car.letterbox_to_original(lbx, r, dx, dy)
    crop = crop_loader_path(im, orig)
    text, conf = "", 0.0
    if crop is not None:
        seq = rdr(torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(car.DEVICE))
        text, conf = car.greedy(seq[0].cpu().numpy()), car.ctc_conf(seq[0])
    return orig, crop, text, conf


def outputs_two(sel, rdr, im, x, r, dx, dy):
    """한 번의 순전파에서 B2(2단계)·B1(A 식) 결과를 함께 만든다."""
    with torch.no_grad():
        obj, size, lobj, lsize = sel(x.unsqueeze(0).to(car.DEVICE))
        st = select_two_stage(obj, size, lobj, lsize)
        if st["state"] == "pass":
            orig, crop, text, conf = read_crop(im, r, dx, dy, st["pick"]["lbx"], rdr)
            pb2 = dict(st["pick"], orig_box=orig, crop=crop, crop_ok=crop is not None, text=text, confidence=conf)
        else:
            ref_box = st["pick"]["lbx"] if st["pick"] is not None else st["lcd"]["lbx"]
            pb2 = dict(lbx=ref_box, score=0.0, fraction=0.0, cell=(st["pick"]["cell"] if st["pick"] else None), grid=52,
                       orig_box=car.letterbox_to_original(ref_box, r, dx, dy), crop=None, crop_ok=False, text="", confidence=0.0)
        p1 = car.predict_box(obj, size)
        orig1, crop1, text1, conf1 = read_crop(im, r, dx, dy, p1["lbx"], rdr)
        pb1 = dict(p1, orig_box=orig1, crop=crop1, crop_ok=crop1 is not None, text=text1, confidence=conf1)
    st = dict(st, lcd_orig_box=car.letterbox_to_original(st["lcd"]["lbx"], r, dx, dy),
              expanded_orig_box=(car.letterbox_to_original(st["expanded_lcd"], r, dx, dy) if st["expanded_lcd"] else None))
    return pb2, pb1, st


def synth_row(pool, i, obj, pb, rdr):
    """dw.eval_rows 한 장 분 — 상자(pb)가 이미 정해진 입력(2단계 또는 A 식). 필드는 dw.eval_rows 와 같다."""
    with torch.no_grad():
        heat = torch.sigmoid(obj[0, 0])
        g = pool.rows[i]["gt_box_letterbox"]
        G = pb["grid"]
        gc = car.gt_cell(g, G)
        full, cover, state = cs.stroke_state(pool, i, pb["orig_box"])
        gw, gh = g[2] - g[0], g[3] - g[1]
        text, conf, value = pb["text"], pb["confidence"], pool.rows[i]["value"]
        v = classify_v2(pb["score"], pb["fraction"], text, conf, dict(source="human", value=int(value)))
        score_ok, area_ok = pb["score"] >= GATE_SCORE, pb["fraction"] >= GATE_AREA
        mask = torch.ones_like(heat, dtype=torch.bool)
        if gc is not None:
            mask[gc[1], gc[0]] = False
        return dict(
            i=i, text=text, confidence=conf, score=pb["score"], fraction=pb["fraction"],
            gt_cell_score=(float(heat[gc[1], gc[0]]) if gc is not None else None), bg_max_score=float(heat[mask].max()),
            iou=vpc.box_iou(pb["lbx"], g), cell_hit=(gc == tuple(pb["cell"]) if pb["cell"] else False), gt_cell=gc,
            center_dx=((pb["lbx"][0] + pb["lbx"][2]) - (g[0] + g[2])) / 2, center_dy=((pb["lbx"][1] + pb["lbx"][3]) - (g[1] + g[3])) / 2,
            stroke_full=full, stroke_cover=cover, stroke_state=state,
            size_ratio_w=(pb["lbx"][2] - pb["lbx"][0]) / gw, size_ratio_h=(pb["lbx"][3] - pb["lbx"][1]) / gh,
            raw_exact=text == value, raw_highconf_wrong=bool(text and text != value and conf >= 0.85),
            gate_pass=bool(score_ok and area_ok),
            gate_reason=("pass" if score_ok and area_ok else "score_fail" if (not score_ok and area_ok) else "area_fail" if score_ok else "both_fail"),
            stage=v["stage"], outcome=v["outcome"], edge_deficit_cells=None, crop=pb["crop"])


# ── 음성 288: 25차 와 같은 조리본(dab.build_negatives) + 같은 렌더의 glass_quad ───────────
def _neg_worker(seed):
    """dab.render_neg_group 을 그대로 부른다(25차 평가가 쓰는 프레임) + 같은 조리본을 한 번 더 돌려 픽셀 동치를 확인하고 glass_quad 를 받는다."""
    cv2.setNumThreads(1)
    import synth_panel as synth
    frames_ref, info = dab.render_neg_group(seed)
    synth.STROKE_IDS = False
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        s = synth.render_panel(synth.sample_value(rng), rng, scene="device")
        rng_o = random.Random(seed)
        s_off = synth.render_panel(synth.sample_value(rng_o), rng_o, scene="device", skip_digits=True)
        rng_c = random.Random(seed)
        cr = random.Random(f"{seed}:code")
        code_val = cr.randint(601, 999) if cr.random() < 0.7 else cr.randint(1, 9)
        s_code = synth.render_panel(code_val, rng_c, scene="device", screen_mode="code")
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
    gray = lambda p: p if p.ndim == 2 else cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    mine = dict(no_meter=gray(s["neg_frame"]), off_lcd=gray(s_off["panel"]), code=gray(s_code["panel"]))
    same = {k: bool(np.array_equal(mine[k], frames_ref[k])) for k in mine}
    aabb = lambda q: [float(min(p[0] for p in q)), float(min(p[1] for p in q)), float(max(p[0] for p in q)), float(max(p[1] for p in q))]
    return dict(seed=seed, info=info, same=same, frames={k: np.ascontiguousarray(v) for k, v in frames_ref.items()},
                glass=dict(no_meter=None, off_lcd=aabb(np.asarray(s_off["glass_quad"], float)), code=aabb(np.asarray(s_code["glass_quad"], float))))


def build_negatives_lcd(workers, n_groups=None):
    """25차 평가와 같은 음성(dab.build_negatives 와 같은 함수·같은 순서) + 같은 렌더의 glass_quad AABB.
    no_meter=LCD 없는 음성(LCD 라벨 없음), off_lcd·code=화면 있는 음성(LCD 양성·혈당 음성)."""
    n_groups = dab.NEG_GROUPS if n_groups is None else n_groups
    seeds = [f"{dab.NEG_SEED_BASE}:{k}" for k in range(n_groups)]
    res_ = {}
    with mp.Pool(workers) as mpp:
        for out in mpp.imap_unordered(_neg_worker, seeds, chunksize=4):
            res_[out["seed"]] = out
    groups, meta, bad = {}, [], []
    for seed in seeds:
        o = res_[seed]
        if not all(o["same"].values()):
            bad.append(dict(seed=seed, same=o["same"]))
        for kind, g in o["frames"].items():
            x, r, dx, dy = frame_tensor(g)
            gb = o["glass"][kind]
            groups.setdefault(kind, []).append(dict(
                seed=seed, gray=g, x=x, r=r, dx=dx, dy=dy, gray_sha256=hashlib.sha256(np.ascontiguousarray(g).tobytes()).hexdigest(),
                glass_box_orig=gb, glass_box_letterbox=([gb[0] * r + dx, gb[1] * r + dy, gb[2] * r + dx, gb[3] * r + dy] if gb else None)))
        meta.append(dict(seed=seed, **o["info"]))
    return groups, dict(n_groups=n_groups, n_items=sum(len(v) for v in groups.values()), rerender_identical_all=not bad, mismatches=bad,
                        note="프레임 = dab.render_neg_group(seed) 의 반환값(25차 평가와 같은 함수). glass_box = 같은 조리본 재렌더(픽셀 동치 확인)의 glass_quad AABB.")


def score_neg(sel, rdr, groups):
    """음성 288 — 장면당 B 순전파 한 번: B2(2단계)·B1(A 식) 행 + LCD 분기 채점."""
    out = {B1: {}, B2: {}}
    lcd_rows = []
    with torch.no_grad():
        for kind, items in groups.items():
            rows = {B1: [], B2: []}
            for it in items:
                pb2, pb1, st = outputs_two(sel, rdr, it["gray"], it["x"], it["r"], it["dx"], it["dy"])
                for a, pb in ((B2, pb2), (B1, pb1)):
                    v = classify_v2(pb["score"], pb["fraction"], pb["text"], pb["confidence"], dict(source="synthetic_negative", value=None))
                    rows[a].append(dict(seed=it["seed"], score=pb["score"], fraction=pb["fraction"], text=pb["text"], confidence=pb["confidence"],
                                        stage=v["stage"], outcome=v["outcome"], crop_ok=pb["crop_ok"]))
                lcd_rows.append(dict(kind=kind, seed=it["seed"], state=st["state"], lcd_gate_reason=st["lcd_gate_reason"],
                                     lcd_score=st["lcd"]["score"], lcd_fraction=st["lcd"]["fraction"],
                                     lcd_iou=(vpc.box_iou(st["lcd"]["lbx"], it["glass_box_letterbox"]) if it["glass_box_letterbox"] else None), n_cands=st["n_cands"]))
            for a in (B1, B2):
                rr = rows[a]
                out[a][kind] = dict(n=len(rr), gate_pass=sum(r["stage"] != "detector_gate" for r in rr),
                                    stage=dict(Counter(r["stage"] for r in rr)), outcome=dict(Counter(r["outcome"] for r in rr)),
                                    score_median=dab.q([r["score"] for r in rr], 50), score_max=dab.q([r["score"] for r in rr], 100),
                                    area_median=dab.q([r["fraction"] for r in rr], 50),
                                    confirmed=[dict(seed=r["seed"], text=r["text"], confidence=r["confidence"]) for r in rr if r["stage"] == "confirmed"])
    lcd = {}
    for kind in groups:
        rr = [x for x in lcd_rows if x["kind"] == kind]
        has = [x for x in rr if x["lcd_iou"] is not None]
        lcd[kind] = dict(n=len(rr), lcd_gate_pass=sum(x["lcd_gate_reason"] == "pass" for x in rr), lcd_gate_reason=dict(Counter(x["lcd_gate_reason"] for x in rr)),
                         lcd_iou50=sum(x["lcd_iou"] >= .5 for x in has), lcd_iou50_gated=sum(x["lcd_iou"] >= .5 and x["lcd_gate_reason"] == "pass" for x in has),
                         lcd_median_iou=(float(np.median([x["lcd_iou"] for x in has])) if has else None), two_stage=dict(Counter(x["state"] for x in rr)),
                         rows=rr)
    return out, lcd


def real_row_two(p, pb, st, bands, meta, arr, orow_row):
    """eval_confuse_39.real_row 과 같은 행 + position(IoU·명목·실제·게이트) + two_stage 상세(사람 밴드와 확장 LCD 의 겹침 포함)."""
    row, d = e39.real_row(p, pb, pb["text"], pb["confidence"], bands, meta, arr)
    hb = [float(v) for v in orow_row["verify"]["band_box"]] if (orow_row and orow_row.get("verify", {}).get("band_box")) else None
    pos = None
    if hb is not None:
        orig = pb["orig_box"]
        rng4 = crop_pixel_range(arr.shape, orig) if pb["crop_ok"] else None
        pos = dict(iou=round(float(vpc.box_iou(orig, hb)), 4), nominal=bool(tk.contains(orig, hb)),
                   actual=bool(rng4 and rng4[0] <= hb[0] and rng4[1] <= hb[1] and rng4[2] >= hb[2] and rng4[3] >= hb[3]),
                   gate=bool(pb["score"] >= GATE_SCORE and pb["fraction"] >= GATE_AREA and pb["crop_ok"]), score=round(float(pb["score"]), 6), fraction=round(float(pb["fraction"]), 6))
        if st is not None and st["expanded_orig_box"] is not None:
            ex = st["expanded_orig_box"]
            ix = max(0.0, min(ex[2], hb[2]) - max(ex[0], hb[0]))
            iy = max(0.0, min(ex[3], hb[3]) - max(ex[1], hb[1]))
            pos["band_in_expanded_lcd"] = round(ix * iy / max(1e-9, (hb[2] - hb[0]) * (hb[3] - hb[1])), 6)
    row["position"] = pos
    row["two_stage"] = None if st is None else dict(
        state=st["state"], lcd_gate_reason=st["lcd_gate_reason"], gate_reason=st.get("gate_reason"), n_cands=st["n_cands"],
        inside_frac=(None if st["inside_frac"] is None else round(st["inside_frac"], 6)),
        lcd_score=round(st["lcd"]["score"], 6), lcd_fraction=round(st["lcd"]["fraction"], 6), lcd_cell=list(st["lcd"]["cell"]), lcd_grid=st["lcd"]["grid"],
        lcd_box_display=[round(v, 2) for v in st["lcd_orig_box"]],
        expanded_lcd_display=([round(v, 2) for v in st["expanded_orig_box"]] if st["expanded_orig_box"] else None),
        pick=(None if st["pick"] is None else dict(score=round(st["pick"]["score"], 6), fraction=round(st["pick"]["fraction"], 6), cell=list(st["pick"]["cell"]), grid=st["pick"]["grid"],
                                                   box_display=[round(v, 2) for v in pb["orig_box"]], text=pb["text"], confidence=round(float(pb["confidence"]), 5))))
    return row, d


def _load_cache(path):
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def score_real(photos, sel, rdr, bands, orow, cache):
    """실촬 전량 — B 순전파 장면당 한 번. 행은 캐시에 붙인다(같은 폴더를 다시 돌리면 이미 채점한 장면은 추론하지 않는다)."""
    done = {o["id"] for o in _load_cache(cache)}
    todo = [p for p in photos if p["id"] not in done]
    with torch.no_grad(), open(cache, "a", encoding="utf-8") as f:
        for k, p in enumerate(todo, 1):
            arr, meta = sw.load_display(p["path"])
            x, r, dx, dy = frame_tensor(arr)
            pb2, pb1, st = outputs_two(sel, rdr, arr, x, r, dx, dy)
            row2, _ = real_row_two(p, pb2, st, bands, meta, arr, orow.get(p["id"]))
            row1, _ = real_row_two(p, pb1, None, bands, meta, arr, orow.get(p["id"]))
            f.write(json.dumps(vpc.jsonable(dict(id=p["id"], b2=row2, b1=row1)), ensure_ascii=False) + "\n")
            if k % 50 == 0 or k == len(todo):
                f.flush()
            if k % 250 == 0:
                print(f"  real {k}/{len(todo)} {round(time.perf_counter() - T0, 1)}s", flush=True)
    rows = {B1: {}, B2: {}}
    for o in _load_cache(cache):
        rows[B2][o["id"]], rows[B1][o["id"]] = o["b2"], o["b1"]
    return rows, len(todo)


def score_val(pool, idxs, sel, rdr, lab, cache):
    """보호 양성 — B 순전파 장면당 한 번(캐시)."""
    done = {o["i"] for o in _load_cache(cache)}
    with torch.no_grad(), open(cache, "a", encoding="utf-8") as f:
        for i in [v for v in idxs if v not in done]:
            x, r, dx, dy = frame_tensor(pool.gray(i))
            obj, size, lobj, lsize = sel(x.unsqueeze(0).to(car.DEVICE))     # frame_tensor 은 (1,416,416) — 배치 차원을 얹는다
            st = select_two_stage(obj, size, lobj, lsize)
            if st["state"] == "pass":
                orig, crop, text, conf = read_crop(pool.gray(i), r, dx, dy, st["pick"]["lbx"], rdr)
                pb2 = dict(st["pick"], orig_box=orig, crop=crop, text=text, confidence=conf)
            else:
                ref_box = st["pick"]["lbx"] if st["pick"] is not None else st["lcd"]["lbx"]
                pb2 = dict(lbx=ref_box, score=0.0, fraction=0.0, cell=(st["pick"]["cell"] if st["pick"] else None), grid=52,
                           orig_box=car.letterbox_to_original(ref_box, r, dx, dy), crop=None, text="", confidence=0.0)
            p1 = car.predict_box(obj, size)
            orig1, crop1, text1, conf1 = read_crop(pool.gray(i), r, dx, dy, p1["lbx"], rdr)
            pb1 = dict(p1, orig_box=orig1, crop=crop1, text=text1, confidence=conf1)
            r2, r1 = synth_row(pool, i, obj, pb2, rdr), synth_row(pool, i, obj, pb1, rdr)
            gl = lab.get(i)
            lcd = dict(i=i, state=st["state"], lcd_gate_reason=st["lcd_gate_reason"], lcd_score=st["lcd"]["score"], lcd_fraction=st["lcd"]["fraction"],
                       lcd_iou=(vpc.box_iou(st["lcd"]["lbx"], gl["glass_box_letterbox"]) if gl and gl.get("glass_box_letterbox") else None), n_cands=st["n_cands"])
            f.write(json.dumps(vpc.jsonable(dict(i=i, b2=r2, b1=r1, lcd=lcd)), ensure_ascii=False) + "\n")
    recs = _load_cache(cache)
    entry = {}
    for a in ("b2", "b1"):
        rr = [o[a] for o in recs]
        e = dw.summarize(rr)
        e.update(iou0=sum(r["iou"] == 0 for r in rr), iou_ge_05=sum(r["iou"] >= .5 for r in rr))
        rows280 = {r["i"]: dict(iou=r["iou"], stroke_full=r["stroke_full"], score=r["score"], gate_pass=r["gate_pass"], raw_exact=r["raw_exact"], outcome=r["outcome"]) for r in rr}
        entry[a.upper()] = dict(val280=e, rows_val280=rows280)      # 43차 REF entry 와 같은 껍데기 구조
    lcd = [o["lcd"] for o in recs]
    has = [x for x in lcd if x["lcd_iou"] is not None]
    entry["lcd_branch"] = dict(n=len(lcd), gate_pass=sum(x["lcd_gate_reason"] == "pass" for x in lcd), gate_reason=dict(Counter(x["lcd_gate_reason"] for x in lcd)),
                               iou50=sum(x["lcd_iou"] >= .5 for x in has), iou50_gated=sum(x["lcd_iou"] >= .5 and x["lcd_gate_reason"] == "pass" for x in has),
                               median_iou=(float(np.median([x["lcd_iou"] for x in has])) if has else None), two_stage=dict(Counter(x["state"] for x in lcd)), rows=lcd)
    return entry, len(recs)


def state_sha(ck):
    h = hashlib.sha256()
    for k, v in ck["state"].items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


CYAN, RED, GREEN, YELLOW, ORANGE, MAGENTA = (0, 230, 255), (255, 60, 60), (60, 255, 90), (255, 230, 0), (255, 150, 0), (255, 60, 255)


def make_panels(out, ids_by_kind, by_id, rowm, hb_map, ref_pos):
    """이득·손실 대표 판 — 한 사진 = [실제 416 입력 + REF top1 상자(빨강) | 같은 입력 + 확장 LCD(주황)·LCD 상자(노랑)·선택 상자(초록) | 같은 입력 + B 의 A 식 top1 상자(자주)].
    숫자·상자는 저장 행. 상자는 자기 셀 중심을 담는지 단언, 그린 테두리 색이 판에 있는지 픽셀로 확인한다(이미지를 열지 않는다).
    hb_map = 사람 밴드(원본 좌표) id → box, ref_pos = 43차 저장 REF 위치 후보 id → 기록."""
    from train_band import letterbox
    pd = out / "panels"
    pd.mkdir(exist_ok=True)
    public, sealed, checks = [], [], []
    n = 0
    for kind in ("gain", "loss"):
        for i in ids_by_kind[kind]:
            n += 1
            p, r2, r1, r0 = by_id[i], rowm[B2][i], rowm[B1][i], rowm[REF][i]
            arr, _meta = sw.load_display(p["path"])
            lb416, r, dx, dy = letterbox(arr, IN_SIZE)
            to416 = lambda b: None if b is None else [b[0] * r + dx, b[1] * r + dy, b[2] * r + dx, b[3] * r + dy]
            S = 2
            ts = r2["two_stage"]
            sets = [
                ("REF top1", [(to416(r0.get("pred_box_display")), RED, None)]),
                ("B two-stage: LCD + pick", [(to416(ts["expanded_lcd_display"]), ORANGE, None), (to416(ts["lcd_box_display"]), YELLOW, tuple(ts["lcd_cell"]) + (ts["lcd_grid"],)),
                                             (to416(ts["pick"]["box_display"]) if ts["pick"] else None, GREEN, (tuple(ts["pick"]["cell"]) + (ts["pick"]["grid"],)) if ts["pick"] else None)]),
                ("B A-style top1", [(to416(r1.get("pred_box_display")), MAGENTA, None)]),
            ]
            tiles = []
            for title, boxes in sets:
                im = Image.fromarray(lb416).convert("RGB").resize((IN_SIZE * S, IN_SIZE * S), Image.NEAREST)
                d = ImageDraw.Draw(im)
                drawn = []
                if i in hb_map:
                    hb4 = to416([float(v) for v in hb_map[i]])
                    d.rectangle([v * S for v in hb4], outline=CYAN, width=2)
                    drawn.append((hb4, CYAN))
                for b, col, cell in boxes:
                    if b is None:
                        continue
                    if cell is not None:
                        cx, cy = (cell[0] + .5) / cell[2] * IN_SIZE, (cell[1] + .5) / cell[2] * IN_SIZE
                        assert b[0] - 0.05 <= cx <= b[2] + 0.05 and b[1] - 0.05 <= cy <= b[3] + 0.05, ("상자가 자기 셀 중심을 담지 않는다", title, b, cell)
                    d.rectangle([b[0] * S, b[1] * S, b[2] * S, b[3] * S], outline=col, width=2)
                    drawn.append((b, col))
                tiles.append((title, im, drawn))
            W = IN_SIZE * S
            HEAD = 120
            canvas = Image.new("RGB", (3 * W + 16, HEAD + W + 20), (16, 16, 16))
            for k_, (title, im, _d) in enumerate(tiles):
                canvas.paste(im, (k_ * (W + 8), HEAD))
            dr = ImageDraw.Draw(canvas)
            try:
                f_big, f_small = ImageFont.truetype("arial.ttf", 18), ImageFont.truetype("arial.ttf", 13)
            except OSError:
                f_big = f_small = ImageFont.load_default()
            tf = lambda v: "T" if v else "F"
            dr.text((10, 4), f"60 {kind} #{n}  {p['corpus']}  id ...{i[-28:]}  gt {p['gt']}", fill=(255, 255, 255), font=f_big)
            dr.text((10, 30), f"REF  (A)        {r0['outcome']:<12} '{r0['reader_text']}' score {r0['detector_score']:.4f}", fill=(255, 255, 255), font=f_small)
            pk = ts["pick"]
            dr.text((10, 50), f"B2   two-stage {r2['outcome']:<12} '{r2['reader_text']}' state {ts['state']} lcd {ts['lcd_score']:.4f}/{ts['lcd_fraction']:.4f} ({ts['lcd_gate_reason']})"
                    + (f" pick {pk['score']:.4f}/{pk['fraction']:.4f} cell {tuple(pk['cell'])}" if pk else " pick none") + f" cands {ts['n_cands']}", fill=(255, 255, 255), font=f_small)
            dr.text((10, 70), f"B1   A-style    {r1['outcome']:<12} '{r1['reader_text']}' score {r1['detector_score']:.4f}", fill=(255, 255, 255), font=f_small)
            pos2 = r2.get("position")
            p1_ = rowm[B1][i].get("position")
            dr.text((10, 90), ("band IoU REF top1 " + (f"{ref_pos[i]['cands'][0]['iou']:.2f}" if i in ref_pos else "n/a") + " | B2 pick " + (f"{pos2['iou']:.2f} gated {tf(pos2['gate'])}" if pos2 else "n/a")
                               + " | B1 " + (f"{p1_['iou']:.2f}" if p1_ else "n/a") + (f" | band in expanded LCD {pos2.get('band_in_expanded_lcd')}" if pos2 and pos2.get("band_in_expanded_lcd") is not None else "")),
                    fill=(255, 230, 0), font=f_small)
            for k_, (title, _im, _d) in enumerate(tiles):
                dr.text((k_ * (W + 8) + 10, HEAD - 20), title, fill=CYAN, font=f_small)
            # 픽셀 검사: 그린 테두리 색이 자기 상자의 윗변 행에 있는지(이미지를 열지 않는다)
            px_bad = []                                      # 픽셀 검사: 그린 테두리 색이 자기 상자 테두리(네 변)에 있는지
            for title, im, drawn in tiles:
                for b, col in drawn:
                    x0, y0, x1, y1 = int(round(b[0] * S)), int(round(b[1] * S)), int(round(b[2] * S)), int(round(b[3] * S))
                    pts = ([(x, y0) for x in range(x0, x1 + 1, 3)] + [(x, y1) for x in range(x0, x1 + 1, 3)]
                           + [(x0, y) for y in range(y0, y1 + 1, 3)] + [(x1, y) for y in range(y0, y1 + 1, 3)])
                    pts = [(x, y) for x, y in pts if 0 <= x < im.width and 0 <= y < im.height]
                    if not pts or not any(im.getpixel(pt) == col for pt in pts):
                        px_bad.append(dict(tile=title, color=list(col), box416=[round(v, 2) for v in b]))
            assert not px_bad, ("그린 상자 테두리 색이 판에 없다", kind, i, px_bad)
            name = f"{'g' if kind == 'gain' else 'l'}{n:02d}_{p['corpus']}.png"
            png = pd / name
            canvas.save(png)
            back = np.asarray(Image.open(png).convert("RGB"))
            assert back.shape == (HEAD + W + 20, 3 * W + 16, 3), back.shape
            checks.append(dict(panel=name, kind=kind, id=i, corpus=p["corpus"], size=list(back.shape), sha256=sha_file(png), overlay_pixels_found=True,
                                boxes_contain_cell_centres=True))
            public.append(dict(anon=name, png=name, sha256=sha_file(png), kind=kind, n=1))
            sealed.append(dict(png=name, kind=kind, id=i, corpus=p["corpus"], gt_value=p["gt"],
                               REF=dict(outcome=r0["outcome"], text=r0["reader_text"], score=r0["detector_score"], box=r0.get("pred_box_display")),
                               B2=dict(outcome=r2["outcome"], text=r2["reader_text"], two_stage=ts, box=(pk["box_display"] if pk else None)),
                               B1=dict(outcome=r1["outcome"], text=r1["reader_text"], score=r1["detector_score"], box=r1.get("pred_box_display"))))
    (pd / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (pd / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(n=len(checks), gains=len(ids_by_kind["gain"]), losses=len(ids_by_kind["loss"]), checks=checks,
                public_sha256=sha_file(pd / "manifest_public.json"), sealed_sha256=sha_file(pd / "manifest_sealed.json"),
                note="왼쪽부터 [REF top1 상자(빨강)] [B 2단계: LCD 상자 노랑·확장 주황·선택 상자 초록] [B 의 A 식 top1 상자 자주]. cyan=사람 밴드. 실제 416 입력 2배. ASCII 라벨 — 위치에 이름 없음. GLM 은 열지 않았다(셀 중심·테두리 픽셀 자동 검사만).")




def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train60", type=Path, required=True, help="lcd_train_60.py 의 정본 폴더(train60.json·ckpt/SEL_lcdB_4000.pt)")
    ap.add_argument("--labels", type=Path, required=True, help="lcd_labels_60.py 의 정본 lcd_labels.json")
    ap.add_argument("--eval43", type=Path, default=HERE / "_diag" / "zoom_43_eval_20261126", help="43차 저장(REF 행·위치 후보·합성)")
    for a in ("three", "run", "rank", "rb", "hm47", "oracle", "pool"):
        ap.add_argument(f"--{a}", type=Path, default=HERE / "_diag" / {"three": "w_3seed_20261124", "run": "scale_2k_20261123", "rank": "rank_ab_20261125",
                                                                        "rb": "reader_budget_20261125", "hm47": "heatmap_47_b_20261126",
                                                                        "oracle": "oracle_split_20261124", "pool": "scale_pool_20261123"}[a])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 실촬·보호 양성 앞 N장, 음성 4그룹")
    ap.add_argument("--workers", type=int, default=16, help="음성 렌더 워커")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    for a in ("train60", "labels", "eval43", "three", "run", "rank", "rb", "hm47", "oracle", "pool", "out"):
        setattr(args, a, getattr(args, a).resolve())
    out = args.out
    if out.exists():
        allowed = {"val_cache.jsonl", "real_cache.jsonl"}
        assert out.is_dir() and all(f.name in allowed for f in out.iterdir()), ("--out 폴더에 다른 파일이 있다", [f.name for f in out.iterdir()])
    else:
        out.mkdir(parents=True, exist_ok=False)
    dev = args.device
    sw.dbn.DEVICE = sw.car.DEVICE = sw.vpc.DEVICE = sw.cs.DEVICE = sw.d3.DEVICE = dev
    set_deterministic()
    g, ctx = sw.gate(args)
    rank = json.loads((args.rank / "rank_ab.json").read_text(encoding="utf-8"))
    rb = json.loads((args.rb / "reader_budget.json").read_text(encoding="utf-8"))
    t60 = json.loads((args.train60 / "train60.json").read_text(encoding="utf-8"))
    ev43 = json.loads((args.eval43 / "eval43.json").read_text(encoding="utf-8"))
    lj = json.loads(args.labels.read_text(encoding="utf-8"))
    STEP = 250 if args.limit else 4000                      # 연기 검사는 250 update 학습본, 정본은 4,000
    sel_path = args.train60 / "ckpt" / f"SEL_lcdB_{STEP}.pt"
    rdr_path = args.rb / "ckpt" / "RDR_j50_5000.pt"
    tr, par = t60["arms"]["B"]["training"], t60["gate"]["parity_control"]
    gb = dict(
        ref_sha_ok=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt") == rank["arms"]["B"]["checkpoint_sha256"]["4000"] == ev43["model"]["sels"]["REF"],
        rdr_5k_sha_ok=sha_file(rdr_path) == rb["training"]["checkpoint_sha256"]["5000"] == ev43["model"]["rdr_r5k"],
        b_sha_ok=sha_file(sel_path) == t60["arms"]["B"]["checkpoint_sha256"][str(STEP)],
        b_tensor_sha_ok=t60["arms"]["B"]["checkpoint_tensor_sha256"][str(STEP)] == state_sha(torch.load(sel_path, map_location="cpu")),
        train60_gate_ok=bool(t60["gate"]["passed"]),
        train60_nonsmoke_ok=bool(not t60["smoke"]),
        train60_full_4k_ok=bool(tr["updates"] == 4000 and tr["lcd_weight"] == 1.0 and tr["lcd_labelled_items"] == 4000 * 8),
        parity_control_ok=bool(par["A0"]["glucose_tensors_identical_to_25th_B_250"] and par["A1"]["glucose_tensors_identical_to_25th_B_250"]),
        init_glucose_ok=tr["init_glucose_sha256"] == rank["arms"]["B"]["training"]["init_params_sha256"],
        eval43_nonsmoke_ok=bool(not ev43["smoke"]),
        labels_nonsmoke_ok=bool(not lj["summary"]["smoke"] and lj["summary"]["gate"]["passed"]),
        stored_rows_sha_ok={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") == ev43["hash_bindings"]["rows"][f"{c}_REF"] for c in ("datumo", "dc238")},
        shas=dict(B=sha_file(sel_path)[:12], REF=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt")[:12], rdr=sha_file(rdr_path)[:12]))
    strict = not args.limit                                  # 연기 검사에서는 '정본 학습' 조건만 건너뛴다(나머지는 그대로 검사)
    skip = {"train60_nonsmoke_ok", "train60_full_4k_ok"} if not strict else set()
    flags = {k: v for k, v in gb.items() if k.endswith("_ok") and k != "stored_rows_sha_ok" and k not in skip}
    gb["passed"] = bool(g["passed"] and all(flags.values()) and all(gb["stored_rows_sha_ok"].values()))
    dump(out / "gate.json", dict(round16_assertions=g, assets=gb))
    print(f"gate round16={g['passed']} assets={gb['passed']} {gb['shas']}", flush=True)
    if not (g["passed"] and gb["passed"]):
        raise SystemExit("관문 미통과 (gate.json 참조)")
    sel = load_b(sel_path)
    rdr = CandidateBReader().to(dev).eval()
    rdr.load_state_dict(torch.load(rdr_path, map_location=dev)["state"])
    photos, lists, mismatch, missing = sw.build_lists(ctx["fz"], None)
    assert not (mismatch or missing) and lists["datumo_denominator"] == 2507 and lists["dc238_denominator"] == 238, (len(photos), bool(mismatch), bool(missing))
    if not args.limit:
        assert not sw.verify_images(photos), "원본 SHA 불일치"
    by_id = {p["id"]: p for p in photos}
    bands = {}
    for l in sw.BAND.read_text(encoding="utf-8").splitlines():
        if l.strip():
            b = json.loads(l)
            if b.get("source") == "human":
                bands[b["id"]] = b
    hb_map = {}
    orow = {r["id"]: r for r in e39.jsonl(args.oracle / "rows_oracle.jsonl") if r.get("limit") and r.get("verify", {}).get("band_box")}
    for i_, r_ in orow.items():
        hb_map[i_] = r_["verify"]["band_box"]
    res = dict(scope="60차 LCD→혈당 숫자 줄 2단계 후보 B 본평가 — B 만 채점(순전파 장면당 한 번), A(REF 25차 B 4K×r5k)는 43차 저장 행", device=dev, smoke=bool(args.limit),
               arms=dict(REF="A: 25차 B 4K 전체 프레임 top1(43차 저장 행)", B1="같은 B 출력을 A 식으로 고른 참고(보조 감독 효과)", B2="B 2단계: LCD 제약(보조 감독+제약 효과)"),
               gate=dict(round16_assertions=g, assets=gb), model=dict(thresholds=g["thresholds"], B=sha_file(sel_path), REF=sha_file(args.rank / "ckpt" / "SEL_rank_B_4000.pt"), rdr_r5k=sha_file(rdr_path)),
               synthetic={}, real={}, parity={}, transitions={}, position={}, two_stage_553={}, fixed_groups_47={}, candidate={}, incidents={}, panels={},
               not_claimed=["앱 변경·채택", "실촬 학습·신규 라벨·문턱 튜닝", "리더·원근 보정·질감·해상도 변경", "다른 배율·확장 비율·시드"])

    # ── 1) 보호 양성 val280 — B 순전파 장면당 한 번 ──
    pool = cs.Pool(args.pool)
    va_idx = [r["i"] for r in pool.rows if r["split"] == "val"]
    if args.limit:
        va_idx = va_idx[:args.limit]
    lab = {r["i"]: r for r in lj["rows"]}
    entry, n_val = score_val(pool, va_idx, sel, rdr, lab, out / "val_cache.jsonl")
    res["synthetic"][B2], res["synthetic"][B1] = entry["B2"], entry["B1"]
    res["synthetic"]["lcd_branch_val"] = entry["lcd_branch"]
    if not args.limit:
        res["synthetic"][REF] = ev43["synthetic"][REF]
    for a in (REF, B1, B2):
        if a in res["synthetic"]:
            v = res["synthetic"][a]["val280"]
            print(f"[{a}] val280 final {v['final_exact']}/{v['final_wrong']}/gate {v['final_gate_rejected']} IoU0 {v['iou0']} IoU≥.5 {v['iou_ge_05']}", flush=True)
    lb_ = entry["lcd_branch"]
    print(f"[LCD branch · val] gate pass {lb_['gate_pass']}/{lb_['n']} IoU≥.5 {lb_['iou50']} gated {lb_['iou50_gated']} median IoU {lb_['median_iou']} two-stage {lb_['two_stage']}", flush=True)

    # ── 2) 보호 음성 288 — 25차 평가와 같은 프레임 + 같은 렌더의 glass_quad ──
    groups, neg_meta = build_negatives_lcd(args.workers, (4 if args.limit else None))
    assert neg_meta["rerender_identical_all"], neg_meta["mismatches"][:3]
    neg_out, lcd_neg = score_neg(sel, rdr, groups)
    res["synthetic"]["negatives_meta"] = neg_meta
    res["synthetic"][B2]["negatives"] = neg_out[B2]
    res["synthetic"][B1]["negatives"] = neg_out[B1]
    res["synthetic"]["lcd_branch_neg"] = lcd_neg
    if not args.limit:
        raw = _load_cache(out / "val_cache.jsonl")
        for a, key in ((B2, "b2"), (B1, "b1")):
            res["transitions"][f"val280:{a}_vs_REF"] = e39.transitions(e45.stored_val_rows(res["synthetic"][REF]), e39.to_rows([o[key] for o in raw], "val280"))
    for a in (B1, B2):
        print(f"[{a} · neg] " + " · ".join(f"{k} pass {v['gate_pass']}/{v['n']} conf {len(v['confirmed'])}" for k, v in res["synthetic"][a]["negatives"].items()), flush=True)
    print("[LCD · neg] " + " · ".join(f"{k} lcd gate {v['lcd_gate_pass']}/{v['n']} IoU≥.5 {v['lcd_iou50']}" for k, v in lcd_neg.items()), flush=True)

    # ── 3) 실촬 — B 전량 채점(순전파 장면당 한 번), REF 는 43차 저장 행 ──
    photos_f = photos if not args.limit else ([p for p in photos if p["corpus"] == "datumo"][:args.limit] + [p for p in photos if p["corpus"] == "dc238"][:args.limit])
    rows_b, n_new = score_real(photos_f, sel, rdr, bands, orow, out / "real_cache.jsonl")
    stored = {(REF, c): e45.jrows(args.eval43 / f"rows_{c}_REF.jsonl") for c in ("datumo", "dc238")}
    R = {}
    for c in ("datumo", "dc238"):
        for a in (B2, B1):
            R[(a, c)] = [r for i_, r in rows_b[a].items() if by_id[i_]["corpus"] == c]
            with open(out / f"rows_{c}_{a}.jsonl", "w", encoding="utf-8") as f:
                for r in R[(a, c)]:
                    f.write(json.dumps(vpc.jsonable(r), ensure_ascii=False) + "\n")
        R[(REF, c)] = list(stored[(REF, c)].values())
    res["parity"] = dict(real_scored_this_run=n_new, real_rows_B=len(rows_b[B2]), ref_rows_from_43rd={c: len(R[(REF, c)]) for c in ("datumo", "dc238")},
                         a_model_calls=0, b_forward_passes=dict(real=len(rows_b[B2]), val=n_val, negatives=neg_meta["n_items"]))
    for a in ARMS:
        res["real"][a] = e43.real_summary(R[(a, "dc238")], R[(a, "datumo")])
        x = res["real"][a]
        print(f"[{a}] Datumo {x['datumo']['correct']}·{x['datumo']['wrong']}·{x['datumo']['unconfirmed']} | DC238 pos {x['dc238']['positives']['correct']}/{x['dc238']['positives']['wrong']} mixed conf {x['dc238']['unlabeled']['confirmed']}", flush=True)
    rowm = {a: {r["id"]: r for r in R[(a, "datumo")] + R[(a, "dc238")]} for a in ARMS}
    common = lambda ids: [i for i in ids if all(i in rowm[a] for a in ARMS)]
    ids_dt = common(list(stored[(REF, "datumo")]))
    ids_dcp = common([r["id"] for r in R[(REF, "dc238")] if r["positive"]])
    ids_dcm = common([r["id"] for r in R[(REF, "dc238")] if not r["positive"]])
    for a in (B2, B1):
        for cname, ids in (("datumo", ids_dt), ("dc238_positive", ids_dcp), ("dc238_mixed31", ids_dcm)):
            res["transitions"][f"{cname}:{a}_vs_REF"] = e39.transitions([rowm[REF][i] for i in ids], [rowm[a][i] for i in ids])
    res["transitions"]["datumo:B2_vs_B1"] = e39.transitions([rowm[B1][i] for i in ids_dt], [rowm[B2][i] for i in ids_dt])
    res["transitions"]["dc238_positive:B2_vs_B1"] = e39.transitions([rowm[B1][i] for i in ids_dcp], [rowm[B2][i] for i in ids_dcp])
    fz = {r["id"]: r for r in ctx["fz"]["rows"]}
    for cname in ("datumo", "dc238_positive"):
        t = res["transitions"][f"{cname}:B2_vs_REF"]
        res["incidents"][cname] = {k: e45.incidents(t[k], fz) for k in ("new_wrong_ids", "regressed_ids", "recovered_ids", "resolved_wrong_ids")}

    # ── 4) 사람 밴드 553 위치 — 주 지표 IoU≥.50 게이트 통과. REF 는 43차 저장 후보 ──
    pos_stored = json.loads((args.eval43 / "position_candidates.json").read_text(encoding="utf-8"))["rows"][REF]
    ids_all = [i for i in pos_stored if i in rowm[B2]]
    cand = lambda row: dict(rank=1, **row["position"])
    pos = {REF: {i: pos_stored[i] for i in ids_all},
           B2: {i: dict(corpus=rowm[B2][i]["corpus"], cands=[cand(rowm[B2][i])]) for i in ids_all},
           B1: {i: dict(corpus=rowm[B1][i]["corpus"], cands=[cand(rowm[B1][i])]) for i in ids_all}}
    pt = {a: e39.pos_table(pos[a], ids_all) for a in ARMS}
    dt_b = [i for i in ids_all if rowm[B2][i]["corpus"] == "datumo"]
    dc_b = [i for i in ids_all if rowm[B2][i]["corpus"] == "dc238"]
    res["position"] = dict(
        n=len(ids_all), n_datumo=len(dt_b), n_dc238=len(dc_b),
        table={a: dict(all=pt[a], datumo=e39.pos_table(pos[a], dt_b), dc238=e39.pos_table(pos[a], dc_b)) for a in ARMS},
        pairs={"B2_vs_REF": e39.pos_pairs(pos[REF], pos[B2], ids_all), "B1_vs_REF": e39.pos_pairs(pos[REF], pos[B1], ids_all), "B2_vs_B1": e39.pos_pairs(pos[B1], pos[B2], ids_all)},
        note="주 지표 = top1 IoU≥.50 게이트 통과. REF·B1 top1 = 전체 프레임 최고점, B2 top1 = 2단계로 고른 후보(고른 후보가 없으면 미도달). 사람 밴드가 있는 553장.")
    print("position top1:iou50:gated", {a: pt[a]["top1:iou50:gated"] for a in ARMS}, "| top1:iou50", {a: pt[a]["top1:iou50"] for a in ARMS}, flush=True)

    # ── 5) 1단계(화면)가 놓친 수와 2단계(점수·자르기) 실패의 분리 ──
    ts = {i: rowm[B2][i]["two_stage"] for i in ids_all}
    bin_ = {i: rowm[B2][i]["position"].get("band_in_expanded_lcd") for i in ids_all}
    has_bin = [i for i in ids_all if bin_[i] is not None]
    missA = [i for i in ids_all if ts[i]["state"] == "lcd_rejected"]
    missB = [i for i in ids_all if ts[i]["state"] == "lcd_rejected" or (bin_[i] is not None and bin_[i] < 0.8)]
    missC = [i for i in ids_all if ts[i]["state"] == "lcd_rejected" or (bin_[i] is not None and bin_[i] < 1.0)]

    def stage2(ok):
        return dict(n=len(ok), state=dict(Counter(ts[i]["state"] for i in ok)),
                    reach_iou50_gated=sum(rowm[B2][i]["position"]["iou"] >= .5 and rowm[B2][i]["position"]["gate"] for i in ok),
                    pick_iou50=sum(rowm[B2][i]["position"]["iou"] >= .5 for i in ok),
                    pick_iou50_not_gated=sum(rowm[B2][i]["position"]["iou"] >= .5 and not rowm[B2][i]["position"]["gate"] for i in ok),
                    pick_iou_lt_05_pass=sum(ts[i]["state"] == "pass" and rowm[B2][i]["position"]["iou"] < .5 for i in ok),
                    outcomes=dict(Counter(rowm[B2][i]["outcome"] for i in ok)),
                    glucose_gate_reason=dict(Counter(ts[i]["gate_reason"] for i in ok if ts[i]["state"] == "glucose_rejected")))

    reach_ref = lambda ids: sum(e39.reach(pos[REF][i], "iou50", 1, True) for i in ids)
    reach_b2 = lambda ids: sum(e39.reach(pos[B2][i], "iou50", 1, True) for i in ids)
    res["two_stage_553"] = dict(
        lcd_state=dict(Counter(ts[i]["state"] for i in ids_all)),
        lcd_gate_reason=dict(Counter(ts[i]["lcd_gate_reason"] for i in ids_all)),
        n_cands=dict(median=float(np.median([ts[i]["n_cands"] for i in ids_all])), zero=sum(ts[i]["n_cands"] == 0 for i in ids_all)),
        band_in_expanded_lcd=dict(n_with_lcd=len(has_bin), lcd_rejected=len(missA), full=sum(bin_[i] == 1.0 for i in has_bin),
                                  ge_08_lt_1=sum(0.8 <= bin_[i] < 1.0 for i in has_bin), lt_08=sum(bin_[i] < 0.8 for i in has_bin)),
        stage1_miss=dict(A_lcd_rejected=dict(n=len(missA), ref_reached=reach_ref(missA)),
                         B_lcd_rejected_or_band_lt_08=dict(n=len(missB), ref_reached=reach_ref(missB), ids=missB[:40]),
                         C_lcd_rejected_or_band_lt_1=dict(n=len(missC), ref_reached=reach_ref(missC)),
                         rule="본표는 B — LCD 최고 상자가 .25/.02 를 통과하지 못했거나 사람 밴드 면적의 80% 미만만 확장 LCD 안에 든 장면"),
        stage2_given_stage1_ok=dict(B=stage2([i for i in ids_all if i not in set(missB)]), C=stage2([i for i in ids_all if i not in set(missC)])),
        stage2_given_stage1_ok_B_reached=reach_b2([i for i in ids_all if i not in set(missB)]),
        all_lcd_states_real2745=dict(Counter(r["two_stage"]["state"] for r in R[(B2, "datumo")] + R[(B2, "dc238")])),
        all_lcd_gate_reason_real2745=dict(Counter(r["two_stage"]["lcd_gate_reason"] for r in R[(B2, "datumo")] + R[(B2, "dc238")])))
    print("two-stage 553", json.dumps(dict(lcd_state=res["two_stage_553"]["lcd_state"], band_in=res["two_stage_553"]["band_in_expanded_lcd"],
                                           stage1_miss={k: v["n"] for k, v in res["two_stage_553"]["stage1_miss"].items() if k != "rule"},
                                           stage2_B=res["two_stage_553"]["stage2_given_stage1_ok"]["B"]), ensure_ascii=False), flush=True)

    # ── 6) 47차 고정 ID 군(339·132·82) 재비교 — 분모 고정 ──
    gp = args.hm47 / "groups.json"
    if gp.is_file() and not args.limit:
        g47 = json.loads(gp.read_text(encoding="utf-8"))

        def state(arm, i):
            return ("top1 IoU≥.5·게이트 통과" if pos[arm][i]["cands"][0]["iou"] >= .5 and pos[arm][i]["cands"][0]["gate"] else
                    "top1 IoU≥.5·게이트 미통과" if pos[arm][i]["cands"][0]["iou"] >= .5 else "그 밖")
        for gname, short in (("목록 5개 안에 혈당 영역 후보 없음", "339(목록에 없음)"), ("혈당 후보가 목록 2~5번째(점수에 밀림)", "132(목록 2~5번째)"), ("top1 이 혈당 영역", "82(top1 이 혈당 영역)")):
            ids = [i for i in pos[REF] if g47.get(i, {}).get("group") == gname]
            fg = dict(n_47=len([1 for v in g47.values() if v["group"] == gname]), n_compared=len(ids))
            for a in ARMS:
                c1 = [pos[a][i]["cands"][0] for i in ids]
                fg[a] = dict(top1_iou50_gated=sum(c["iou"] >= .5 and c["gate"] for c in c1), top1_iou50=sum(c["iou"] >= .5 for c in c1),
                             outcomes=dict(Counter(rowm[a][i]["outcome"] for i in ids)), states=dict(Counter(state(a, i) for i in ids)))
            fg["state_move_REF_to_B2"] = dict(Counter(f"{state(REF, i)} → {state(B2, i)}" for i in ids))
            fg["outcome_move_REF_to_B2"] = dict(Counter(f"{rowm[REF][i]['outcome']} → {rowm[B2][i]['outcome']}" for i in ids))
            res["fixed_groups_47"][short] = fg

    # ── 7) 판정 ──
    dtN, dtR = res["real"][B2]["datumo"], res["real"][REF]["datumo"]
    dpN, dpR = res["real"][B2]["dc238"]["positives"], res["real"][REF]["dc238"]["positives"]
    mx = lambda a: res["real"][a]["dc238"]["unlabeled"]["confirmed"]
    sy = res["synthetic"]
    if not args.limit:
        c = dict(
            position_top1_iou50_gated_increases=pt[B2]["top1:iou50:gated"] > pt[REF]["top1:iou50:gated"],
            datumo_correct_increases=dtN["correct"] > dtR["correct"],
            datumo_wrong_not_increases=dtN["wrong"] <= dtR["wrong"],
            dc238_positive_correct_not_decreases=dpN["correct"] >= dpR["correct"],
            dc238_positive_wrong_not_increases=dpN["wrong"] <= dpR["wrong"],
            dc238_mixed_confirmed_not_increases=mx(B2) <= mx(REF),
            negatives_gate_pass_not_increases=e39.neg_pass(sy[B2]) <= e39.neg_pass(sy[REF]),
            negatives_confirmed_not_increases=e39.neg_confirmed(sy[B2]) <= e39.neg_confirmed(sy[REF]),
            protected_correct_not_decreases=sy[B2]["val280"]["final_exact"] >= sy[REF]["val280"]["final_exact"],
            protected_wrong_not_increases=sy[B2]["val280"]["final_wrong"] <= sy[REF]["val280"]["final_wrong"])
        res["candidate"] = dict(conditions=c, passed=bool(all(c.values())), failed=[k for k, v in c.items() if not v],
                                decision=("판정 조건 전부 충족" if all(c.values()) else "판정 조건 미충족"),
                                note="우선 판정(Codex 00:43): 실촬 위치 관문 통과·정답 확정 순증, 각 코퍼스 오확정·함정 통과 증가 없음. 고정 기준 = 25차 REF×r5k(43차 저장 행).")

    # ── 8) 새 이득·손실 대표 판(각 ≤6, 해시 순서, 숫자·좌표는 저장 행) ──
    tg = res["transitions"]
    gain_ids = set(tg.get("datumo:B2_vs_REF", {}).get("recovered_ids", [])) | set(tg.get("dc238_positive:B2_vs_REF", {}).get("recovered_ids", [])) | set(res["position"]["pairs"]["B2_vs_REF"]["top1:iou50:gated"]["gained_ids"])
    loss_ids = (set(tg.get("datumo:B2_vs_REF", {}).get("regressed_ids", [])) | set(tg.get("datumo:B2_vs_REF", {}).get("new_wrong_ids", []))
                | set(tg.get("dc238_positive:B2_vs_REF", {}).get("regressed_ids", [])) | set(tg.get("dc238_positive:B2_vs_REF", {}).get("new_wrong_ids", []))
                | set(res["position"]["pairs"]["B2_vs_REF"]["top1:iou50:gated"]["lost_ids"]))
    gain_ids -= loss_ids
    gains = sorted(gain_ids, key=lambda i: hashlib.sha256(f"60g:{i}".encode()).hexdigest())[:GAINS_MAX]
    losses = sorted(loss_ids, key=lambda i: hashlib.sha256(f"60l:{i}".encode()).hexdigest())[:LOSSES_MAX]
    forced = False
    if args.limit and not gains and not losses:
        picks = common(list(stored[(REF, "datumo")]))[:3]
        gains, losses, forced = picks[:2], picks[2:], True
    res["panels"] = (make_panels(out, dict(gain=gains, loss=losses), by_id, rowm, {i: orow[i]["verify"]["band_box"] for i in ids_all}, pos_stored)
                     if (gains or losses) else dict(n=0))
    res["panels"]["forced_smoke_queue"] = forced
    res["panels"]["candidate_pool"] = dict(gain_ids=len(gain_ids), loss_ids=len(loss_ids))

    res["environment"] = dict(python=platform.python_version(), torch=torch.__version__, device=dev)
    res["hash_bindings"] = dict(script_sha256=sha_file(Path(__file__)), lcd_rule_60_sha256=sha_file(HERE / "lcd_rule_60.py"), lcd_train_60_sha256=sha_file(HERE / "lcd_train_60.py"),
                                train60_json_sha256=sha_file(args.train60 / "train60.json"), eval43_json_sha256=sha_file(args.eval43 / "eval43.json"), labels_json_sha256=sha_file(args.labels),
                                stored_rows={f"rows_{c}_REF": sha_file(args.eval43 / f"rows_{c}_REF.jsonl") for c in ("datumo", "dc238")},
                                new_rows={f"rows_{c}_{a}": sha_file(out / f"rows_{c}_{a}.jsonl") for c in ("datumo", "dc238") for a in (B2, B1)})
    res["seconds"] = round(time.perf_counter() - T0, 1)
    name = "eval60_smoke.json" if args.limit else "eval60.json"
    dump(out / name, res)
    print(json.dumps(dict(smoke=res["smoke"], candidate=res["candidate"].get("decision"), failed=res["candidate"].get("failed"),
                          position={a: pt[a]["top1:iou50:gated"] for a in ARMS}, panels=res["panels"].get("n"), seconds=res["seconds"], sha256=sha_file(out / name)),
                     ensure_ascii=False), flush=True)
    print("out", out / name, flush=True)


if __name__ == "__main__":
    main()
