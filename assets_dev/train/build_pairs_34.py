"""34차 — 학습 전 쌍 데이터 검증 (2026-11-25, 무학습·모델 미사용).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 08:36 판정(원문):
"33차 검토 승인(기하 한계). … 좌우 각 0.75를 두 번째 크롭의 주 후보, 0.50을 같은 장면의 비교군으로 고정.
y 각 0.25, 144×96, 동일 좁은 뷰/로더. 4건은 전체 획이 복구되지 않았으므로 무시 라벨과 별도 스트레스 집계로만
유지. 0.75 초과나 내용 보충, 검정 패딩은 추가하지 말 것. 이 수치는 숫자 전체 포함이며 OCR 점수가 아니다.
34차는 학습 전 데이터 검증이다. 29~33차 seed는 회귀 확인에만 둔다. 기존 합성 전용 scene pool/렌더러와
v3 픽셀 경계 계약을 재사용해 신규 장면으로 train ≥512쌍, synthetic validation ≥128쌍을 목표로 한다. 목표
미달이면 탐색 분모와 탈락 원인을 그대로 보고한다. 쌍은 잘린 3자리→겉보기 2자리와 동일한 보이는 값의 정상
2자리(예 168→68/68)를 우선 매칭. 절단은 좌·우 포함, 완전히 사라진 자리와 일부 획만 남은 자리 구분. 정상은
모든 획 보존 조건에서 여백·중심 jitter를 줘 완벽 정렬에 의존하지 않게 한다. 실제 train/val은 원천
장면/seed와 파생 뷰를 한 그룹으로 고정하고 gray/tensor 중복과 교차 split을 검사한다. 매칭 쌍도 같은
split에 둔다. 렌더러 전역 기본값 및 기존 eval 파일 변경 금지."

쌍 한 개 = (잘린 뷰: 3자리 장면에서 좌·우 끝자리를 잘라 없앤 좁은 상자의 A 크롭 + 같은 상자의 넓은 뷰
B75[주 후보]·B50[비교군]) ↔ (정상 뷰: 같은 split 의 2자리 장면에서 같은 보이는 값의 A + B75·B50).
라벨: 잘린 쪽 "incomplete", 정상 쪽 "complete". 넓은 뷰 B75 에 원값 획이 다 들어오지 않는 절단은
"ignore" — 쌍으로 묶지 않고 stress 목록에만 남긴다.

계약 — 슬롯·획 픽셀·범위·넓은 상자는 32~33차 함수를 그대로 부른다: v3.ordered_slots · v3.slot_px_in_range ·
v3.full_px · v3.quad_aabb · crop_pixel_range/crop_loader_path(±2 규약) · p33.expand_xy(x, y=0.25) ·
p33.render_scene(gray SHA 확인). 렌더러는 건드리지 않는다.

절단 두 가지(겉보기 값 = 남는 두 자리):
- full   — v3 픽셀 경계 계약(33차 승인): 좌절단 x0 = sb0[2]+2, 우절단 x1 = sb2[0]−3 → 잘린 자리 완전 소실.
- partial — 29차 절단 상자 그대로: x0 = sb0[2]−2, x1 = sb2[0]+2 → 문자 슬롯과 2px 겹쳐 ±2 패딩과 함께
           획 일부가 남는다("일부 획만 남은 자리"). 30차가 이 겹침을 결함으로 지목한 것은 '완전 소실'
           용도였다 — 여기서는 판정문의 구분을 위해 별도 층으로 세기 위한 것이다. main 쌍과 따로 집계한다.

판정에 없어 내가 정한 값(확인 요청):
- 정상 jitter: 여백 배율 1.00~1.15(중심 기준), 중심 이동 ±8%(너비·높이 비례), 모든 획 보존이 될 때까지
  최대 20회 재추첨(끝내 못 하면 지터 없는 밴드 상자), 같은 정상 장면에서 같은 픽셀 범위는 두 번 쓰지
  않는다. 난수는 쌍 식별자 시드.
- 절단 뷰는 지터를 주지 않는다(판정문이 정상에만 지터를 말했다).
- 정상 장면 고르기: 같은 값의 2자리 장면이 절단보다 훨씬 적어 재사용이 불가피하다 — 지금까지 가장 적게
  쓴 장면, 같으면 시드가 작은 쪽. 절단 뷰 하나에 쌍 하나.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import random
import time

import cv2
import numpy as np

import compare_scale_2k as cs
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
import pilot_two_view_v3_32 as v3
import pilot_two_view_xexp_33 as p33
from candidate_paths_smoke import CROP_H, crop_loader_path, crop_pixel_range, set_deterministic

HERE = Path(__file__).resolve().parent
OPT_MAIN, OPT_CMP, FY = 0.75, 0.50, 0.25             # 08:36 판정: 0.75 주 후보·0.50 비교군·y 각 변 0.25
TARGET = dict(train=512, val=128)
JITTER_MARGIN, JITTER_SHIFT, JITTER_TRIES = 0.15, 0.08, 20
KINDS, SIDES = ("full", "partial"), ("left", "right")
QUEUE_PER_SPLIT, ZOOM = 12, 4
TRAITS = ("c_deg", "lowc", "tilt_deg", "quad_clipped", "inverted", "profile")
X33_JSON_SHA = "f763d7ad8cde24725bb891e0ff51f93224da49eca94128f01097ecb1be53da8e"
X33_SCRIPT_SHA = "59ced865ee9daaeac91e6b4c1f77a64ded758935a93a8836cc6ad96b05bbfdd7"
V3_SCRIPT_SHA = "e942b39661ee810b31c295e8e4297eb718e400ed48f1d8df096b8358e891086a"
P29_JSON_SHA = "b0eae3d63004d6e742bf16bbd95fced25e229226ee8eb33fdce663ba49175257"


def sha_file(path):
    return d3.sha_file(path)


def clip_box(box, shape):
    return [max(0, box[0]), max(0, box[1]), min(shape[1], box[2]), min(shape[0], box[3])]


def quad_tilt(q):
    """밴드 쿼드 윗변의 기울기(도, 0~90). 고각도 층을 세기 위한 값 — 기준선 대비 각도 아니다."""
    q = np.asarray(q, np.float64)
    a = abs(np.degrees(np.arctan2(q[1][1] - q[0][1], q[1][0] - q[0][0])))
    return round(a if a <= 90 else 180 - a, 2)


def quad_clipped(q, shape):
    """내보낸 quad 가 프레임으로 클립됐는가 — 클립된 좌표는 정확히 0 또는 W−1/H−1 이다(synth_panel 의 np.clip)."""
    q = np.asarray(q)
    return bool((q[:, 0] <= 0).any() or (q[:, 1] <= 0).any() or (q[:, 0] >= shape[1] - 1).any() or (q[:, 1] >= shape[0] - 1).any())


def scene_traits(r, o, gray):
    """장면 층 — 대비(합성기 c_deg, 저대비 <0.40 은 33차 와 같은 정의)·기울기·프레임 클립."""
    return dict(c_deg=float(r["c_deg"]), lowc=bool(r["c_deg"] < p33.LOWC), tilt_deg=quad_tilt(o["quad"]),
                quad_clipped=quad_clipped(o["quad"], gray.shape), inverted=bool(r["inverted"]), profile=r["profile"])


def cut_narrow(kind, side, slots, band, shape):
    """절단 좁은 상자. full = v3 계약(완전 소실), partial = 29차 절단 상자(2px 겹침, 획 일부 잔존)."""
    if side == "left":
        x0 = slots[0]["bbox"][2] + (2.0 if kind == "full" else -2)
        return clip_box([x0, band[1], band[2], band[3]], shape)
    x1 = slots[-1]["bbox"][0] + (-3.0 if kind == "full" else 2)
    return clip_box([band[0], band[1], x1, band[3]], shape)


def view(o, slots, gray, narrow, tiles=False):
    """좁은 뷰 A 와 넓은 뷰(B75 주 후보·B50 비교군)의 상자·픽셀 범위·슬롯 획 픽셀·텐서 SHA."""
    nr = crop_pixel_range(gray.shape, narrow)
    if nr is None:
        return None
    sp, shape = o["stroke_plane"], gray.shape
    nc = crop_loader_path(gray, narrow)
    r = dict(narrow=list(narrow), rng=list(nr), a_sha=p33.tensor_sha(nc), ns=v3.slot_px_in_range(sp, slots, nr))
    if tiles:
        r["tile_a"] = v3.panel_img(v3.denorm(nc), CROP_H)
    for name, f in (("b75", OPT_MAIN), ("b50", OPT_CMP)):
        nominal, wide = p33.expand_xy(narrow, f, FY, shape)
        wr = crop_pixel_range(shape, wide)
        wc = crop_loader_path(gray, wide)
        r[name] = dict(box=wide, rng=list(wr), sha=p33.tensor_sha(wc), ws=v3.slot_px_in_range(sp, slots, wr),
                       clip_px=round(sum(p33.clip_info(nominal, wide, narrow, shape)["clipped_px"].values()), 1))   # 화면 밖에서 잘린 확대(px)
        if tiles:
            r[name]["tile"] = v3.panel_img(v3.denorm(wc), CROP_H)
    return r


def complete(ws, fp):
    return all(ws.get(i, 0) == fp.get(i, 0) > 0 for i in range(len(fp)))


def cut_view(o, slots, gray, kind, side, band, fp):
    """절단 뷰 한 개(원료). strong75 = 넓은 B75 에 원값 전체 획이 다 들어옴(33차 정의 그대로)."""
    target = 0 if side == "left" else len(slots) - 1
    r = view(o, slots, gray, cut_narrow(kind, side, slots, band, gray.shape))
    if r is None:
        return None
    t = r["ns"][target]
    r.update(kind=kind, side=side, target=target,
             target_state="gone" if t == 0 else ("partial" if t < fp[target] else "kept"),
             others_complete_in_narrow=all(r["ns"][i] == fp[i] > 0 for i in range(len(slots)) if i != target),
             # 절단 경로(끝자리 bbox 가장자리)와 옆 슬롯 bbox 의 가로 겹침(음수 = 겹침)과 잘려나간 옆 숫자 획 px.
             # 기울임·롤이 큰 장면은 인접 bbox 가 겹쳐 경계가 가운데 숫자의 획도 자른다(34차 진단: train 표본 52/140).
             adj_overlap_px=(slots[1]["bbox"][0] - slots[0]["bbox"][2]) if side == "left" else (slots[-1]["bbox"][0] - slots[-2]["bbox"][2]),
             sliced_px=sum(fp[i] - r["ns"][i] for i in range(len(slots)) if i != target),
             strong75=complete(r["b75"]["ws"], fp), complete50=complete(r["b50"]["ws"], fp), full=[fp[i] for i in range(len(slots))])
    return r


def normal_view(o, slots, gray, rng, band, fp, used_rng):
    """정상 2자리 뷰 — 모든 획 보존 조건에서 여백·중심 jitter. 매 시도 난수 소비는 늘 같다(재현).
    20회 안에 못 찾으면 지터 없는 밴드 상자(jitter=None)로 떨어진다. 둘 다 아니면 None."""
    w, h = band[2] - band[0], band[3] - band[1]
    for tries in range(1, JITTER_TRIES + 1):
        m = 1.0 + JITTER_MARGIN * rng.random()
        dx, dy = (2 * rng.random() - 1) * JITTER_SHIFT * w, (2 * rng.random() - 1) * JITTER_SHIFT * h
        cx, cy = (band[0] + band[2]) / 2 + dx, (band[1] + band[3]) / 2 + dy
        r = view(o, slots, gray, clip_box([cx - w * m / 2, cy - h * m / 2, cx + w * m / 2, cy + h * m / 2], gray.shape))
        if r is None or not complete(r["ns"], fp):
            continue                                               # 획이 잘리면 다시
        ranges = (tuple(r["rng"]), tuple(r["b75"]["rng"]), tuple(r["b50"]["rng"]))
        if any(k in used_rng for k in ranges):
            continue                                               # 같은 장면에서 좁은·넓은 픽셀 범위가 겹치면 다시(텐서 중복)
        used_rng.update(ranges)
        r.update(jitter=dict(margin=round(m, 4), dx=round(dx, 2), dy=round(dy, 2)), tries=tries)
        return r
    r = view(o, slots, gray, band)
    if r is not None and complete(r["ns"], fp) and not any(k in used_rng for k in (tuple(r["rng"]), tuple(r["b75"]["rng"]), tuple(r["b50"]["rng"]))):
        used_rng.update((tuple(r["rng"]), tuple(r["b75"]["rng"]), tuple(r["b50"]["rng"])))
        r.update(jitter=None, tries=JITTER_TRIES)
        return r
    return None


def pub_view(r):
    """JSON 기록 — 상자는 반올림하지 않는다(다시 읽어 같은 픽셀 범위가 나와야 한다)."""
    n = len(r["ns"])
    return dict(box=list(r["narrow"]), rng=list(r["rng"]), a_sha=r["a_sha"], ns=[r["ns"][i] for i in range(n)],
                b75=dict(box=list(r["b75"]["box"]), rng=list(r["b75"]["rng"]), sha=r["b75"]["sha"], ws=[r["b75"]["ws"].get(i, 0) for i in range(n)], clip_px=r["b75"]["clip_px"]),
                b50=dict(box=list(r["b50"]["box"]), rng=list(r["b50"]["rng"]), sha=r["b50"]["sha"], ws=[r["b50"]["ws"].get(i, 0) for i in range(n)], clip_px=r["b50"]["clip_px"]))


def cut_scene(r):
    """3자리 장면 하나 — 절단 4개(2종×좌·우)."""
    o, slots, gray = p33.render_scene(r["seed"], r["gray_sha256"])
    base = dict(seed=r["seed"], split=r["split"], value=r["value"], near_group=r["near_group"], gray_sha256=r["gray_sha256"],
                **scene_traits(r, o, gray))
    if slots is None:
        return dict(base, ok=False, reason="diagnostic_unavailable")
    chars = [s["ch"] for s in slots]
    if len(slots) != 3 or "".join(chars) != str(r["value"]):
        return dict(base, ok=False, reason="value_slot_mismatch")
    sp, band = o["stroke_plane"], v3.quad_aabb(o["quad"])
    fp = v3.full_px(sp, slots)
    cuts = []
    for kind in KINDS:
        for side in SIDES:
            c = cut_view(o, slots, gray, kind, side, band, fp)
            if c is None:
                cuts.append(dict(kind=kind, side=side, ok=False, reason="empty_range"))
                continue
            # 계약의 불변식: full 은 잘린 자리 0px(완전 소실), partial 은 획이 남는다(0 < 남은 < 전체 or 극소글자 kept), B50 ⊂ B75
            kept, tot = c["ns"][c["target"]], c["full"][c["target"]]
            if kind == "full":
                assert c["target_state"] == "gone"
            else:
                assert 0 < kept <= tot
            assert not c["complete50"] or c["strong75"]
            cuts.append(dict(c, ok=True, apparent=r["value"][1:] if side == "left" else r["value"][:2]))
    return dict(base, ok=True, cuts=cuts)


def self_test():
    """작은 단위 증명 — 장면 없이 계약 함수만. 슬롯 0 = 100~159열, 슬롯 2 = 260~319열."""
    shape = (467, 896)
    slots = [dict(bbox=[100.0, 200.0, 160.0, 300.0]), dict(bbox=[180.0, 200.0, 240.0, 300.0]), dict(bbox=[260.0, 200.0, 320.0, 300.0])]
    band = [80.0, 190.0, 340.0, 310.0]
    out = {}
    for kind, x0 in (("full", 162.0), ("partial", 158.0)):
        b = cut_narrow(kind, "left", slots, band, shape)
        assert b[0] == x0 and crop_pixel_range(shape, b)[0] == x0 - 2      # 남는 열 = x0-2 부터
        out[f"{kind}_left_px0"] = x0 - 2
    for kind, x1 in (("full", 257.0), ("partial", 262.0)):
        b = cut_narrow(kind, "right", slots, band, shape)
        assert b[2] == x1 and crop_pixel_range(shape, b)[2] == int(x1 + 2.0) + 1
        out[f"{kind}_right_px1"] = int(x1 + 2.0) + 1
    assert out == dict(full_left_px0=160.0, partial_left_px0=156.0, full_right_px1=260, partial_right_px1=265)
    assert cut_narrow("full", "left", [dict(bbox=[0.0, 0.0, 5.0, 5.0])] + slots[1:], [-5.0, -5.0, 500.0, 400.0], shape)[:2] == [7.0, 0]
    return out


def regression(j33, by_seed, reg_seeds):
    """29~33차 seed 는 여기에만 쓴다 — 33차 기록 80행을 이 파일 함수로 다시 만들어 상자·SHA·등급이 같은지."""
    assert {r["seed"] for r in j33["rows"]} == reg_seeds and len(reg_seeds) == 48
    strong = Counter()
    rows = 0
    for rec in j33["rows"]:
        o, slots, gray = p33.render_scene(rec["seed"], by_seed[rec["seed"]]["gray_sha256"])
        sp = o["stroke_plane"]
        fp = v3.full_px(sp, slots)
        if rec["kind"] == "cut":
            assert cut_narrow("full", rec["side"], slots, v3.quad_aabb(o["quad"]), gray.shape) == rec["narrow"]
        r = view(o, slots, gray, rec["narrow"])
        assert r["a_sha"] == rec["narrow_sha"]
        for name, k, f in (("b75", "0.75", OPT_MAIN), ("b50", "0.50", OPT_CMP), ("b25", "0.25", 0.25)):
            wide = r[name]["box"] if name in r else p33.expand_xy(rec["narrow"], f, FY, gray.shape)[1]
            sha = r[name]["sha"] if name in r else p33.tensor_sha(crop_loader_path(gray, wide))
            ws = r[name]["ws"] if name in r else v3.slot_px_in_range(sp, slots, crop_pixel_range(gray.shape, wide))
            assert sha == rec["opt"][k]["sha"], (rec["seed"], rec["side"], k)
            if rec["kind"] == "cut":
                strong[(k, complete(ws, fp) == rec["opt"][k]["strong"])] += 1
                strong[(k, "count")] += int(complete(ws, fp))
        rows += 1
    got = {k: [strong[(k, "count")], strong[(k, True)], strong[(k, False)]] for k in ("0.25", "0.50", "0.75")}
    assert rows == 80 and all(v[1] == 64 and v[2] == 0 for v in got.values()) and [got[k][0] for k in ("0.25", "0.50", "0.75")] == [13, 42, 60], got
    return dict(rows=rows, seeds=len(reg_seeds), strong_recount={k: got[k][0] for k in got}, grade_mismatch=0,
                sha_equal="A·B75·B50·B25 80행 전부")


def dist(vals):
    vals = [float(v) for v in vals]
    if not vals:
        return dict(n=0)
    q = np.percentile(vals, [5, 25, 50, 75, 95])
    return dict(n=len(vals), min=round(min(vals), 2), p25=round(float(q[1]), 2), median=round(float(q[2]), 2), p75=round(float(q[3]), 2), max=round(max(vals), 2))


def leak_checks(pairs, stress):
    """원천 seed 단위 분할·gray/tensor 중복·교차 split. 교차는 0 이어야 한다(단언)."""
    seeds = defaultdict(set)          # seed → splits
    groups = defaultdict(set)         # near_group → splits
    grays = defaultdict(set)          # gray sha → splits
    gray_seed = defaultdict(set)      # gray sha → seeds (같은 split 내 중복 보고용)
    tensors = defaultdict(set)        # tensor sha → splits
    owners = defaultdict(list)        # tensor sha → [(쌍, 편, 뷰)]
    same_view = Counter()             # 같은 뷰 안에서 B75 텐서 == B50 텐서(양쪽이 화면에 닿아 확장이 같게 잘림)
    for p in pairs:
        for side in ("cut", "normal"):
            rec = p[side]
            seeds[rec["seed"]].add(p["split"])
            groups[rec["near_group"]].add(p["split"])
            grays[rec["gray_sha256"]].add(p["split"])
            gray_seed[rec["gray_sha256"]].add(rec["seed"])
            same_view[side] += int(rec["b75"]["sha"] == rec["b50"]["sha"])
            for name, sha in (("A", rec["a_sha"]), ("B75", rec["b75"]["sha"]), ("B50", rec["b50"]["sha"])):
                tensors[sha].add(p["split"])
                owners[sha].append((p["pair_id"], side, name))
    for s in stress:
        seeds[s["seed"]].add(s["split"])
    cross_seeds = sum(1 for v in seeds.values() if len(v) > 1)
    cross_groups = sum(1 for v in groups.values() if len(v) > 1)
    cross_gray = sum(1 for v in grays.values() if len(v) > 1)
    cross_tensor = sum(1 for v in tensors.values() if len(v) > 1)
    dup_views = sum(1 for v in owners.values() if len({(o[0], o[1]) for o in v}) > 1)   # 서로 다른 뷰끼리 같은 텐서
    assert (cross_seeds, cross_groups, cross_gray, cross_tensor) == (0, 0, 0, 0), (cross_seeds, cross_groups, cross_gray, cross_tensor)
    # 뷰 간 중복의 정체 — 같은 장면의 같은 편(넓은 뷰가 화면에서 같게 잘림)인지, 다른 장면인지. 교차 split 은 위에서 0 확인.
    by_pid = {p["pair_id"]: p for p in pairs}
    dup_detail = []
    for sha, v in owners.items():
        if len({(o[0], o[1]) for o in v}) > 1:
            who = sorted({(by_pid[pid][side]["seed"], by_pid[pid][side]["value"], side, name, by_pid[pid]["split"]) for pid, side, name in v})
            dup_detail.append(dict(sha=sha[:16], who=[list(w) for w in who], same_scene=len({w[0] for w in who}) == 1,
                                   names=sorted({w[3] for w in who})))
    dup_same_scene = sum(1 for d in dup_detail if d["same_scene"])
    dup_other = len(dup_detail) - dup_same_scene
    vals = defaultdict(set)
    for p in pairs:
        vals[p["visible"]].add(p["split"])
    return dict(seeds_used=len(seeds), cross_split_seeds=cross_seeds, near_groups_used=len(groups), near_groups_cross_split=cross_groups,
                gray_shas=len(grays), gray_cross_split=cross_gray, gray_same_split_dup=sum(1 for v in gray_seed.values() if len(v) > 1),
                tensor_shas=len(tensors), tensor_cross_split=cross_tensor, tensor_dup_across_views=dup_views,
                tensor_dup_same_scene_views=dup_same_scene, tensor_dup_other_scene_views=dup_other, tensor_dup_detail=dup_detail,
                same_view_b75_eq_b50=dict(same_view),
                visible_values=len(vals), visible_values_in_both_splits=sum(1 for v in vals.values() if len(v) > 1))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--x33", type=Path, default=HERE / "_diag" / "two_view_xexp_33_20261125")
    ap.add_argument("--pilot29", type=Path, default=HERE / "_diag" / "incomplete_crop_pilot_20261125")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true", help="cuts.jsonl 에 이미 있는 장면은 건너뛴다")
    ap.add_argument("--smoke", action="store_true", help="분할별 3자리 8·2자리 4 장면만 — 본체와 같은 분기")
    ap.add_argument("--heartbeat", type=Path, default=None, help="3자리 장면 60개마다 여기에 한 줄 붙인다")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    hb = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))["hash_bindings"]
    gate = dict(pool_files_ok=(sha_file(args.pool / "pool.json") == hb["pool_json_sha256"]
                               and sha_file(args.pool / "pool_inputs.npz") == hb["pool_inputs_sha256"]
                               and sha_file(args.pool / "pool_grays.npz") == hb["pool_grays_sha256"]),
                x33_json_sha_ok=sha_file(args.x33 / "two_view_xexp_33.json") == X33_JSON_SHA,
                x33_script_sha_ok=sha_file(HERE / "pilot_two_view_xexp_33.py") == X33_SCRIPT_SHA,
                v3_script_sha_ok=sha_file(HERE / "pilot_two_view_v3_32.py") == V3_SCRIPT_SHA,
                pilot29_sha_ok=sha_file(args.pilot29 / "incomplete_crop_pilot.json") == P29_JSON_SHA)
    gate["passed"] = all(gate.values())
    (out / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate {gate}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과")
    print("self_test", json.dumps(self_test()), flush=True)

    pool = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    by_seed = {r["seed"]: r for r in pool}
    p29 = json.loads((args.pilot29 / "incomplete_crop_pilot.json").read_text(encoding="utf-8"))
    j33 = json.loads((args.x33 / "two_view_xexp_33.json").read_text(encoding="utf-8"))
    reg_seeds = {s["seed"] for s in p29["scenes"]} | {r["seed"] for r in j33["rows"]}
    reg = regression(j33, by_seed, reg_seeds)                     # 회귀 확인 — 29~33차 seed 는 여기에만
    print("regression", json.dumps(reg, ensure_ascii=False), flush=True)
    all_three = [r for r in pool if r["digit_n"] == 3 and r["seed"] not in reg_seeds]
    all_two = [r for r in pool if r["digit_n"] == 2 and r["seed"] not in reg_seeds]
    three, two = all_three, all_two
    if args.smoke:       # 보이는 값이 그 split 의 2자리 장면과 맞는 장면만 — 쌍·큐 분기까지 돈다
        three, two = [], []
        for sp in ("train", "val"):
            vals = {r["value"] for r in all_two if r["split"] == sp}
            pick = [r for r in all_three if r["split"] == sp and (r["value"][1:] in vals or r["value"][:2] in vals)][:8]
            need = {v for r in pick for v in (r["value"][1:], r["value"][:2]) if v in vals}
            three += pick
            two += [r for r in all_two if r["split"] == sp and r["value"] in need][:6]

    # ── 1단계: 절단 뷰 (증분 — 장면 하나에 한 줄, --resume 으로 이어감) ─────
    cuts_path = out / "cuts.jsonl"
    done = set()
    if args.resume and cuts_path.exists():
        done = {json.loads(l)["seed"] for l in cuts_path.read_text(encoding="utf-8").splitlines()}
    with cuts_path.open("a", encoding="utf-8") as f:
        for i, r in enumerate(three, 1):
            if r["seed"] in done:
                continue
            f.write(json.dumps(vpc.jsonable(cut_scene(r)), ensure_ascii=False) + "\n")
            f.flush()
            if args.heartbeat and i % 60 == 0:
                with args.heartbeat.open("a", encoding="utf-8") as h:
                    h.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} 34ch: cut scenes {i}/{len(three)}\n")
    want = {r["seed"] for r in three}
    scenes = []
    for line in cuts_path.read_text(encoding="utf-8").splitlines():
        s = json.loads(line)
        if s["seed"] not in want:
            continue
        if s["ok"]:                                   # JSON 키는 문자열 — 획 픽셀 딕셔너리는 정수 슬롯 인덱스로 되돌린다
            for c in s["cuts"]:
                if c["ok"]:
                    c["ns"] = {int(k): v for k, v in c["ns"].items()}
                    for name in ("b75", "b50"):
                        c[name]["ws"] = {int(k): v for k, v in c[name]["ws"].items()}
        scenes.append(s)
    assert len(scenes) == len(three) and len({s["seed"] for s in scenes}) == len(three)
    print(f"cut scenes {len(scenes)} {time.perf_counter() - t0:.0f}s", flush=True)

    # ── 2단계: 자격 — 무시(stress)·옆 숫자 잘림·쌍 후보. 교차표는 0건 칸도 남긴다 ────────────
    drop, stress, elig, sliced = Counter(), [], [], []
    xtab = Counter()
    for sc in scenes:
        if not sc["ok"]:
            drop[(sc["split"], sc["reason"])] += 1
            continue
        for c in sc["cuts"]:
            if not c["ok"]:
                drop[(sc["split"], "empty_range")] += 1
                continue
            xtab[(sc["split"], c["kind"], c["target_state"], c["others_complete_in_narrow"], c["strong75"])] += 1
            if not c["strong75"]:                                   # 무시 라벨 — 쌍으로 묶지 않는다
                stress.append(dict(seed=sc["seed"], split=sc["split"], value=sc["value"], kind=c["kind"], side=c["side"],
                                   target_state=c["target_state"], b75_ws=[c["b75"]["ws"].get(i, 0) for i in range(3)],
                                   missing=[i for i in range(3) if c["b75"]["ws"].get(i, 0) != c["full"][i]]))
                continue
            if not c["others_complete_in_narrow"]:                   # 옆 숫자가 좁은 뷰에서 잘림 — 보이는 값이 2자리가 아니다
                # 3자리에서 잘린 자리(0 또는 2)의 옆은 항상 슬롯 1, 반대쪽 끝은 2 또는 0. 어느 쪽이 잘렸는지 슬롯별로 남긴다.
                sliced.append(dict(seed=sc["seed"], split=sc["split"], value=sc["value"], kind=c["kind"], side=c["side"],
                                   frozen=bool(by_seed[sc["seed"]]["frozen"]),
                                   adjacent_lost_px=c["full"][1] - c["ns"][1],
                                   outer_lost_px=c["full"][2 if c["side"] == "left" else 0] - c["ns"][2 if c["side"] == "left" else 0],
                                   sliced_px=c["sliced_px"], adj_overlap_px=round(c["adj_overlap_px"], 1)))
                drop[(sc["split"], f"adjacent_digit_sliced_in_narrow:{c['kind']}")] += 1
                continue
            elig.append((sc, c))
    cells = {f"{sp}:{k}:{ts}:{oc}:{s75}": xtab.get((sp, k, ts, oc, s75), 0)
             for sp in ("train", "val") for k in KINDS for ts in ("gone", "partial", "kept") for oc in (True, False) for s75 in (True, False)}
    stress_n = Counter((s["split"], s["kind"], s["side"]) for s in stress)
    sliced_n = Counter((s["split"], s["kind"], s["side"]) for s in sliced)
    sliced_who = dict(                                                  # 어떤 숫자가 잘렸나 — 절단 경로 바로 옆(가운데) vs 반대쪽 끝
        adjacent_only=sum(1 for s in sliced if s["adjacent_lost_px"] > 0 and s["outer_lost_px"] == 0),
        outer_only=sum(1 for s in sliced if s["adjacent_lost_px"] == 0 and s["outer_lost_px"] > 0),
        both=sum(1 for s in sliced if s["adjacent_lost_px"] > 0 and s["outer_lost_px"] > 0),
        scenes=len({s["seed"] for s in sliced}), scenes_frozen=len({s["seed"] for s in sliced if s["frozen"]}),
        scenes_not_frozen=len({s["seed"] for s in sliced if not s["frozen"]}),
        three_digit_scenes_frozen=len({r["seed"] for r in three if r["frozen"]}),
        adjacent_lost_px=dist([s["adjacent_lost_px"] for s in sliced]),
        outer_lost_px=dist([s["outer_lost_px"] for s in sliced]),
        adjacent_lost_nonzero=sum(1 for s in sliced if s["adjacent_lost_px"] > 0),
        outer_lost_nonzero=sum(1 for s in sliced if s["outer_lost_px"] > 0))
    print(f"eligible {len(elig)} stress {len(stress)} sliced {len(sliced)}", flush=True)

    # ── 3단계: 정상 장면 배정 — 같은 split 의 같은 보이는 값, 가장 적게 쓴 장면 ──
    normals = defaultdict(list)
    for r in two:
        normals[(r["split"], r["value"])].append(r)
    order = sorted(elig, key=lambda t: (t[0]["split"], t[1]["kind"], t[1]["side"], t[0]["seed"]))
    use, assign, demand, demand_kind = Counter(), [], Counter(), Counter()
    for sc, c in order:
        cands = normals.get((sc["split"], c["apparent"]))
        if not cands:
            demand[(sc["split"], c["apparent"])] += 1
            demand_kind[(sc["split"], c["kind"], c["apparent"])] += 1
            drop[(sc["split"], "no_normal_same_value_in_split")] += 1
            continue
        row = min(cands, key=lambda q: (use[q["seed"]], q["seed"]))
        use[row["seed"]] += 1
        assign.append((sc, c, row))

    # ── 4단계: 정상 뷰 만들기(장면마다 한 번 렌더) + 쌍 조립 ──────────────
    by_norm = defaultdict(list)
    for sc, c, row in assign:
        by_norm[row["seed"]].append((sc, c))
    pairs, fallback = [], 0
    for seed in sorted(by_norm):
        r = by_seed[seed]
        o, slots, gray = p33.render_scene(seed, r["gray_sha256"])
        if slots is None or "".join(s["ch"] for s in slots) != str(r["value"]):
            for sc, c in by_norm[seed]:
                drop[(sc["split"], "normal_value_slot_mismatch")] += 1
            continue
        fp, band, used_rng = v3.full_px(o["stroke_plane"], slots), v3.quad_aabb(o["quad"]), set()
        for sc, c in by_norm[seed]:
            nv = normal_view(o, slots, gray, random.Random(f"{sc['seed']}:{c['side']}:{c['kind']}:{seed}"), band, fp, used_rng)
            if nv is None:
                drop[(sc["split"], "normal_strokes_not_preserved")] += 1
                continue
            fallback += int(nv["jitter"] is None)
            assert complete(nv["ns"], fp) and complete(nv["b75"]["ws"], fp) and complete(nv["b50"]["ws"], fp)   # 정상은 세 뷰 모두 모든 획
            pairs.append(dict(
                pair_id=f"{sc['split']}:{sc['seed']}:{c['side']}:{c['kind']}:{seed}", split=sc["split"], visible=c["apparent"],
                stratum="main" if c["kind"] == "full" else "partial",
                cut=dict(seed=sc["seed"], value=sc["value"], kind=c["kind"], side=c["side"], target_state=c["target_state"],
                         target_kept_px=c["ns"][c["target"]], target_full_px=c["full"][c["target"]], strong75=c["strong75"],
                         complete50=c["complete50"], label="incomplete", near_group=sc["near_group"], gray_sha256=sc["gray_sha256"],
                         **{k: sc[k] for k in TRAITS}, **pub_view(c)),
                normal=dict(seed=seed, value=r["value"], label="complete", near_group=r["near_group"], gray_sha256=r["gray_sha256"],
                            jitter=nv["jitter"], tries=nv["tries"], **scene_traits(r, o, gray), **pub_view(nv))))
    pair_n = dict(
        by_split={sp: dict(main=sum(1 for p in pairs if p["split"] == sp and p["stratum"] == "main"),
                           partial=sum(1 for p in pairs if p["split"] == sp and p["stratum"] == "partial"),
                           total=sum(1 for p in pairs if p["split"] == sp)) for sp in ("train", "val")},
        by_side={sp: dict(Counter(p["cut"]["side"] for p in pairs if p["split"] == sp)) for sp in ("train", "val")},
        by_stratum_side={sp: dict(Counter(f"{p['stratum']}:{p['cut']['side']}" for p in pairs if p["split"] == sp)) for sp in ("train", "val")})
    pair_n["target_met"] = dict(train_main=pair_n["by_split"]["train"]["main"] >= TARGET["train"],
                                val_main=pair_n["by_split"]["val"]["main"] >= TARGET["val"],
                                train_total=pair_n["by_split"]["train"]["total"] >= TARGET["train"],
                                val_total=pair_n["by_split"]["val"]["total"] >= TARGET["val"])
    # 미달분 참고(실행하지 않는다): 값마다 2자리 장면 1개를 더하면 그 값의 쌍 후보가 전부 풀린다 — 정상 장면은 재사용되므로.
    shortfall = {}
    for sp in ("train", "val"):
        for k in KINDS:
            need = TARGET[sp] - pair_n["by_split"][sp]["main" if k == "full" else "partial"]
            vals = sorted(((kk[2], v) for kk, v in demand_kind.items() if kk[0] == sp and kk[1] == k), key=lambda t: (-t[1], t[0]))
            take, cum = [], 0
            for val, n in vals if need > 0 else []:
                take.append([val, n])
                cum += n
                if cum >= need:
                    break
            shortfall[f"{sp}:{k}"] = dict(short_by=max(need, 0), values_without_normal=len(vals), values_to_add=len(take),
                                         pairs_unlocked_by_those=cum, top_values=take[:12])
    per_value = {sp: dist(Counter(p["visible"] for p in pairs if p["split"] == sp).values()) for sp in ("train", "val")}
    per_normal = dist(Counter(p["normal"]["seed"] for p in pairs).values())
    cut_use = Counter(p["cut"]["seed"] for p in pairs)                    # 절단 장면 하나가 몇 쌍에 쓰였나
    kept_frac = [100.0 * p["cut"]["target_kept_px"] / p["cut"]["target_full_px"] for p in pairs if p["stratum"] == "partial"]   # partial 절단의 남은 획(%)
    tries = dist([p["normal"]["tries"] for p in pairs])
    jm = dist([p["normal"]["jitter"]["margin"] for p in pairs if p["normal"]["jitter"]])
    sps = ("train", "val")

    def cov(f):
        return {sp: sum(1 for p in pairs if p["split"] == sp and f(p)) for sp in sps}

    strata = dict(                                                  # 층별 덮임 — 0건 칸도 그대로
        lowc=dict(cut=cov(lambda p: p["cut"]["lowc"]), normal=cov(lambda p: p["normal"]["lowc"]),
                  either=cov(lambda p: p["cut"]["lowc"] or p["normal"]["lowc"])),
        tilt_deg=dict(cut=dist([p["cut"]["tilt_deg"] for p in pairs]), normal=dist([p["normal"]["tilt_deg"] for p in pairs])),
        tilt_ge15=dict(cut=cov(lambda p: p["cut"]["tilt_deg"] >= 15), normal=cov(lambda p: p["normal"]["tilt_deg"] >= 15)),
        tilt_ge30=dict(cut=cov(lambda p: p["cut"]["tilt_deg"] >= 30), normal=cov(lambda p: p["normal"]["tilt_deg"] >= 30)),
        frame_clip=dict(quad_either=cov(lambda p: p["cut"]["quad_clipped"] or p["normal"]["quad_clipped"]),
                        cut_b75=cov(lambda p: p["cut"]["b75"]["clip_px"] > 0), cut_b50=cov(lambda p: p["cut"]["b50"]["clip_px"] > 0),
                        normal_b75=cov(lambda p: p["normal"]["b75"]["clip_px"] > 0), normal_b50=cov(lambda p: p["normal"]["b50"]["clip_px"] > 0)),
        inverted=dict(cut=cov(lambda p: p["cut"]["inverted"]), normal=cov(lambda p: p["normal"]["inverted"])),
        profiles=dict(cut=dict(Counter(p["cut"]["profile"] for p in pairs)), normal=dict(Counter(p["normal"]["profile"] for p in pairs))),
        cut_b75_eq_b50=cov(lambda p: p["cut"]["b75"]["sha"] == p["cut"]["b50"]["sha"]),
        normal_b75_eq_b50=cov(lambda p: p["normal"]["b75"]["sha"] == p["normal"]["b50"]["sha"]))
    checks = leak_checks(pairs, stress)
    print(f"pairs {len(pairs)} {json.dumps(pair_n['by_split'])} stress {len(stress)}", flush=True)

    # ── 5단계: 대표 큐 — split 마다 12쌍, [잘린 A | 잘린 B75 | 정상 A | 정상 B75] ──
    qdir, zdir = out / "queue", out / "queue" / f"zoom{ZOOM}x"
    qdir.mkdir()
    zdir.mkdir()
    items = []
    for sp in ("train", "val"):
        cand = sorted([p for p in pairs if p["split"] == sp], key=lambda p: hashlib.sha256(p["pair_id"].encode()).hexdigest())
        items += cand[:QUEUE_PER_SPLIT]
    sep = np.full((CROP_H, 4, 3), 90, np.uint8)
    pub, sealed = [], []
    for n, p in enumerate(items, 1):
        anon = f"t{n:03d}"
        tiles = []
        for side in ("cut", "normal"):
            rec = p[side]
            o, slots, gray = p33.render_scene(rec["seed"], by_seed[rec["seed"]]["gray_sha256"])
            r = view(o, slots, gray, rec["box"], tiles=True)
            assert r["a_sha"] == rec["a_sha"] and r["b75"]["sha"] == rec["b75"]["sha"] and r["b50"]["sha"] == rec["b50"]["sha"]
            tiles += [r["tile_a"], r["b75"]["tile"]]
        img = tiles[0]
        for t in tiles[1:]:
            img = np.hstack([img, sep, t])
        for png, im in ((qdir / f"{anon}.png", img),
                        (zdir / f"{anon}.png", cv2.resize(img, (img.shape[1] * ZOOM, img.shape[0] * ZOOM), interpolation=cv2.INTER_NEAREST))):
            if not cv2.imwrite(str(png), im):
                raise RuntimeError(f"imwrite failed: {png}")
        pub.append(dict(anon_id=anon, png=png.name, zoom_png=f"zoom{ZOOM}x/{png.name}", sha256=sha_file(qdir / png.name),
                        zoom_sha256=sha_file(zdir / png.name)))
        sealed.append(dict(anon=anon, split=p["split"], stratum=p["stratum"], visible=p["visible"], pair_id=p["pair_id"],
                           cut=dict(seed=p["cut"]["seed"], value=p["cut"]["value"], side=p["cut"]["side"], kind=p["cut"]["kind"],
                                    target_state=p["cut"]["target_state"], target_kept_px=p["cut"]["target_kept_px"],
                                    target_full_px=p["cut"]["target_full_px"], a_sha=p["cut"]["a_sha"], b75_sha=p["cut"]["b75"]["sha"],
                                    box=p["cut"]["box"], rng=p["cut"]["rng"], ns=p["cut"]["ns"], b75_ws=p["cut"]["b75"]["ws"]),
                           normal=dict(seed=p["normal"]["seed"], value=p["normal"]["value"], jitter=p["normal"]["jitter"],
                                       a_sha=p["normal"]["a_sha"], b75_sha=p["normal"]["b75"]["sha"], box=p["normal"]["box"], rng=p["normal"]["rng"],
                                       ns=p["normal"]["ns"], b75_ws=p["normal"]["b75"]["ws"]),
                           visual_fields_to_fill=dict(narrow_cut_shows_visible_value=None, narrow_normal_shows_same_value=None,
                                                      b75_shows_full_value=None, cut_digit_completely_gone=None)))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=pub), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")

    res = dict(scope="34차 — 학습 전 쌍 데이터 검증(잘린 3자리↔같은 보이는 값의 정상 2자리), 무학습·모델 미사용", device=dev, gate=gate,
               design=dict(opt_main=OPT_MAIN, opt_cmp=OPT_CMP, fy=FY, target=TARGET, jitter=dict(margin=[1.0, 1.0 + JITTER_MARGIN], shift=JITTER_SHIFT, tries=JITTER_TRIES),
                           cut_kinds=dict(full="v3 계약: sb[2]+2 / sb[0]-3 (완전 소실)", partial="29차 절단 상자: sb[2]-2 / sb[0]+2 (획 일부 잔존)"),
                           normal_choice="같은 split·같은 보이는 값의 2자리 장면 중 가장 적게 쓴 것(같으면 작은 시드)", cut_view_jitter="없음",
                           regression_seeds="29~33차 seed 48개 — 데이터에서 빼고 regression 에만 씀",
                           readings="판정문 '완전히 사라진 자리와 일부 획만 남은 자리' 를 두 독해로 잼: (A) v3 계약 한에서 잘린 자리=완전 소실, 옆 숫자 획 일부 잔존(adjacent_digit_sliced — 쌍 불가·별도 목록) (B) 29차 겹침 절단(partial — 잘린 자리에 획 일부 잔존·별도 층)"),
               self_test=self_test(), regression=reg,
               denominator=dict(
                   three_digit=dict(all=len(all_three), used=len(scenes), by_split=dict(Counter(s["split"] for s in scenes)),
                                    lowc_by_split=dict(Counter(r["split"] for r in all_three if r["c_deg"] < p33.LOWC)),
                                    not_ok=dict(Counter(f"{s['split']}:{s.get('reason')}" for s in scenes if not s["ok"]))),
                   two_digit=dict(all=len(all_two), by_split=dict(Counter(r["split"] for r in all_two)), distinct_values=len({r["value"] for r in all_two}),
                                  distinct_values_by_split={sp: len({r["value"] for r in all_two if r["split"] == sp}) for sp in ("train", "val")},
                                  lowc_by_split=dict(Counter(r["split"] for r in all_two if r["c_deg"] < p33.LOWC))),
                   cuts_total=sum(len(s["cuts"]) if s["ok"] else 4 for s in scenes),
                   cuts_ok=sum(1 for s in scenes if s["ok"] for c in s["cuts"] if c["ok"]),
                   cuts_xtab=cells,                                  # split:종류:잘린 자리 상태:옆 숫자 온전:B75 온전 — 0건 칸 포함
                   ignore_not_strong75=len(stress), ignore_by_split_kind_side={f"{k[0]}:{k[1]}:{k[2]}": v for k, v in sorted(stress_n.items())},
                   adjacent_digit_sliced=len(sliced),
                   adjacent_sliced_by_split_kind_side={f"{k[0]}:{k[1]}:{k[2]}": v for k, v in sorted(sliced_n.items())},
                   adjacent_overlap_px=dist([s["adj_overlap_px"] for s in sliced]),
                   adjacent_sliced_px=dist([s["sliced_px"] for s in sliced]),
                   sliced_who=sliced_who,
                   eligible=len(elig),
                   eligible_by_split_kind_side={f"{k[0]}:{k[1]}:{k[2]}": v for k, v in sorted(Counter((s["split"], c["kind"], c["side"]) for s, c in elig).items())},
                   no_normal={sp: {k[1]: v for k, v in sorted(demand.items()) if k[0] == sp} for sp in ("train", "val")},
                   no_normal_by_kind={f"{k[0]}:{k[1]}": {kk[2]: v for kk, v in sorted(demand_kind.items()) if kk[0] == k[0] and kk[1] == k[1]} for k in [(sp, kd) for sp in ("train", "val") for kd in KINDS]},
                   drop_all={f"{k[0]}:{k[1]}": v for k, v in sorted(drop.items())},
                   pairs=len(pairs)),
               pairs_summary=dict(counts=pair_n, per_visible_value=per_value, per_normal_scene=per_normal,
                                  jitter_tries=tries, jitter_margin=jm, jitter_fallback=fallback, strata=strata,
                                  pairs_per_cut_scene=dist(cut_use.values()),
                                  pairs_per_cut_scene_hist={str(k): v for k, v in sorted(Counter(cut_use.values()).items())},
                                  partial_kept_pct=dist(kept_frac),
                                  shortfall_reference=shortfall,
                                  distinct_normals=len({p["normal"]["seed"] for p in pairs}), distinct_cut_scenes=len({p["cut"]["seed"] for p in pairs})),
               checks=checks,
               adjacent_sliced=sliced,
               stress=stress,
               rows=pairs,
               queue=dict(n=len(items), by_split=dict(Counter(p["split"] for p in items)), by_stratum=dict(Counter(p["stratum"] for p in items)),
                          public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                          note="한 줄 = [잘린 A | 잘린 B75 | 정상 A | 정상 B75] — 리더 실제 144×96. zoom4x/ 는 같은 판의 최근접 4배."),
               environment=dict(python=platform.python_version(), opencv=cv2.__version__, device=dev, seconds=round(time.perf_counter() - t0, 1)),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), x33_json_sha256=sha_file(args.x33 / "two_view_xexp_33.json"),
                                  x33_script_sha256=sha_file(HERE / "pilot_two_view_xexp_33.py"), pilot29_json_sha256=sha_file(args.pilot29 / "incomplete_crop_pilot.json"),
                                  pool_json_sha256=sha_file(args.pool / "pool.json")),
               not_claimed=["학습·모델 추론", "실촬·앱·기존 eval 파일 변경", "렌더러 전역 기본값 변경", "0.75 초과 확장·검정 패딩", "OCR 점수"])
    (out / "pairs_34.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=res["environment"]["seconds"], pairs=len(pairs), by_split=pair_n["by_split"], target_met=pair_n["target_met"],
                          stress=len(stress), drop=res["denominator"]["drop_all"], checks=checks, queue=res["queue"]["n"],
                          sha256=sha_file(out / "pairs_34.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
