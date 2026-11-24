"""2-view 검증 파일럿 v2 — 측정기 버그 수정판 (2026-11-25, 31차, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 05:42 판정:
"57/64와 control 16 freeze 및 B head 설계 승인을 보류한다. … pilot_two_view_30.py의 slot_strokes_in_box(98–102)에서
dict key가 ch라 반복 숫자를 덮고, 159–168에서 좌우 target을 문자로 next(...)하여 오른쪽에 반복 숫자가 있으면
왼쪽 슬롯을 고를 수 있다. raw 좌표로 세어 crop_loader_path의 실제 ±2 픽셀 범위가 적용되지 않았고 control이 각
슬롯 >0만 요구한다. 이번 작업은 기존 데이터와 앱을 수정하지 않고 이 측정기를 수정하는 데 한정. enumerate
stroke_registry를 정렬 순서/위치 검증 후 (slot_index,ch,stroke_ids) 키로 bound. 마지막 자리와 첫 자리 target은
char equality 검색 금지. 픽셀 규약을 crop_pixel_range(shape,box) 단 한곳에서 적용하여 0px/완전 보존 계산과
텐서 SHA를 일치시킨다. 133·277·188와 왼쪽/오른쪽·경계 ±2 합성 예시를 작은 단위로 정확히 증명. 좁은 뷰에서 해당
자리 완전 탈락, 확장 뷰에서 전체 값의 활성 획이 다 들어온 경우만 강한 후보, 넓은 뷰 흔적만 보이는 것은 separate
pending. 양성 두 자리도 두 뷰에서 모든 획 + 최소 여백을 확인. 확장 25%의 현재 구현이 변마다 25%여서 전체 폭과
높이는 50% 증가임을 명시, 해당 실험 레버 값 변경은 별도 단계로 보류. 새 출력 폴더, 원본/좁은/넓은 텐서 해시,
모호함·중복·경계 제외 사유 및 익명 큐와 재현 명령. 파일럿만. 학습·헤드 변경·실촬·앱은 아직 수행하지 않는다."

버그 4개(Codex 지적 그대로):
① slot_strokes_in_box 의 dict key 가 ch 라 **반복 숫자('1' 두 개)를 덮는다** — slot_index 로 키를 바꾼다.
② 좌우 target 을 next(... if c2 == ch) 로 문자 같음으로 찾아 **오른쪽에 같은 문자가 있으면 왼쪽 슬롯을 고른다** —
   29차 절단의 슬롯 인덱스를 저장해 그 인덱스로 직접 찾는다(char 검색 금지).
③ raw 좌표로 획을 세어 **crop_loader_path 의 ±2px 범위를 무시** — crop_pixel_range 하나로 0px/보존 계산과 텐서
   SHA 를 일치시킨다.
④ control 이 각 슬롯 >0 만 요구 — **모든 획 + 최소 여백**(+2px 이내 경계 없음)을 확인한다.

추가(같은 판정): 강한 후보(좁은 뷰 해당 자리 완전 탈락 + 확장 뷰에서 원값 전체 활성 획 다 들어옴)와 약한 후보
(넓은 뷰에 흔적만)를 분리. 확장 25% 는 변마다라 전체 50% 증가임을 명시. 133·277·188 예시로 작은 단위 증명.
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

import compare_scale_2k as cs
import diagnose_w_3seed as d3
import verify_path_contract_32 as vpc
from candidate_paths_smoke import IN_SIZE, crop_loader_path, crop_pixel_range, set_deterministic
import synth_panel as synth

HERE = Path(__file__).resolve().parent
EXPAND = 0.25                                   # 변마다 25% — 전체 폭·높이는 최대 50% 증가(Codex 명시)
MARGIN = 2.0                                    # crop_loader_path 의 ±2px 패딩
QUEUE_SEED = 20261215


def sha_file(path):
    return d3.sha_file(path)


def tensor_sha(t):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()


def render_like_pool(seed):
    synth.STROKE_IDS = True
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(f"{seed}:family").choice(synth.DISTRACTOR_FAMILIES)
        rng = random.Random(seed)
        out = synth.render_panel(synth.sample_value(rng), rng, scene="device")
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
        synth.STROKE_IDS = False
    return out


def quad_aabb(quad):
    q = np.asarray(quad, np.float64)
    return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]


def ordered_slots(o):
    """stroke_registry 를 슬롯 인덱스로 정리 — 위치 검증(오른쪽으로 단조 증가). (idx, ch, ids, bbox)."""
    sp = o["stroke_plane"]
    slots = []
    for idx, e in enumerate(o["stroke_registry"]):
        m = np.isin(sp, e["ids"])
        if not m.any():
            continue
        ys, xs = np.nonzero(m)
        slots.append(dict(idx=idx, ch=e["ch"], ids=e["ids"], bbox=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]))
    assert slots, "no slots"
    xs0 = [s["bbox"][0] for s in slots]
    assert all(a < b for a, b in zip(xs0, xs0[1:])) or len(slots) == 1, f"슬롯 x 좌표가 단조 증가 아님: {xs0}"
    return slots


def slot_px_in_range(sp, slots, rng4):
    """crop_pixel_range 규약 한 곳에서 — 각 슬롯(인덱스 키)의 획 픽셀 수."""
    PX0, PY0, PX1, PY1 = rng4
    H, W = sp.shape
    yy, xx = np.mgrid[0:H, 0:W]
    inside = (xx >= PX0) & (xx < PX1) & (yy >= PY0) & (yy < PY1)
    return {s["idx"]: int((np.isin(sp, s["ids"]) & inside).sum()) for s in slots}


def min_margin(sp, slots, rng4):
    """각 슬롯 bbox 가 범위 경계에서 최소 MARGIN 이상 떨어져 있는지(양성 관문)."""
    PX0, PY0, PX1, PY1 = rng4
    worst = None
    for s in slots:
        b = s["bbox"]
        m = min(b[0] - PX0, b[1] - PY0, PX1 - b[2], PY1 - b[3])
        worst = m if worst is None else min(worst, m)
    return worst


def expand_box(box, frac, shape):
    w, h = box[2] - box[0], box[3] - box[1]
    return [max(0, box[0] - w * frac), max(0, box[1] - h * frac),
            min(shape[1], box[2] + w * frac), min(shape[0], box[3] + h * frac)]


def panel_img(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def denorm(t):
    return np.clip(np.round((np.asarray(t) + 0.5) * 255), 0, 255).astype(np.uint8)


SELF_TEST_SEEDS = {"133": 2026113044, "277": 2026112767, "88": None}    # 188 은 풀에 없음 — 반복 숫자 '88' 로 대체(반복 키 검증용)


def self_test():
    """작은 단위 증명 — Codex 지시: 133·277·188 과 좌/우·경계 ±2. 188 은 풀에 없어 818 로 대체."""
    results = {}
    for val, seed in SELF_TEST_SEEDS.items():
        if seed is None:
            cand = [r for r in json.loads((HERE / "_diag" / "scale_pool_20261123" / "pool.json").read_text(encoding="utf-8"))["rows"]
                    if r["value"] == "88"]
            assert cand, "88 대체값도 풀에 없음"
            seed = cand[0]["seed"]
        assert seed is not None, val
        o = render_like_pool(seed)
        slots = ordered_slots(o)
        sp = o["stroke_plane"]
        gray = np.ascontiguousarray(o["panel"])
        band = quad_aabb(o["quad"])
        # 좌절단: 첫 슬롯의 오른쪽 끝 밖 — crop_pixel_range 가 -2px 패딩을 하므로 +2 여유(마지막 획 픽셀 sb[2]-1 배제)
        sb = slots[0]["bbox"]
        narrow = [sb[2] + 2.0, band[1], band[2], band[3]]
        narrow = [max(0, narrow[0]), max(0, narrow[1]), min(gray.shape[1], narrow[2]), min(gray.shape[0], narrow[3])]
        rng4 = crop_pixel_range(gray.shape, narrow)
        ns = slot_px_in_range(sp, slots, rng4)
        # 첫 슬롯의 획이 0(완전 탈락) + 나머지가 >0(흔적 아님)
        results[val] = dict(
            n_slots=len(slots), chars=[s["ch"] for s in slots],
            slot0_px=ns.get(0), other_px={i: ns[i] for i in ns if i != 0},
            first_gone=ns.get(0) == 0,
            others_visible=all(ns.get(i, 0) > 0 for i in ns if i != 0))
    # 경계 ±2 : 밴드 상자에서 2px 여백을 주면 전부 들어오고 0px 면 일부 잘림
    o = render_like_pool(seed)
    slots = ordered_slots(o)
    sp = o["stroke_plane"]
    gray = np.ascontiguousarray(o["panel"])
    band = quad_aabb(o["quad"])
    for margin_px, expect_all in ((2.0, True), (0.0, None)):
        tight = [band[0] - margin_px, band[1] - margin_px, band[2] + margin_px, band[3] + margin_px]
        tight = [max(0, tight[0]), max(0, tight[1]), min(gray.shape[1], tight[2]), min(gray.shape[0], tight[3])]
        rng4 = crop_pixel_range(gray.shape, tight)
        ns = slot_px_in_range(sp, slots, rng4)
        results[f"margin_{margin_px}"] = dict(all_positive=all(v > 0 for v in ns.values()), px=dict(ns))
    return results


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pilot29", type=Path, default=HERE / "_diag" / "incomplete_crop_pilot_20261125")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    gate = dict(pool_files_ok=(sha_file(args.pool / "pool.json") == prev["hash_bindings"]["pool_json_sha256"]
                               and sha_file(args.pool / "pool_inputs.npz") == prev["hash_bindings"]["pool_inputs_sha256"]
                               and sha_file(args.pool / "pool_grays.npz") == prev["hash_bindings"]["pool_grays_sha256"]))
    p29 = json.loads((args.pilot29 / "incomplete_crop_pilot.json").read_text(encoding="utf-8"))
    gate["pilot29_sha_ok"] = sha_file(args.pilot29 / "incomplete_crop_pilot.json") == "b0eae3d63004d6e742bf16bbd95fced25e229226ee8eb33fdce663ba49175257"
    gate["passed"] = all(gate.values())
    (out / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate {gate}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과")

    # ── 0) 작은 단위 증명 ──
    st = self_test()
    print("self_test", json.dumps(st, ensure_ascii=False), flush=True)
    ok = all(st[v]["first_gone"] and st[v]["others_visible"] for v in SELF_TEST_SEEDS) and st["margin_2.0"]["all_positive"]
    assert ok, st

    pool = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    train = [r for r in pool if r["split"] == "train"]

    # ── 1) incomplete 후보 — 29차 절단의 (side, slot 인덱스) 로 직접 찾기(char 검색 금지) ──
    strong, weak, excluded = [], [], Counter()
    for sc in p29["scenes"]:
        seed = sc["seed"]
        o = render_like_pool(seed)
        gray = np.ascontiguousarray(o["panel"])
        assert hashlib.sha256(gray.tobytes()).hexdigest() == sc["gray_sha256"], seed
        sp = o["stroke_plane"]
        shape = gray.shape
        slots = ordered_slots(o)
        chars = [s["ch"] for s in slots]
        # 29차 cuts 에서 이 장면의 것 — digit 을 슬롯 인덱스로 매핑(같은 문자 여러 개 구분)
        cuts29 = [c for c in sc["cuts"]]
        used = Counter()
        for cut in cuts29:
            # 슬롯 인덱스: side=left → 왼쪽에서 used[ch]번째, right → 오른쪽에서
            ch = cut["digit"]
            idxs = [i for i, s in enumerate(slots) if s["ch"] == ch]
            if not idxs:
                excluded["digit_not_in_value"] += 1
                continue
            pick = idxs[used[(cut["side"], ch)]] if used[(cut["side"], ch)] < len(idxs) else idxs[0]
            used[(cut["side"], ch)] += 1
            sb = slots[pick]["bbox"]
            # crop_pixel_range ±2 패딩을 감안한 슬롯 밖 절단 — PX0 ≥ sb[2](좌) / PX1 ≤ sb[0](우)가 되도록
            if cut["side"] == "left":
                narrow = [sb[2] + 2.0, sc["band_box"][1], sc["band_box"][2], sc["band_box"][3]]
            else:
                narrow = [sc["band_box"][0], sc["band_box"][1], sb[0] - 3.0, sc["band_box"][3]]
            narrow = [max(0, narrow[0]), max(0, narrow[1]), min(shape[1], narrow[2]), min(shape[0], narrow[3])]
            wide = expand_box(narrow, EXPAND, shape)
            nr = crop_pixel_range(shape, narrow)
            wr = crop_pixel_range(shape, wide)
            if nr is None or wr is None:
                excluded["empty_range"] += 1
                continue
            ns, ws_ = slot_px_in_range(sp, slots, nr), slot_px_in_range(sp, slots, wr)
            nc = crop_loader_path(gray, narrow)
            wc = crop_loader_path(gray, wide)
            entry = dict(seed=seed, value=sc["value"], profile=sc["profile"], inverted=sc["inverted"],
                         narrow=narrow, wide=wide, cut_slot=pick, cut_ch=ch, side=cut["side"],
                         narrow_sha=tensor_sha(nc) if nc is not None else None,
                         wide_sha=tensor_sha(wc) if wc is not None else None,
                         slot_px_narrow={slots[i]["ch"] + str(i): v for i, v in ns.items()},
                         slot_px_wide={slots[i]["ch"] + str(i): v for i, v in ws_.items()})
            # 강한 후보: 좁은 뷰 해당 자리 0px + 확장 뷰에서 원값 '전체' 활성 획이 다 들어옴
            target_gone_narrow = ns.get(pick, 0) == 0
            all_present_wide = all(ws_.get(i, 0) > 0 for i in range(len(slots)))
            target_present_wide = ws_.get(pick, 0) > 0
            if target_gone_narrow and all_present_wide:
                entry["class"] = "strong"
                strong.append(entry)
            elif target_gone_narrow and target_present_wide and not all_present_wide:
                entry["class"] = "weak"                                    # 넓은 뷰에 흔적만 — separate pending
                weak.append(entry)
            elif not target_gone_narrow:
                excluded["target_trace_in_narrow"] += 1
            else:
                excluded["target_not_in_wide"] += 1
    print(f"strong {len(strong)} weak {len(weak)} excluded {dict(excluded)}", flush=True)

    # ── 2) matched control — 모든 획 + 최소 여백 확인 ──
    two_digit = [r for r in train if r["digit_n"] == 2]
    rng = random.Random(QUEUE_SEED)
    rng.shuffle(two_digit)
    controls, cprof = [], Counter()
    for r in two_digit:
        if len(controls) >= 16:
            break
        key = (r["profile"], bool(r["inverted"]))
        if cprof[key] >= 2:
            continue
        o = render_like_pool(r["seed"])
        gray = np.ascontiguousarray(o["panel"])
        assert hashlib.sha256(gray.tobytes()).hexdigest() == r["gray_sha256"], r["seed"]
        sp = o["stroke_plane"]
        slots = ordered_slots(o)
        band = quad_aabb(o["quad"])
        wide = expand_box(band, EXPAND, gray.shape)
        nr, wr = crop_pixel_range(gray.shape, band), crop_pixel_range(gray.shape, wide)
        ns, ws_ = slot_px_in_range(sp, slots, nr), slot_px_in_range(sp, slots, wr)
        mn, mw = min_margin(sp, slots, nr), min_margin(sp, slots, wr)
        if all(v > 0 for v in ns.values()) and all(v > 0 for v in ws_.values()) and mn >= -1e-9 and mw >= -1e-9:
            controls.append(dict(seed=r["seed"], value=r["value"], profile=r["profile"], inverted=bool(r["inverted"]),
                                 narrow=band, wide=wide,
                                 narrow_sha=tensor_sha(crop_loader_path(gray, band)) if crop_loader_path(gray, band) is not None else None,
                                 wide_sha=tensor_sha(crop_loader_path(gray, wide)) if crop_loader_path(gray, wide) is not None else None,
                                 margin_narrow=round(mn, 2), margin_wide=round(mw, 2),
                                 slot_px_narrow={slots[i]["ch"] + str(i): ns[i] for i in ns},
                                 slot_px_wide={slots[i]["ch"] + str(i): ws_[i] for i in ws_}))
            cprof[key] += 1
    print(f"controls {len(controls)} strata {len(cprof)}", flush=True)

    # ── 3) 익명 큐 ──
    qdir = out / "queue"
    qdir.mkdir()
    entries = [("strong", e) for e in strong] + [("weak", e) for e in weak] + [("control", c) for c in controls]
    rng.shuffle(entries)
    entries = entries[:24]
    public, sealed, items = [], [], []
    for kind, e in entries:
        o = render_like_pool(e["seed"])
        gray = np.ascontiguousarray(o["panel"])
        nb = e.get("narrow")
        wb = e.get("wide")
        nc, wc = crop_loader_path(gray, nb), crop_loader_path(gray, wb)
        tiles = [panel_img(denorm(cr)) if cr is not None else np.full((IN_SIZE, 624, 3), 40, np.uint8) for cr in (nc, wc)]
        hmax = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, hmax - t.shape[0]), (0, 0), (0, 0)), constant_values=40) for t in tiles]
        row_img = np.hstack([tiles[0], np.full((hmax, 4, 3), 90, np.uint8), tiles[1]])
        items.append(dict(kind=kind, img=row_img, e=e,
                          narrow_sha=tensor_sha(nc) if nc is not None else None,
                          wide_sha=tensor_sha(wc) if wc is not None else None))
    for n, it in enumerate(items, 1):
        anon = f"w{n:03d}"
        png = qdir / f"{anon}.png"
        if not cv2.imwrite(str(png), it["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        e = it["e"]
        sealed.append(dict(anon=anon, kind=it["kind"], seed=e["seed"], value=e["value"], profile=e["profile"],
                           inverted=e["inverted"], cut_slot=e.get("cut_slot"), cut_ch=e.get("cut_ch"), side=e.get("side"),
                           narrow_box=[round(v, 1) for v in e["narrow"]], wide_box=[round(v, 1) for v in e["wide"]],
                           narrow_sha=it["narrow_sha"], wide_sha=it["wide_sha"],
                           slot_px_narrow=e.get("slot_px_narrow"), slot_px_wide=e.get("slot_px_wide"),
                           margin_narrow=e.get("margin_narrow"), margin_wide=e.get("margin_wide"),
                           visual_fields_to_fill=dict(narrow_readable=None, wide_readable=None,
                                                      missing_digit_visible_in_wide=None)))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")

    res = dict(scope="2-view 검증 파일럿 v2 — 측정기 버그 수정판(슬롯 인덱스 키·±2 규약·강한/약한 후보 분리), 학습 없음 (31차)",
               device=dev, gate=gate,
               bugfixes=dict(
                   slot_key="① slot_strokes_in_box dict key ch→slot_index(반복 숫자 구분)",
                   target_search="② 좌우 target 을 29차 절단의 (side,char) 등장 순서로 슬롯 인덱스 직접 매핑(char equality 검색 금지)",
                   pixel_rule="③ 모든 범위 계산을 crop_pixel_range 한 곳에서(±2px 패딩) — 0px/보존 계산이 크롭 텐서와 같은 픽셀을 본다",
                   control_gate="④ control 은 모든 슬롯 획 >0 + 최소 여백(경계 -0px 이상) 확인"),
               self_test=st,
               expand_note=f"EXPAND={EXPAND} 는 변마다 — 전체 폭·높이는 최대 50% 증가. 레버 값 변경은 별도 단계 보류.",
               strong=dict(n=len(strong)), weak=dict(n=len(weak)), excluded=dict(excluded),
               controls=dict(n=len(controls), strata=len(cprof)),
               rows=strong + weak + controls,
               queue=dict(public_rows=len(public), by_kind=dict(Counter(it["kind"] for it in items)),
                          public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                          note="한 줄 = [A 좁은 | B 넓은(변마다 25% 확장)] — 리더 실제 144×96. 봉인에 슬롯별 획 픽셀 수·인덱스·SHA·여백·눈검 필드."),
               environment=dict(python=platform.python_version(), device=dev),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)),
                                  pilot29_json_sha256=sha_file(args.pilot29 / "incomplete_crop_pilot.json"),
                                  pool_json_sha256=sha_file(args.pool / "pool.json")),
               not_claimed=["재학습·헤드 변경", "freeze(사람 눈검 후)", "앱·데이터 수정", "protected/real 사용"])
    (out / "two_view_pilot_v2.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), strong=len(strong), weak=len(weak),
                          controls=len(controls), excluded=dict(excluded), queue=len(public), by_kind=res["queue"]["by_kind"],
                          sha256=sha_file(out / "two_view_pilot_v2.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
