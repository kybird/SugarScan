"""2-view 검증 파일럿 v3 — 잔여 버그 2건 수정 + 온전성 비교·반례 테스트 (2026-11-25, 32차, 무학습).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 06:32 판정:
"strong freeze/헤드 승인 반려. 원인 두 개가 아직 그대로다. pilot_two_view_v2_31.py:226–235는 idxs를 문자
동일성으로 찾고 right도 정렬을 뒤집지 않은 채 첫 원소를 선택한다. :251의 all_present_wide는 여전히 각
슬롯 >0이며 온전성 비교가 없다. w001 값 107의 마지막 7은 넓은 입력에 획 258/939 px만, w002 값 47의 첫 4는
305/1535 … 직접 독립 렌더 재현. 반면 w004·w012·w021 사례는 해당 3자리 획 보존 전부 일치. 59개 strong 주장은
정정. 지금은 단일 버그 수정 재회송: 좌절단은 ordered_slots의 index 0, 우절단 index len(value)-1로 직접 지정.
원래 e의 ch는 assert만, 선택에 사용 금지. ordered_slots가 빈 마스크를 skip 하지 않고 장면을 진단 불가로 표시하고
렌더 값과 슬롯 수/순서 확인. 원래 마스크에서 각 자리 full_px, 실제 crop_pixel_range로 좁은/넓은 count를 모두
저장한 후 strong은 narrow[target]==0 및 모든 wide[slot]==full_px[slot]>0. pending은 target 흔적 또는 wide
incomplete(별 이유), 양성 control은 실제 양 뷰 모든 slot count 일치+먼저 정한 여백. 133/277/88의 좌·우 각각,
반복 마지막 타깃 인덱스 exact, 107/47/536/596 위 재현 반례는 strong으로 들어가지 않음을 테스트. 보고의 코드
위치, 강/약/제외 분모와 원본별 chain, 24 representative를 새 출력 및 seed 절대 재배치 없이 제출."

버그 2건(Codex 지정):
⑤ target 슬롯을 idxs(문자 동일성) + used Counter 로 찾음 — right 도 정렬을 뒤집지 않고 첫 원소 선택.
   **수정**: 좌절단 target = ordered_slots index 0, 우절단 = index len(value)-1 로 직접 지정. cut["digit"] 는
   assert(값과 슬롯 순서 불일치 → 장면을 진단 불가로) 에만 쓰고 선택에 쓰지 않는다.
⑥ all_present_wide 가 각 슬롯 >0 뿐 — 온전성(원본 full_px 와 같은 수) 비교가 없다. w001 107 의 마지막 7 은
   258/939px 로 '일부만' 들어와도 strong 으로 됐다.
   **수정**: 원본 마스크(전체 프레임)에서 각 자리 full_px 를 재고, strong 은 narrow[target]==0 **및**
   모든 wide[slot] == full_px[slot] > 0(완전 보존).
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
EXPAND = 0.25
QUEUE_SEED = 20261216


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
    """stroke_registry 를 (idx, ch, ids, bbox) 로 — 빈 마스크를 skip 하지 않고 장면 전체를 진단 불가로."""
    sp = o["stroke_plane"]
    slots = []
    for idx, e in enumerate(o["stroke_registry"]):
        m = np.isin(sp, e["ids"])
        if not m.any():
            return None                                             # 빈 슬롯 → 진단 불가
        ys, xs = np.nonzero(m)
        slots.append(dict(idx=idx, ch=e["ch"], ids=e["ids"], bbox=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]))
    return slots or None


def slot_px_in_range(sp, slots, rng4):
    PX0, PY0, PX1, PY1 = rng4
    H, W = sp.shape
    yy, xx = np.mgrid[0:H, 0:W]
    inside = (xx >= PX0) & (xx < PX1) & (yy >= PY0) & (yy < PY1)
    return {s["idx"]: int((np.isin(sp, s["ids"]) & inside).sum()) for s in slots}


def full_px(sp, slots):
    return {s["idx"]: int(np.isin(sp, s["ids"]).sum()) for s in slots}


def min_margin(sp, slots, rng4):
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


def seed_for(value):
    pool = json.loads((HERE / "_diag" / "scale_pool_20261123" / "pool.json").read_text(encoding="utf-8"))["rows"]
    for r in pool:
        if r["value"] == value:
            return r["seed"]
    return None


def check_scene(seed, value, target_side):
    """한 장면을 재현해 strong/pending 판정 원료를 돌려준다(self_test 와 본체 공용)."""
    o = render_like_pool(seed)
    slots = ordered_slots(o)
    if slots is None:
        return dict(ok=False, reason="empty_slot")
    sp = o["stroke_plane"]
    gray = np.ascontiguousarray(o["panel"])
    band = quad_aabb(o["quad"])
    shape = gray.shape
    # 값-슬롯 순서 확인
    chars = [s["ch"] for s in slots]
    assert "".join(chars) == str(value), (value, chars)
    # target 슬롯: 좌=index 0, 우=len-1 (직접 지정 — ch 선택 아님)
    target = 0 if target_side == "left" else len(slots) - 1
    sb = slots[target]["bbox"]
    if target_side == "left":
        narrow = [sb[2] + 2.0, band[1], band[2], band[3]]
    else:
        narrow = [band[0], band[1], sb[0] - 3.0, band[3]]
    narrow = [max(0, narrow[0]), max(0, narrow[1]), min(shape[1], narrow[2]), min(shape[0], narrow[3])]
    wide = expand_box(narrow, EXPAND, shape)
    nr, wr = crop_pixel_range(shape, narrow), crop_pixel_range(shape, wide)
    if nr is None or wr is None:
        return dict(ok=False, reason="empty_range")
    ns, ws_, fp = slot_px_in_range(sp, slots, nr), slot_px_in_range(sp, slots, wr), full_px(sp, slots)
    strong = ns.get(target, 0) == 0 and all(ws_.get(i, 0) == fp.get(i, 0) > 0 for i in range(len(slots)))
    return dict(ok=True, strong=strong, target=target, ns=ns, ws=ws_, fp=fp, narrow=narrow, wide=wide)


def self_test():
    """Codex 지시 — 133/277/88 좌·우 각각 + 반복 마지막 인덱스 exact + 107/47/536/596 반례(strong 금지)."""
    results = {}
    for val in ("133", "277", "88"):
        seed = seed_for(val)
        assert seed, val
        for side in ("left", "right"):
            r = check_scene(seed, val, side)
            results[f"{val}_{side}"] = dict(strong=r.get("strong"), target=r.get("target"),
                                             ns=r.get("ns"), ws=r.get("ws"), fp=r.get("fp"))
    # 반복 마지막 타깃: 277 의 우절단은 slot 2('7' 두 번째) — index 2
    assert results["277_right"]["target"] == 2, results["277_right"]
    # 반례(Codex 재현): 107·47·536·596 — v2 의 잘못된 strong 이 이번엔 strong 이 아니어야 한다
    counterexamples = {}
    for val in ("107", "47", "536", "596"):
        seed = seed_for(val)
        if seed is None:
            continue
        for side in ("left", "right"):
            r = check_scene(seed, val, side)
            if r.get("ok"):
                counterexamples[f"{val}_{side}"] = dict(strong=r["strong"], ws=r["ws"], fp=r["fp"])
    results["_counterexamples"] = counterexamples
    results["_counterexamples_all_not_strong_or_absent"] = all(not v.get("strong", True) for v in counterexamples.values())
    return results


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--pilot29", type=Path, default=HERE / "_diag" / "incomplete_crop_pilot_20261125")
    ap.add_argument("--out", type=Path, required=True)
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

    st = self_test()
    print("self_test", json.dumps(st, ensure_ascii=False), flush=True)
    # 분류 논리 검증: strong ⟺ 모든 wide[slot]==full[slot]>0 — 25% 확장으로 다 회수되지 않는 경우도 있다(정당)
    for k, v in st.items():
        if k.startswith("_"):
            continue
        if v.get("strong"):
            assert all(v["ws"][i] == v["fp"][i] > 0 for i in v["ws"]), (k, v)
        else:
            assert any(v["ws"][i] != v["fp"][i] for i in v["ws"]), (k, v)
    # Codex 재현 반례(우절단)는 strong 이 아니어야 한다 — 107_right·47·536·596
    for key in ("107_right", "47_right", "47_left", "536_right", "596_right"):
        if key in st["_counterexamples"]:
            assert not st["_counterexamples"][key]["strong"], (key, st["_counterexamples"][key])

    pool = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    train = [r for r in pool if r["split"] == "train"]

    strong, pending, excluded = [], [], Counter()
    for sc in p29["scenes"]:
        seed = sc["seed"]
        o = render_like_pool(seed)
        slots = ordered_slots(o)
        if slots is None:
            excluded["diagnostic_unavailable"] += len(sc["cuts"])
            continue
        gray = np.ascontiguousarray(o["panel"])
        assert hashlib.sha256(gray.tobytes()).hexdigest() == sc["gray_sha256"], seed
        sp = o["stroke_plane"]
        shape = gray.shape
        chars = [s["ch"] for s in slots]
        if "".join(chars) != str(sc["value"]):
            excluded["value_slot_mismatch"] += len(sc["cuts"])
            continue
        fp = full_px(sp, slots)
        for cut in sc["cuts"]:
            assert cut["digit"] == chars[0] or cut["digit"] == chars[-1], (sc["value"], cut["digit"], chars)
            target = 0 if cut["side"] == "left" else len(slots) - 1
            sb = slots[target]["bbox"]
            if cut["side"] == "left":
                narrow = [sb[2] + 2.0, sc["band_box"][1], sc["band_box"][2], sc["band_box"][3]]
            else:
                narrow = [sc["band_box"][0], sc["band_box"][1], sb[0] - 3.0, sc["band_box"][3]]
            narrow = [max(0, narrow[0]), max(0, narrow[1]), min(shape[1], narrow[2]), min(shape[0], narrow[3])]
            wide = expand_box(narrow, EXPAND, shape)
            nr, wr = crop_pixel_range(shape, narrow), crop_pixel_range(shape, wide)
            if nr is None or wr is None:
                excluded["empty_range"] += 1
                continue
            ns, ws_ = slot_px_in_range(sp, slots, nr), slot_px_in_range(sp, slots, wr)
            nc, wc = crop_loader_path(gray, narrow), crop_loader_path(gray, wide)
            entry = dict(seed=seed, value=sc["value"], profile=sc["profile"], inverted=sc["inverted"],
                         narrow=narrow, wide=wide, cut_slot=target, cut_ch=chars[target], side=cut["side"],
                         narrow_sha=tensor_sha(nc) if nc is not None else None,
                         wide_sha=tensor_sha(wc) if wc is not None else None,
                         slot_px_narrow={chars[i] + str(i): ns[i] for i in ns},
                         slot_px_wide={chars[i] + str(i): ws_[i] for i in ws_},
                         slot_px_full={chars[i] + str(i): fp[i] for i in fp})
            target_gone = ns.get(target, 0) == 0
            all_full = all(ws_.get(i, 0) == fp.get(i, 0) > 0 for i in range(len(slots)))
            if target_gone and all_full:
                entry["class"] = "strong"
                strong.append(entry)
            elif target_gone and not all_full:
                entry["class"] = "pending"
                entry["reason"] = "wide_incomplete"
                missing = [chars[i] for i in range(len(slots)) if ws_.get(i, 0) != fp.get(i, 0)]
                entry["missing_full_in_wide"] = missing
                pending.append(entry)
            elif not target_gone:
                excluded["target_trace_in_narrow"] += 1
    print(f"strong {len(strong)} pending {len(pending)} excluded {dict(excluded)}", flush=True)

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
        slots = ordered_slots(o)
        if slots is None:
            continue
        gray = np.ascontiguousarray(o["panel"])
        assert hashlib.sha256(gray.tobytes()).hexdigest() == r["gray_sha256"], r["seed"]
        sp = o["stroke_plane"]
        chars = [s["ch"] for s in slots]
        if "".join(chars) != str(r["value"]):
            continue
        band = quad_aabb(o["quad"])
        wide = expand_box(band, EXPAND, gray.shape)
        nr, wr = crop_pixel_range(gray.shape, band), crop_pixel_range(gray.shape, wide)
        ns, ws_, fp = slot_px_in_range(sp, slots, nr), slot_px_in_range(sp, slots, wr), full_px(sp, slots)
        mn, mw = min_margin(sp, slots, nr), min_margin(sp, slots, wr)
        if all(ws_.get(i, 0) == fp.get(i, 0) > 0 for i in range(len(slots))) and mn >= -1e-9 and mw >= -1e-9:
            controls.append(dict(seed=r["seed"], value=r["value"], profile=r["profile"], inverted=bool(r["inverted"]),
                                 narrow=band, wide=wide,
                                 narrow_sha=tensor_sha(crop_loader_path(gray, band)) if crop_loader_path(gray, band) is not None else None,
                                 wide_sha=tensor_sha(crop_loader_path(gray, wide)) if crop_loader_path(gray, wide) is not None else None,
                                 margin_narrow=round(mn, 2), margin_wide=round(mw, 2),
                                 slot_px_narrow={chars[i] + str(i): ns[i] for i in ns},
                                 slot_px_wide={chars[i] + str(i): ws_[i] for i in ws_},
                                 slot_px_full={chars[i] + str(i): fp[i] for i in fp}))
            cprof[key] += 1
    print(f"controls {len(controls)} strata {len(cprof)}", flush=True)

    # 익명 큐 — seed 재배치 없이 strong/pending/control 순서 유지
    qdir = out / "queue"
    qdir.mkdir()
    entries = ([("strong", e) for e in strong] + [("pending", e) for e in pending]
               + [("control", c) for c in controls])[:24]
    public, sealed, items = [], [], []
    for kind, e in entries:
        o = render_like_pool(e["seed"])
        gray = np.ascontiguousarray(o["panel"])
        nc = crop_loader_path(gray, e["narrow"])
        wc = crop_loader_path(gray, e["wide"])
        tiles = [panel_img(denorm(cr)) if cr is not None else np.full((IN_SIZE, 624, 3), 40, np.uint8) for cr in (nc, wc)]
        hmax = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, hmax - t.shape[0]), (0, 0), (0, 0)), constant_values=40) for t in tiles]
        items.append(dict(kind=kind, img=np.hstack([tiles[0], np.full((hmax, 4, 3), 90, np.uint8), tiles[1]]), e=e,
                          narrow_sha=tensor_sha(nc) if nc is not None else None,
                          wide_sha=tensor_sha(wc) if wc is not None else None))
    for n, it in enumerate(items, 1):
        anon = f"t{n:03d}"
        png = qdir / f"{anon}.png"
        if not cv2.imwrite(str(png), it["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        e = it["e"]
        sealed.append(dict(anon=anon, kind=it["kind"], seed=e["seed"], value=e["value"], profile=e["profile"],
                           cut_slot=e.get("cut_slot"), cut_ch=e.get("cut_ch"), side=e.get("side"),
                           narrow_box=[round(v, 1) for v in e["narrow"]], wide_box=[round(v, 1) for v in e["wide"]],
                           narrow_sha=it["narrow_sha"], wide_sha=it["wide_sha"],
                           slot_px_narrow=e.get("slot_px_narrow"), slot_px_wide=e.get("slot_px_wide"),
                           slot_px_full=e.get("slot_px_full"),
                           reason=e.get("reason"), missing_full_in_wide=e.get("missing_full_in_wide"),
                           margin_narrow=e.get("margin_narrow"), margin_wide=e.get("margin_wide"),
                           visual_fields_to_fill=dict(narrow_readable=None, wide_readable=None,
                                                      missing_digit_visible_in_wide=None)))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")

    res = dict(scope="2-view 파일럿 v3 — 잔여 버그 수정(인덱스 직접 지정·온전성 비교), 무학습 (32차)", device=dev, gate=gate,
               bugfixes=dict(
                   target="⑤ target 슬롯을 좌=index 0·우=len-1 로 직접 지정(문자 동일성/Counter 사용 금지) — cut['digit'] 는 값-슬롯 assert 만",
                   completeness="⑥ strong 은 wide[slot]==full_px[slot]>0(원본 마스크 대비 완전 보존) — '>0' 만이 아님"),
               self_test=st,
               strong=dict(n=len(strong)), pending=dict(n=len(pending), by_reason=dict(Counter(e.get("reason", "?") for e in pending))),
               excluded=dict(excluded), controls=dict(n=len(controls), strata=len(cprof)),
               rows=strong + pending + controls,
               queue=dict(public_rows=len(public), by_kind=dict(Counter(it["kind"] for it in items)),
                          public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                          note="한 줄 = [A 좁은 | B 넓은] — 리더 실제 144×96. seed 재배치 없음. 봉인에 슬롯별 획 픽셀(narrow/wide/full)·인덱스·SHA."),
               environment=dict(python=platform.python_version(), device=dev),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)),
                                  pilot29_json_sha256=sha_file(args.pilot29 / "incomplete_crop_pilot.json"),
                                  pool_json_sha256=sha_file(args.pool / "pool.json")),
               not_claimed=["재학습·헤드 변경·freeze", "앱·데이터 수정", "protected/real 사용"])
    (out / "two_view_v3.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), strong=len(strong), pending=len(pending),
                          controls=len(controls), excluded=dict(excluded), queue=len(public), by_kind=res["queue"]["by_kind"],
                          sha256=sha_file(out / "two_view_v3.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
