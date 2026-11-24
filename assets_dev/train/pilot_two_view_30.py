"""2-view 검증 파일럿 — 좁은 크롭(A) 대 좁은+확장 크롭(B), 합성, 학습 없음 (2026-11-25, 30차).

카드 "같성 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 04:36 판정:
"다음 설계는 2-view 검증 파일럿. A=실제 좁은 크롭 단독, B=동일 좁은 크롭+원본의 중심 고정 상하·좌우 25% 확장
크롭을 별도 채널로, 확대 전후 실제 숫자 획/대상 ID·좌표와 오른쪽/왼쪽 경계 위치를 저장. 모든 원값이 보이는 합성
2자리 matched control을 현재 같은 기기/극성/숫자 높이·가독성 대역에서 16+ 포함하고 protected/real은 사용하지
않는다. 좁은 패널에서 통째 누락된 숫자가 넓은 증거 패널에서 보이는 경우만 B의 incomplete 후보로 승격하며, 넓은
패널에도 원값 확인 증거가 없거나 혼동이면 ignore. 단순 crop-only CTC 빈 문자열 라벨 자료로는 승인하지 않는다.
후속 학습 후보는 B의 별도 유효성(head)과 고정 기존 CTC; 아직 파일럿만. 평가 의도는 valid 두 자리의 불필요한
거절 제어와 실제 크롭 바깥 획 정보의 회복. 양쪽에 같은 3-way 난이도·독자 입력 hash 및 16–24 익명 대조 검수,
제외 이유/합성 mask 계약/기존 문서 비교 handoff. 시간/버튼은 이번 파일럿에 추가하지 않는다."

29차 눈검 반영(Codex 04:36): 절단 p01 168→68·p04 160→60 등 좌측 1 소실 → 두 자리와 구분 단서 부족(이 유형이
B-뷰의 표적). 근접 양성 8장(p03/p09/p10/p19/p20/p23/p26/p32)은 마지막 자리 유효 획이 경계에서 잘림 → 이번 판에서
재생성/ignore. 새 양성 관문: 모든 활성 획 보존 + 최소 여백 0~2px(crop loader ±2 고려).

하는 일(무학습):
1) 장면 선택: 29차 절단 후보 중 '좁은 패널에서 통째 누락된 숫자가 있다'는 것을 활성 획 좌표로 확인된 것만 —
   즉 절단으로 그 숫자의 활성 획이 0px 남은 경우(완전 탈락). 일부 획 흔적(p23·p24)은 ignore.
2) A-뷰 = 좁은 크롭(29차 절단 상자 그대로) — 리더 실제 144×96.
3) B-뷰 = 같은 절단 중심을 유지하며 상하·좌우 25% 확장한 크롭 — **별도 채널**(같은 판에 나란히).
   확장 크롭에서 그 숫자의 활성 획이 보이는지(>0px)를 합성 좌표로 기록.
4) matched control 16+: 원값 전체가 보이는 합성 2자리 장면 — 같은 기기/극성 대역. 좁은=양성 상자 그대로,
   넓은=25% 확장. 두 뷰 모두 원값 식별 가능해야 control.
5) 모든 크롭에 리더 실제 crop_loader_path 텐서 SHA·활성 획 좌표·경계 위치 기록. 익명 대조 큐(16~24).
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
from candidate_paths_smoke import IN_SIZE, crop_loader_path, set_deterministic
import synth_panel as synth

HERE = Path(__file__).resolve().parent
EXPAND = 0.25                                   # Codex 지시 — 상하·좌우 25% 확장
QUEUE_SEED = 20261214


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


def stroke_bbox(stroke_plane, ids):
    m = np.isin(stroke_plane, ids)
    if not m.any():
        return None
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def expand_box(box, frac, shape):
    w, h = box[2] - box[0], box[3] - box[1]
    return [max(0, box[0] - w * frac), max(0, box[1] - h * frac),
            min(shape[1], box[2] + w * frac), min(shape[0], box[3] + h * frac)]


def strokes_in_box(sp, box):
    H, W = sp.shape
    yy, xx = np.mgrid[0:H, 0:W]
    m = (sp > 0) & (xx >= box[0]) & (xx < box[2]) & (yy >= box[1]) & (yy < box[3])
    return int(m.sum())


def slot_strokes_in_box(sp, slot_ids, box):
    H, W = sp.shape
    yy, xx = np.mgrid[0:H, 0:W]
    inside = (xx >= box[0]) & (xx < box[2]) & (yy >= box[1]) & (yy < box[3])
    return {ch: int(((np.isin(sp, ids)) & inside).sum()) for ch, ids in slot_ids}


def panel_img(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def denorm(t):
    return np.clip(np.round((np.asarray(t) + 0.5) * 255), 0, 255).astype(np.uint8)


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

    pool = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    train = [r for r in pool if r["split"] == "train"]

    # ── 1) incomplete 후보: 29차 절단 재계산 — '통째 누락'이 되도록 슬롯 경계 밖으로 절단 ──
    # 29차 상자(bb[2]-2)는 문자와 2px 겹쳐 획 흔적이 남는다(Codex 눈검 "일부 획 흔적"과 일치) —
    # 이번 판은 그 문자의 슬롯 bbox 밖에서 잘라 완전히 사라지게 하고, 25% 확장에서 다시 보이는지 잰다.
    incomplete = []
    ignored = Counter()
    for sc in p29["scenes"]:
        seed = sc["seed"]
        o = render_like_pool(seed)
        gray = np.ascontiguousarray(o["panel"])
        assert hashlib.sha256(gray.tobytes()).hexdigest() == sc["gray_sha256"], seed
        sp = o["stroke_plane"]
        shape = gray.shape
        slots = [(e["ch"], e["ids"]) for e in o["stroke_registry"]]
        for cut in sc["cuts"]:
            ch = cut["digit"]
            sb = next((bb for c2, bb in [(e2[0], stroke_bbox(sp, e2[1])) for e2 in slots] if c2 == ch), None)
            if sb is None:
                ignored["no_slot_bbox"] += 1
                continue
            # 완전 탈락 절단: 좌절단은 그 문자의 오른쪽 끝(sb[2])+1(슬롯 밖), 우절단은 왼쪽 끝(sb[0])-1
            if cut["side"] == "left":
                narrow = [sb[2] + 1, sc["band_box"][1], sc["band_box"][2], sc["band_box"][3]]
            else:
                narrow = [sc["band_box"][0], sc["band_box"][1], sb[0] - 1, sc["band_box"][3]]
            narrow = [max(0, narrow[0]), max(0, narrow[1]), min(shape[1], narrow[2]), min(shape[0], narrow[3])]
            wide = expand_box(narrow, EXPAND, shape)
            ns = slot_strokes_in_box(sp, slots, narrow)
            ws_ = slot_strokes_in_box(sp, slots, wide)
            fully_missing = [c2 for c2, n in ns.items() if n == 0]
            visible_in_wide = [c2 for c2 in fully_missing if ws_.get(c2, 0) > 0]
            if fully_missing and visible_in_wide:
                nc, wc = crop_loader_path(gray, narrow), crop_loader_path(gray, wide)
                incomplete.append(dict(seed=seed, value=sc["value"], profile=sc["profile"], inverted=sc["inverted"],
                                       narrow=narrow, wide=wide, missing_digits=fully_missing,
                                       wide_visible=visible_in_wide, depth=cut["depth"], side=cut["side"],
                                       narrow_sha=tensor_sha(nc) if nc is not None else None,
                                       wide_sha=tensor_sha(wc) if wc is not None else None,
                                       sc29_idx=sc["idx"], cut_digit=ch))
            elif fully_missing:
                ignored["missing_but_not_in_wide"] += 1
            else:
                ignored["partial_trace"] += 1
    print(f"incomplete candidates {len(incomplete)} ignored {dict(ignored)}", flush=True)

    # ── 2) matched control 16+: 원값 전체가 보이는 2자리 합성 — 같은 기기/극성 대역 ──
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
        band = quad_aabb(o["quad"])
        wide = expand_box(band, EXPAND, gray.shape)
        slots = [(e["ch"], e["ids"]) for e in o["stroke_registry"]]
        ns, ws_ = slot_strokes_in_box(sp, slots, band), slot_strokes_in_box(sp, slots, wide)
        if all(v > 0 for v in ns.values()) and all(v > 0 for v in ws_.values()):
            controls.append(dict(seed=r["seed"], value=r["value"], profile=r["profile"], inverted=bool(r["inverted"]),
                                 narrow=band, wide=wide, missing_digits=[], wide_visible=[],
                                 narrow_sha=tensor_sha(crop_loader_path(gray, band)) if crop_loader_path(gray, band) is not None else None,
                                 wide_sha=tensor_sha(crop_loader_path(gray, wide)) if crop_loader_path(gray, wide) is not None else None))
            cprof[key] += 1
    print(f"controls {len(controls)} strata {len(cprof)}", flush=True)

    # ── 3) 익명 대조 큐 — [A 좁은 | B 넓은] 쌍, 리더 실제 144×96 ──
    qdir = out / "queue"
    qdir.mkdir()
    public, sealed, items = [], [], []
    entries = ([("incomplete", e) for e in incomplete] + [("control", c) for c in controls])
    rng.shuffle(entries)
    entries = entries[:24]
    for kind, e in entries:
        o = render_like_pool(e["seed"])
        gray = np.ascontiguousarray(o["panel"])
        sp = o["stroke_plane"]
        narrow_crop = crop_loader_path(gray, e["narrow"])
        wide_crop = crop_loader_path(gray, e["wide"])
        tiles = []
        for cr in (narrow_crop, wide_crop):
            tiles.append(panel_img(denorm(cr)) if cr is not None else np.full((IN_SIZE, 624, 3), 40, np.uint8))
        hmax = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, hmax - t.shape[0]), (0, 0), (0, 0)), constant_values=40) for t in tiles]
        row_img = np.hstack([tiles[0], np.full((hmax, 4, 3), 90, np.uint8), tiles[1]])
        items.append(dict(kind=kind, img=row_img, e=e,
                          narrow_sha=tensor_sha(narrow_crop) if narrow_crop is not None else None,
                          wide_sha=tensor_sha(wide_crop) if wide_crop is not None else None))
    for n, it in enumerate(items, 1):
        anon = f"v{n:03d}"
        png = qdir / f"{anon}.png"
        if not cv2.imwrite(str(png), it["img"]):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        e = it["e"]
        sealed.append(dict(anon=anon, kind=it["kind"], seed=e["seed"], value=e["value"], profile=e["profile"],
                           inverted=e["inverted"], missing_digits=e.get("missing_digits", []),
                           wide_visible=e.get("wide_visible", []),
                           narrow_box=[round(v, 1) for v in e["narrow"]], wide_box=[round(v, 1) for v in e["wide"]],
                           narrow_sha=it["narrow_sha"], wide_sha=it["wide_sha"],
                           visual_fields_to_fill=dict(narrow_readable=None, wide_readable=None,
                                                      missing_digit_visible_in_wide=None)))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")

    res = dict(scope="2-view 검증 파일럿 — 좁은(A) 대 좁은+확장(B) 크롭, 합성, 학습 없음 (30차)", device=dev, gate=gate,
               design=dict(expand=EXPAND, note="B 뷰 = 같은 절단 중심·상하좌우 25% 확장(별도 채널). 좁은 패널에서 통째 누락된 숫자가 넓은 패널에서 보이는 경우만 incomplete 후보 — 넓은 패널에도 없으면 ignore. crop-only CTC 빈 라벨은 승인되지 않음(이 파일럿은 증거만)."),
               incomplete=dict(n=len(incomplete), ignored=dict(ignored)),
               controls=dict(n=len(controls), strata=len(cprof)),
               rows=incomplete + controls,
               queue=dict(public_rows=len(public), by_kind=dict(Counter(it["kind"] for it in items)),
                          public_sha256=sha_file(qdir / "manifest_public.json"), sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                          note="한 줄 = [A 좁은 크롭 | B 넓은(25% 확장) 크롭] — 리더 실제 144×96. 봉인에 누락/보이는 숫자·박스·SHA·눈검 필드."),
               followup=dict(option="B 뷰 별도 유효성 head + 기존 CTC 고정(파일럿 후보 — 실행은 승인 뒤)"),
               environment=dict(python=platform.python_version(), device=dev),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)),
                                  pilot29_json_sha256=sha_file(args.pilot29 / "incomplete_crop_pilot.json"),
                                  pool_json_sha256=sha_file(args.pool / "pool.json")),
               not_claimed=["재학습(승인 전 금지)", "crop-only CTC 빈 라벨 자료", "앱·학습 규약 변경", "protected/real 사용"])
    (out / "two_view_pilot.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), incomplete=len(incomplete), controls=len(controls),
                          ignored=dict(ignored), queue=len(public), by_kind=res["queue"]["by_kind"],
                          sha256=sha_file(out / "two_view_pilot.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
