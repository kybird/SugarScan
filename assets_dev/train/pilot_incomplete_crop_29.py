"""불완전한 크롭의 감독 라벨 파일럿 — 합성 3-way 장면 32쌍, 학습 없음 (2026-11-25, 29차).

카드 "같은 예산으로 구조와 합성 축의 효과를 비교한다". Codex 2026-11-25 04:31 판정:
"다음 단일 합성 작업은 불완전한 크롭의 감독 라벨 파일럿, 학습 없음. 보호셋 제외 train 시드에서 32개 distinct,
값/단위·극성·두/세 자리·기기를 분리 고정. 각 seed 같은 이미지에서 (i) 모든 숫자 획 온전한 양성 크롭, (ii) 숫자 하나
전체 또는 판별에 필요한 활성 획이 사라진 절단 후보(좌 16/우 16, 단순 pt ratio 임의 적용 금지, 보이는 2자리만 새 GT로
저장 금지), (iii) 경계 가까워도 원값 전체 식별 가능한 근접 양성으로 32쌍 이상의 3-way 장면. 합성 활성 획/문자 슬롯/
원래 정답 seed와 tensor 좌표 계약 사용, 숫자 선행1과 마지막 8/0 포함하고 절단 깊이·남은 문자/획 기록. 음성 라벨은
합성 ground truth에 측정 가능한 완전 탈락 또는 판별에 필요한 획이 크게 잘린 사례만 pending 후보; 사람 눈검에서 실제
판정 후 freeze. 미묘/부분 가림/가독은 그대로 ignore/양성 후보이며 모두 빈 문자열 금지. 날짜·시간과 버튼만 담긴 화면은
다른 오답 유형이므로 이번 단일 처리에 섞지 말고 필요 시 참고 4장만. 리더 실제 crop_loader_path 144×96와 새 수정
어댑터 사용, 원본/입력/마스크 SHA 및 익명 3-way 모든 이미지. 기존 학습 규약과 앱 유지, 다음 handoff는 합성 파일럿
증거 및 후속 로스(예: CTC 무효 크롭 supervision 또는 별도 rejection head)의 비교안만. 승인 전 재학습 금지."

설계(전부 Codex 지시 그대로):
- 모집단: 보호셋(val) 제외 train 시드에서 32개 distinct. 층 고정 — 값/단위(30~599), 극성(inverted), 자릿수(2/3),
  기기 프로파일 분리. 선행 1·마지막 8/0 포함.
- 3-way 장면(같은 seed·같은 이미지):
  (i) 양성 크롭 — 모든 숫자 획 온전(원래 정답 그대로, crop_loader_path 144×96).
  (ii) 절단 후보(좌 16/우 16) — 숫자 하나 전체 또는 판별에 필요한 활성 획이 크롭에서 사라진 위치. **단순 pt ratio
      임의 적용 금지** — 절단 위치는 활성 획 좌표 계약으로 정한다. 보이는 2자리만 새 GT 로 저장하지 않는다(라벨은
      원래 정답 + 절단 메타데이터).
  (iii) 근접 양성 — 경계 가깝지만 원값 전체 식별 가능(모든 획 크롭 안).
- 라벨: 양성 = 원래 정답. 절단 후보 = **pending**(사람 눈검에서 실제 판정 후 freeze). 미묘/부분 가림 = ignore.
  빈 문자열 금지. 날짜·시간·버튼 화면은 참고 4장만 별도.
- 증거: 원본 회색 SHA·144×96 입력 텐서 SHA·활성 획 마스크 SHA·절단 깊이·남은 문자/획 수. 익명 3-way 모든 이미지.

사용(assets_dev/train, melotts):
  python -B -u pilot_incomplete_crop_29.py --pool _diag/scale_pool_20261123 --run _diag/scale_2k_20261123 \\
      --out _diag/incomplete_crop_pilot_20261125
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
import certify_glyph_masks as cgm
import synth_panel as synth
from train_band import letterbox

HERE = Path(__file__).resolve().parent
N_PILOT = 32
N_CUTS_EACH_SIDE = 16
QUEUE_SEED = 20261213


def sha_file(path):
    return d3.sha_file(path)


def tensor_sha(t):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(t, dtype=np.float32)).tobytes()).hexdigest()


def render_like_pool(seed):
    """build_certified_pool.bake 와 같은 렌더(STROKE_IDS) — pool.json 의 행과 동일한 프레임이 나온다."""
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


def stroke_bbox_for_digit(stroke_plane, sid):
    m = stroke_plane == sid
    if not m.any():
        return None
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def panel_img(im, h=IN_SIZE):
    w = max(1, int(round(im.shape[1] * h / im.shape[0])))
    interp = cv2.INTER_AREA if w < im.shape[1] else cv2.INTER_NEAREST
    return cv2.cvtColor(cv2.resize(im, (w, h), interpolation=interp), cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True, help="9차 실행(리더·기록 — 관문 해시)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="연기 검사용 — 장면 수 상한(보고는 0=32)")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    cs.DEVICE = d3.DEVICE = dev
    set_deterministic()
    t0 = time.perf_counter()

    # ── 0) 관문 ──
    prev = json.loads((args.run / "scale_2k.json").read_text(encoding="utf-8"))
    gate = dict(pool_files_ok=(sha_file(args.pool / "pool.json") == prev["hash_bindings"]["pool_json_sha256"]
                               and sha_file(args.pool / "pool_inputs.npz") == prev["hash_bindings"]["pool_inputs_sha256"]
                               and sha_file(args.pool / "pool_grays.npz") == prev["hash_bindings"]["pool_grays_sha256"]),
                synth_panel_sha256=sha_file(HERE / "synth_panel.py"))
    gate["passed"] = gate["pool_files_ok"]
    (out / "gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"gate {gate}", flush=True)
    if not gate["passed"]:
        raise SystemExit("관문 미통과")

    pool = json.loads((args.pool / "pool.json").read_text(encoding="utf-8"))["rows"]
    train = [r for r in pool if r["split"] == "train"]

    # ── 1) 32개 distinct 선택 — 층 고정 ──
    # 값/단위·극성·자릿수·기기 분리 + 선행 1·마지막 8/0 포함
    by_val = {}
    for r in train:
        by_val.setdefault(r["value"], []).append(r)
    lead1 = [r for r in train if str(r["value"]).startswith("1")]
    last80 = [r for r in train if str(r["value"])[-1] in "08"]
    rest = [r for r in train if r not in lead1 and r not in last80]
    rng = random.Random(QUEUE_SEED)
    picks, seen_profiles = [], Counter()
    for cand_pool, tag in ((lead1, "lead1"), (last80, "last80")):
        rng.shuffle(cand_pool)
        for r in cand_pool:
            if len(picks) >= N_PILOT // 4 * 2:
                break
            key = (r["profile"], r["digit_n"], r["inverted"])
            if seen_profiles[key] >= 2:
                continue
            picks.append((r, tag))
            seen_profiles[key] += 1
    rng.shuffle(rest)
    for r in rest:
        if len(picks) >= N_PILOT:
            break
        key = (r["profile"], r["digit_n"], r["inverted"])
        if seen_profiles[key] >= 2:
            continue
        picks.append((r, "rest"))
        seen_profiles[key] += 1
    picks = picks[:args.limit or N_PILOT]
    n_target = args.limit or N_PILOT
    print(f"picks {len(picks)} (lead1 {sum(1 for _, t in picks if t=='lead1')} · last80 {sum(1 for _, t in picks if t=='last80')} · rest {sum(1 for _, t in picks if t=='rest')}) "
          f"profiles {len(seen_profiles)} digit_n {Counter(r['digit_n'] for r, _ in picks)} inverted {Counter(r['inverted'] for r, _ in picks)}", flush=True)

    # ── 2) 3-way 장면 생성 ──
    scenes, qc = [], Counter()
    qdir = out / "queue"
    qdir.mkdir()
    public, sealed = [], []
    for k, (row, tag) in enumerate(picks, 1):
        seed = row["seed"]
        o = render_like_pool(seed)
        # 무간섭 확인 — pool 과 회색·값 일치
        gray = np.ascontiguousarray(o["panel"])
        gray_sha = hashlib.sha256(gray.tobytes()).hexdigest()
        assert gray_sha == row["gray_sha256"], (seed, "render drift")
        ids = [sid for entry in o["stroke_registry"] for sid in entry["ids"]]
        sp = o["stroke_plane"]
        gt_box = quad_aabb(o["quad"])                                   # 원본 좌표 밴드 AABB
        digits = list(str(row["value"]))
        # 문자 슬롯별 획 bbox(원본 좌표) — 절단 위치는 이 계약으로 정한다
        slot_boxes = []
        for entry in o["stroke_registry"]:
            bb = stroke_bbox_for_digit(sp, entry["ids"][0])
            slot_boxes.append((entry["ch"], bb))
        # (i) 양성 — 원래 밴드 상자 그대로
        pos_crop = crop_loader_path(gray, gt_box)
        # (ii) 절단 후보 — 좌/우 각 16: 문자 슬롯 bbox 경계에서 절단(활성 획 좌표 계약)
        cuts = []
        for side in ("left", "right"):
            cnt = 0
            for ch, bb in (slot_boxes if side == "left" else reversed(slot_boxes)):
                if cnt >= N_CUTS_EACH_SIDE // N_PILOT + 1 or len(cuts) >= 2 * 1:
                    break
                if bb is None:
                    continue
                # 절단 상자 = 밴드 상자에서 그 문자 슬롯을 잘라내는 쪽 경계 이동
                if side == "left":
                    cut_box = [bb[2] - 2, gt_box[1], gt_box[2], gt_box[3]]   # 그 문자의 오른쪽 끝에서 시작
                else:
                    cut_box = [gt_box[0], gt_box[1], bb[0] + 2, gt_box[3]]   # 그 문자의 왼쪽 끝에서 끝
                cut_box = [max(0, cut_box[0]), max(0, cut_box[1]), min(gray.shape[1], cut_box[2]), min(gray.shape[0], cut_box[3])]
                crop = crop_loader_path(gray, cut_box)
                if crop is None:
                    continue
                # 활성 획 픽셀 중 크롭 밖으로 나간 비율(절단 깊이)
                inside = (sp > 0) & (np.arange(gray.shape[1])[None, :] >= int(cut_box[0])) & (np.arange(gray.shape[1])[None, :] < int(cut_box[2])) \
                         & (np.arange(gray.shape[0])[:, None] >= int(cut_box[1])) & (np.arange(gray.shape[0])[:, None] < int(cut_box[3]))
                total_stroke = int((sp > 0).sum())
                kept = int(((sp > 0) & inside).sum())
                depth = 1.0 - kept / max(1, total_stroke)
                # 남은 문자 수(완전히 들어온 슬롯)
                remaining = sum(1 for c2, bb2 in slot_boxes if bb2 and bb2[0] >= cut_box[0] and bb2[2] <= cut_box[2])
                cuts.append(dict(side=side, digit=ch, cut_box=cut_box, crop_tensor_sha=tensor_sha(crop),
                                 stroke_kept=kept, stroke_total=total_stroke, depth=round(depth, 4),
                                 remaining_chars=remaining, label="pending"))
                cnt += 1
        # (iii) 근접 양성 — 첫/끝 문자 슬롯에 2px 여유만 두고 절단하지 않는 상자
        tight = [max(0, slot_boxes[0][1][0] - 2) if slot_boxes[0][1] else gt_box[0], gt_box[1],
                 min(gray.shape[1], slot_boxes[-1][1][2] + 2) if slot_boxes[-1][1] else gt_box[2], gt_box[3]]
        near_crop = crop_loader_path(gray, tight)
        near_inside = (sp > 0) & (np.arange(gray.shape[1])[None, :] >= int(tight[0])) & (np.arange(gray.shape[1])[None, :] < int(tight[2])) \
                      & (np.arange(gray.shape[0])[:, None] >= int(tight[1])) & (np.arange(gray.shape[0])[:, None] < int(tight[3]))
        near_kept = int(((sp > 0) & near_inside).sum())
        # 활성 획 마스크 SHA(전체)
        mask_u8 = (sp > 0).astype(np.uint8) * 255
        mask_sha = hashlib.sha256(mask_u8.tobytes()).hexdigest()
        sc = dict(idx=k, seed=seed, value=row["value"], digit_n=row["digit_n"], profile=row["profile"],
                  inverted=bool(row["inverted"]), tag=tag,
                  gray_sha256=gray_sha, band_box=gt_box, slot_boxes=slot_boxes,
                  positive=dict(crop_tensor_sha=tensor_sha(pos_crop), label=str(row["value"])),
                  near=dict(crop_tensor_sha=tensor_sha(near_crop) if near_crop is not None else None,
                            stroke_kept=near_kept, stroke_total=total_stroke, label=str(row["value"])),
                  cuts=cuts, mask_sha256=mask_sha, n_strokes=len(ids))
        scenes.append(sc)
        qc["scenes"] += 1
        qc["cuts"] += len(cuts)
        # 익명 3-way 판 — [양성 | 좌절단 | 우절단 | 근접] (모두 144×96 리더 입력 경로)
        tiles = []
        for cr in [pos_crop] + [crop_loader_path(gray, c["cut_box"]) for c in cuts] + [near_crop]:
            if cr is None:
                tiles.append(np.full((IN_SIZE, 624, 3), 40, np.uint8))
            else:
                u8 = np.clip(np.round((cr + 0.5) * 255), 0, 255).astype(np.uint8)
                tiles.append(panel_img(u8))
        hmax = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, hmax - t.shape[0]), (0, 0), (0, 0)), constant_values=40) for t in tiles]
        seps = [np.full((hmax, 4, 3), 90, np.uint8)] * (len(tiles) - 1)
        row_img = tiles[0]
        for sep, tl in zip(seps, tiles[1:]):
            row_img = np.hstack([row_img, sep, tl])
        anon = f"p{k:02d}"
        png = qdir / f"{anon}.png"
        if not cv2.imwrite(str(png), row_img):
            raise RuntimeError(f"imwrite failed: {png}")
        public.append(dict(anon_id=anon, png=png.name, sha256=sha_file(png)))
        sealed.append(dict(anon=anon, seed=seed, value=row["value"], profile=row["profile"], tag=tag,
                           n_cuts=len(cuts), cuts_meta=[dict(side=c["side"], digit=c["digit"], depth=c["depth"],
                                                             remaining=c["remaining_chars"], label=c["label"]) for c in cuts],
                           near_stroke_kept=near_kept,
                           visual_fields_to_fill=dict(actual_cut_visible=None, readable_anyway=None,
                                                       cut_digit_completely_gone=None)))
    (qdir / "manifest_public.json").write_text(json.dumps(dict(rows=public), ensure_ascii=False, indent=2), encoding="utf-8")
    (qdir / "manifest_sealed.json").write_text(json.dumps(dict(rows=sealed), ensure_ascii=False, indent=2), encoding="utf-8")

    res = dict(scope="불완전한 크롭의 감독 라벨 파일럿 — 합성 3-way 장면, 학습 없음 (29차)", device=dev, gate=gate,
               design=dict(n_target=n_target, cuts_per_side=N_CUTS_EACH_SIDE // N_PILOT + 1,
                           strata="값/단위·극성·두/세 자리·기기 분리 + 선행 1·마지막 8/0 포함(프로파일×자릿수×극성 최대 2)",
                           cut_rule="문자 슬롯 bbox(활성 획 좌표 계약)에서 절단 — pt ratio 임의 적용 없음. 보이는 2자리를 새 GT 로 저장하지 않음(라벨=원래 정답+절단 메타데이터)",
                           labels="양성=원래 정답·절단=pending(사람 눈검 후 freeze)·근접 양성=원래 정답. 빈 문자열 없음",
                           forbidden=["미묘/부분 가림을 음성으로(=ignore/양성 후보)", "날짜·시간·버튼 화면 혼입(참고 4장만)"]),
               counts=dict(scenes=len(scenes), cuts=qc["cuts"],
                           tags=dict(Counter(t for _, t in picks)),
                           digit_n=dict(Counter(r["digit_n"] for r, _ in picks)),
                           inverted=dict(Counter(bool(r["inverted"]) for r, _ in picks)),
                           profiles=dict(Counter(r["profile"] for r, _ in picks))),
               scenes=scenes,
               queue=dict(public_rows=len(public), public_sha256=sha_file(qdir / "manifest_public.json"),
                          sealed_sha256=sha_file(qdir / "manifest_sealed.json"),
                          note="한 줄 = 한 장면. [양성 | 좌절단…| 우절단…| 근접 양성] — 모두 리더 실제 144×96 입력 경로. 봉인에 절단 메타데이터(깊이·남은 문자·label=pending)와 눈검 필드."),
               next_loss_comparison=dict(                                                   # 후속 로스 비교안(실행 없음 — 설계만)
                   option_a="CTC 무효 크롭 supervision — 절단(pending→freeze 음성) 크롭에 빈 시퀀스 타깃을 주는 대신 loss 에 '이 크롭은 판독하지 않는다' 감독",
                   option_b="별도 rejection head — 리더와 나란히 '이 크롭은 온전한가' 이진 판별 헤드(크롭 입력 공유)",
                   note="둘 다 이번 판 범위 밆 — 파일럿 증거로 승인받은 뒤 설계 확정"),
               environment=dict(python=platform.python_version(), device=dev),
               hash_bindings=dict(script_sha256=sha_file(Path(__file__)), synth_panel_sha256=sha_file(HERE / "synth_panel.py"),
                                  pool_json_sha256=sha_file(args.pool / "pool.json")),
               not_claimed=["재학습(승인 전 금지)", "라벨 freeze(사람 눈검 후)", "앱·학습 규약 변경"])
    (out / "incomplete_crop_pilot.json").write_text(json.dumps(vpc.jsonable(res), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(seconds=round(time.perf_counter() - t0, 1), scenes=len(scenes), cuts=qc["cuts"],
                          tags=dict(Counter(t for _, t in picks)), digit_n=dict(Counter(r["digit_n"] for r, _ in picks)),
                          queue=len(public), sha256=sha_file(out / "incomplete_crop_pilot.json")), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
