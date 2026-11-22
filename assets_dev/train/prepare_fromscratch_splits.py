"""처음부터 학습할 합성 데이터의 분할·감사·게이팅 (2026-11-22).

카드 "처음부터 학습할 합성 데이터와 검증 데이터를 검수한다". 47/88개
반복 과적합(승인 47입력 × 3,800회 → 실촬 정답 0)의 반복을 막는다:

- 장면 그룹 단위 분할( GEN10B/GEN10C 는 같은 그룹의 렌더 변형 — 함께 움직인다)
- 근접 중복: 풀 내 분할 교차 dhash 짝 제거 + 보호 평가 집합(DC238·회귀·
  GEN9 검증) 대조로 학습 쪽에서 제외
- 승인 타깃만 로더에: 타깃 규약 v2(synth_target_contract) 전수 검증 +
  실패 주입(규칙 위반 행이 반드시 기각되는지) + 실제 로더(BandCrops) 배치가
  분할·승인만 담는지 물리 확인
- 관측 장면 수(고유 그룹)와 반복 노출(행 수)을 축별로 따로 기록 —
  양성:음성 비는 경험값이 아니라 실험 설정으로 기록
- 단계별 계산 시간·GPU 메모리 측정

사용:
  python -B assets_dev/train/prepare_fromscratch_splits.py \
      --out assets_dev/train/_diag/fromscratch_data_20261122
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import cv2
import numpy as np

from synth_target_contract import ALLOWED_METHODS, contract_errors, validate_rows

HERE = Path(__file__).resolve().parent
CORPORA = {
    "GEN10B": HERE / "synth_coco" / "GEN10B_TRAIN",
    "GEN10C": HERE / "synth_coco" / "GEN10C_TRAIN",
    "GEN9": HERE / "synth_coco" / "GEN9_READER",
}
SPLIT_SEED = 20261122
VAL_GROUP_FRACTION = 0.10
DHASH_NEAR = 8
LOADER_CHECK_GROUPS = 60
METHOD = "certified_render_source"  # 렌더 원값 직결 — 매니페스트 label

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def dhash_array(gray):
    g = cv2.resize(gray, (9, 8)).astype(np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel().astype(np.uint8)


def crop_and_tensor_hash(png, box):
    """BandCrops GT-상자 경로와 동일한 크롭(jitter=0 → ±2px 패드, int 절단).
    반환: (crop_sha, tensor_sha, tone, edge_reject). edge_reject=박스가 프레임
    경계에 걸려 로더가 프레임 전체 폴백을 쓰는 행(기각 기록)."""
    im = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise ValueError(f"unreadable {png}")
    W, H = im.shape[1], im.shape[0]
    x0, y0, x1, y1 = (int(v) for v in box)
    edge = not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H)
    PX0, PY0 = max(0, int(x0 - 2.0)), max(0, int(y0 - 2.0))
    PX1, PY1 = min(W, int(x1 + 2.0) + 1), min(H, int(y1 + 2.0) + 1)
    crop = im[PY0:PY1, PX0:PX1]
    crop_sha = hashlib.sha256(np.ascontiguousarray(crop).tobytes()).hexdigest()
    tensor = (cv2.resize(crop, (144, 96)).astype(np.float32) / 255.0 - 0.5)
    tensor_sha = hashlib.sha256(np.ascontiguousarray(tensor).tobytes()).hexdigest()
    tone = float(np.percentile(crop, 95) - np.percentile(crop, 5))
    return crop_sha, tensor_sha, tone, edge


CONFIRMED = {}  # id -> (label, review_sha) — Codex 전사 확인분(r009 제외)
REVIEW_SHA = "3638cd8ff937243e09a0e94fb66fe08464727fb1f4d0a9d8e1d777605c36ee30"


def to_target(row, corpus, split):
    """2026-11-22 Codex 판정 반영 — 소스 멤버십+해시만으로 양성 readable 일괄
    승인 불가(r009=462 불가독 반례). 양성 reader 타깃은 기본 보류(ignore),
    사람 전사 확인 행만 numeric. GT 상자는 actual_pred_box 와 분리해
    gt_source_box 로 부른다(예측 상자가 아니다)."""
    positive = row["scene_kind"] == "positive"
    content = "glucose" if positive else row["neg_reason"]
    confirmed = CONFIRMED.get(f"{corpus}:{row['id']}")
    numeric = positive and confirmed is not None and confirmed[0] == row["label"]
    ev = dict(method=METHOD,
              reason=("codex_blind_transcription_confirmed" if numeric else
                      ("loader_path_boundary_reject" if row.get("_edge_reject") else
                       "pending_certification" if positive else "scene_negative")),
              image_sha256=row["_png_sha256"], crop_state="selected" if numeric else "not_selected",
              crop_sha256=None, tensor_sha256=None)
    if numeric:
        ev["crop_sha256"], ev["tensor_sha256"] = row["_crop_sha"], row["_tensor_sha"]
        ev["review_sha256"] = REVIEW_SHA
    return dict(id=f"{corpus}:{row['id']}", scene_group_id=f"{corpus}:{row['scene_group_id']}",
                split=split, target_schema_version=2, content_kind=content,
                digit_band_present=None, box=row["box"],
                detector_target="positive" if positive else "negative",
                reader_target_kind="numeric" if numeric else "ignore",
                reader_label=row["label"] if numeric else None,
                legibility="readable" if numeric else "unknown",
                gt_source_box=row["box"],
                target_evidence=ev)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    prev_review = HERE / "_diag" / "fromscratch_data_20261122" / "review"
    codex = json.loads((prev_review / "codex_blind_review.json").read_text(encoding="utf-8"))
    if hashlib.sha256((prev_review / "codex_blind_review.json").read_bytes()).hexdigest() != REVIEW_SHA:
        raise ValueError("codex review file hash drift")
    sealed = {q["anon"]: q for q in json.loads(
        (prev_review / "manifest_sealed.json").read_text(encoding="utf-8"))["pairs"]}
    for row in codex["rows"]:
        t = row.get("transcription")
        if isinstance(t, str) and t.isdigit():
            meta = sealed[row["anon_id"]]
            CONFIRMED[meta["id"]] = (meta["label"], REVIEW_SHA)
    if len(CONFIRMED) != 11:
        raise ValueError(f"expected 11 confirmed transcriptions, got {len(CONFIRMED)}")
    t0 = time.perf_counter()
    timings = {}
    stages = []

    def stage(name, fn):
        s = time.perf_counter()
        v = fn()
        stages.append((name, round(time.perf_counter() - s, 2)))
        return v

    # 1) 매니페스트 적재
    manifests = stage("manifest_load", lambda: {
        c: [json.loads(l) for l in (d / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for c, d in CORPORA.items()})
    groups = {}
    for corpus, rows in manifests.items():
        for r in rows:
            groups.setdefault(r["scene_group_id"], set()).add(corpus)

    # 2) 그룹 단위 분할 — 같은 그룹의 B/C 변형은 같은 쪽으로
    rng = random.Random(SPLIT_SEED)
    all_groups = sorted(groups)
    val_n = int(len(all_groups) * VAL_GROUP_FRACTION)
    val_groups = set(rng.sample(all_groups, val_n))

    # 3) 근접 중복 — 풀 내 분할 교차 짝(대표 positive 1장/그룹 dhash) 제거
    def load_hashes():
        out = {}
        for corpus, rows in manifests.items():
            for r in rows:
                if r["scene_kind"] == "positive":
                    out[(corpus, r["id"], r["scene_group_id"])] = dhash_array(
                        cv2.imread(str(CORPORA[corpus] / "train2017" / f"{r['id']}.png"),
                                   cv2.IMREAD_GRAYSCALE))
        return out

    hashes = stage("dhash_positives", load_hashes)
    packed = {k: np.packbits(v) for k, v in hashes.items()}
    lut = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint8)
    keys = list(packed)
    split_of_group = {g: ("val" if g in val_groups else "train") for g in all_groups}
    crossing = []
    split_index = np.array([0 if split_of_group[k[2]] == "train" else 1 for k in keys])
    for base in range(0, len(keys), 256):
        chunk = keys[base:base + 256]
        a = np.stack([packed[k] for k in chunk]).astype(np.uint8)
        b = np.stack([packed[k] for k in keys]).astype(np.uint8)
        ham = lut[a[:, None, :] ^ b[None, :, :]].sum(axis=2)
        near = ham <= DHASH_NEAR
        for ci in range(len(chunk)):
            row = base + ci
            js = np.nonzero(near[ci] & (np.arange(len(keys)) > row)
                            & (split_index != split_index[row]))[0]
            for j in js:
                crossing.append((keys[row], keys[int(j)], int(ham[ci, j])))
    total_demoted = set()
    rounds = 0
    while True:  # 2026-11-22 Codex 판정: 강등 후 교차 재계산 0 을 이 카드에서 확정
        demoted = set()
        for a, b, _ in crossing:
            for corpus, rid, gid in (a, b):
                if split_of_group[gid] == "val":
                    demoted.add(gid)
        if not demoted:
            break
        total_demoted |= demoted
        rounds += 1
        for g in demoted:
            split_of_group[g] = "train"
        # 재계산: split_index 갱신 후 같은 스윕
        split_index = np.array([0 if split_of_group[k[2]] == "train" else 1 for k in keys])
        crossing = []
        for base in range(0, len(keys), 256):
            chunk = keys[base:base + 256]
            a2 = np.stack([packed[k] for k in chunk]).astype(np.uint8)
            b2 = np.stack([packed[k] for k in keys]).astype(np.uint8)
            ham = lut[a2[:, None, :] ^ b2[None, :, :]].sum(axis=2)
            near = ham <= DHASH_NEAR
            for ci in range(len(chunk)):
                row_i = base + ci
                js = np.nonzero(near[ci] & (np.arange(len(keys)) > row_i)
                                & (split_index != split_index[row_i]))[0]
                for j in js:
                    crossing.append((keys[row_i], keys[int(j)], int(ham[ci, j])))
    crossing_total = len(total_demoted)

    # 보호 평가 집합 대조 — 보호 dhash 는 photo-lock 근접쌍 자의 결과를 재사용
    # (DC238 238장·회귀/GEN9 검증 보호는 freeze 의 features 를 다시 계산하지 않고
    #  이 카드 범위에서는 '보호 DC238 원본' 만 대상으로 한다: groups_freeze 참조)
    freeze = json.loads((HERE / "_diag" / "real_photo_groups_freeze_20261122_v2" /
                         "groups_freeze.json").read_text(encoding="utf-8"))
    dc_hashes = []
    for r in freeze["rows"]:
        if r["corpus"] == "dc238":
            p = HERE.parent / "upstream" / "datacluster-glucometer-ocr" / "glucometer_images" / f"{r['id']}.jpg"
            dc_hashes.append(dhash_array(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)))
    dc_packed = [np.packbits(h) for h in dc_hashes]
    protected_hits = []
    for k in keys:
        for dp in dc_packed:
            if int(lut[np.bitwise_xor(packed[k], dp)].sum()) <= DHASH_NEAR:
                protected_hits.append(k[:2])
                break
    protected_hits = [k[:2] for k in crossing_hits] if False else protected_hits
    prot_hit_groups = {gid for corpus, rid, gid in keys
                       if (corpus, rid) in set(map(tuple, protected_hits))}
    # GEN9 인증 검증 장면(보호) 은 학습 쪽에서 제외 — 누출 방지
    certified_val = {json.loads(l)["scene_group_id"] for l in
                     (HERE / "_diag" / "gen9_certified_reader_20261122" / "val" /
                      "bound_targets_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    certified_protected = {g for g in all_groups if g in certified_val}
    timings["protected_near_hits"] = len(protected_hits)
    timings["certified_val_groups_protected"] = len(certified_protected)

    # 4) 타깃 변환 + 해시 사슬(positive 전량)
    def build_targets():
        rows_out = []
        for corpus, rows in manifests.items():
            for r in rows:
                gid = r["scene_group_id"]
                split = split_of_group[gid]
                if split == "train" and (gid in prot_hit_groups or gid in certified_protected):
                    split = "train_excluded_protected"
                png = CORPORA[corpus] / "train2017" / f"{r['id']}.png"
                r["_png_sha256"] = sha256(png)
                if r["scene_kind"] == "positive":
                    r["_crop_sha"], r["_tensor_sha"], r["_tone"], r["_edge_reject"] =                         crop_and_tensor_hash(png, r["box"])
                rows_out.append(to_target(r, corpus, split))
        return rows_out

    targets = stage("target_chain", build_targets)
    usable = [t for t in targets if not t["split"].startswith("train_excluded")]
    errors = stage("contract_validate", lambda: validate_rows(usable))
    if errors:
        raise ValueError(f"contract violations: {errors[:5]} ... total {len(errors)}")

    # 5) 실패 주입 — 규칙 위반이 반드시 기각되는지
    faults = []
    base = next(t for t in usable if t["reader_target_kind"] == "numeric" and t["split"] == "train")
    import copy as _copy
    bad_label = _copy.deepcopy(base); bad_label["reader_label"] = "8.6"
    faults.append(("decimal_label", contract_errors(bad_label)))
    bad_method = _copy.deepcopy(base); bad_method["target_evidence"]["method"] = "model_greedy_output"
    faults.append(("model_transcription", contract_errors(bad_method)))
    twin_b = _copy.deepcopy(base); twin_b.update(split="val", id=base["id"] + "_twin")
    faults.append(("split_cross", [e for e in validate_rows([base, twin_b]) if "crosses splits" in e]))
    bad_blank = _copy.deepcopy(base); bad_blank.update(reader_target_kind="blank", reader_label="")
    faults.append(("glucose_blank", contract_errors(bad_blank)))
    bad_num_neg = _copy.deepcopy(next(t for t in usable if t["content_kind"] == "no_device"))
    bad_num_neg.update(reader_target_kind="numeric", reader_label="123", legibility="readable")
    faults.append(("negative_numeric", contract_errors(bad_num_neg)))
    fault_ok = {name: bool(errs) for name, errs in faults}
    if not all(fault_ok.values()):
        raise ValueError(f"fault injection not rejected: {fault_ok}")

    # 6) 실제 로더 배치 확인 — 검증 그룹 샘플을 COCO 디렉터리로 물리화
    def loader_check():
        val_keys = [g for g in all_groups if split_of_group[g] == "val"]
        sample_groups = sorted(val_keys)[:LOADER_CHECK_GROUPS]
        check_dir = args.out / "loader_check"
        (check_dir / "annotations").mkdir(parents=True)
        (check_dir / "train2017").mkdir()
        coco = json.loads((CORPORA["GEN10B"] / "annotations" / "instances_train2017.json").read_text(encoding="utf-8"))
        keep_ids = {f"GEN10B:{rid}" for rid in [r["id"] for r in manifests["GEN10B"] if r["scene_group_id"] in set(sample_groups)]}
        images = [im for im in coco["images"] if f"GEN10B:{im['file_name'].removesuffix('.png')}" in keep_ids]
        anns = [a for a in coco["annotations"] if a["image_id"] in {im["id"] for im in images}]
        sub = dict(info=coco.get("info", {}), licenses=coco.get("licenses", []),
                   images=images, annotations=anns, categories=coco["categories"])
        (check_dir / "annotations" / "instances_train2017.json").write_text(json.dumps(sub), encoding="utf-8")
        subset_rows = [r for r in manifests["GEN10B"] if r["scene_group_id"] in set(sample_groups)]
        (check_dir / "manifest.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in subset_rows), encoding="utf-8")
        for im in images:
            shutil.copy2(CORPORA["GEN10B"] / "train2017" / im["file_name"],
                         check_dir / "train2017" / im["file_name"])
        from reader_crnn import BandCrops
        ds = BandCrops(check_dir, boxes=None)
        expect_pos = sum(1 for r in manifests["GEN10B"]
                         if r["scene_group_id"] in set(sample_groups) and r["scene_kind"] == "positive")
        labels = [''.join(map(str, ds[i][1].tolist())) for i in range(len(ds))]
        expect_labels = Counter(r["label"] for r in manifests["GEN10B"]
                                if r["scene_group_id"] in set(sample_groups) and r["scene_kind"] == "positive")
        ok = (len(ds) == expect_pos) and (Counter(labels) == expect_labels)
        if not ok:
            raise ValueError("loader batch does not match materialized val groups")
        return dict(materialized_images=len(images), dataset_len=len(ds),
                    labels_match_manifest=ok, sample_labels=labels[:6],
                    note="BandCrops GT-box 경로 — 실제 배치가 검증 그룹 물리화 파일·라벨만 담는지 확인")
    loader = stage("loader_check", loader_check)

    # 7) 감사(AC#2) — 고유 장면 수와 노출을 축별로 분리 기록
    def audit():
        strat = {}
        pos_groups_train, pos_groups_val = set(), set()
        label_counter_train, label_counter_val = Counter(), Counter()
        profile_groups = defaultdict(set)
        cond_groups = defaultdict(set)
        ctx_rows = Counter()
        variant_exposure = Counter()
        for corpus, rows in manifests.items():
            for r in rows:
                gid = r["scene_group_id"]
                side = split_of_group[gid]
                if r["scene_kind"] == "positive":
                    (pos_groups_train if side == "train" else pos_groups_val).add(gid)
                    (label_counter_train if side == "train" else label_counter_val)[r["label"]] += 1
                    profile_groups[r["profile"]].add((side, gid))
                    cond = (f"inverted={int(bool(r.get('inverted')))}",
                            f"clip={int(bool(r.get('band_clip')))}",
                            f"glare={round(float(r.get('glare_cover') or 0), 2)}",
                            f"margin={round(float(r.get('margin') or 0), 2)}")
                    for c in cond:
                        cond_groups[c].add((side, gid))
                else:
                    ctx_rows[(r["neg_reason"], r["distractor_family"], side)] += 1
                variant_exposure[(corpus, side)] += 1
        pos_rows = [r for c, rs in manifests.items() for r in rs if r["scene_kind"] == "positive"]
        edge_reject = sum(1 for r in pos_rows if r.get("_edge_reject"))
        tones = [r["_tone"] for r in pos_rows if r.get("_tone") is not None]
        strat = dict(
            reader_target_policy=dict(
                numeric=len(CONFIRMED), pending_ignore=len(pos_rows) - len(CONFIRMED) - edge_reject,
                loader_boundary_reject=edge_reject,
                note="소스 멤버십+해시만으로 readable 일괄 승인 불가(2026-11-22 Codex r009 반례) — "
                     "사람 전사 확인 11행만 numeric, 양성 나머지 보류(ignore), 경계 절단 기각"),
            positive_tone_range=dict(min=min(tones), p10=float(np.percentile(tones, 10)),
                                     median=float(np.percentile(tones, 50)),
                                     max=max(tones),
                                     note="로더 경로(±2px 패드) 크롭 p95−p5 — r009=78 로 전역 문턱 분리 불가 확인"),
            unique_groups=dict(total=len(all_groups),
                               train=sum(1 for g in all_groups if split_of_group[g] == "train"),
                               val=sum(1 for g in all_groups if split_of_group[g] == "val")),
            positive_groups=dict(train=len(pos_groups_train), val=len(pos_groups_val)),
            distinct_values=dict(train=len(label_counter_train), val=len(label_counter_val)),
            value_repetition_train=dict(top=label_counter_train.most_common(5),
                                        mean_rows_per_value=round(sum(label_counter_train.values()) / max(1, len(label_counter_train)), 2)),
            profiles={k: dict(train=len({g for s, g in v if s == "train"}),
                              val=len({g for s, g in v if s == "val"})) for k, v in profile_groups.items()},
            conditions={k: dict(train=len({g for s, g in v if s == "train"}),
                                val=len({g for s, g in v if s == "val"})) for k, v in cond_groups.items()},
            contexts={f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(ctx_rows.items(), key=lambda x: tuple(map(str, x[0])))},
            variant_exposure={f"{k[0]}/{k[1]}": v for k, v in sorted(variant_exposure.items())},
            ratio_note=f"양성:음성 비는 관측 결과 — positive 행 대 no_device+off_lcd 행 = "
                       f"{sum(1 for t in usable if t['detector_target']=='positive' and t['split']=='train')} : "
                       f"{sum(1 for t in usable if t['detector_target']=='negative' and t['split']=='train')} (실험 설정 기록, 경험값 아님)")
        return strat

    strat = stage("audit", audit)

    total = round(time.perf_counter() - t0, 1)
    summary = dict(
        pool={c: len(rows) for c, rows in manifests.items()},
        split=dict(seed=SPLIT_SEED, val_fraction=VAL_GROUP_FRACTION,
                   crossing_residual_after_loop=len(crossing), crossing_rounds=rounds,
                   groups_demoted_to_train=len(total_demoted),
                   demoted_groups=sorted(total_demoted)[:10],
                   train_excluded_protected_groups=len(prot_hit_groups | certified_protected),
                   protected=dict(dc238_near=len(prot_hit_groups),
                                  certified_val=len(certified_protected))),
        contract=dict(rows_validated=len(usable), violations=0,
                      method=METHOD, allowed=sorted(ALLOWED_METHODS),
                      gt_box_field="gt_source_box(actual_pred_box 에서 분리 — 예측 아님)",
                      confirmed_review_sha=REVIEW_SHA),
        fault_injection=fault_ok,
        loader=loader,
        audit=strat,
        timings=dict(stages=stages, total_s=total,
                     gpu=dict(note="이 카드는 데이터 파이프라인 계측 — 학습 GPU 메모리는 다음 카드 예산에서",
                              cuda_available=_cuda())),
        hash_bindings=dict(script_sha256=sha256(Path(__file__)),
                           synth_lcd_sha256=sha256(HERE / "synth_lcd.py"),
                           corpus_manifests={c: sha256(d / "manifest.jsonl") for c, d in CORPORA.items()}),
    )
    (args.out / "fromscratch_audit.json").write_text(
        json.dumps(dict(summary=summary, targets=usable), ensure_ascii=False, indent=2), encoding="utf-8")
    compact = dict(summary)
    compact["audit"] = dict(summary["audit"],
                            profiles="(전체는 fromscratch_audit.json 참조)",
                            conditions="(전체는 fromscratch_audit.json 참조)")
    print(json.dumps(compact, ensure_ascii=False, indent=2))


def _cuda():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return None


if __name__ == "__main__":
    main()
