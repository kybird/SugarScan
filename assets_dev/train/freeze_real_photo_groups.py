"""실사진 평가 사진 목록·촬영·기기 그룹 동결 (2026-11-22).

카드 "평가 사진의 출처와 촬영 그룹을 고정한다"(마일스톤: 합성 학습으로
실촬 혈당값 판독을 재설계한다). 실촬은 관찰·평가 전용이다.

DC238(CC0)과 Datumo(공개본) 전량을 '개발' 역할로 동결하고 사진별 원본
SHA-256·기기 키·촬영 세션 프록시·근접 중복 클러스터를 남긴다. 독립 최종
평가 사진은 존재하지 않는다 — 대체 목록을 만들지 않고 부재를 기록한다
(카드 Notes. 보고서 docs/reports/real-photo-groups-freeze-20261122.md).

재사용 규칙(두 벌이 되면 그룹이 갈라진다):
- dhash·세션 런(같은 batch 내 연속 번호+같은 reading)·근접 판정 해밍 8:
  audit_split_leakage.py
- 기기 정체성 brand+model+variant: build_device_split.py device_key
- DC238 원본 해시 대조: frozen_dc238_20261121/photo-lock.json

사용:
  python -B assets_dev/train/freeze_real_photo_groups.py \
      --out assets_dev/train/_diag/real_photo_groups_freeze_20261122/groups_freeze.json
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from audit_split_leakage import DATUMO, dhash

HERE = Path(__file__).resolve().parent
DC_IMG = HERE.parent / "upstream" / "datacluster-glucometer-ocr" / "glucometer_images"
DC_LABELS = HERE / "dc238_labels.jsonl"
PHOTO_LOCK = HERE / "_diag" / "frozen_dc238_20261121" / "photo-lock.json"
DEVICE_LABELS = HERE / "device_labels.jsonl"
GT_CORRECTIONS = HERE / "gt_corrections.jsonl"
BAND_EXCLUDED = HERE / "band_label_excluded.jsonl"
BAND_BOXES = HERE / "band_boxes.jsonl"
ROBOFLOW_IMG = HERE.parent / "upstream" / "roboflow-glucometer-images"
ROBOFLOW_AMTKM = HERE.parent / "upstream" / "roboflow-glucometer-amtkm" / "Glucometer.coco.zip"
DHASH_NEAR = 8  # audit_split_leakage 와 같은 값


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def rows_of(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8-sig").splitlines() if l.strip()]


def exif_datetime(path):
    try:
        ex = Image.open(path).getexif()
    except Exception:
        return None
    return ex.get(36867) or ex.get(306)


def photo_meta(path):
    with Image.open(path) as im:
        size = im.size
    return dict(sha256=sha256(path), bytes=Path(path).stat().st_size,
                width=size[0], height=size[1], exif_datetime=exif_datetime(path))


def device_key(row):
    """build_device_split.device_key 규칙 — print/rotation 은 정체성이 아니다."""
    return "|".join(p.strip() for p in (row["brand"], row["model"], row["variant"]))


class Union:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def join(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def near_pairs(hashes):
    """전체쌍 dhash 해밍. 반환: (히스토그램 dict 0..DHASH_NEAR, ≤4 쌍 목록, ids, Union).

    해밍 ≤8 쌍은 '시각 근접쌍' 신호다(audit_split_leakage 와 같은 문턱). 연쇄
    성분(connected component)은 비슷한 구도의 사슬이지 중복 선언이 아니므로
    그 이름으로만 쓴다. 동일 촬영 후보 큐는 더 강한 문턱(≤4)으로 낸다.
    """
    ids = sorted(hashes)
    packed = {i: np.packbits(hashes[i]) for i in ids}
    lut = np.array([bin(v).count("1") for v in range(256)], dtype=np.uint8)
    n = len(ids)
    hist = Counter()
    strong = []
    union = Union(n)
    for base in range(0, n, 128):
        chunk = ids[base:base + 128]
        a = np.stack([packed[i] for i in chunk]).astype(np.uint8)
        b = np.stack([packed[i] for i in ids]).astype(np.uint8)
        ham = lut[a[:, None, :] ^ b[None, :, :]].sum(axis=2)
        for ci in range(len(chunk)):
            for j in range(n):
                if j <= base + ci:
                    continue
                h = int(ham[ci, j])
                if h <= DHASH_NEAR:
                    hist[h] += 1
                    union.join(base + ci, j)
                    if h <= 4:
                        strong.append((ids[base + ci], ids[j], h))
    return dict(hist), sorted(strong, key=lambda p: p[2]), ids, union


def dc238_rows():
    labels = {r["id"].split("/", 1)[1]: r for r in rows_of(DC_LABELS)}
    lock = json.loads(PHOTO_LOCK.read_text(encoding="utf-8"))
    photos = {p["id"].split("/", 1)[1]: p for p in lock["photos"]}
    out = []
    for stem in sorted(labels):
        path = DC_IMG / f"{stem}.jpg"
        meta = photo_meta(path)
        if meta["sha256"] != photos[stem]["image_sha256"]:
            raise ValueError(f"DC238 photo-lock hash mismatch: {stem}")
        label = labels[stem]
        out.append(dict(corpus="dc238", id=stem, role="dev", **meta,
                        session_key=(meta["exif_datetime"][:13] if meta["exif_datetime"] else None),
                        filename_day=stem[:8],
                        device_key=None, device_status=photos[stem]["device"],
                        human_tags=photos[stem].get("human_tags", []),
                        gt_value=label["value"], gt_status=("human" if label["value"] is not None else "unknown-skipped")))
    return out


def datumo_rows():
    device = {r["id"]: r for r in rows_of(DEVICE_LABELS)}
    readings = {r["id"]: r["reading"] for r in rows_of(DATUMO / "labels.jsonl")}
    for r in rows_of(GT_CORRECTIONS):
        readings[r["id"]] = r["corrected"]
    excluded = {r["id"]: r for r in rows_of(BAND_EXCLUDED)}
    band_labeled = {r["id"] for r in rows_of(BAND_BOXES)}
    if set(readings) - set(device) or set(device) - set(readings) != {"glucose_batch1/2431"}:
        raise ValueError("datumo label/device id sets differ from the frozen expectation")
    out = []
    for cid in sorted(device, key=lambda i: (i.split("/")[0], int(i.split("/")[1]))):
        path = DATUMO / "extracted" / "TILDE" / f"{cid}.jpg"
        row = device[cid]
        meta = photo_meta(path)
        reading = readings.get(cid)
        out.append(dict(corpus="datumo", id=cid, role="dev", **meta,
                        session_key=(meta["exif_datetime"][:13] if meta["exif_datetime"] else None),
                        device_key=device_key(row) if row.get("status") == "identified" else None,
                        device_status=row.get("status"),
                        gt_value=int(reading) if isinstance(reading, int) else
                                 (int(reading) if str(reading).isdigit() else None),
                        gt_status=("excluded" if cid in excluded else
                                   "human" if reading is not None else "unknown-no-reading"),
                        excluded_reason=excluded[cid]["reason"] if cid in excluded else None,
                        band_labeled=cid in band_labeled))
    # reading 런 — audit_split_leakage 규칙(같은 batch 내 연속 번호+같은 보정 reading).
    # 세션 키는 EXIF 시각(date-hour)이고 이 런은 보조 신호로만 남긴다.
    corrected = {r["id"]: str(r["gt_value"]) if r["gt_value"] is not None else None for r in out}
    run_id, cur_run, prev = {}, 0, None
    for r in out:
        batch, num = r["id"].split("/")
        num = int(num)
        if prev is not None:
            pb, pn = prev["id"].split("/")
            if pb == batch and num == int(pn) + 1 and corrected[r["id"]] == corrected[prev["id"]]:
                run_id[r["id"]] = run_id[prev["id"]]
                prev = r
                continue
        cur_run += 1
        run_id[r["id"]] = f"{batch}#r{cur_run:04d}"
        prev = r
    for r in out:
        r["reading_run"] = run_id[r["id"]]
    return out


def roboflow_counts():
    """SPEC §3 로 평가·측정에서 배제된 외부 소스 — 목록에 넣지 않고 존재만 기록."""
    splits = {}
    for split in ("train", "valid"):
        d = json.loads((ROBOFLOW_IMG / "extracted" / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        splits[f"roboflow-glucometer-images/{split}"] = len(d["images"])
    with zipfile.ZipFile(ROBOFLOW_AMTKM) as z:
        for name in ("train", "valid", "test"):
            d = json.loads(z.read(f"{name}/_annotations.coco.json"))
            splits[f"roboflow-glucometer-amtkm/{name}"] = len(d["images"])
    return splits


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dc = dc238_rows()
    dt = datumo_rows()
    all_rows = dc + dt

    # 근접쌍(dhash) — 코퍼스 구분 없이 전체 쌍에서 잡는다
    hashes = {}
    for r in all_rows:
        path = (DC_IMG / f"{r['id']}.jpg") if r["corpus"] == "dc238" else (
            DATUMO / "extracted" / "TILDE" / f"{r['id']}.jpg")
        h = dhash(path)
        if h is not None:
            hashes[r["id"]] = h
    hist, strong_pairs, ids, union = near_pairs(hashes)
    component_of = {ids[k]: f"vis{union.find(k):04d}" for k in range(len(ids))}
    for r in all_rows:
        r["dhash8_component"] = component_of.get(r["id"])
    component_sizes = Counter(component_of.values())
    exact_dupes = Counter(r["sha256"] for r in all_rows)
    exact_dup_groups = [[r["id"] for r in all_rows if r["sha256"] == k]
                        for k, v in exact_dupes.items() if v > 1]
    strong_ids = sorted({p[0] for p in strong_pairs} | {p[1] for p in strong_pairs})
    queue = [dict(id_a=a, id_b=b, hamming=h,
                  corpus_a=next(r["corpus"] for r in all_rows if r["id"] == a),
                  corpus_b=next(r["corpus"] for r in all_rows if r["id"] == b))
             for a, b, h in strong_pairs]
    cross_sha_overlap = len({r["sha256"] for r in dc} & {r["sha256"] for r in dt})
    dc_name_mismatch = [r["id"] for r in dc
                        if r["exif_datetime"] and r["exif_datetime"][:10].replace(":", "") != r["filename_day"]]

    # reading 런 가정 검증(audit_split_leakage 방식): 런 내 인접쌍 vs 무작위쌍 해밍
    def ham(a, b):
        return int(np.bitwise_xor(hashes[a], hashes[b]).sum())
    run_index = {}
    for r in dt:
        run_index.setdefault(r["reading_run"], []).append(r["id"])
    intra = [ham(a, b) for run in run_index.values() for a, b in zip(run, run[1:])
             if a in hashes and b in hashes]
    rng = np.random.RandomState(0)
    pool = sorted(hashes)
    inter = []
    for _ in range(len(intra) * 3):
        x, y = rng.choice(len(pool), 2, replace=False)
        inter.append(ham(pool[x], pool[y]))

    device_counts = Counter(r["device_key"] for r in dt if r["device_key"])
    dc238_sessions = Counter(r["session_key"] for r in dc if r["session_key"])
    datumo_sessions = Counter(r["session_key"] for r in dt if r["session_key"])
    summary = dict(
        totals=dict(dc238=len(dc), datumo=len(dt), all=len(all_rows)),
        roles=dict(dev=len(all_rows), final_independent=0,
                   note="DC238·Datumo 전량은 개발에 반복 사용됐다(정본 보고서의 사용 이력). "
                        "독립 최종 평가 사진은 없다 — 대체 목록을 만들지 않았다."),
        gt_status=dict(Counter(r["gt_status"] for r in all_rows)),
        dc238_gt=dict(Counter(r["gt_status"] for r in dc)),
        datumo_gt=dict(Counter(r["gt_status"] for r in dt)),
        datumo_band_labeled=sum(1 for r in dt if r.get("band_labeled")),
        datumo_device=dict(n_identified=sum(1 for r in dt if r["device_key"]),
                           distinct_device_keys=len(device_counts),
                           largest=dict(device_counts.most_common(5)),
                           single_photo_keys=sum(1 for v in device_counts.values() if v == 1)),
        dc238_device=dict(all_unknown=not any(r["device_key"] for r in dc),
                          note="DC238 은 기기 출처 불명(전장 unknown) — 고유 기기로 세지 않는다"),
        sessions=dict(
            key="EXIF DateTimeOriginal/DateTime 의 date-hour(없으면 null)",
            dc238=dict(with_exif=sum(1 for r in dc if r["exif_datetime"]),
                       session_hours=len(dc238_sessions),
                       largest=dict(dc238_sessions.most_common(5)),
                       filename_vs_exif_date_mismatch=len(dc_name_mismatch),
                       filename_vs_exif_mismatch_ids=dc_name_mismatch),
            datumo=dict(with_exif=sum(1 for r in dt if r["exif_datetime"]),
                        without_exif=sum(1 for r in dt if not r["exif_datetime"]),
                        session_hours=len(datumo_sessions),
                        largest=dict(datumo_sessions.most_common(5)),
                        reading_runs=len(run_index),
                        reading_run_sizes=dict(Counter(len(v) for v in run_index.values())))),
        near_pairs=dict(
            hamming_histogram_le8=dict(sorted(hist.items())),
            pairs_le4=len(strong_pairs),
            pairs_le4_distinct_photos=len(strong_ids),
            dhash8_components_ge2=sum(1 for v in component_sizes.values() if v >= 2),
            dhash8_largest_components=sorted(
                (v for v in component_sizes.values() if v >= 2), reverse=True)[:10],
            caveat="dhash≤8 성분은 시각 유사 사슬이지 중복 선언이 아니다. "
                   "동일 촬영 후보는 ≤4 쌍 큐(queue_le4)로 별도 제공.",
            exact_sha_duplicate_groups=len(exact_dup_groups),
            exact_sha_duplicate_ids=exact_dup_groups,
            cross_corpus_sha_overlap=cross_sha_overlap),
        reading_run_assumption_check=dict(
            intra_adjacent_mean=float(np.mean(intra)) if intra else None,
            intra_adjacent_p90=float(np.percentile(intra, 90)) if intra else None,
            random_pairs_mean=float(np.mean(inter)) if inter else None,
            n_intra=len(intra)),
        excluded_external_sources=dict(counts=roboflow_counts(),
            policy="SPEC §3 — 학습·검증·측정 기준 전 구간 배제(2026-09-17 사람 결정). 값 정답 라벨 없음."),
    )
    result = dict(summary=summary,
                  queue_le4=queue,
                  hash_bindings=dict(
                      dc238_labels_sha256=sha256(DC_LABELS),
                      photo_lock_sha256=sha256(PHOTO_LOCK),
                      datumo_labels_sha256=sha256(DATUMO / "labels.jsonl"),
                      device_labels_sha256=sha256(DEVICE_LABELS),
                      gt_corrections_sha256=sha256(GT_CORRECTIONS),
                      band_excluded_sha256=sha256(BAND_EXCLUDED),
                      band_boxes_sha256=sha256(BAND_BOXES),
                      script_sha256=sha256(Path(__file__)),
                      dhash_source_sha256=sha256(HERE / "audit_split_leakage.py")),
                  rows=all_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    compact = dict(summary)
    compact["near_pairs"] = dict(
        summary["near_pairs"],
        exact_sha_duplicate_ids=f"{len(exact_dup_groups)} groups",
        dhash8_largest_components=summary["near_pairs"]["dhash8_largest_components"][:5])
    compact["sessions"] = dict(
        compact["sessions"],
        datumo=dict(compact["sessions"]["datumo"],
                    reading_run_sizes=dict(compact["sessions"]["datumo"]["reading_run_sizes"])),
    )
    print(json.dumps(compact, ensure_ascii=False, indent=2, default=dict))


if __name__ == "__main__":
    main()
