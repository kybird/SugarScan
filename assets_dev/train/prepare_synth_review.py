"""Publish saved synthetic diagnostic artifacts in webtool.py's read-only corpus viewer."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DIAG = HERE / "_diag"
REVIEW = HERE / "synth_review_local"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(corpus, rows):
    path = REVIEW / corpus / "manifest.jsonl"
    with path.with_suffix(".tmp").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    path.with_suffix(".tmp").replace(path)
    print(f"{corpus}: {len(rows)}")


def export_boards(corpus, sources, caption):
    images = REVIEW / corpus / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in sources:
        sealed = {r["anon"]: r for r in read_json(source / "manifest_sealed.json")["rows"]}
        for entry in read_json(source / "manifest_public.json")["rows"]:
            key = entry["anon_id"]
            src = source / f"{key}.png"
            if hashlib.sha256(src.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Review image hash mismatch: {src}")
            with Image.open(src) as im:
                w, h = im.size
            shutil.copyfile(src, images / src.name)
            label, profile, note = caption(sealed[key])
            rows.append(dict(id=key, label=label, profile=profile, w=w, h=h, review_note=note))
    save_manifest(corpus, rows)


def shift_caption(row):
    return (
        row["outcome"],
        row["profile"],
        f'A 이동 전 | B 실험 옵션 적용 | 픽셀 차이 ×8 · seed {row["seed"]} · 대비 {row["c_deg"]:.3f}',
    )


def expansion_caption(row):
    return (
        row["value"],
        row["profile"],
        "좁은 크롭 | 좌우 각각 +25% | +50% | +75% · " + row["kind"],
    )


def pair_caption(row):
    return (
        f'{row["cut"]["value"]} → {row["visible"]} / 정상 {row["normal"]["value"]}',
        f'{row["split"]} · {row["stratum"]}',
        "절단 좁게 | 절단 +75% | 정상 좁게 | 정상 +75%",
    )


def targeted_pair_caption(row):
    if row["kind"] == "stress":
        angle = row.get("angle")
        angle_text = f" · {angle:.1f}°" if angle is not None else ""
        reason = {
            "middle_digit_sliced_both_sides": "가운데 자리까지 잘림",
            "match_cap": "크기·중심 불일치",
            "normal_no_candidate": "정상 후보 없음",
            "cut_band_clipped": "밴드 프레임 이탈",
        }.get(row["reason"], "매칭 실패")
        return row["value"], f'{row["split"]} · 실패 사례', f"원본 | 절단 시도 | 넓은 크롭 · {reason}{angle_text}"
    return (
        f'{row["cut_value"]} → {row["visible"]} / 정상 {row["visible"]}',
        f'{row["split"]} · {row["pair_kind"]}',
        f'절단 좁게 | 절단 +75% | 정상 좁게 | 정상 +75% · {row["angle_cut"]:.1f}°',
    )


def export_full_frames():
    corpus = "20-가로이동-합성원본"
    source = DIAG / "shift_pool_20261124"
    images = REVIEW / corpus / "images"
    images.mkdir(parents=True, exist_ok=True)
    shifted = [row for row in read_json(source / "pool.json")["rows"] if row["shift"]]
    sample = [row for row in shifted if row["c_deg"] < 0.40]
    for profile in sorted({row["profile"] for row in shifted}):
        regular = sorted(
            (row for row in shifted if row["profile"] == profile and row["c_deg"] >= 0.40),
            key=lambda row: row["c_deg"],
        )
        if regular:
            sample.extend(regular[i] for i in np.linspace(0, len(regular) - 1, min(16, len(regular)), dtype=int))
    rows = []
    with np.load(source / "pool_grays.npz") as grays:
        for row in sample:
            gray = grays[f'g{row["i"]:04d}']
            if list(gray.shape) != row["gray_hw"] or hashlib.sha256(gray.tobytes()).hexdigest() != row["gray_sha256"]:
                raise ValueError(f'Frame mismatch: seed {row["seed"]}')
            h, w = gray.shape
            key = f'seed-{row["seed"]}'
            Image.fromarray(gray).save(images / f"{key}.png")
            rows.append(dict(
                id=key, label=row["value"], profile=row["profile"], w=w, h=h,
                box=row["gt_box_orig"], inverted=row["inverted"],
                review_note=f'이동 적용 원본 · {row["shift"]["x_px_native"]}px · 대비 {row["c_deg"]:.3f}',
            ))
    save_manifest(corpus, rows)


if __name__ == "__main__":
    shift = DIAG / "pilot_shift_x_20261124_v6"
    export_boards("19-가로이동-전후", [shift / "grid", shift / "grid_supplement_lowc"], shift_caption)
    export_full_frames()
    export_boards("33-크롭-확장비교", [DIAG / "two_view_xexp_33_20261125" / "queue"], expansion_caption)
    export_boards("34-절단과-정상-비교", [DIAG / "pairs_34_20261125" / "queue"], pair_caption)
    round35 = DIAG / "pairs_35_20261125" / "qa" / "queue"
    if round35.is_dir():
        export_boards("35-저대비와-고각도-비교", [round35], targeted_pair_caption)
