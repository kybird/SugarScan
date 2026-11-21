"""Build an immutable-source review queue and original-scale crop evidence.

  python -B assets_dev/train/audit_corpus_visibility.py --out <NEW-DIR>
Geometry is only queue selection. Unknown rows are not relabeled from geometry,
glyph scores, model predictions, or the renderer's intended numeric value.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]


def crop(image, box):
    h, w = image.shape
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, round(box[2])), min(h, round(box[3]))
    return image[y0:y1, x0:x1].copy()


def thumb(image, w, h):
    canvas = np.full((h, w), 245, np.uint8)
    ratio = min(w/image.shape[1], h/image.shape[0])
    p = cv2.resize(image, (max(1, round(image.shape[1]*ratio)), max(1, round(image.shape[0]*ratio))))
    y, x = (h-p.shape[0])//2, (w-p.shape[1])//2
    canvas[y:y+p.shape[0], x:x+p.shape[1]] = p
    return canvas


def apply_review(out, annotations):
    report = json.loads((out / "inventory.json").read_text(encoding="utf-8"))
    queue = rows(out / "review_queue.jsonl")
    labels = rows(annotations)
    by = {(r["corpus"], r["id"]): r for r in queue}
    assert len(labels) == len({(r["corpus"], r["id"]) for r in labels})
    for p, expected in report["source_sha256"].items():
        assert sha(Path(p)) == expected, "source manifest/crops changed"
    for r in queue:
        assert sha(Path(r["image_path"])) == r["image_sha256"], "source image changed"
        r["target_schema_version"] = 2
        r["candidate_only"] = True
        r["eligible_for_training"] = False
        r["requires_independent_review"] = True
    for label in labels:
        r = by[(label["corpus"], label["id"])]
        assert label["image_sha256"] == r["image_sha256"]
        assert label["manifest_crop_sha256"] == r["manifest_crop_sha256"]
        assert label["legibility"] in ("readable", "unreadable", "unknown")
        r.update(review_status="visual_triage", legibility=label["legibility"])
        r["observed_text"] = label.get("observed_text")
        r["target_evidence"] = {"method": "Codex visual triage, non-blind contact sheet plus original-scale crop",
            "model_prediction_is_gt": False, "reason": label["reason"],
            "image_sha256": r["image_sha256"], "manifest_crop_sha256": r["manifest_crop_sha256"],
            "date": "2026-11-20", "independent_value_verification": False}
        # Conservative proposed targets are separate from approved training GT.
        r["candidate_reader_target_kind"] = "numeric" if label["legibility"] == "readable" else "ignore"
        r["candidate_reader_label"] = label.get("observed_text") if label["legibility"] == "readable" else None
    destination = out / "reviewed_sidecar.jsonl"
    with destination.open("x", encoding="utf-8") as f:
        for r in queue:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = collections.Counter(r["legibility"] for r in labels)
    summary = {"queued": len(queue), "visually_triaged": len(labels), "triage_legibility": dict(counts),
               "unreviewed": len(queue)-len(labels), "approved_training_labels": 0,
               "source_integrity": "PASS", "model_predictions_used_as_truth": False}
    (out / "review_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def verify(out):
    inv = json.loads((out / "inventory.json").read_text(encoding="utf-8"))
    queue = rows(out / "review_queue.jsonl")
    reviewed = rows(out / "reviewed_sidecar.jsonl")
    assert len(queue) == len(reviewed) == inv["queue_n"]
    assert {(r["corpus"], r["id"]) for r in queue} == {(r["corpus"], r["id"]) for r in reviewed}
    for corpus, summary in inv["corpora"].items():
        assert sum(r["corpus"] == corpus and r["digit_aabb_outside"] for r in reviewed) == summary["outside_n"]
    assert all(not r["eligible_for_training"] for r in reviewed)
    assert all(not r["target_evidence"]["model_prediction_is_gt"] for r in reviewed)
    assert all(set(r["predicted_crops"]) == {"ps10b_det_neg25", "ps10d_det640"}
               for r in reviewed if r["corpus"] == "GEN9_READER")
    for p, expected in inv["source_sha256"].items():
        assert sha(Path(p)) == expected
    for r in reviewed:
        assert sha(Path(r["image_path"])) == r["image_sha256"]
        assert sha(Path(r["manifest_crop_path"])) == r["manifest_crop_sha256"]
        for crop_info in r["predicted_crops"].values():
            if crop_info["pred"]:
                assert sha(Path(crop_info["crop_path"])) == crop_info["crop_sha256"]
    print(json.dumps({"invariants": "PASS", "queue_n": len(queue),
        "visual_triage_n": sum(r["review_status"] == "visual_triage" for r in reviewed),
        "approved_training_labels": 0}, indent=2))


def blind(out):
    reviewed = rows(out / "reviewed_sidecar.jsonl")
    folder = out / "blind_reader_crops"
    folder.mkdir(exist_ok=False)
    public, sealed = [], []
    for r in reviewed:
        if r["review_status"] != "visual_triage" or r["legibility"] != "readable":
            continue
        for model, c in r["predicted_crops"].items():
            if not c["pred"]:
                continue
            assert sha(Path(c["crop_path"])) == c["crop_sha256"]
            token = hashlib.sha256((r["corpus"] + r["id"] + model).encode()).hexdigest()[:16]
            image = cv2.imread(c["crop_path"], cv2.IMREAD_GRAYSCALE)
            image = cv2.resize(image, (144, 96), interpolation=cv2.INTER_LINEAR)
            target = folder / (token + ".png")
            cv2.imwrite(str(target), image)
            public.append({"token": token, "path": str(target), "sha256": sha(target)})
            sealed.append({"token": token, "corpus": r["corpus"], "id": r["id"], "model": model,
                "expected_legacy": r["legacy_label"], "nonblind_observed": r["observed_text"],
                "crop_source_sha256": c["crop_sha256"], "image_source_sha256": r["image_sha256"]})
    public.sort(key=lambda r: r["token"])
    (out / "blind_manifest.json").write_text(json.dumps(public, indent=2), encoding="utf-8")
    (out / "blind_key.json").write_text(json.dumps(sealed, indent=2), encoding="utf-8")
    print(json.dumps({"blind_n": len(public), "public_manifest": str(out / "blind_manifest.json"),
        "sealed_key_do_not_show_to_reviewer": str(out / "blind_key.json"),
        "scope": "GEN9 actual predicted crops resized144x96 without random augmentation; GEN10B detector corpus has no reader crop mapping"}, indent=2))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--annotations", type=Path)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--blind", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    if args.verify:
        verify(out)
        return
    if args.blind:
        blind(out)
        return
    if args.annotations:
        apply_review(out, args.annotations)
        return
    out.mkdir(parents=True, exist_ok=False)
    (out / "detail").mkdir()
    cv2.setNumThreads(1)
    crop_maps = {n: {r["file_name"]: r for r in rows(ROOT / "band_out" / (n + "_crops.jsonl"))}
                 for n in ("ps10b_det_neg25", "ps10d_det640")}
    report = {"source_sha256": {}, "corpora": {}, "selection": [],
              "policy": "geometry selects candidates; no automatic legibility GT"}
    queue, tiles = [], []
    for corpus in ("GEN10B_TRAIN", "GEN9_READER"):
        root = ROOT / "synth_coco" / corpus
        manifest = root / "manifest.jsonl"
        before = sha(manifest)
        report["source_sha256"][str(manifest)] = before
        positives = [r for r in rows(manifest) if r["has_band"]]
        outside, inside = [], []
        strata = collections.Counter()
        for r in positives:
            b = r["digit_box"]
            over = max(0, -b[0]) + max(0, -b[1]) + max(0, b[2]-r["w"]+1) + max(0, b[3]-r["h"]+1)
            r = {**r, "overflow_px": over}
            (outside if over else inside).append(r)
            strata[(r["profile"], "wide_frame" if r["w"] > r["h"] else "portrait_frame", r["inverted"])] += 1
        # Six out-of-frame examples: 3 greatest geometry excursions + 3 hash-selected.
        selected = []
        reasons = {}
        def add(candidates, count, reason):
            for r in candidates:
                if r["id"] in reasons:
                    continue
                selected.append(r)
                reasons[r["id"]] = reason
                count -= 1
                if count == 0:
                    break
        add(sorted(outside, key=lambda r: (-r["overflow_px"], r["id"])), 3, "largest_digit_aabb_excursion")
        add(sorted(outside, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest()), 3, "hash_selected_outside")
        # Six in-frame examples: diagnostics select, never determine truth.
        for inv in (False, True):
            add(sorted([r for r in inside if r["inverted"] == inv], key=lambda r: (r["glyph_plane_check"], r["id"])),
                1, "low_glyph_check_inverted" if inv else "low_glyph_check_normal")
        for wide in (False, True):
            add(sorted([r for r in inside if (r["w"] > r["h"]) == wide], key=lambda r: (-r.get("glare_cover", 0), r["id"])),
                1, "high_glare_wide_frame" if wide else "high_glare_portrait_frame")
        add(sorted(inside, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest()), 2, "hash_selected_inside")
        selected_ids = {r["id"] for r in selected}
        candidates = outside + [r for r in selected if not r["overflow_px"]]
        report["corpora"][corpus] = {"positive_n": len(positives), "outside_n": len(outside),
            "inside_n": len(inside), "review_sample_n": len(selected),
            "strata_denominators": [{"profile": k[0], "frame_orientation": k[1], "inverted": k[2], "n": v}
                                    for k, v in sorted(strata.items())]}
        for r in candidates:
            p = root / "train2017" / (r["id"] + ".png")
            image_hash = sha(p)
            image = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            assert image.shape == (r["h"], r["w"])
            gt = crop(image, r["box"])
            assert gt.size
            prefix = corpus + "__" + r["id"]
            full_crop = out / "detail" / (prefix + "__manifest_box.png")
            cv2.imwrite(str(full_crop), gt)
            links = {}
            if corpus == "GEN9_READER":
                for n, mapping in crop_maps.items():
                    c = mapping[r["id"] + ".png"]
                    links[n] = {"source_file": str(ROOT / "band_out" / (n + "_crops.jsonl")),
                                "pred": c["pred"], "score": c["score"], "used_for_review_truth": False}
                    if c["pred"]:
                        pred_crop = crop(image, c["pred"])
                        assert pred_crop.size
                        target = out / "detail" / (prefix + "__" + n + ".png")
                        cv2.imwrite(str(target), pred_crop)
                        links[n]["crop_path"] = str(target)
                        links[n]["crop_sha256"] = sha(target)
            record = {"corpus": corpus, "id": r["id"], "image_path": str(p), "image_sha256": image_hash,
                "manifest_sha256": before, "legacy_label": r["label"], "box": r["box"], "digit_box": r["digit_box"],
                "profile": r["profile"], "frame_orientation": "wide_frame" if r["w"] > r["h"] else "portrait_frame",
                "inverted": r["inverted"], "glyph_plane_check": r["glyph_plane_check"], "glare_cover": r.get("glare_cover"),
                "digit_aabb_outside": r["overflow_px"] > 0, "selection_reason": reasons.get(r["id"], "all_outside_queue"),
                "manifest_crop_path": str(full_crop), "manifest_crop_sha256": sha(full_crop), "predicted_crops": links,
                "review_status": "unknown", "legibility": "unknown", "reader_target_kind": "ignore",
                "reader_label": None, "target_evidence": {"method": "unreviewed candidate only", "model_prediction_is_gt": False}}
            queue.append(record)
            if r["id"] in selected_ids:
                index = len(tiles)
                report["selection"].append({"index": index, "corpus": corpus, "id": r["id"], "reason": reasons[r["id"]],
                    "legacy_label": r["label"], "detail_path": str(full_crop), "image_sha256": image_hash})
                body = np.hstack([thumb(image, 300, 200), thumb(gt, 340, 200)])
                tile = cv2.copyMakeBorder(body, 48, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
                cv2.putText(tile, f"#{index} {corpus} {r['id']} expected={r['label']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, .36, 0, 1)
                cv2.putText(tile, reasons[r["id"]], (4, 35), cv2.FONT_HERSHEY_SIMPLEX, .4, 0, 1)
                tiles.append(tile)
        assert sha(manifest) == before, "source manifest changed during audit"
    for start in range(0, len(tiles), 8):
        group = tiles[start:start+8]
        cv2.imwrite(str(out / f"sheet_{start//8}.png"), np.vstack([np.hstack(group[i:i+2]) for i in range(0, len(group), 2)]))
    for n in crop_maps:
        p = ROOT / "band_out" / (n + "_crops.jsonl")
        report["source_sha256"][str(p)] = sha(p)
    assert len(queue) == len({(r["corpus"], r["id"]) for r in queue})
    assert all(r["legibility"] == "unknown" and r["reader_label"] is None for r in queue)
    with (out / "review_queue.jsonl").open("w", encoding="utf-8") as f:
        for r in queue:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report["queue_n"] = len(queue)
    (out / "inventory.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "selection"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
