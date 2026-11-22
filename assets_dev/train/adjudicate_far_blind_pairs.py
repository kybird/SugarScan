"""Join an exact far crop review to the sealed rendered pair and B inference."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import cv2
import numpy as np

from prepare_far_blind_pairs import crop_actual, dump, pixels_hash, read, sha


def index(rows):
    indexed = {row["token"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate token")
    return indexed


def validate_crop(row):
    source = Path(row["source_path"])
    if sha(source) != row["source_sha256"]:
        raise ValueError("source PNG changed")
    if row["stage"] != "crop_reached":
        if not row["gate_failures"] or row["crop_path"] is not None or row["crop_sha256"] is not None:
            raise ValueError("rejected input has inconsistent gate or crop evidence")
        return
    image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    pixels, edges = crop_actual(image, row["detected_box"])
    crop, tensor_path = Path(row["crop_path"]), Path(row["tensor_path"])
    tensor = (pixels.astype(np.float32) / 255 - .5)[None, None]
    if (sha(crop) != row["crop_sha256"] or sha(tensor_path) != row["tensor_file_sha256"]
            or edges != row["actual_crop_edges"] or pixels_hash(pixels) != row["crop_pixel_sha256"]
            or hashlib.sha256(tensor.tobytes()).hexdigest() != row["tensor_sha256"]
            or not np.array_equal(pixels, cv2.imread(str(crop), cv2.IMREAD_GRAYSCALE))
            or not np.array_equal(tensor, np.load(tensor_path, allow_pickle=False))):
        raise ValueError("selected crop disagrees with frozen B box, PNG, or tensor")


def run(folder, review_path, out):
    folder = folder.resolve()
    summary = read(folder / "summary.json")
    manifest_path = folder / "public/manifest.json"
    key_path = folder / "sealed/key.json"
    if (sha(manifest_path) != summary["public_manifest_sha256"]
            or sha(key_path) != summary["private_key_sha256"]):
        raise ValueError("public manifest or sealed key changed")
    public, reviewed = index(read(manifest_path)), index(read(review_path))
    key = read(key_path)
    if set(public) != set(reviewed) or len(key) != summary["group_n"]:
        raise ValueError("public and review coverage differ")
    admitted = Counter()
    gate_reasons = Counter()
    targets = []
    for pair in key:
        normal, far = pair["normal"], pair["far"]
        validate_crop(normal)
        validate_crop(far)
        token = far.get("token")
        decision = "ignore"
        reason = "detector_rejected"
        text = None
        if far["stage"] != "crop_reached":
            gate_reasons["+".join(far["gate_failures"])] += 1
        elif pair["overlap_excluded"]:
            reason = "protected_overlap"
        else:
            public_entry, review = public[token], reviewed[token]
            actual_crop = folder / "public" / public_entry["path"]
            if (actual_crop.resolve() != Path(far["crop_path"]).resolve()
                    or not (review["sha256"] == public_entry["sha256"] == far["crop_sha256"]
                            == sha(actual_crop))):
                raise ValueError("review, manifest and far PNG are not the same input")
            admitted[token] += 1
            reason = "transcription_not_source"
            if review["status"] == "numeric" and review["text"] == pair["source_value"]:
                decision, reason, text = "numeric", "independent_transcription_matches_source", review["text"]
        targets.append(dict(scene_group_id=pair["scene_group_id"], token=token, reason=reason,
                            reader_target_kind=decision, reader_label=text, detector_target="ignore",
                            source_sha256=far["source_sha256"], crop_path=far["crop_path"],
                            crop_sha256=far["crop_sha256"], tensor_path=far.get("tensor_path"),
                            tensor_file_sha256=far.get("tensor_file_sha256"),
                            tensor_sha256=far.get("tensor_sha256"), predicted_box=far["detected_box"],
                            predicted_box_area_fraction=far["detected_box_area_fraction"],
                            detector_score=far["detector_score"], gate_failures=far["gate_failures"],
                            normal_band_area_fraction=normal["render_geometry"]["band_area_fraction"],
                            far_band_area_fraction=far["render_geometry"]["band_area_fraction"],
                            requested_far_zoom=far["render_geometry"]["camera_requested"]["requested_zoom"]))
    if admitted != Counter(public.keys()):
        raise ValueError("review tokens do not exactly match B-reached eligible far rows")
    result = dict(
        counts=dict(Counter(row["reader_target_kind"] for row in targets)),
        gate_failures=dict(gate_reasons), verified_source_frames=2 * len(key),
        verified_exact_crops=sum(pair[side]["stage"] == "crop_reached"
                                 for pair in key for side in ("normal", "far")),
        source_hashes=dict(manifest=sha(manifest_path), key=sha(key_path), review=sha(review_path),
                           adjudicator=sha(Path(__file__))),
        scope="Approval applies to these exact CPU B640-selected reader crops and tensors only.",
        targets=targets,
    )
    dump(out, result)
    print(result["counts"], result["gate_failures"], "verified", result["verified_exact_crops"], "crops")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.folder, args.review, args.out)
