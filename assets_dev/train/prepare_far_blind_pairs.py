"""Generate fixed normal/far pairs and freeze B's gate-admitted far crops for review."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from band_net import BandNet, decode
from freeze_synth_regression import guard_training_inputs, pixels_hash
from prepare_gen9_blind_reader import crop_actual, dhash, features, protected_inputs, read, rows, sha
from probe_frame_orientation import HERE, letterbox
from eval_reject_stages import CONF_GATE, MIN_FRAC
import synth_panel as synth


DIAG = HERE / "_diag"
CHECKPOINT = HERE / "band_out/ps10b_det_neg25.pt"
SEED = 2026112209
GROUP_COUNT = 10
FAR_RANGE = (0.20, 0.35)


def dump(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)


def pyramid_range(sample, key):
    x0, y0, x1, y1 = sample[key]
    return [float(x0), float(y0), float(x1), float(y1)]


def pair(seed):
    # Same procedural scene, pose RNG, depth-dependent position and LCD layout.
    options = dict(shared_numeric_layout=True, pose_scale=1.0, isolated_optics=True,
                   allow_clip_shot=False, min_band_frac=0.0)
    variant = {}
    old = synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY
    try:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER = True, True
        synth.DISTRACT_FAMILY = random.Random(seed + ":family").choice(synth.DISTRACTOR_FAMILIES)
        for kind, zoom_range in (("normal", synth.CAM_ZOOM_RANGE), ("far", FAR_RANGE)):
            rng = random.Random(seed)
            value = synth.sample_value(rng)
            variant[kind] = synth.render_panel(value, rng, scene="device",
                                               render_options=dict(options, zoom_range=zoom_range))
    finally:
        synth.PROCEDURAL_BG, synth.DISTRACT_LAYER, synth.DISTRACT_FAMILY = old
    normal, far = variant["normal"], variant["far"]
    for k in ("label", "profile", "W", "H", "inverted", "clip_shot"):
        if normal[k] != far[k]:
            raise ValueError(f"paired rendering drift: {seed}:{k}")
    if normal["clip_shot"] or not np.array_equal(normal["quad_panel"], far["quad_panel"]):
        raise ValueError(f"paired pre-camera band differs: {seed}")
    return variant


@torch.inference_mode()
def detect(model, image):
    padded, ratio, dx, dy = letterbox(image, 640)
    obj, reg = model(torch.from_numpy(padded).float().div(255)[None, None])
    boxes, scores = decode(obj.float(), reg.float(), model.stride)
    x0, y0, x1, y1 = [(v - delta) / ratio for v, delta in zip(boxes[0].tolist(), (dx, dy, dx, dy))]
    area = (x1 - x0) * (y1 - y0) / image.size
    score = scores[0].item()
    fails = [tag for ok, tag in ((score >= CONF_GATE, "score"), (area >= MIN_FRAC, "area")) if not ok]
    return [x0, y0, x1, y1], score, area, fails


def shape_evidence(rendered):
    quad = np.asarray(rendered["quad"], dtype=np.float32)
    glass_quad = np.asarray(rendered["glass_quad"], dtype=np.float32)
    w, h = rendered["W"], rendered["H"]
    return {
        "frame_wh": [w, h],
        "band_quad": quad.tolist(),
        "glass_quad": glass_quad.tolist(),
        "digit_box": pyramid_range(rendered, "digit_box"),
        "band_area_fraction": cv2.contourArea(quad) / (w * h),
        "glass_area_fraction": cv2.contourArea(glass_quad) / (w * h),
        "camera_requested": rendered["camera_diagnostic"],
    }


def pair_overlap(variant):
    by_kind = {k: shape_evidence(s) for k, s in variant.items()}
    a, b = (np.asarray(by_kind[k]["glass_quad"], float) for k in ("normal", "far"))
    ac, bc = a - a.mean(axis=0), b - b.mean(axis=0)
    scale = float((ac * bc).sum() / (ac**2).sum())
    residual = float(np.abs(bc - scale * ac).max())
    if scale >= 1 or by_kind["far"]["band_area_fraction"] >= by_kind["normal"]["band_area_fraction"]:
        raise ValueError("far branch did not shrink the projected meter and band")
    return by_kind, {"zoom_only_geometry_max_residual_px": residual,
                     "observed_glass_scale_from_centered_quads": scale}


def write_png(path, pixels):
    if not cv2.imwrite(str(path), pixels):
        raise ValueError(f"could not write {path}")
    decoded = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if not np.array_equal(decoded, pixels):
        raise ValueError(f"PNG changed pixels: {path}")


def freeze(output, seed=SEED, groups=GROUP_COUNT):
    output = output.resolve()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    cache = DIAG / "stack_diagnosis_20261120_canonical"
    genotype = DIAG / "gen9_blind_reader_20261121_v3/adjudication_20261122.json"
    real_lock = DIAG / "frozen_dc238_20261121/photo-lock.json"
    protected, bindings = protected_inputs(DIAG / "synth_regression_20261121_final", real_lock, cache)
    baseline_sha = {c["sha256"] for c in read(cache / "baseline-lock.json")["checkpoints"]}
    detector_sha = sha(CHECKPOINT)
    if detector_sha not in baseline_sha:
        raise ValueError("B checkpoint does not match the frozen baseline lock")
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = BandNet(width=state["width"], stride=state["stride"]).eval()
    model.load_state_dict(state["model"])
    grouped = {"protected_evaluation": protected, "reader_train": [], "reader_val": [],
               "detector_train": [], "detector_val": []}
    for r in read(genotype)["targets"]:
        source, crop = Path(r["source_path"]), Path(r["crop_path"])
        if sha(source) != r["source_sha256"] or sha(crop) != r["crop_sha256"]:
            raise ValueError(f"changed protected reader evidence: {r['id']}")
        grouped[f"reader_{r['split']}"].extend([r["source_features"], r["crop_features"]])
    bindings[str(genotype)] = sha(genotype)
    for split in ("train", "val"):
        base = DIAG / "dref_pool_20261122" / split
        sidecar = base / "targets_v2.jsonl"
        for r in rows(sidecar):
            path = base / ("train2017" if split == "train" else "val2017") / (r["id"] + ".png")
            path = path if path.is_file() else base / "train2017" / (r["id"] + ".png")
            source_hash = sha(path)
            if source_hash != r["target_evidence"]["image_sha256"]:
                raise ValueError(f"changed Dref input: {r['id']}")
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            grouped[f"detector_{split}"].append(features(r["id"], r["scene_group_id"], image, source_hash))
        bindings[str(sidecar)] = sha(sidecar)

    output.mkdir(parents=True, exist_ok=False)
    private, public = output / "sealed", output / "public"
    (private / "originals").mkdir(parents=True)
    (private / "normal_crops").mkdir()
    (private / "tensors").mkdir()
    (public / "images").mkdir(parents=True)
    key, manifest, status = [], [], Counter()
    for i in range(groups):
        group = f"far_pair_{seed}_{i:02d}"
        fit = pair(f"{seed}:g{i}")
        geometry, relation = pair_overlap(fit)
        results = {}
        for kind, source in fit.items():
            rid = group + "_" + kind
            image = source["panel"]
            source_path = private / "originals" / f"{rid}.png"
            write_png(source_path, image)
            box, score, fraction, fails = detect(model, image)
            original = features(rid, group, image, sha(source_path))
            found = None
            if not fails:
                try:
                    pixels, edges = crop_actual(image, box)
                except ValueError:
                    fails.append("integer_crop_empty")
                else:
                    found = (pixels, edges)
            bound = dict(
                stage="detector_gate_fail" if fails else "crop_reached",
                gate_failures=fails, detected_box=box, detector_score=score,
                detected_box_area_fraction=fraction, source_path=str(source_path),
                source_sha256=original["file_sha256"], render_geometry=geometry[kind],
                crop_path=None, crop_sha256=None, crop_state="not_selected",
                reader_target_kind="ignore", reader_label=None, legibility="unknown",
            )
            checks = [original]
            if found is not None:
                pixels, edges = found
                checks.append(features(rid + ":crop", group, pixels, "not_a_file"))
            exclusions = {}
            for name, items in grouped.items():
                try:
                    guard_training_inputs(checks, items)
                except ValueError as error:
                    exclusions[name] = str(error)
            bound["overlap_exclusions"] = exclusions
            results[kind] = (bound, found)
            status[(kind, bound["stage"])] += 1
        # An excluded arm excludes both as a matched pair, and all evidence is sealed.
        pair_excluded = any(row["overlap_exclusions"] for row, _ in results.values())
        for kind, (bound, found) in results.items():
            if found is None:
                continue
            pixels, edges = found
            token = hashlib.sha256(f"far-blind-v1:{group}:{kind}".encode()).hexdigest()[:20]
            # Keep normal counterpart away from the far reviewer.
            visible = kind == "far" and not pair_excluded
            crop_folder = public / "images" if visible else private / "normal_crops"
            path = crop_folder / (token + ".png")
            write_png(path, pixels)
            tensor = (pixels.astype(np.float32) / 255.0 - .5)[None, None]
            tensor_path = private / "tensors" / (token + ".npy")
            np.save(tensor_path, tensor, allow_pickle=False)
            bound.update(actual_crop_edges=edges, crop_state="selected",
                         crop_path=str(path), crop_sha256=sha(path), token=token,
                         crop_pixel_sha256=pixels_hash(pixels),
                         tensor_path=str(tensor_path), tensor_file_sha256=sha(tensor_path),
                         tensor_sha256=hashlib.sha256(tensor.tobytes()).hexdigest())
            if visible:
                manifest.append({"token": token, "path": path.relative_to(public).as_posix(), "sha256": sha(path)})
        key.append(dict(scene_group_id=group, source_value=fit["far"]["label"],
                        profile=fit["far"]["profile"], comparison=relation,
                        overlap_excluded=pair_excluded, normal=results["normal"][0], far=results["far"][0]))
    dump(public / "manifest.json", sorted(manifest, key=lambda r: r["token"]))
    dump(private / "key.json", key)
    summary = dict(
        group_n=groups, far_review_n=len(manifest),
        normal_gate_reached_n=status[("normal", "crop_reached")],
        far_gate_reached_n=status[("far", "crop_reached")],
        far_gate_failure_n=status[("far", "detector_gate_fail")],
        overlap_excluded_pair_n=sum(r["overlap_excluded"] for r in key),
        public_manifest_sha256=sha(public / "manifest.json"),
        private_key_sha256=sha(private / "key.json"), detector_sha256=detector_sha,
        source_sha256={str(p): sha(p) for p in (Path(__file__), Path(synth.__file__),
                       HERE / "band_net.py", HERE / "train_band.py", HERE / "prepare_gen9_blind_reader.py")},
        protected_hashes=bindings, guard_records={label: len(items) for label, items in grouped.items()},
        seed=seed, crop_rule="integer truncate all four source edges, clamp, INTER_LINEAR 144x96",
        score_gate=CONF_GATE, area_gate=MIN_FRAC, detector_size=640, device="cpu",
        actual_zoom_arms=dict(normal=list(synth.CAM_ZOOM_RANGE), far=list(FAR_RANGE)),
    )
    dump(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    freeze(args.out)
