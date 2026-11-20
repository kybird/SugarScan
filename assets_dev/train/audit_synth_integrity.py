"""Audit current generator contracts without training or changing generator code.

Run from repository root with an existing cv2/numpy environment:
  python -B assets_dev/train/audit_synth_integrity.py --count 128 --out <new-dir>
Outputs are probes, not OCR scores or estimates of field failure prevalence.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import cv2
import numpy as np

import synth_panel as sp
import build_synth_coco as bc


def summary(values):
    return dict(zip(("min", "p10", "median", "p90", "max"),
                    map(float, np.percentile(values, [0, 10, 50, 90, 100]))))


def render(seed, zoom=None):
    old = sp.CAM_ZOOM_RANGE
    try:
        if zoom is not None:
            sp.CAM_ZOOM_RANGE = zoom
        rng = random.Random(f"20261120:g{seed}")
        return sp.render_panel(sp.sample_value(rng), rng, scene="device")
    finally:
        sp.CAM_ZOOM_RANGE = old


def crop(sample):
    q = sample["quad"]
    x0, y0 = np.floor(q.min(0)).astype(int)
    x1, y1 = np.ceil(q.max(0)).astype(int)
    return cv2.resize(sample["panel"][y0:y1, x0:x1], (288, 192))


def tile(sample, title):
    full = cv2.resize(sample["panel"], (320, 240))
    c = cv2.copyMakeBorder(crop(sample), 24, 24, 16, 16,
                           cv2.BORDER_CONSTANT, value=220)
    im = np.hstack([full, c])
    im = cv2.copyMakeBorder(im, 28, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(im, title, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, 0, 1)
    return im


def audit_code(out, count):
    """Observe real CODE drawing calls; absence is proof of omission, presence
    alone is not proof that the final warped text remains legible."""
    original = sp._lcd_text
    calls = []

    def observed(*args, **kwargs):
        if args[3] == "CODE":
            calls.append(True)
        return original(*args, **kwargs)

    missing, pictures = [], []
    sp.PROCEDURAL_BG = True
    with patch.object(sp, "_lcd_text", observed):
        for i in range(count):
            calls.clear()
            seed = f"20261120:g{i}"
            cr = random.Random(seed + ":code")
            value = cr.randint(601, 999) if cr.random() < .7 else cr.randint(1, 9)
            s = sp.render_panel(value, random.Random(seed), scene="device", screen_mode="code")
            if not calls:
                missing.append({"seed": i, "value": value, "profile": s["profile"], "dropped": s["dropped"]})
                if len(pictures) < 6:
                    pictures.append(tile(s, f"CODE missing seed={i} value={value} {s['profile']}"))
    if pictures:
        cv2.imwrite(str(out / "code_missing_sheet.png"), np.vstack(pictures))
    result = {"n": count, "missing_code_draw": missing,
              "sources_sha256": hashlib.sha256(Path(sp.__file__).read_bytes()).hexdigest()}
    (out / "code_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    sp.set_wide_share(sp.DEFAULT_WIDE_SHARE)
    if args.code_only:
        audit_code(out, args.count)
        return
    report = {"count": args.count, "seed_prefix": "20261120:g",
              "git_head": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], text=True).strip(),
              "python": sys.version, "cv2": cv2.__version__,
              "numpy": np.__version__,
              "sources_sha256": {p: hashlib.sha256(
                  (Path(__file__).parent / p).read_bytes()).hexdigest()
                  for p in ("synth_panel.py", "build_synth_coco.py", "reader_crnn.py")}}
    far_heights, near_heights, same_geometry = [], [], []
    pixel_identical = []
    clips, drops, far_examples, clip_examples = [], {}, [], []
    sp.PROCEDURAL_BG = True
    for i in range(args.count):
        normal = render(i, (.40, 1.0))
        far = render(i, (.20, .35))
        far_heights.append(float(far["digit_box"][3] - far["digit_box"][1]))
        near_heights.append(float(normal["digit_box"][3] - normal["digit_box"][1]))
        same_geometry.append(bool(np.allclose(normal["quad"], far["quad"], atol=.05)))
        identical = np.array_equal(normal["panel"], far["panel"])
        pixel_identical.append(identical)
        if identical and sum(pixel_identical) <= 3:
            cv2.imwrite(str(out / f"contradiction_seed_{i}.png"), normal["panel"])
        if i < 6:
            far_examples.append(tile(far, f"far seed={i} label={far['label']} h={far_heights[-1]:.1f}px"))
        for d in normal["dropped"]:
            key = normal["profile"] + ":" + d
            drops[key] = drops.get(key, 0) + 1
        if normal["clip_shot"]:
            db = normal["digit_box"]
            outside = db[0] < 0 or db[1] < 0 or db[2] > normal["W"]-1 or db[3] > normal["H"]-1
            clips.append({"seed": i, "label": normal["label"], "digit_box": db,
                          "w": normal["W"], "h": normal["H"], "digits_outside": outside,
                          "band_clip": normal["band_clip"]})
            if len(clip_examples) < 8:
                clip_examples.append(tile(normal, f"clip seed={i} label={normal['label']} outside={outside}"))
        if (i+1) % 32 == 0:
            print(f"geometry probes {i+1}/{args.count}", flush=True)
    report["far"] = {"digit_aabb_height_px": summary(far_heights),
                     "normal_digit_aabb_height_px": summary(near_heights),
                     "same_geometry_as_normal": sum(same_geometry),
                     "pixel_identical_to_normal": sum(pixel_identical),
                     "identical_seeds": [i for i, yes in enumerate(pixel_identical) if yes],
                     "note": "AABB height includes rotation; inspect reader crops, not height alone."}
    report["clipped_positive"] = clips
    report["placement_drops"] = drops
    cv2.imwrite(str(out / "far_sheet.png"), np.vstack(far_examples))
    if clip_examples:
        cv2.imwrite(str(out / "clip_sheet.png"), np.vstack(clip_examples))

    # Real build+verify path in a new isolated directory. Alter an in-bounds
    # positive bbox while retaining manifest GT: verifier should detect mismatch.
    root = out / "verify_probe"
    root.mkdir()
    (root / "seeds.json").write_text(json.dumps({"sets": {"AUDIT": {"seed": 20261120}}}), encoding="utf-8")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        bc.build_scene_group_set("AUDIT", 2, 20261120, root, code_p=1, far_p=1)
        before = bc.verify(root, ["AUDIT"])
    ann = root / "AUDIT/annotations/instances_train2017.json"
    data = json.loads(ann.read_text(encoding="utf-8"))
    data["annotations"][0]["bbox"] = [0, 0, 1, 1]
    data["annotations"][0]["area"] = 1
    ann.write_text(json.dumps(data), encoding="utf-8")
    with contextlib.redirect_stdout(buf):
        after = bc.verify(root, ["AUDIT"])
    report["verify_corrupt_bbox"] = {"before_exit": before, "after_exit": after,
                                     "mutation": "first positive bbox=[0,0,1,1], area=1"}
    (out / "verify.log").write_text(buf.getvalue(), encoding="utf-8")

    # Existing corpus checker on current generate() output, not an invented schema.
    checker_dir = out / "checker_probe"
    with contextlib.redirect_stdout(io.StringIO()):
        sp.generate(1, 20261120, checker_dir, scene="device", bg="procedural")
    cp = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("synth_check.py")),
                         str(checker_dir)], capture_output=True, text=True,
                        encoding="utf-8", errors="replace")
    report["synth_check_current_manifest"] = {"exit": cp.returncode, "stderr": cp.stderr}
    (out / "checker.log").write_text(cp.stdout + cp.stderr, encoding="utf-8")

    # Direct generator is public to scripts; rerunning into an existing directory
    # must not revive optional variants from an earlier invocation unnoticed.
    stale = out / "rerun_probe"
    with contextlib.redirect_stdout(io.StringIO()):
        sp.generate_scene_groups(1, 20261120, stale, code_p=1, far_p=1, sheet_n=0)
        first = [json.loads(l) for l in (stale / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        sp.generate_scene_groups(1, 20261120, stale, code_p=0, far_p=0, sheet_n=0)
    rows = [json.loads(l) for l in (stale / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    report["direct_rerun"] = {"first_rows": len(first), "second_total_rows": len(rows),
                              "second_new_ids": [r["id"] for r in rows[len(first):]],
                              "unique_ids": len({r["id"] for r in rows})}
    # Preserve raw generated rows so label omissions and provenance can be inspected.
    report["scene_group_positive_keys"] = sorted(rows[0])
    # Inspect actual child command construction, without launching workers or
    # touching any existing corpus. Failed fake workers prevent the merge stage.
    commands = []

    class FailedWorker:
        returncode = 1

        def __init__(self, cmd, **kwargs):
            commands.append(cmd)

        def wait(self):
            return 1

    with patch("subprocess.Popen", FailedWorker), patch.object(sys, "argv", [
            "build_synth_coco.py", "--out", str(out / "parallel_probe"),
            "--sets", "", "--scene-group", "P:1:20261120", "--jobs", "4",
            "--degrade", "blur=3", "--plan-only"]), contextlib.redirect_stdout(io.StringIO()):
        bc.main()
    report["parallel_child_commands"] = commands
    report["parallel_requested_groups"] = 1
    report["parallel_dispatched_groups"] = sum(
        int(c[c.index("--scene-group")+1].split(":")[1]) for c in commands)
    # CODE/HI/LO and low-number coverage are verified from source, not inferred
    # as OCR failures by these probes.
    (out / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
