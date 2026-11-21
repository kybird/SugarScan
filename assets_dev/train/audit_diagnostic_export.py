"""Verify diagnostic export changes neither legacy pixels nor training labels.

python -B assets_dev/train/audit_diagnostic_export.py --out <new-directory>
The baseline source is read from git; no checkout or existing outputs are changed.
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import types

import cv2
import numpy as np

import synth_panel as sp
from synth_integrity import merge_diagnostics, validate_corpus
from synth_check import check
from collections import defaultdict


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline-ref", default="90a197d")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    source = subprocess.check_output(["git", "show", args.baseline_ref+":assets_dev/train/synth_panel.py"])
    old = types.ModuleType("pre_diagnostic_synth")
    old.__file__ = sp.__file__
    exec(compile(source, sp.__file__, "exec"), old.__dict__)
    report = {"baseline_ref": args.baseline_ref,
              "baseline_source_sha256": hashlib.sha256(source).hexdigest(),
              "current_source_sha256": hashlib.sha256(Path(sp.__file__).read_bytes()).hexdigest(),
              "render_pairs": [], "corpora": {}}
    for scene in ("panel", "device", "mixed"):
        for seed in (113, 502, 909):
            a = old.render_panel(123, random.Random(seed), scene=scene)
            b = sp.render_panel(123, random.Random(seed), scene=scene)
            for key in ("panel", "quad", "digit_box", "glass_quad", "glyph_warped"):
                np.testing.assert_array_equal(a[key], b[key], err_msg=f"{scene}:{seed}:{key}")
            assert a["label"] == b["label"] and a["rects"] == b["rects"]
            report["render_pairs"].append({"scene": scene, "seed": seed, "pixels_and_geometry_equal": True})
    for mode in ("ordinary", "groups"):
        for tag, module in (("old", old), ("new", sp)):
            dest = out/f"{mode}_{tag}"
            with contextlib.redirect_stdout(io.StringIO()):
                if mode == "ordinary":
                    module.generate(3, 20261121, dest, scene="device", bg="procedural",
                                    degrade_spec={"noise": (2, 3), "blur": (.1, .3)})
                else:
                    module.generate_scene_groups(3, 20261121, dest, code_p=1, far_p=1,
                                                 degrade_spec={"blur": (.1, .3)}, sheet_n=0)
        a, b = out/f"{mode}_old", out/f"{mode}_new"
        old_rows, new_rows = read_rows(a/"manifest.jsonl"), read_rows(b/"manifest.jsonl")
        assert len(old_rows) == len(new_rows)
        dimension_corrections = []
        for previous, current in zip(old_rows, new_rows):
            expected = dict(previous)
            if previous["id"].endswith("_code"):
                actual = cv2.imread(str(b/"images"/(current["id"]+".png")), cv2.IMREAD_GRAYSCALE)
                expected.update(w=actual.shape[1], h=actual.shape[0])
                if previous != expected:
                    dimension_corrections.append(current["id"])
            assert expected == current, current["id"]
        files = sorted((a/"images").glob("*.png"))
        for path in files:
            assert path.read_bytes() == (b/"images"/path.name).read_bytes(), path.name
        rows = read_rows(b/"manifest.jsonl")
        assert all(not ({"quad", "warp", "quad_panel"} & r.keys()) for r in rows)
        diag = read_rows(b/"diagnostics.jsonl")
        assert len(diag) == len(rows)
        merged = merge_diagnostics(b, rows, b/"diagnostics.jsonl")
        coverage = defaultdict(int)
        failures, _ = check(merged, coverage=coverage)
        structure = validate_corpus(b)
        # A layout failure is a finding; never loosen checks to make it PASS.
        report["corpora"][mode] = dict(images=len(files),
            manifest_equal=old_rows == new_rows,
            permitted_metadata_corrections=dimension_corrections,
            metadata_equal_except_actual_code_dimensions=True,
            png_bytes_equal=True, diagnostic_rows=len(diag), structure_pass=structure["pass"],
            structure_errors=structure["errors"],
            layout_failures={k:v for k,v in failures.items() if v}, coverage=dict(coverage))
    (out/"result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
