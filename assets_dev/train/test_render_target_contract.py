"""Actual-render contracts for explicit experimental targets and legacy pixels."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import synth_panel as sp

OPTIONS = dict(shared_numeric_layout=True, pose_scale=1.0, isolated_optics=True)


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


class RenderTargetContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        source = subprocess.check_output(["git", "show", "90a197d:assets_dev/train/synth_panel.py"], text=True, encoding="utf-8")
        cls.old = types.ModuleType("legacy_render_reference")
        cls.old.__file__ = sp.__file__
        exec(compile(source, sp.__file__, "exec"), cls.old.__dict__)

    def test_default_pixels_geometry_and_rng_still_match_legacy(self):
        for scene in ("panel", "device", "mixed"):
            for seed in (18, 113, 502):
                a, b = random.Random(seed), random.Random(seed)
                expected = self.old.render_panel(123, a, scene=scene)
                actual = sp.render_panel(123, b, scene=scene)
                for key in ("panel", "quad", "digit_box", "glass_quad", "glyph_warped"):
                    np.testing.assert_array_equal(actual[key], expected[key], err_msg=f"{scene}:{seed}:{key}")
                self.assertEqual(a.getstate(), b.getstate())
                self.assertEqual(actual["label"], expected["label"])

    def test_code_same_value_profile_numeric_layout_camera(self):
        for value in (67, 123):
            for seed in (18, 113, 502):
                a = sp.render_panel(value, random.Random(seed), scene="device", render_options=OPTIONS)
                b = sp.render_panel(value, random.Random(seed), scene="device", screen_mode="code", render_options=OPTIONS)
                self.assertEqual(a["label"], b["label"])
                self.assertEqual(a["profile"], b["profile"])
                self.assertEqual(a["panel"].shape, b["panel"].shape)
                np.testing.assert_array_equal(a["quad"], b["quad"])
                np.testing.assert_array_equal(a["glass_quad"], b["glass_quad"])
                self.assertEqual(a["camera_diagnostic"], b["camera_diagnostic"])
                self.assertEqual(b["code_context"]["legibility"], "unknown")
                self.assertTrue(b["code_context"]["drawn"])

    def test_far_disables_forced_clip_and_minimum_size(self):
        opts = {**OPTIONS, "zoom_range": (.25, .25), "allow_clip_shot": False, "min_band_frac": 0.0}
        with patch.object(sp, "BAND_CLIP_P", 1.0), patch.object(sp, "MIN_BAND_FRAC", .2):
            for seed in (18, 113, 502, 909):
                far = sp.render_panel(123, random.Random(seed), scene="device", render_options=opts)
                close = sp.render_panel(123, random.Random(seed), scene="device",
                    render_options={**opts, "zoom_range": (.8, .8)})
                self.assertEqual(far["clip_shot"], 0)
                self.assertEqual(far["camera_diagnostic"]["requested_zoom"], .25)
                # Actual projected polygon area, not only declared zoom.
                self.assertLess(cv2.contourArea(far["quad"]), cv2.contourArea(close["quad"]) * .2)

    def test_generated_v2_shapes_hashes_unknown_targets_and_paired_body(self):
        captured = []
        original = sp.render_panel
        def remember(*args, **kwargs):
            sample = original(*args, **kwargs)
            captured.append((kwargs.get("screen_mode", "glucose"), sample))
            return sample
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "fresh"
            with patch.object(sp, "render_panel", remember), contextlib.redirect_stdout(io.StringIO()):
                sp.generate_scene_groups(3, 20261121, dest, code_p=1, far_p=1, sheet_n=0,
                                         target_mode="experimental_v2")
            rows = read_rows(dest / "manifest.jsonl")
            targets = read_rows(dest / "targets_v2.jsonl")
            self.assertEqual(len(rows), 15)
            self.assertEqual({r["id"] for r in rows}, {r["id"] for r in targets})
            for r in rows:
                image = cv2.imread(str(dest / "images" / (r["id"] + ".png")), 0)
                self.assertEqual((r["h"], r["w"]), image.shape)
            for r in targets:
                self.assertEqual(r["reader_target_kind"], "ignore")
                self.assertIsNone(r["reader_label"])
                self.assertIsNone(r["target_evidence"]["crop_sha256"])
                self.assertEqual(r["target_evidence"]["crop_state"], "not_selected")
                self.assertEqual(r["legibility"], "unknown")
                self.assertEqual(r["image_sha256"], hashlib.sha256((dest/"images"/(r["id"]+".png")).read_bytes()).hexdigest())
                if r["id"].endswith("_far"):
                    self.assertEqual(r["detector_target"], "ignore")
                    self.assertIsNotNone(r["box"])
                if r["id"].endswith("_code"):
                    self.assertNotEqual(r["reader_target_kind"], "blank")
            for i in range(0, len(captured), 4):
                normal = captured[i][1]
                code = captured[i+2][1]
                self.assertEqual(normal["label"], code["label"])
                self.assertEqual(normal["profile"], code["profile"])
                outside = np.zeros_like(normal["panel"])
                cv2.fillConvexPoly(outside, np.rint(normal["glass_quad"]).astype(np.int32), 255)
                np.testing.assert_array_equal(normal["panel"][outside == 0], code["panel"][outside == 0])

    def test_nonempty_refusal_preserves_existing_outputs_and_globals(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p / "sentinel").write_bytes(b"preserve")
            before = sp.CAM_ZOOM_RANGE
            with self.assertRaises(FileExistsError):
                sp.generate_scene_groups(1, 3, p, zoom_min=.1, target_mode="experimental_v2")
            self.assertEqual((p / "sentinel").read_bytes(), b"preserve")
            self.assertEqual(sp.CAM_ZOOM_RANGE, before)

    def test_legacy_code_metadata_uses_actual_variant_dimensions(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            dest = Path(temp) / "fresh"
            sp.generate_scene_groups(3, 20261121, dest, code_p=1, far_p=1, sheet_n=0)
            for r in read_rows(dest / "manifest.jsonl"):
                im = cv2.imread(str(dest / "images" / (r["id"] + ".png")), 0)
                self.assertEqual((r["h"], r["w"]), im.shape)


if __name__ == "__main__":
    unittest.main()
