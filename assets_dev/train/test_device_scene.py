"""Geometry and paired-background checks through the real renderer."""
import random
import unittest
from pathlib import Path

import cv2
import numpy as np

import synth_panel as sp
from device_scene import compose


class DeviceSceneTest(unittest.TestCase):
    def test_default_panel_still_matches_existing_corpus(self):
        root = Path(__file__).parent / "synth_coco/TB/train2017"
        if not root.exists():
            self.skipTest("optional local TB corpus not present")
        old = sp.PROCEDURAL_BG
        self.addCleanup(setattr, sp, "PROCEDURAL_BG", old)
        sp.PROCEDURAL_BG = True
        rng = random.Random(20261001)
        for i in range(3):
            sample = sp.render_panel(sp.sample_value(rng), rng)
            expected = cv2.imread(str(root/f"panel_20261001_{i}.png"), 0)
            np.testing.assert_array_equal(sample["panel"], expected)

    def test_panel_pixels_and_glyph_are_translated_without_resampling(self):
        panel = np.arange(80*120, dtype=np.uint8).reshape(80, 120)
        mask = np.full_like(panel, 255)
        glyph = np.zeros_like(panel)
        glyph[25:55, 20:90] = 255
        out, cover, moved, (x, y) = compose(panel, mask, glyph, random.Random(2), 130, 40)
        np.testing.assert_array_equal(out[y:y+80, x:x+120], panel)
        np.testing.assert_array_equal(moved[y:y+80, x:x+120], glyph)
        self.assertTrue(np.all(cover[y:y+80, x:x+120] == 255))

    def test_camera_geometry_and_background_parity(self):
        old = sp.PROCEDURAL_BG
        self.addCleanup(setattr, sp, "PROCEDURAL_BG", old)
        cv2.setNumThreads(1)
        for seed in range(12):
            sp.PROCEDURAL_BG = False
            a = sp.render_panel(123, random.Random(seed), scene="device")
            sp.PROCEDURAL_BG = True
            b = sp.render_panel(123, random.Random(seed), scene="device")
            for key in ("quad", "digit_box", "glass_quad", "cover", "glyph_warped"):
                np.testing.assert_array_equal(a[key], b[key], err_msg=key)
            inner = a["cover"] == 255
            np.testing.assert_array_equal(a["panel"][inner], b["panel"][inner])
            box = np.r_[b["quad"].min(0), b["quad"].max(0)]
            digit = b["digit_box"]
            self.assertTrue(all(box[i] <= digit[i]+1 for i in (0, 1)))
            self.assertTrue(all(box[i] >= digit[i]-1 for i in (2, 3)))
            self.assertGreaterEqual(min(digit), 0)
            self.assertLessEqual(digit[2], b["W"])
            self.assertLessEqual(digit[3], b["H"])
            self.assertEqual(max(b["W"], b["H"]), sp.LONG_SIDE)

    def test_glass_highlight_changes_only_glass_pixels(self):
        original_rng = random.Random(46)
        highlight_rng = random.Random(46)
        original = sp.render_panel(114, original_rng, scene="profile_device")
        reflected = sp.render_panel(114, highlight_rng, scene="profile_device",
                                    render_options={"glass_highlight_p": 1.0})

        self.assertEqual(original_rng.getstate(), highlight_rng.getstate())
        for key in ("quad", "glass_quad", "digit_box", "label", "glyph_warped"):
            np.testing.assert_array_equal(original[key], reflected[key], err_msg=key)

        y, x = np.where(original["panel"] != reflected["panel"])
        self.assertGreater(x.size, 0)
        unit_square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        to_glass = cv2.getPerspectiveTransform(original["glass_quad"], unit_square)
        changed = np.column_stack((x, y)).astype(np.float32)
        coords = cv2.perspectiveTransform(changed[None], to_glass)
        self.assertTrue(np.all((coords >= -1e-5) & (coords <= 1 + 1e-5)))
        self.assertTrue(np.any(reflected["panel"][y, x] > original["panel"][y, x]))
        self.assertTrue(np.any(reflected["panel"][y, x] < original["panel"][y, x]))

    def test_scene_does_not_change_parent_rng_or_value_sequence(self):
        a, b = random.Random(71), random.Random(71)
        for _ in range(5):
            va, vb = sp.sample_value(a), sp.sample_value(b)
            self.assertEqual(va, vb)
            x = sp.render_panel(va, a)
            y = sp.render_panel(vb, b, scene="mixed")
            self.assertEqual(a.getstate(), b.getstate())
            self.assertEqual(x["profile"], y["profile"])

    def test_lcd_photo_grip_and_glass_reflection_preserve_geometry(self):
        profile = {"id": "performa_silver"}
        options = {"photo_closeup_p": 1, "photo_grip_p": 0, "photo_reflection_p": 0}

        def render(**effects):
            return sp.render_panel(117, random.Random(2034), profile=profile, scene="lcd_photo",
                                   render_options={**options, **effects})

        base = render()
        held = render(photo_grip_p=1)
        reflected = render(photo_reflection_p=1)
        for sample in (held, reflected):
            np.testing.assert_array_equal(sample["glass_quad"], base["glass_quad"])
            np.testing.assert_array_equal(sample["digit_box"], base["digit_box"])
            self.assertEqual(sample["label"], base["label"])
        self.assertGreater(held["photo_scene"]["grip"]["body_pixels_covered"], 0)
        self.assertGreater(reflected["photo_scene"]["lcd_reflection_layer"]["changed_pixels"], 0)
        glass = np.zeros_like(base["panel"])
        cv2.fillConvexPoly(glass, np.rint(base["glass_quad"]).astype(np.int32), 255)
        outside = cv2.dilate(glass, np.ones((3, 3), np.uint8)) == 0
        np.testing.assert_array_equal(reflected["panel"][outside], base["panel"][outside])
        np.testing.assert_array_equal(reflected["neg_frame"], base["neg_frame"])

    def test_lcd_photo_records_both_oblique_pitch_directions(self):
        for pitch in (-30, 30):
            sample = sp.render_panel(
                117, random.Random(2034), profile={"id": "onetouch_ultramini"},
                scene="lcd_photo", render_options={"photo_closeup_p": 1, "photo_pitch_deg": pitch},
            )
            self.assertEqual(sample["photo_scene"]["pitch_deg"], pitch)
            glass = sample["glass_quad"]
            self.assertGreaterEqual(float(glass.min()), 0)
            self.assertLess(float(glass[:, 0].max()), sample["W"])
            self.assertLess(float(glass[:, 1].max()), sample["H"])
            self.assertTrue(sample["photo_scene"]["closeup"])


if __name__ == "__main__":
    unittest.main()
