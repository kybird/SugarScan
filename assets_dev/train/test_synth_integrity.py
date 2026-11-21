"""Corruption tests: independent validator must reject plausible in-bounds lies."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from synth_integrity import validate_corpus, validate_rows, merge_diagnostics
from synth_check import check


class CorpusIntegrityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "train2017").mkdir()
        (self.root / "annotations").mkdir()
        cv2.imwrite(str(self.root / "train2017/p.png"), np.arange(32*24, dtype=np.uint8).reshape(24, 32))
        self.rows = [{"id": "p", "w": 32, "h": 24, "has_band": 1,
                      "scene_kind": "positive", "label": "123", "box": [2, 3, 20, 18]}]
        self.coco = {"categories": [{"id": 1}],
                     "images": [{"id": 0, "file_name": "p.png", "width": 32, "height": 24}],
                     "annotations": [{"id": 0, "image_id": 0, "category_id": 1,
                                       "bbox": [2, 3, 18, 15], "area": 270}]}

    def run_check(self):
        (self.root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in self.rows), encoding="utf-8")
        (self.root / "annotations/instances_train2017.json").write_text(json.dumps(self.coco), encoding="utf-8")
        return validate_corpus(self.root)

    def test_valid_legacy_is_structure_only(self):
        r = self.run_check()
        self.assertTrue(r["pass"], r)
        self.assertFalse(r["crop_evidence_pixels_checked"])

    def test_in_bounds_wrong_box_is_rejected(self):
        self.coco["annotations"][0].update(bbox=[0, 0, 5, 5], area=25)
        self.assertIn("COCO bbox differs", " ".join(self.run_check()["errors"]))

    def test_tiny_box_regression_is_rejected(self):
        self.coco["annotations"][0].update(bbox=[0, 0, 1, 1], area=1)
        self.assertFalse(self.run_check()["pass"])

    def test_missing_annotation(self):
        self.coco["annotations"] = []
        self.assertFalse(self.run_check()["pass"])

    def test_duplicate_manifest_id(self):
        self.rows.append(copy.deepcopy(self.rows[0]))
        self.assertFalse(self.run_check()["pass"])

    def test_duplicate_coco_ids(self):
        self.coco["images"].append(copy.deepcopy(self.coco["images"][0]))
        self.assertFalse(self.run_check()["pass"])

    def test_nonfinite_box(self):
        self.rows[0]["box"][0] = float("nan")
        self.assertFalse(self.run_check()["pass"])

    def test_scene_label_conflict(self):
        self.rows[0]["scene_kind"] = "negative"
        self.assertFalse(self.run_check()["pass"])

    def test_actual_image_dimensions_checked(self):
        cv2.imwrite(str(self.root / "train2017/p.png"), np.zeros((10, 12), np.uint8))
        self.assertIn("actual dimensions differ", " ".join(self.run_check()["errors"]))

    def test_area_and_category_checked(self):
        self.coco["annotations"][0].update(area=2, category_id=2)
        self.assertFalse(self.run_check()["pass"])

    def v2(self):
        r = self.rows[0]
        r.update(target_schema_version=2, content_kind="glucose", digit_band_present=True,
                 detector_target="positive", reader_target_kind="numeric", reader_label="123", legibility="readable",
                 target_evidence={"method": "reviewed_final_crop", "reason": "all_digits_observable",
                                  "image_sha256": hashlib.sha256((self.root / "train2017/p.png").read_bytes()).hexdigest(),
                                  "crop_sha256": "0"*64})
        return r

    def test_numeric_v2_requires_readability(self):
        self.v2()["legibility"] = "unknown"
        self.assertFalse(self.run_check()["pass"])

    def test_ignore_is_not_blank(self):
        r = self.v2()
        r.update(reader_target_kind="ignore", reader_label=None, legibility="unreadable")
        self.assertTrue(self.run_check()["pass"])
        r["reader_label"] = ""
        self.assertFalse(self.run_check()["pass"])

    def test_ignore_may_have_explicitly_unselected_crop(self):
        r = self.v2()
        r.update(reader_target_kind="ignore", reader_label=None, legibility="unknown")
        r["target_evidence"].update(crop_state="not_selected", crop_sha256=None)
        self.assertTrue(self.run_check()["pass"])
        r["target_evidence"].pop("crop_state")
        self.assertFalse(self.run_check()["pass"])

    def test_numeric_and_blank_require_actual_selected_crop_hash(self):
        r = self.v2()
        r["target_evidence"].update(crop_state="not_selected", crop_sha256=None)
        self.assertFalse(self.run_check()["pass"])
        r.update(content_kind="off_lcd", reader_target_kind="blank", reader_label="")
        r["target_evidence"]["reason"] = "no_target_sequence_in_final_crop"
        self.assertFalse(self.run_check()["pass"])

    def test_digit_like_code_cannot_be_blank(self):
        r = self.v2()
        r.update(content_kind="code", reader_target_kind="blank", reader_label="")
        r["target_evidence"]["reason"] = "no_target_sequence_in_final_crop"
        self.assertFalse(self.run_check()["pass"])

    def test_blank_requires_crop_absence_evidence(self):
        r = self.v2()
        r.update(content_kind="off_lcd", reader_target_kind="blank", reader_label="")
        self.assertFalse(self.run_check()["pass"])
        r["target_evidence"]["reason"] = "no_target_sequence_in_final_crop"
        self.assertTrue(self.run_check()["pass"])

    def test_evidence_image_hash_mismatch(self):
        self.v2()["target_evidence"]["image_sha256"] = "0"*64
        self.assertFalse(self.run_check()["pass"])

    def test_current_manifest_never_uses_final_box_for_pre_camera_rects(self):
        self.rows[0].update(profile="device", rects=[[50, 50, 70, 70, "band"]])
        coverage = __import__("collections").defaultdict(int)
        fail, _ = check(self.rows, coverage=coverage)
        self.assertFalse(fail.get("1 band-contains-slots"))
        self.assertEqual(coverage["band_layout_skipped"], 1)
        self.assertEqual(coverage["glass_layout_skipped"], 1)

    def test_explicit_same_frame_diagnostics_are_checked(self):
        self.rows[0].update(profile="device", rects=[[50, 50, 70, 70, "band"]],
                            quad_panel=[[0, 0], [40, 0], [40, 40], [0, 40]],
                            coordinate_frames={"rects": "panel_pre_camera", "quad_panel": "panel_pre_camera"})
        fail, _ = check(self.rows)
        self.assertTrue(fail["1 band-contains-slots"])

    def diagnostics(self):
        return {"id": "p", "image_sha256": hashlib.sha256((self.root / "train2017/p.png").read_bytes()).hexdigest(),
                "coordinate_frames": {"rects": "panel_pre_camera", "quad_panel": "panel_pre_camera", "glass_rect_panel": "panel_pre_camera"},
                "rects": [[4, 4, 12, 12, "band"]],
                "quad_panel": [[2, 2], [20, 2], [20, 18], [2, 18]],
                "glass_rect_panel": [0, 0, 24, 24]}

    def write_diagnostics(self, entries):
        p = self.root / "diagnostics.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in entries), encoding="utf-8")
        return p

    def test_diagnostic_sidecar_bound_to_image_and_not_training_label(self):
        d = self.diagnostics()
        d["label"] = "BAD"
        p = self.write_diagnostics([d])
        rows = merge_diagnostics(self.root, self.rows, p)
        self.assertEqual(rows[0]["label"], "123")
        self.assertEqual(rows[0]["_diagnostics"]["label"], "BAD")
        coverage = __import__("collections").defaultdict(int)
        fail, _ = check(rows, coverage=coverage)
        self.assertFalse(any(fail.values()), fail)
        self.assertEqual(coverage["band_layout_checked"], 1)
        self.assertNotIn("quad_panel", self.rows[0])

    def test_diagnostic_sidecar_wrong_image_hash(self):
        d = self.diagnostics()
        d["image_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            merge_diagnostics(self.root, self.rows, self.write_diagnostics([d]))

    def test_diagnostic_sidecar_duplicate_id(self):
        d = self.diagnostics()
        with self.assertRaisesRegex(ValueError, "duplicate diagnostic id"):
            merge_diagnostics(self.root, self.rows, self.write_diagnostics([d, d]))

    def test_diagnostic_sidecar_nonfinite_geometry(self):
        d = self.diagnostics()
        d["quad_panel"][0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid diagnostic quad_panel"):
            merge_diagnostics(self.root, self.rows, self.write_diagnostics([d]))


if __name__ == "__main__":
    unittest.main()
