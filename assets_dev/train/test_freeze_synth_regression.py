"""Regression fixture isolation; no trained model or GPU required."""
import copy
from pathlib import Path
import tempfile
import unittest

from freeze_synth_regression import guard_training_inputs,components,validate_freeze,build


class LeakageGuardTest(unittest.TestCase):
    def setUp(self):
        self.protected=dict(id="eval",scene_group_id="scene",split="evaluation_only",file_sha256="a",pixel_sha256="p",dhash_bits=[0]*64)
        self.train=dict(id="train",scene_group_id="other",split="train",file_sha256="b",pixel_sha256="q",dhash_bits=[1]*64)

    def test_distinct_training_input_allowed(self):guard_training_inputs([self.train],[self.protected])

    def test_training_evaluation_flag_forbidden(self):
        t=copy.deepcopy(self.train);t["split"]="evaluation_only"
        with self.assertRaisesRegex(ValueError,"evaluation-only"):guard_training_inputs([t],[self.protected])

    def test_scene_alias_forbidden(self):
        t=copy.deepcopy(self.train);t["scene_group_id"]="scene"
        with self.assertRaisesRegex(ValueError,"scene group"):guard_training_inputs([t],[self.protected])

    def test_same_file_or_decoded_pixels_forbidden(self):
        for key in ("file_sha256","pixel_sha256"):
            t=copy.deepcopy(self.train);t[key]=self.protected[key]
            with self.assertRaisesRegex(ValueError,"exact frozen"):guard_training_inputs([t],[self.protected])

    def test_near_duplicate_forbidden(self):
        t=copy.deepcopy(self.train);t["dhash_bits"]=[1]*8+[0]*56
        with self.assertRaisesRegex(ValueError,"near-duplicate"):guard_training_inputs([t],[self.protected])

    def test_transitive_near_component_binds_images(self):
        rs=[]
        for i,bits in enumerate(([0]*64,[1]*8+[0]*56,[1]*16+[0]*48)):
            rs.append(dict(id=str(i),scene_group_id=str(i),dhash_bits=bits))
        comps,_=components(rs)
        self.assertEqual(len(comps),1)

    def test_frozen_manifest_and_image_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"freeze";build(root);validate_freeze(root)
            manifest=root/"manifest.jsonl";original=manifest.read_bytes();manifest.write_bytes(original+b"\n")
            with self.assertRaisesRegex(ValueError,"manifest changed"):validate_freeze(root)
            manifest.write_bytes(original)
            image=next((root/"images").glob("*.png"));image.write_bytes(image.read_bytes()+b"unexpected")
            with self.assertRaisesRegex(ValueError,"file changed"):validate_freeze(root)


if __name__=="__main__":unittest.main()
