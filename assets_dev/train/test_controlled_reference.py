"""CPU corruption tests for restricted procedural certificates."""
import copy
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import controlled_reference as renderer
import controlled_reference_check as checker


class CertificateTest(unittest.TestCase):
    def setUp(self):
        self.plan=renderer.reference_plan("383","dark_on_light",20,"fixture")
        self.image=renderer.render(self.plan)
        self.box=[80.,200.,435.,450.]
        self.crop=cv2.resize(self.image[200:450,80:435],(144,96))

    def test_valid_construction_and_binding(self):
        c=checker.certify(self.plan,self.image,self.crop,self.box)
        self.assertEqual([d["char"] for d in c["digits"]],list("383"))
        self.assertTrue(all(d["minimum_alternative_bit_difference"]>=1 for d in c["digits"]))
        self.assertTrue(all(len(d["counterfactual_reader_rasters"])==9 for d in c["digits"]))
        self.assertTrue(all(a["different_pixel_count"]>0 for d in c["digits"] for a in d["counterfactual_reader_rasters"].values()))
        self.assertEqual(c,checker.certify(self.plan,self.image,self.crop,self.box,c))

    def test_independent_checker_rejects_renderer_wrong_glyph(self):
        with patch.dict(renderer.ON,{"3":"ABDEG"}):
            bad=renderer.render(self.plan)
        with self.assertRaisesRegex(ValueError,"actual raster"):
            checker.certify(self.plan,bad,cv2.resize(bad[200:450,80:435],(144,96)),self.box)

    def test_stroke_missing(self):
        bad=self.image.copy()
        x0,y0,x1,y1=checker.regions(self.plan["slots"][0],20)["A"]
        bad[y0:y1,x0:x1]=255
        with self.assertRaisesRegex(ValueError,"actual raster"):
            checker.certify(self.plan,bad,self.crop,self.box)

    def test_overlap(self):
        bad=copy.deepcopy(self.plan);bad["slots"][1]=bad["slots"][0][:]
        with self.assertRaisesRegex(ValueError,"overlapping"):
            checker.certify(bad,self.image,self.crop,self.box)

    def test_actual_crop_loses_support(self):
        with self.assertRaisesRegex(ValueError,"loses digit-field"):
            checker.certify(self.plan,self.image,self.crop,[150,200,435,450])

    def test_reader_pixels_substituted(self):
        bad=self.crop.copy();bad[0,0]^=1
        with self.assertRaisesRegex(ValueError,"reader pixels"):
            checker.certify(self.plan,self.image,bad,self.box)

    def test_claimed_hash_mismatch(self):
        c=checker.certify(self.plan,self.image,self.crop,self.box);c["tensor_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"binding mismatch"):
            checker.certify(self.plan,self.image,self.crop,self.box,c)

    def test_alternative_pattern_alias_is_rejected(self):
        with patch.dict(checker.BITS,{"2":checker.BITS["3"]}):
            with self.assertRaisesRegex(ValueError,"alternative digit raster collapsed"):
                checker.certify(self.plan,self.image,self.crop,self.box)

    def test_final_resize_information_collapse_is_rejected(self):
        bad=cv2.resize(cv2.resize(self.crop,(1,1)),(144,96))
        with self.assertRaisesRegex(ValueError,"reader pixels"):
            checker.certify(self.plan,self.image,bad,self.box)

    def test_initial_cohort_is_prespecified_and_balanced(self):
        plans=renderer.plan_cohort()
        from collections import Counter
        self.assertEqual(len(plans),64)
        self.assertEqual(set(Counter(p["layer"] for p in plans).values()),{8})
        self.assertEqual({c for p in plans for c in p["value"]},set("0123456789"))

    def test_illegal_value_and_unknown_recipe(self):
        for value in ("LO","001","9","600"):
            with self.assertRaises(ValueError):renderer.reference_plan(value,"dark_on_light",20,"bad")
        bad=copy.deepcopy(self.plan);bad["recipe"]="noisy"
        with self.assertRaises(ValueError):checker.certify(bad,self.image,self.crop,self.box)


if __name__=="__main__":unittest.main()
