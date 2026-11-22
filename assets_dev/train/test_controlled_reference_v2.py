import unittest

import cv2
import numpy as np

from controlled_reference import render
from controlled_reference_v2 import plans
from controlled_reference_v2_check import certify


class ControlledReferenceV2Test(unittest.TestCase):
    def setUp(self):
        self.plan = next(plan for plan in plans() if plan["value"] == "599")
        self.image = render(self.plan)
        self.box = [80, 206, 445, 415]
        self.crop = self.resize(self.image)

    def resize(self, image):
        x0,y0,x1,y1 = self.box
        return cv2.resize(image[y0:y1, x0:x1], (144, 96))

    def test_repeated_digits_have_separate_witnesses(self):
        out = certify(self.plan, self.image, self.crop, self.box)
        self.assertEqual([d["char"] for d in out["digits"]], ["5", "9", "9"])
        for digit in out["digits"]:
            self.assertGreater(min(digit["independent_core_pixels"]), 0)
            self.assertGreater(min(digit["alternative_minimum_different_pixels"].values()), 0)

    def test_certificate_rejects_changed_first_digit(self):
        modified = render(dict(self.plan, value="399"))
        with self.assertRaisesRegex(ValueError, "independently reconstructed"):
            certify(self.plan, modified, self.resize(modified), self.box)

    def test_certificate_rejects_missing_field(self):
        with self.assertRaisesRegex(ValueError, "loses digit-field support"):
            certify(self.plan, self.image, self.crop, [137, 206, 445, 415])

    def test_certificate_rejects_crop_substitution(self):
        with self.assertRaisesRegex(ValueError, "bound actual detector crop"):
            certify(self.plan, self.image, np.flip(self.crop, axis=1), self.box)

    def test_certificate_rejects_unregistered_geometry(self):
        with self.assertRaisesRegex(ValueError, "slot plan"):
            certify(dict(self.plan,slots=[[0,0,80,150]] * 3),self.image,self.crop,self.box)
