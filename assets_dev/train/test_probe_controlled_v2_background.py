import unittest

import numpy as np

from controlled_reference import render
from controlled_reference_v2 import plans
from prepare_gen9_blind_reader import crop_actual
from probe_controlled_v2_background import BODY, certify_background, substitute_background


class BackgroundProbeTest(unittest.TestCase):
    def setUp(self):
        self.plan = next(plans())
        self.frame = render(self.plan)
        self.box = [1, 210, 500, 420]

    def test_two_styles_preserve_entire_device_and_its_actual_crop_evidence(self):
        x0,y0,x1,y1 = BODY
        a = substitute_background(self.frame,"bright_gradient")
        b = substitute_background(self.frame,"soft_textile")
        self.assertFalse(np.array_equal(a,b))
        for frame in (a,b):
            np.testing.assert_array_equal(frame[y0:y1,x0:x1],self.frame[y0:y1,x0:x1])
            crop,_ = crop_actual(frame,self.box)
            proof = certify_background(self.plan,self.frame,frame,crop,self.box)
            self.assertGreater(proof["compared_protected_pixels"],0)
        self.assertFalse(np.array_equal(crop_actual(a,self.box)[0],crop_actual(b,self.box)[0]))

    def test_changed_lcd_or_substituted_actual_crop_fails(self):
        a = substitute_background(self.frame,"bright_gradient")
        b = substitute_background(self.frame,"soft_textile")
        other_crop,_ = crop_actual(b,self.box)
        with self.assertRaisesRegex(ValueError,"background crop changed"):
            certify_background(self.plan,self.frame,a,other_crop,self.box)
        a[200,200] ^= 1
        with self.assertRaisesRegex(ValueError,"device raster changed"):
            certify_background(self.plan,self.frame,a,other_crop,self.box)
