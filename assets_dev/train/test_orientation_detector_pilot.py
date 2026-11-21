import unittest
import numpy as np
from orientation_detector_pilot import transform


class QuarterTurnTest(unittest.TestCase):
    def test_nonsquare_half_open_box_follows_pixels_at_boundary(self):
        im = np.zeros((8, 19), np.uint8)
        box = [0, 2, 14, 8]
        im[2:8, 0:14] = 255
        for turn in (-1, 0, 1):
            changed, (x, y, right, bottom) = transform(im, box, turn)
            expected = np.zeros_like(changed)
            expected[y:bottom, x:right] = 255
            np.testing.assert_array_equal(changed, expected)
            self.assertIsNone(transform(im, None, turn)[1])
