"""Boundary behavior for the diagnostic stage classifier; no GPU/model needed."""
import unittest
from diagnose_transferred_stacks import classify


class StageTest(unittest.TestCase):
    def test_thresholds_and_blocked_correct_are_not_confirmations(self):
        gt = {"source": "human", "value": 123}
        for score,frac,conf,expected in ((.25,.02,.85,"correct"),(.249,.02,1,"unconfirmed"),
                                        (1,.0199,1,"unconfirmed"),(1,1,.8499,"unconfirmed")):
            self.assertEqual(classify(gt,score,frac,"123",conf)["outcome"],expected)
        self.assertEqual(classify(gt,1,1,"124",1)["outcome"],"wrong")

    def test_empty_invalid_range_and_invalid_crop_are_rejected(self):
        gt = {"source": "human", "value": 123}
        for text in ("","9","601","12.3","LO","HI"):
            self.assertEqual(classify(gt,1,1,text,1)["outcome"],"unconfirmed")
        self.assertEqual(classify(gt,1,1,"123",1,False)["stage"],"reader")

    def test_traps_require_actual_confirmation(self):
        trap = {"source":"human","value":None}
        self.assertEqual(classify(trap,1,1,"123",.85)["outcome"],"false_confirm")
        self.assertEqual(classify(trap,1,1,"123",.8499)["outcome"],"rejected")
        self.assertEqual(classify(trap,1,1,"601",1)["outcome"],"rejected")


if __name__ == "__main__":
    unittest.main()
