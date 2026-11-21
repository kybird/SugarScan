"""Independent geometry, matched actual update, and paired-score contracts."""
import copy
import unittest

from verify_orientation_pilot import rotated_box,verify_update_pair,compare_rows


class PilotVerifierTest(unittest.TestCase):
    def test_continuous_bbox_quarter_turns(self):
        self.assertEqual(rotated_box([2,3,8,7],10,20,1),[3,2,7,8])
        self.assertEqual(rotated_box([2,3,8,7],10,20,-1),[13,2,17,8])
        self.assertIsNone(rotated_box(None,10,20,1))

    def test_skipped_step_cannot_match_attempt_budget(self):
        valid=dict(attempts=3,executed=3,learning_rates=[0,.1,.2])
        verify_update_pair(valid,copy.deepcopy(valid),3)
        corrupted=copy.deepcopy(valid);corrupted["executed"]=2
        with self.assertRaisesRegex(ValueError,"budget"):verify_update_pair(valid,corrupted,3)

    def test_equal_counts_cannot_hide_different_actual_learning_rates(self):
        valid=dict(attempts=3,executed=3,learning_rates=[0,.1,.2])
        bad=copy.deepcopy(valid);bad["learning_rates"]=[0,.2,.1]
        with self.assertRaisesRegex(ValueError,"schedules"):verify_update_pair(valid,bad,3)
        bad=copy.deepcopy(valid);bad["learning_rates"].pop()
        with self.assertRaisesRegex(ValueError,"budget"):verify_update_pair(valid,bad,3)

    def test_stage_transition_and_new_error_are_distinct(self):
        rows=[dict(id="a",case="normal",expected_behavior="readable_numeric",outcome="correct",text="123",stage="confirmed"),
              dict(id="b",case="code",expected_behavior="must_not_confirm",outcome="rejected",text="",stage="det_score")]
        after=copy.deepcopy(rows);after[0].update(outcome="unconfirmed",stage="read_conf")
        after[1]["stage"]="band_fraction"
        result=compare_rows(rows,after)
        self.assertEqual(result["new_error_ids"],["a"])
        self.assertEqual([r["id"] for r in result["transitions"]],["a","b"])
        self.assertEqual(compare_rows(after,rows)["recovered_ids"],["a"])

    def test_missing_id_or_modified_target_rejected(self):
        rows=[dict(id="a",case="normal",expected_behavior="readable_numeric",outcome="correct",text="12",stage="confirmed")]
        with self.assertRaisesRegex(ValueError,"coverage"):compare_rows(rows,[])
        changed=copy.deepcopy(rows);changed[0]["case"]="code"
        with self.assertRaisesRegex(ValueError,"target"):compare_rows(rows,changed)


if __name__=="__main__":unittest.main()
