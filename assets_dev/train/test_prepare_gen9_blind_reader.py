"""Candidate contracts with artificial arrays/reviews only; no actual blind QA."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from prepare_gen9_blind_reader import crop_actual,array_dhash,features,adjudicate,sha
from audit_split_leakage import dhash


class BlindPrepareTest(unittest.TestCase):
    def test_crop_exact_truncation_no_gt_fallback(self):
        a=np.arange(100,dtype=np.uint8).reshape(10,10)
        crop,edges=crop_actual(a,[-.1,1.9,7.8,9.9])
        self.assertEqual(edges,[0,1,7,9])
        self.assertTrue(np.array_equal(crop,cv2.resize(a[1:9,:7],(144,96))))
        with self.assertRaisesRegex(ValueError,"never substitute"):crop_actual(a,[2,2,2.9,8])

    def test_array_dhash_matches_canonical_saved_png(self):
        a=np.random.RandomState(21).randint(0,256,(96,144),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.png";cv2.imwrite(str(p),a)
            self.assertEqual(array_dhash(a),dhash(p).tolist())

    def test_unserialized_arrays_do_not_share_fake_file_hash(self):
        a=features("a","g",np.zeros((2,2),np.uint8),"not_a_file")
        b=features("b","h",np.ones((2,2),np.uint8),"not_a_file")
        self.assertNotEqual(a["file_sha256"],b["file_sha256"])

    def adjudication(self,source,reviewlist):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"sealed").mkdir();(root/"public").mkdir()
            (root/"public/manifest.json").write_text("[]")
            (root/"sealed/key.json").write_text(json.dumps([dict(token="x",source_value=source,crop_sha256="hash",
                reader_target_kind="ignore",reader_label=None,reason="pending")]))
            paths=[]
            for i,review in enumerate(reviewlist):
                p=root/(str(i)+".json");p.write_text(json.dumps([dict(token="x",sha256="hash",**review)]));paths.append(p)
            with patch("prepare_gen9_blind_reader.verify"):
                adjudicate(root,paths,root/"result.json")
            return json.loads((root/"result.json").read_text())["targets"][0]

    def test_single_individual_numeric_transcription_can_match_source(self):
        r=self.adjudication("109",[dict(status="numeric",text="109",reason="all three digits clear")])
        self.assertEqual((r["reader_target_kind"],r["reader_label"]),("numeric","109"))

    def test_source_conflict_and_reviewer_disagreement_ignore(self):
        for reviews in ([dict(status="numeric",text="100",reason="visible")],
                        [dict(status="numeric",text="109",reason="visible"),dict(status="ignore",text=None,reason="unclear")]):
            self.assertEqual(self.adjudication("109",reviews)["reader_target_kind"],"ignore")

    def test_blank_requires_absence_reason_and_cannot_relabel_positive(self):
        review=dict(status="blank",text=None,reason="uniform empty crop with no glyphs")
        self.assertEqual(self.adjudication(None,[review])["reader_target_kind"],"blank")
        self.assertEqual(self.adjudication("109",[review])["reader_target_kind"],"ignore")
        review["reason"]=""
        with self.assertRaisesRegex(ValueError,"absence evidence"):self.adjudication(None,[review])


if __name__=="__main__":unittest.main()
