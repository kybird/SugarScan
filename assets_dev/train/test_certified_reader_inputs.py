import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import torch
from reader_crnn import BandCrops, collate
from export_gen9_reader_targets import export


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BoundCropsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.crop = np.arange(96*144,dtype=np.uint8).reshape(96,144)
        self.tensor = self.crop[None,None].astype(np.float32)/255-.5
        png = self.root/"crop.png"
        cv2.imwrite(str(png), self.crop)
        tensor_path = self.root/"tensor.npy"
        np.save(tensor_path, self.tensor)
        evidence = dict(method="sealed_blind_layer_and_individual_certificate_v1",reason="both_required_checks_passed",
                        certificate_valid=True,crop_state="selected",crop_path=str(png),image_path=str(png),
                        crop_sha256=digest(png),image_sha256=digest(png),tensor_path=str(tensor_path),
                        tensor_file_sha256=digest(tensor_path),tensor_sha256=hashlib.sha256(self.tensor.tobytes()).hexdigest())
        numeric = dict(id="x",recipe="test",layer="approved",cohort_status="approved_layer",box=[0,0,144,96],
                       actual_pred_box=[0,0,144,96],target_schema_version=2,content_kind="glucose",
                       digit_band_present=True,legibility="readable",detector_target="positive",
                       reader_target_kind="numeric",reader_label="41",target_evidence=evidence)
        ignored = dict(numeric,id="unknown",reader_label=None,reader_target_kind="ignore",legibility="unknown")
        blank = dict(numeric,id="empty",content_kind="no_device", reader_target_kind="blank",reader_label="",
                     detector_target="negative",digit_band_present=False,
                     target_evidence=dict(evidence,reason="no_target_sequence_in_final_crop"))
        self.rows = [numeric,ignored,blank]
        self.save()

    def save(self):
        path = self.root/"bound_targets_v2.jsonl"
        path.write_text("\n".join(map(json.dumps,self.rows)),encoding="utf-8")
        (self.root/"adjudication.json").write_text(json.dumps(dict(rows=3,approved_layers=["approved"],
            bound_targets_sha256=digest(path))),encoding="utf-8")

    def test_sampler_uses_exact_normalized_tensor_and_explicit_targets(self):
        ds = BandCrops(self.root)
        self.assertEqual((len(ds),ds.skipped),(2,1))
        batch = collate([ds[0],ds[1]])
        self.assertEqual(batch[-1],["41",""])
        torch.testing.assert_close(batch[0][0],torch.from_numpy(self.tensor[0]),atol=0,rtol=0)

    def test_transform_or_alternate_box_refused(self):
        for kwargs in [dict(jitter=.01),dict(aug=True),dict(aug_paddle=True),dict(boxes="other.json")]:
            with self.assertRaises(ValueError):
                BandCrops(self.root, **kwargs)

    def test_tensor_substitution_refused(self):
        np.save(self.root/"tensor.npy", self.tensor+1)
        with self.assertRaisesRegex(ValueError,"changed tensor"):
            BandCrops(self.root)

    def test_unapproved_or_raw_target_refused(self):
        self.rows[0]["layer"] = "quarantined"
        self.save()
        with self.assertRaisesRegex(ValueError,"unapproved"):
            BandCrops(self.root)
        (self.root/"bound_targets_v2.jsonl").rename(self.root/"targets_v2.jsonl")
        with self.assertRaisesRegex(ValueError,"raw v2"):
            BandCrops(self.root)

    def test_individual_review_export_keeps_splits_and_rechecks_seal(self):
        evidence = self.rows[0]["target_evidence"]
        base = dict(id="train-image", scene_group_id="train-scene", split="train",
                    source_negative_name=None, source_path=evidence["image_path"],
                    source_sha256=evidence["image_sha256"], actual_pred_box=[0, 0, 144, 96],
                    crop_path=evidence["crop_path"], crop_sha256=evidence["crop_sha256"],
                    tensor_path=evidence["tensor_path"], tensor_file_sha256=evidence["tensor_file_sha256"],
                    tensor_sha256=evidence["tensor_sha256"], token="sealA", reader_target_kind="numeric",
                    reader_label="41", reason="reviewed")
        other = dict(base, id="val-image", scene_group_id="val-scene", split="val", token="sealB",
                     source_negative_name="no_device", reader_target_kind="blank", reader_label="")
        review = self.root/"review.json"
        review.write_text("[]", encoding="utf-8")
        source = self.root/"joined.json"
        source.write_text(json.dumps(dict(targets=[base,other],counts={"numeric":1,"blank":1},
                                         review_seals=[dict(path=str(review),sha256=digest(review))])),
                          encoding="utf-8")
        out = self.root/"export"
        export(source, out)
        self.assertEqual(BandCrops(out/"train")[0][-1],"41")
        self.assertEqual(BandCrops(out/"val")[0][-1],"")
        review.write_text("[{}]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "seals"):
            BandCrops(out/"train")
