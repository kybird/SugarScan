"""Exercise actual CocoBand -> sampler -> tensors -> assignment on stored PNGs."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_band import CocoBand, NegRatioBatchSampler, assign

HERE=Path(__file__).resolve().parent


class DetectorV2Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(prefix="detector_v2_inputs_")
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        (self.root/"annotations").mkdir();(self.root/"train2017").mkdir()
        self.coco=dict(images=[],annotations=[])
        self.rows=[]
        for i,kind in enumerate(("positive","negative","ignore")):
            a=np.full((24,32),40+i*40,np.uint8);a[3:21,2:25]+=40
            path=self.root/"train2017"/(kind+".png");cv2.imwrite(str(path),a)
            self.coco["images"].append(dict(id=i,file_name=path.name,width=32,height=24))
            # Deliberately stale COCO annotations for all 3 kinds.
            self.coco["annotations"].append(dict(image_id=i,bbox=[1,1,5,5]))
            self.rows.append(dict(id=kind,target_schema_version=2,w=32,h=24,
                detector_target=kind,box=[2,3,25,21] if kind=="positive" else None,
                content_kind="glucose" if kind=="positive" else "no_device",
                digit_band_present=kind=="positive",reader_target_kind="ignore",
                reader_label=None,legibility="unknown",target_evidence=dict(
                    method="test_fixture",reason="explicit_final_frame_target",crop_state="not_selected",
                    crop_sha256=None,image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
        self.save()

    def save(self):
        (self.root/"annotations/instances_train2017.json").write_text(json.dumps(self.coco))
        (self.root/"targets_v2.jsonl").write_text("\n".join(map(json.dumps,self.rows)),encoding="utf-8")
        # Intentionally conflicts with v2: it must never win.
        (self.root/"manifest.jsonl").write_text("\n".join(json.dumps(dict(id=r["id"],has_band=1,label="123")) for r in self.rows))

    def dataset(self, **kwargs):
        return CocoBand(self.root,"instances_train2017.json",size=64,**kwargs)

    def test_actual_dataset_sampler_batch_and_loss_assignment(self):
        ds=self.dataset(include_neg=True)
        self.assertEqual((len(ds.items),ds.pos_idx,ds.neg_idx,ds.ignored_count),(2,[0],[1],1))
        self.assertEqual(ds.items[0][1],[2,3,25,21])
        sampler=NegRatioBatchSampler(ds.pos_idx,ds.neg_idx,2,.5,1,seed=123)
        x,b,has=next(iter(DataLoader(ds,batch_sampler=sampler,num_workers=0)))
        self.assertEqual(tuple(x.shape),(3,1,64,64))
        self.assertEqual(int(has.sum()),2)
        torch.testing.assert_close(b[0],torch.tensor([4.,14.,50.,50.]))
        pos,_=assign(b,4,4,16,1.5,force=has.view(-1).bool())
        self.assertTrue(pos[:2].any());self.assertFalse(pos[2].any())
        loss=torch.nn.functional.binary_cross_entropy_with_logits(torch.zeros_like(pos,dtype=torch.float32),pos.float())
        self.assertTrue(torch.isfinite(loss))

    def test_excluding_negatives_still_skips_ignore(self):
        ds=self.dataset()
        self.assertEqual((len(ds.items),len(ds.pos_idx),len(ds.neg_idx),ds.ignored_count),(1,1,0,1))

    def test_positive_without_coco_annotation_uses_bound_target(self):
        self.coco["annotations"]=[];self.save()
        self.assertEqual(self.dataset(include_neg=True).items[0][1],[2,3,25,21])

    def test_v2_does_not_read_legacy_annotation_boxes(self):
        self.coco["annotations"]=[dict(image_id=0)]
        self.save()
        self.assertEqual(self.dataset().items[0][1],[2,3,25,21])

    def test_training_refuses_missing_positive_pool_before_model_initialization(self):
        import train_band
        self.rows[0].update(detector_target="ignore",box=None);self.save()
        args=SimpleNamespace(seed=123,data=self.root,train_ann="instances_train2017.json",
            size=64,repeat=1,grow=0.,aug=False,aug_scale_min=.55,neg_ratio=.25)
        with patch.object(train_band,"BandNet") as model:
            with self.assertRaisesRegex(SystemExit,"검출 양성이 없다"):
                train_band.run(args)
            model.assert_not_called()

    def test_negative_and_ignore_do_not_follow_stale_coco_positive(self):
        ds=self.dataset(include_neg=True)
        self.assertIsNone(ds.items[1][1])
        self.assertFalse(any(p.endswith("ignore.png") for p,_ in ds.items))

    def test_positive_is_not_inferred_from_coco_when_v2_target_missing(self):
        self.rows.pop();self.save()
        with self.assertRaisesRegex(ValueError,"missing v2"):self.dataset()

    def test_extra_and_duplicate_sidecar_ids_rejected(self):
        self.rows.append(dict(self.rows[-1],id="stale"));self.save()
        with self.assertRaisesRegex(ValueError,"stale"):self.dataset()
        self.rows[-1]["id"]="ignore";self.save()
        with self.assertRaisesRegex(ValueError,"duplicate id"):self.dataset()

    def test_png_hash_substitution_rejected_even_for_ignored_row(self):
        path=self.root/"train2017/ignore.png"
        cv2.imwrite(str(path),np.zeros((24,32),np.uint8))
        with self.assertRaisesRegex(ValueError,"PNG hash mismatch"):self.dataset()

    def test_actual_shape_and_coco_shape_must_match(self):
        self.rows[0]["w"]=33;self.save()
        with self.assertRaisesRegex(ValueError,"dimensions mismatch"):self.dataset()
        self.rows[0]["w"]=32;self.coco["images"][0]["height"]=25;self.save()
        with self.assertRaisesRegex(ValueError,"dimensions mismatch"):self.dataset()

    def test_nan_and_out_of_bounds_positive_box_rejected(self):
        for box in ([2,3,float("nan"),21],[2,3,35,21],None):
            self.rows[0]["box"]=box;self.save()
            with self.assertRaisesRegex(ValueError,"target|box"):self.dataset()

    def test_unknown_target_and_wrong_schema_rejected(self):
        self.rows[0]["detector_target"]="missing";self.save()
        with self.assertRaisesRegex(ValueError,"invalid v2"):self.dataset()
        self.rows[0]["detector_target"]="positive";self.rows[0]["target_schema_version"]=1;self.save()
        with self.assertRaisesRegex(ValueError,"invalid v2"):self.dataset()

    def test_duplicate_coco_and_path_escape_rejected(self):
        self.coco["images"][1]["id"]=0;self.save()
        with self.assertRaisesRegex(ValueError,"duplicate COCO"):self.dataset()
        self.coco["images"][1]["id"]=1;self.coco["images"][1]["file_name"]="../negative.png";self.save()
        with self.assertRaisesRegex(ValueError,"basename"):self.dataset()

    def test_versioned_manifest_without_sidecar_cannot_fall_back(self):
        (self.root/"targets_v2.jsonl").unlink()
        (self.root/"manifest.jsonl").write_text(json.dumps(self.rows[0]))
        with self.assertRaisesRegex(ValueError,"requires targets_v2"):self.dataset()

    def test_legacy_pixel_box_and_seeded_augmentation_match_frozen_trainer(self):
        path=HERE/"_diag/controlled_reference_frozen_sources_20261121/train_band.py"
        if not path.exists():self.skipTest("requires hash-archived historical trainer")
        expected=json.loads((path.parent/"source_hashes.json").read_text())["train_band.py"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),expected)
        spec=importlib.util.spec_from_file_location("old_train_band",path)
        old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
        (self.root/"targets_v2.jsonl").unlink()
        # One explicitly negative legacy frame; missing annotation remains explicit.
        self.coco["annotations"]=self.coco["annotations"][:2]
        (self.root/"annotations/instances_train2017.json").write_text(json.dumps(self.coco))
        (self.root/"manifest.jsonl").write_text("\n".join(json.dumps(dict(id=r["id"],has_band=0 if r["id"]=="ignore" else 1,label=None if r["id"]=="ignore" else "123")) for r in self.rows))
        for aug in (False,True):
            new=self.dataset(include_neg=True,aug=aug)
            prior=old.CocoBand(self.root,"instances_train2017.json",size=64,include_neg=True,aug=aug)
            self.assertEqual(new.items,prior.items)
            for i in range(len(new.items)):
                random.seed(123);a=new[i]
                random.seed(123);b=prior[i]
                for aa,bb in zip(a,b):torch.testing.assert_close(aa,bb,rtol=0,atol=0)


if __name__=="__main__":unittest.main()
