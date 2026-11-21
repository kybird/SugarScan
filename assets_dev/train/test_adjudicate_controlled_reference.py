"""Error injection against frozen reference adjudication; no training/inference."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np

from adjudicate_controlled_reference import adjudicate, load, sha, write_result, HERE

CANONICAL = HERE/"_diag/controlled_reference_20261121"
BLIND = HERE/"_diag/controlled_reference_20261121_v1_final"
SEAL = "b9aaf1ab109dd8f69cb362a8456feab493fe8d7318d59a51bfeb369755f811cd"
SOURCES = HERE/"_diag/controlled_reference_frozen_sources_20261121"


def save(path, value):
    path.write_text(json.dumps(value,indent=2),encoding="utf-8")


@unittest.skipUnless(CANONICAL.is_dir() and SOURCES.is_dir() and (BLIND/"blind_transcriptions_b.json").is_file(),
                     "requires explicit frozen controlled-reference cohort and sealed B review")
class AdjudicatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="reference_adjudication_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.c, self.b = self.root/"canonical", self.root/"blind"
        shutil.copytree(CANONICAL,self.c)
        self.b.mkdir()
        shutil.copytree(BLIND/"blind_reader_crops",self.b/"blind_reader_crops")
        for root in (self.c,self.b):
            manifest = load((CANONICAL if root == self.c else BLIND)/"blind_manifest.json")
            for r in manifest:r["path"] = str(root/"blind_reader_crops"/(r["token"]+".png"))
            save(root/"blind_manifest.json",manifest)
        self.review = self.root/"review.json"
        shutil.copyfile(BLIND/"blind_transcriptions_b.json",self.review)
        self.seal = SEAL

    def run_audit(self):
        return adjudicate(self.c,self.b,[("B",self.review,self.seal)],source_root=SOURCES)

    def mutate_review(self, fn):
        review = load(self.review); fn(review); save(self.review,review)
        self.seal = sha(self.review)  # New independent fixture seal, never reseal real evidence.

    def rows(self):
        return [json.loads(s) for s in (self.c/"manifest.jsonl").read_text().splitlines()]

    def save_rows(self, rows):
        (self.c/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")

    def test_frozen_real_result_and_pending_preservation(self):
        before = (self.c/"manifest.jsonl").read_bytes()
        targets,report,tensors=self.run_audit()
        self.assertEqual((report["rows"],report["reviewer_count"],report["certificate_valid"],report["numeric"],report["ignored"]),(64,1,42,5,59))
        self.assertEqual((report["blind_exact_matches"],report["blind_mismatches"],report["blind_ambiguous"]),(54,10,0))
        self.assertEqual(report["approved_layers"],["dark_on_light_t14_digits2"])
        self.assertEqual((self.c/"manifest.jsonl").read_bytes(),before)
        self.assertTrue(all(r["reader_target_kind"]=="ignore" for r in targets if r["construction_status"]=="fail"))
        out=self.root/"new_bound";write_result(out,targets,report,tensors)
        for row in targets:
            e=row["target_evidence"]
            self.assertEqual(sha(e["tensor_path"]),e["tensor_file_sha256"])
            a=np.load(e["tensor_path"],allow_pickle=False)
            self.assertEqual(a.shape,(1,1,96,144));self.assertEqual(a.dtype,np.float32)
            np.testing.assert_array_equal(a,tensors[row["id"]])
        with self.assertRaises(FileExistsError):write_result(out,targets,report,tensors)
        tensors[targets[0]["id"]][0,0,0,0]+=0.1
        with self.assertRaisesRegex(ValueError,"output tensor binding"):
            write_result(self.root/"bad_tensor",targets,report,tensors)
        self.assertFalse((self.root/"bad_tensor").exists())

    def test_ambiguous_quarantines_entire_previously_approved_layer(self):
        token=next(r["token"] for r in load(self.c/"blind_key.json") if r["id"]=="reference_v1_008")
        self.mutate_review(lambda rows: next(r for r in rows if r["token"]==token).update(text="ambiguous"))
        targets,report,_=self.run_audit()
        self.assertEqual(report["numeric"],0)
        self.assertTrue(all(r["reader_label"] is None for r in targets))

    def test_wrong_transcription_quarantines_layer(self):
        token=next(r["token"] for r in load(self.c/"blind_key.json") if r["id"]=="reference_v1_008")
        self.mutate_review(lambda rows: next(r for r in rows if r["token"]==token).update(text="999"))
        self.assertEqual(self.run_audit()[1]["numeric"],0)

    def test_transcription_seal_change_aborts(self):
        self.review.write_bytes(self.review.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"sealed transcription"):self.run_audit()

    def test_review_crop_hash_change_aborts(self):
        self.mutate_review(lambda rows: rows[0].update(crop_sha256="0"*64))
        with self.assertRaisesRegex(ValueError,"review crop hash"):self.run_audit()

    def test_missing_and_duplicate_token_abort(self):
        original=self.review.read_bytes()
        self.mutate_review(lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError,"coverage"):self.run_audit()
        self.review.write_bytes(original)
        self.mutate_review(lambda rows: rows.append(copy.deepcopy(rows[0])))
        with self.assertRaisesRegex(ValueError,"duplicate"):self.run_audit()

    def test_blind_png_replaced_aborts(self):
        path=next((self.b/"blind_reader_crops").glob("*.png"))
        a=cv2.imread(str(path),0);a[0,0]^=255;cv2.imwrite(str(path),a)
        with self.assertRaisesRegex(ValueError,"blind image hash"):self.run_audit()

    def test_key_value_and_row_shape_abort(self):
        key=load(self.c/"blind_key.json");key[0]["expected_text"]="123";save(self.c/"blind_key.json",key)
        with self.assertRaisesRegex(ValueError,"plan/key/row"):self.run_audit()

    def test_duplicate_row_aborts(self):
        rows=self.rows();rows.append(copy.deepcopy(rows[0]));self.save_rows(rows)
        with self.assertRaisesRegex(ValueError,"duplicate"):self.run_audit()

    def test_missing_pass_certificate_prevents_numeric(self):
        (self.c/"certificates/reference_v1_008.json").unlink()
        targets,report,_=self.run_audit()
        self.assertEqual(report["numeric"],4)
        self.assertEqual(next(r for r in targets if r["id"]=="reference_v1_008")["reader_target_kind"],"ignore")

    def test_tensor_and_counterfactual_certificate_tampering_prevent_numeric(self):
        path=self.c/"certificates/reference_v1_008.json";original=load(path)
        for mutation in (lambda c:c.update(tensor_sha256="0"*64),
                         lambda c:c["digits"][0]["counterfactual_reader_rasters"]["0"].update(different_pixel_count=0)):
            cert=copy.deepcopy(original);mutation(cert);save(path,cert)
            self.assertEqual(self.run_audit()[1]["numeric"],4)

    def test_certificate_provenance_tampering_prevents_numeric(self):
        path=self.c/"certificates/reference_v1_008.json";original=load(path)
        for key in ("recipe_plan_sha256","image_file_sha256","crop_file_sha256","detector_checkpoint_sha256"):
            cert=copy.deepcopy(original);cert[key]="0"*64;save(path,cert)
            self.assertEqual(self.run_audit()[1]["numeric"],4)

    def test_human_readable_but_slot_clipped_stays_ignore_even_with_forged_pass(self):
        rows=self.rows();rows[0]["construction_status"]="pass";rows[0]["construction_failure"]=None;self.save_rows(rows)
        key=load(self.c/"blind_key.json");key[0]["construction_status"]="pass";save(self.c/"blind_key.json",key)
        targets,report,_=self.run_audit()
        row=next(r for r in targets if r["id"]=="reference_v1_000")
        self.assertEqual(row["reader_target_kind"],"ignore")
        self.assertIn("loses digit-field support",row["target_evidence"]["certificate_failure"])

    def test_changed_actual_box_prevents_numeric(self):
        rows=self.rows();rows[8]["actual_pred_box"][1]+=1;self.save_rows(rows)
        self.assertEqual(self.run_audit()[1]["numeric"],4)

    def test_source_hash_drift_aborts(self):
        summary=load(self.c/"summary.json");summary["source_hashes"]["controlled_reference_check.py"]="0"*64;save(self.c/"summary.json",summary)
        with self.assertRaisesRegex(ValueError,"source hash drift"):self.run_audit()

    def test_row_image_crop_binding_mismatch_aborts(self):
        rows=self.rows();rows[8]["target_evidence"]["crop_sha256"]="0"*64;self.save_rows(rows)
        with self.assertRaisesRegex(ValueError,"row/image/crop"):self.run_audit()

    def test_shape_contract_aborts(self):
        rows=self.rows();rows[8]["w"]=100;self.save_rows(rows)
        with self.assertRaisesRegex(ValueError,"target contract"):self.run_audit()

    def test_duplicate_reviewer_and_empty_review_abort(self):
        with self.assertRaisesRegex(ValueError,"at least one"):adjudicate(self.c,self.b,[],source_root=SOURCES)
        with self.assertRaisesRegex(ValueError,"duplicate reviewer"):
            adjudicate(self.c,self.b,[("B",self.review,self.seal),("B",self.review,self.seal)],source_root=SOURCES)

    def test_current_source_drift_is_not_hidden_by_archived_sources(self):
        with self.assertRaisesRegex(ValueError,"source hash drift"):
            adjudicate(self.c,self.b,[("B",self.review,self.seal)])
        self.assertEqual(self.run_audit()[1]["numeric"],5)
        archive=self.root/"tampered_sources";shutil.copytree(SOURCES,archive)
        p=archive/"controlled_reference_check.py";p.write_bytes(p.read_bytes()+b"\n# changed\n")
        with self.assertRaisesRegex(ValueError,"source hash drift"):
            adjudicate(self.c,self.b,[("B",self.review,self.seal)],source_root=archive)

    def test_wrong_checkpoint_is_rejected_with_historical_sources(self):
        p=self.root/"bad.pt";p.write_bytes(b"not the frozen checkpoint")
        with self.assertRaisesRegex(ValueError,"checkpoint hash drift"):
            adjudicate(self.c,self.b,[("B",self.review,self.seal)],source_root=SOURCES,detector_checkpoint=p)


if __name__=="__main__":unittest.main()
