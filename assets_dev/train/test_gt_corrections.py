"""공용 보정 회귀 검사: python -B -m unittest test_gt_corrections -v"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from gt_corrections import load_corrections, resolve_reading


class GroundTruthCorrectionsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.image = Path(self.tmp.name) / 'photo.jpg'
        self.image.write_bytes(b'original photo bytes')
        self.cid = 'glucose_batch1/586'
        self.records = {self.cid: dict(original=113, vendor_original=131,
            corrected='113', image_sha256=hashlib.sha256(self.image.read_bytes()).hexdigest())}

    def test_already_fixed_and_original_deliveries_use_same_truth(self):
        for delivered in (113, 131, '113', '131'):
            with self.subTest(delivered=delivered):
                self.assertEqual(resolve_reading(self.cid, delivered, self.records,
                                                self.image, source_value=131), 113)

    def test_unknown_disagreement_still_fails(self):
        with self.assertRaisesRegex(ValueError, 'Unregistered GT mismatch'):
            resolve_reading('another', 113, self.records, self.image, source_value=131)

    def test_new_source_value_requires_review(self):
        with self.assertRaisesRegex(ValueError, 'does not cover source values'):
            resolve_reading(self.cid, 113, self.records, self.image, source_value=999)

    def test_another_image_cannot_inherit_correction(self):
        self.image.write_bytes(b'different photo')
        with self.assertRaisesRegex(ValueError, 'image hash mismatch'):
            resolve_reading(self.cid, 113, self.records, self.image)

    def test_duplicate_rows_fail(self):
        path = Path(self.tmp.name) / 'fixes.jsonl'
        row = json.dumps(dict(id=self.cid, original=131, corrected='113')) + '\n'
        path.write_text(row * 2, encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate or empty'):
            load_corrections(path)

    def test_repository_registry_keeps_verified_value_and_source(self):
        record = load_corrections()[self.cid]
        self.assertEqual(record['corrected'], '113')
        self.assertEqual(record['vendor_original'], 131)
        self.assertTrue(record['image_sha256'])


if __name__ == '__main__':
    unittest.main()
