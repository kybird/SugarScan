"""합성 타깃 규약 검증 — 동결 산출 통과 + 반례 기각 (2026-11-22).

규약 정본: docs/reports/synth-target-contract-20261122.md (synth_target_contract).
정상 경로는 동결 산출 전수가 통과해야 하고, 반례는 실제 사례에서 한 필드만
바꿔 규칙이 기각하는지 확인한다. 실행: melotts 환경에서 저장소 루트의
assets_dev/train 에서 `python -m unittest test_synth_target_contract -v`.
"""
import copy
import json
import os
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEN9 = HERE / "_diag" / "gen9_certified_reader_20261122"
DCTX = HERE / "_diag" / "dcontext_pool_20261122_bound" / "targets_v2.jsonl"
FAR = HERE / "_diag" / "far_blind_pairs_20261122" / "summary.json"

from synth_target_contract import contract_errors, validate_rows  # noqa: E402
from certified_reader_inputs import load_bound_reader_set  # noqa: E402


def rows_of(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


class FrozenConformance(unittest.TestCase):
    """AC#1 — 동결 산출이 규약을 통과하고 로더가 그대로 읽는다."""

    @classmethod
    def setUpClass(cls):
        cls.train = rows_of(GEN9 / "train" / "bound_targets_v2.jsonl")
        cls.val = rows_of(GEN9 / "val" / "bound_targets_v2.jsonl")
        cls.dctx = rows_of(DCTX)

    def test_gen9_train_val_conform(self):
        self.assertEqual(validate_rows(self.train), [])
        self.assertEqual(validate_rows(self.val), [])

    def test_dcontext_code_pairs_conform(self):
        self.assertEqual(validate_rows(self.dctx), [])
        code = [r for r in self.dctx if r["content_kind"] == "code"]
        self.assertEqual(len(code), 12)
        self.assertTrue(all(r["reader_target_kind"] == "ignore" for r in code))

    def test_loader_accepts_certified_set(self):
        prev = os.getcwd()
        os.chdir(HERE.parents[1])  # 봉인 경로는 저장소 루트 기준(기존 재현 관례)
        try:
            items, _, skipped, sha = load_bound_reader_set(GEN9 / "train", 96, 144)
        finally:
            os.chdir(prev)
        report = json.loads((GEN9 / "train" / "adjudication.json").read_text(encoding="utf-8"))
        self.assertEqual(len(items) + skipped, report["rows"])
        self.assertEqual(sha, report["bound_targets_sha256"])

    def test_far_numeric_only_for_gate_reached(self):
        summary = json.loads(FAR.read_text(encoding="utf-8"))
        self.assertEqual(summary["far_review_n"], summary["far_gate_reached_n"])
        self.assertEqual(summary["far_review_n"], 2)


class Counterexamples(unittest.TestCase):
    """AC#2 — 잘림·CODE·특수표시·단위·불명·모델 전사·분할 교차의 반례."""

    @classmethod
    def setUpClass(cls):
        cls.base = copy.deepcopy(rows_of(GEN9 / "train" / "bound_targets_v2.jsonl")[0])
        cls.code = copy.deepcopy(next(r for r in rows_of(DCTX) if r["content_kind"] == "code"))

    def mutate(self, row, **fields):
        row = copy.deepcopy(row)
        row.update(fields)
        return row

    def assert_rejected(self, row, needle):
        errors = contract_errors(row)
        self.assertTrue(any(needle in e for e in errors),
                        f"expected {needle!r} in {errors}")

    def test_n1_clipping_is_ignore_not_numeric(self):
        """부분 잘림으로 원값 불명 — numeric 불가, ignore+null 라벨은 통과.
        실제 근거: Datumo 사람 제외 2431·2489·1826(frame-cuts-digit-field)."""
        clipped = self.mutate(self.base, legibility="unknown")
        self.assert_rejected(clipped, "readable complete numeric label")
        handled = self.mutate(self.base, reader_target_kind="ignore",
                              reader_label=None, legibility="unknown")
        self.assertEqual(contract_errors(handled), [])

    def test_n2_code_crop_must_not_be_blank(self):
        """숫자가 보이는 CODE 크롭을 reader blank 로 쓰지 않는다(dcontext 규약)."""
        blanked = self.mutate(self.code, reader_target_kind="blank", reader_label="")
        self.assert_rejected(blanked, "must not become blank")

    def test_n3_code_context_is_not_numeric(self):
        coded = self.mutate(self.base, content_kind="code")
        self.assert_rejected(coded, "numeric requires content_kind=glucose")

    def test_n4_special_display_never_numeric(self):
        """888/Er/000/12H/HI/LO 등 특수표시는 special — numeric·blank 금지.
        실제 근거: DC238 무라벨 맥락 감사(888·Er2·000·12H)."""
        special = self.mutate(self.base, content_kind="special")
        self.assert_rejected(special, "numeric requires content_kind=glucose")
        special_blank = self.mutate(special, reader_target_kind="blank", reader_label="")
        self.assert_rejected(special_blank, "must not become blank")

    def test_n5_decimal_unit_label_rejected(self):
        """mmol 소수 표기(8.6)는 numeric 라벨이 될 수 없다(정수 mg/dL 스코프)."""
        decimal = self.mutate(self.base, reader_label="8.6")
        self.assertTrue(contract_errors(decimal))

    def test_n6_glucose_unknown_is_ignore_not_blank(self):
        """unknown 과 blank 는 다르다 — glucose 불명 크롭의 blank 금지."""
        unknown_blank = self.mutate(self.base, reader_target_kind="blank",
                                    reader_label="", legibility="unknown")
        self.assert_rejected(unknown_blank, "blank requires explicit final-crop absence evidence")

    def test_n7_model_transcription_cannot_establish_target(self):
        model = copy.deepcopy(self.base)
        model["target_evidence"]["method"] = "model_greedy_output"
        self.assert_rejected(model, "method not allowed")

    def test_n8_scene_group_must_not_cross_splits(self):
        other = self.mutate(self.base, id=self.base["id"] + "_x", split="val")
        errors = validate_rows([self.base, other])
        self.assertTrue(any("crosses splits" in e for e in errors))

    def test_n9_numeric_scope_10_600(self):
        low = self.mutate(self.base, reader_label="5")
        self.assert_rejected(low, "outside mg/dL scope")


if __name__ == "__main__":
    unittest.main()
