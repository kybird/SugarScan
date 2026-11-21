# Orientation detector pilot v3: input guard and synthetic regression

2026-11-21. This report covers actual synthetic training-file equivalence and the frozen 72-image procedural regression only. Training and real-photo evaluation belong to the parent task. No training was launched by the verifier, no model was changed, and prior results were preserved.

## Training-file guard

`assets_dev/train/verify_orientation_pilot.py guard` checked all **384 upright + 384 quarter_turn files**, from **128 declared source scene groups**, against all **72 protected reviewed regression images**. Result: **PASS**, zero guard violations.

For every actual file it verified the declared file SHA-256, original source SHA-256, decoded grayscale pixels equal to the original or an exact `np.rot90` result, dimensions, and the bbox transformed independently using four continuous bbox-edge points. It then called the existing `freeze_synth_regression.guard_training_inputs` with actual file hash, decoded-pixel hash, source group, and canonical `audit_split_leakage.dhash` bits. Exact file/pixel, scene-group, evaluation-only, or dHash-distance ≤8 collisions are forbidden. This is an explicit approximate hash guard on these chosen inputs, not a proof against all semantic similarity in every corpus.

The treatment is a mixture: the quarter_turn arm has **64 unchanged, 32 +90-degree, and 32 -90-degree groups**, each with three member images. It is not 128 rotated groups. Both arms use the same 128 source groups and selected IDs.

Evidence: `_diag/orientation_detector_pilot_20261121_v3/training_input_guard.json` (relative to `assets_dev/train`). The JSON preserves each actual filename, file/pixel hash, dHash bits, and rotation. Input manifest SHA-256 is `b983384fa8def2161b266aa591bfeb46194d1e9d447cd9e49f772a56fc8781d0`; protected manifest SHA-256 is `f671c469edd2319e3eedacbb089d715af15d66cd3249824b43913837327ae4a3`.

## Update schedule and baseline binding

All six final v3 checkpoints have the expected final step and seed metadata. Every seed pair has **attempts=96, executed optimizer steps=96**, 96 finite nonnegative actual learning rates, and exactly equal optimizer-update JSONs including actual learning-rate order. Per-file update and planned batch-schedule hashes are recorded in the score summary. The earlier v2 AMP schedule mismatch is preserved and is not used for this comparison.

The original frozen baseline depended on an earlier `reader_crnn.py` hash. The verifier rejected direct comparison rather than weakening its source checks. Inspection showed the changed code adds certified training-dataset handling; nevertheless B@640+Bbest was actually rerun under the current source, saved as a new `baseline_B640_Bbest_current_source.json`. Its complete **72 row dictionaries exactly match** the old baseline, including boxes, scores, text, confidence, stage, outcome, and reader input hash. Detector and reader bindings also match. Each of the six candidate score files then passed strict equality of manifest, sealed review, thresholds, inference ruler, dependencies, and reader binding against this current-source baseline.

All six candidate checkpoints were inferred **once each**. The compare-only rerun used `--reuse-scores`, validating each saved detector hash and size, without rerunning candidate inference. Original outputs and baseline were not overwritten.

## Results on the frozen fixtures

All models use detector size640 and frozen Bbest reader. Gate constants are detector .25, minimum box fraction .02, reader confidence .85, integer10..600. These are the existing offline single-frame evaluation rules, not a complete live app camera/stabilizer validation.

| Model | Normal correct /8 | Normal wrong /8 | Normal unconfirmed /8 | Far correct /8 | Clear rejection false confirms /48 | Partial false confirms /8 |
|---|---:|---:|---:|---:|---:|---:|
| B baseline | 3 | 1 | 4 | 0 | 10 | 0 |
| upright seed20261121 | 0 | 0 | 8 | 0 | 0 | 1 |
| quarter_turn seed20261121 | 2 | 0 | 6 | 0 | 0 | 1 |
| upright seed20261122 | 2 | 0 | 6 | 0 | 1 | 1 |
| quarter_turn seed20261122 | 1 | 0 | 7 | 0 | 0 | 1 |
| upright seed20261123 | 2 | 0 | 6 | 0 | 3 | 1 |
| quarter_turn seed20261123 | 2 | 0 | 6 | 0 | 2 | 1 |

Every far image remains unconfirmed (8/8 for each model). Each candidate recovers some baseline clear rejection mistakes while losing normal numeric confirmations. Every candidate newly falsely confirms `regression_20261121_g5_partial`, whose missing first digit has an exact counterfactual ambiguity proof in the regression manifest. This is a material regression, even where the aggregate number of false confirmations falls.

Clear reject errors by case, with denominator8 for each case:

| Model | CODE | off | no_device | seg7_clock | HI | LO |
|---|---:|---:|---:|---:|---:|---:|
| B baseline | 3 | 0 | 0 | 0 | 5 | 2 |
| upright seed20261121 | 0 | 0 | 0 | 0 | 0 | 0 |
| quarter_turn seed20261121 | 0 | 0 | 0 | 0 | 0 | 0 |
| upright seed20261122 | 1 | 0 | 0 | 0 | 0 | 0 |
| quarter_turn seed20261122 | 0 | 0 | 0 | 0 | 0 | 0 |
| upright seed20261123 | 1 | 0 | 0 | 0 | 2 | 0 |
| quarter_turn seed20261123 | 1 | 0 | 0 | 0 | 1 | 0 |

Paired upright→quarter_turn behavior changes, using `gN_case` below for full prefix `regression_20261121_`:

| Seed | New errors from previously correct/rejected | Recovered errors |
|---|---|---|
| 20261121 | none | g2_normal, g5_normal |
| 20261122 | g7_normal | g5_code |
| 20261123 | g2_HI, g7_normal | g1_HI, g2_normal, g7_HI |

The third pair keeps the same total normal-correct count while changing which IDs succeed. Aggregate counts alone conceal this change. Full per-case stage counts and ID-level `(outcome,text,stage)` transitions are preserved in six individual score JSONs, six `*_vs_baseline.json` comparisons, and three `paired_*.json` files. `new_error_ids` means a previously correct/rejected case became wrong/unconfirmed/false_confirm; `newly_introduced_error_type_ids` also captures transitions between different error types. Text-only or stage-only changes are included in `transitions`.

These are the **same72 fixtures**, eight declared scene groups, and two canonical near-duplicate connected components. Six models do not create432 independent observations. `device_groups=null`: these primitive generic scenes have no physical meter identity. The set is an evaluation-only procedural smoke regression, not an unseen-style holdout or real-photo accuracy estimate. These results do not establish a 99% rate, and do not support approving the candidate family solely on this synthetic evaluation.

## Reproduction

Run from the repository root using the existing environment; no installation is needed. The following output paths already exist, so use a fresh result filename/directory for a new inference run.

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/verify_orientation_pilot.py guard --pilot assets_dev/train/_diag/orientation_detector_pilot_20261121_v3 --regression assets_dev/train/_diag/synth_regression_20261121_final --result assets_dev/train/_diag/orientation_detector_pilot_20261121_v3/training_input_guard.json

& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/freeze_synth_regression.py --evaluate assets_dev/train/_diag/synth_regression_20261121_final --detector assets_dev/train/band_out/ps10b_det_neg25.pt --reader assets_dev/train/reader_out/ps10b_rdr/best.pt --result assets_dev/train/_diag/orientation_detector_pilot_20261121_v3/baseline_B640_Bbest_current_source.json --size 640

& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/verify_orientation_pilot.py score --pilot assets_dev/train/_diag/orientation_detector_pilot_20261121_v3 --regression assets_dev/train/_diag/synth_regression_20261121_final --guard assets_dev/train/_diag/orientation_detector_pilot_20261121_v3/training_input_guard.json --result assets_dev/train/_diag/orientation_detector_pilot_20261121_v3/synthetic_regression_scores --baseline assets_dev/train/_diag/orientation_detector_pilot_20261121_v3/baseline_B640_Bbest_current_source.json
```

The initial six-inference invocation used the frozen baseline and stopped on the dependency mismatch after saving all six actual score files. After the current-source B rerun, the last command was actually run with `--reuse-scores`, which checks saved bindings and constructs the comparisons. This option is appropriate only when all six saved score files already exist and comparison outputs do not.

Focused tests, run from `assets_dev/train`:

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -m unittest test_verify_orientation_pilot test_freeze_synth_regression -v
```

Result: **12 tests PASS** (five verifier contracts and seven existing frozen-regression/guard corruption tests). Coverage includes independent bbox transforms, skipped updates, equal-count but reordered learning rates, changed/missing targets, stage-only transitions, exact/near/group leakage, transitive near components, and protected-manifest/image tampering. No Flutter app source was modified; full Flutter/device tests are outside this verification scope.
