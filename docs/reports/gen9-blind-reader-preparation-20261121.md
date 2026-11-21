# GEN9 individual blind reader candidate preparation

2026-11-21. Canonical preparation is `assets_dev/train/_diag/gen9_blind_reader_20261121_v3/`. This prepares existing historical synthetic training inputs for individual blind review; it does not approve labels, run reader inference, train a model, or establish new holdout performance.

## Actual candidates

The source is `synth_coco/GEN9_READER/manifest.jsonl` and its original `train2017` PNGs. The actual predicted boxes come from the existing B detector export `band_out/ps10b_det_neg25_crops.jsonl`. There are **3,999 positive, 231 no_device, and 424 off_lcd rows with non-null predicted boxes**. Null predictions are logged by stratum and are never replaced with a GT box, another model's box, or a full-frame fallback.

Prepared **64 actual crops from 64 distinct declared scene groups**:

| Sealed candidate stratum | Train | Val | Total |
|---|---:|---:|---:|
| Source says three digits containing0, excluding9 | 12 | 4 | 16 |
| Source says three digits containing9 | 12 | 4 | 16 |
| Other source three-digit string | 6 | 2 | 8 |
| Other source two-digit string | 6 | 2 | 8 |
| Source no_device name | 6 | 2 | 8 |
| Source off_lcd name | 6 | 2 | 8 |
| Total | 48 | 16 | 64 |

The first two strata provide0 and9 candidate coverage; the set contains40 source three-digit candidates and8 two-digit candidates. These are selection metadata, **not visual truth or legibility claims**. All64 remain `reader_target_kind=ignore`, `reader_label=null`, reason `pending_individual_blind_review`.

Positive ordering is deterministic SHA-256 ranking with a fixed versioned seed. Negative ordering prefers lower spatial variation of the actual144×96 crop, using mean adjacent-pixel variation only as a ranking, without a blank/readability classification threshold. A negative filename, low variation, confidence score, or original empty source label never authorizes a blank target. The preparer did not perform a visual transcription or inspect these blind images.

## Exact image and tensor binding

Every selected candidate binds the source image file/pixel SHA-256, original cached detector row, float predicted box, actual integer crop edges, crop PNG file/pixel SHA-256, and exact float32 training tensor file/byte SHA-256. Tensors are `[1,1,96,144]`, exactly `uint8/255 - .5` with no augmentation.

Coordinates use the canonical offline `eval_real_judge` / `diagnose_transferred_stacks` rule: clamp and truncate each of the four coordinates with `int`, then `cv2.resize(...,(144,96),INTER_LINEAR)`. Invalid boxes are rejected. This intentionally uses the actual evaluation convention; the legacy `BandCrops` upper-edge rounding differs and must not be applied to these reviewed tensors. Source PNG dimensions are unchanged. The existing B crop export only retains coordinates to0.1px; these frozen exported coordinates are the exact coordinates used here, and are not claimed to recover unavailable higher-precision historical detector outputs. No new detector or reader inference was performed.

The output locks the GEN9 manifest, B prediction table, declared B checkpoint, protected source artifacts, public manifest, sealed key, and guard JSON hashes. `sealed/prepare_source.py` preserves the exact executed preparation source. B checkpoint binding is declared provenance for the existing B crop table; this preparation does not recreate the old detector-export command.

The verification command rechecked all64 original files, reconstructed crops from the exact boxes, PNG and NPY file hashes, and exact tensor equality. Result: **PASS64**. Public manifest SHA-256: `bae13b1f3e2c336a755cda6476afff7423a539f6287cb9b9738aa9f84a6f8193`.

## Protected sets and train/val split

The existing `freeze_synth_regression.guard_training_inputs` is applied to each selected original image and its actual B reader crop against **620 protected inputs**:

- Frozen synthetic regression:72 source images and72 reconstructed actual B reader crops.
- Frozen DC238:238 source photographs and238 canonical cached actual B reader crops.

The DC photographs are verified against `frozen_dc238_20261121/photo-lock.json`; decoded images use `load_oriented`, while source-file dHash uses the canonical ruler's EXIF-oriented JPEG draft decode. Cached real B crops are checked against their detector-cache raw pixel hashes. Synthetic source images use the sealed reviewed regression set and original baseline boxes. Real labels/values are not used to select GEN9 candidates.

The canonical `audit_split_leakage.dhash` distance≤8, exact file/pixel, and scene-group guards are reused. During final selection **16 near aliases and1 exact alias were rejected** against protected inputs. The selected64 have zero violations. Reasons and rejected IDs are sealed in `guard.json`; conservative comparisons include source-versus-crop cases across scales. This finite approximate guard does not establish semantic independence from every conceivable evaluation scene.

Each source scene is assigned train/val before selection by a fixed group hash (25% val). A group contributes at most one selected image. Selected train/val groups do not overlap, and selected source/crop near aliases are rejected across the split. Within-split similarity is not prohibited;64 groups must not be described as64 statistically independent observations. The resulting train48/val16 is only a future Rref split: **GEN9 was already used by previous reader training**, so this val split is not an unseen holdout for historical B/C/D readers. The two protected evaluation sets remain evaluation-only.

## Public versus sealed review interface

Give reviewers **only** the canonical `public/` folder:

- `images/<anonymous_token>.png`:64 grayscale reader inputs.
- `manifest.json`: only token, relative PNG path, and PNG SHA-256.
- `review_template.json`: token/hash plus pending status, text, and reason fields.
- `REVIEW.txt`: review instructions without expected values, source IDs, candidate strata, or split.

Do not expose `sealed/` or this report to the blind reviewer. Sealed files contain the source IDs/values, split, original boxes, exact crop/tensor binding, group/protected guards, and full selection plan. Token order is independent of stratum and split, and public filenames do not contain original IDs or values.

An independently saved review JSON uses `status=numeric|blank|ignore`, literal `text` only for numeric, and a short reason. Blank requires a clear absence of digit/code content and a specific visual absence reason; uncertainty, clipped digits, nonnumeric code, or unreadability is ignore. The reviewer must not guess an expected value or use model predictions.

The reproducible `adjudicate` action allows **one or more independent sealed individual reviews**, as directed by the parent. Each review must cover every token and match its crop SHA. Numeric is eligible only when all supplied reviewers independently transcribe exactly the source string. Any disagreement, source conflict, or uncertain review remains ignore. Blank is eligible only when every supplied reviewer explicitly marks blank with an absence reason and the source row is not a positive numeric scene. A positive scene whose detector crop lost its number cannot become blank training.

The action records review-file hashes and every individual review beside the proposed target. This is individual adjudication for these exact64 tensors, not a layer/cohort extension, construction certificate, procedural-clean claim, or automatic approval of the remaining GEN9 corpus. No real review JSON has been adjudicated by this preparer. Export to the parent's future training contract is a separate task; the output does not bypass the existing certified-reader loader.

## Reproduction

Run from the repository root in the existing environment. Prepare and adjudication use exclusive new outputs; choose a fresh directory for another preparation. Existing incomplete first preparation and earlier v2 outputs are preserved but are not canonical.

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/prepare_gen9_blind_reader.py prepare --out assets_dev/train/_diag/gen9_blind_reader_20261121_v3

& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/prepare_gen9_blind_reader.py verify --out assets_dev/train/_diag/gen9_blind_reader_20261121_v3

# Later, after actual independent reviews exist; this command was not run on real reviews:
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -u assets_dev/train/prepare_gen9_blind_reader.py adjudicate --out assets_dev/train/_diag/gen9_blind_reader_20261121_v3 --reviews REVIEW_A.json --result NEW_ADJUDICATION.json
```

Focused artificial-input tests, from `assets_dev/train`:

```powershell
& C:/Users/admin/miniconda3/envs/melotts/python.exe -B -m unittest test_prepare_gen9_blind_reader -v
```

**6 tests PASS**: canonical crop truncation/no fallback; canonical PNG dHash parity; no shared fake-file hash for different unsaved arrays; a single independent exact numeric transcription; source conflict/reviewer disagreement ignore; explicit blank absence evidence with positive-to-blank rejection. These tests use constructed arrays and invented review values, not the actual blind PNGs or their source targets.
