# Preprocessing Issue and Required Fix

> **Status: completed in Version 2.** This document records the issue and the
> corrective work. The original 144-run V2 baseline matrix (zero-shot,
> scratch, and FT0) passed the checks below; FT1-FT3 were evaluated later in a
> separate 144-run extension.

## Executive summary

Version 1 had a **real preprocessing consistency issue**. The model could still
train and produce accuracy values, but not every video was represented using
the same temporal sampling process:

- **831 landmark files** contain **18–33 sampled frames**, and three contain 35 frames.
- **30 landmark files** contain **more than 80 frames**.
- All 30 high-frame-count files belong to **`signer_01`** and cover the first ten classes, with all three camera views.
- Every sequence is later resampled to **64 model-input frames**.

This meant most clips were heavily interpolated from a small number of
observations, while the 30 affected clips were downsampled from much denser
observations. Their final tensor shapes were identical, but their information
content and motion characteristics were not.

There was also a separate experiment-reuse issue: two front-view results were
inherited from one-epoch smoke tests and were treated as completed runs.

Those results are therefore retained as a **provisional Version 1 experiment**,
not presented as the final clean baseline. Version 2 corrected the
preprocessing, regenerated the features in a new versioned directory, and
reran the three baseline conditions under identical inputs.

## Experiment context

The three baseline conditions are:

1. **Zero-shot:** evaluate the ASL-trained baseline directly on SgSL.
2. **SgSL scratch:** train a new GRU using only SgSL data.
3. **ASL-to-SgSL fine-tuning:** initialize from the ASL model and fine-tune on SgSL.

The first two conditions mainly provide controls demonstrating whether transfer learning is useful. After a clean, comparable baseline has been established, future model-development experiments can focus mainly on fine-tuning.

## Issue 1: mixed temporal sampling in the landmark cache

### Expected behavior

The original video decoder in `scripts/experiments/sgsl_adaptation_common.py` processed every fourth source frame. For videos recorded at approximately 30 frames per second (fps), this produced landmark observations at approximately 7.5 fps.

The relevant logic is effectively:

```python
if source_index % 4:
    continue
```

If this rule is applied consistently, clips of similar duration should have roughly similar cached-frame counts.

### Observed evidence

Inspection of all 864 cached landmark tensors found two different groups:

| Cache group | Number of files | Typical cached frames | Approximate sampling rate |
|---|---:|---:|---:|
| Quarter-rate group | 834 | 18–35 (831 are 18–33; three are 35) | approximately 7.5 fps |
| High-rate group | 30 | more than 80 | approximately 30 fps |

The 30 high-rate files are not randomly distributed. They all belong to `signer_01` and consist of the first ten classes across three views:

`apple`, `appointment`, `basketball`, `bed`, `before`, `bird`, `brother`, `cold`, `corn`, and `dog`.

For example, the cached front-view `apple` sequence for `signer_01` has 105 frames over approximately 3.50 seconds, or about 30 fps. The corresponding sequences for the other signers contain about 23–30 frames, or approximately 7.5 fps.

This pattern strongly suggests that the 30 cached files were generated using an older extraction configuration and then reused after the extractor changed to every-fourth-frame sampling. The exact history cannot be proven from the tensors alone, but the mixed cache is directly observable.

The cached model timestamps indicate a second likely inconsistency. The full
pose model was downloaded immediately before the first 30 caches, while the
lite pose model was downloaded immediately before the remaining 834. Version 2
therefore force-regenerates every clip with one pinned full pose model rather
than attempting to repair only the temporal outliers.

### Why the cache was reused

The feature-building code reuses an existing `.npz` file unless extraction is run with `--force`. The feature-version identifier also does not encode the sampling stride. Consequently, a code change to the sampling logic does not automatically invalidate older cached files.

The likely sequence was:

1. Some features were generated using full-rate frame extraction.
2. The extractor was later changed to process every fourth frame.
3. Dataset preparation was rerun without forcing regeneration.
4. The existing 30 files remained, while the other files were produced at the new rate.

## Why resampling everything to 64 frames does not remove the issue

The model expects a fixed sequence length of 64 frames, so preprocessing resamples every cached sequence to that length. This makes the tensor **shape** consistent, but it does not make the underlying information consistent.

Examples:

- A 24-frame sequence expanded to 64 frames contains many interpolated time steps. Interpolation cannot recover hand movement that was never observed.
- A 105-frame sequence reduced to 64 frames starts with much denser motion observations and may preserve fast movement more accurately.
- Coordinates, velocities, and hand-local features can be affected differently by upsampling and downsampling.

Therefore, the model may partially learn preprocessing differences instead of only learning sign-language motion.

## How serious is the issue?

### What remains valid

- The training programs run successfully.
- The landmark tensors have compatible shapes.
- The signer-disjoint split is still present, so this is **not direct train/test identity leakage**.
- The large improvement from SgSL training over zero-shot evaluation is probably a genuine broad trend.

### What is not yet reliable

- The exact reported accuracy percentages should be treated as provisional.
- Per-signer and per-class comparisons may be biased because the inconsistent files are concentrated in one signer and ten classes.
- The smaller difference between scratch training and fine-tuning may change after consistent preprocessing.
- Comparisons between future models and the current results would be unfair if their feature caches differ.

In short, this is not a catastrophic failure, but it is significant enough that the baseline should be cleaned before drawing final conclusions or optimizing the model further.

## Issue 2: one-epoch smoke-test results were reused

Two front-view runs contain only one training epoch:

- `outputs/sgsl_adaptation_v1/scratch/front/fold_01/seed_42/history.csv`
- `outputs/sgsl_adaptation_v1/finetune/front/fold_01/seed_42/history.csv`

These do not match the intended full training configuration. The batch runner considers a run reusable when `complete.json` exists, without first verifying that its configuration matches the requested experiment. Therefore, an earlier smoke test can silently enter the final aggregate.

This issue is separate from the mixed feature cache, but both affect the reliability of the Version 1 summary.

## Required fix

### 1. Preserve the Version 1 evidence

Do not delete or overwrite the current cache or results. Keep them for traceability:

- Existing features: Version 1 cache
- Existing outputs: `outputs/sgsl_adaptation_v1`

Label these results as provisional. A new experiment version should use new feature and output directories.

### 2. Make temporal sampling an explicit configuration

Replace the hard-coded every-fourth-frame rule with an argument such as:

```text
--frame-stride 1 --pose-model full
```

The selected stride must be stored in:

- the feature-version name;
- the generated manifest;
- each run's configuration or `complete.json`;
- the output-directory name.

Also store both the source fps and the effective sampled fps:

```text
sampled_fps = source_fps / frame_stride
```

This prevents old caches from appearing compatible after the sampling configuration changes.

### 3. Choose one sampling policy for every clip

A clean transfer baseline is:

- **Frame stride:** 1
- **Effective rate:** approximately 30 fps for 30-fps videos
- **Pose model:** MediaPipe full, pinned by SHA-256
- **Model sequence length:** 64 frames

Full-rate extraction matches the policy used by all 368 frozen ASL tensors
behind the pretrained checkpoints. This removes an avoidable source/target
preprocessing difference from the transfer comparison.

A later controlled ablation can compare:

| Configuration | Effective rate | Suggested sequence length |
|---|---:|---:|
| Stride 1 | approximately 30 fps | 64 frames |
| Stride 2 | approximately 15 fps | 64 frames |
| Stride 4 | approximately 7.5 fps | 32 or 64 frames, tested explicitly |

The essential requirement is that **one declared sampling and extractor policy is applied to all 864 clips in a given experiment**.

### 4. Create a new versioned feature cache

For example:

```text
dataset/features/sgsl_adaptation_v2_stride1_posefull
```

Regenerate every feature file rather than reusing existing `.npz` files:

```powershell
python scripts/data/prepare_sgsl_dataset.py `
  --output-dir dataset/features/sgsl_adaptation_v2_stride1_posefull `
  --frame-stride 1 `
  --pose-model full `
  --force
```

The preparation command records and validates both the stride and pose-model identity.

### 5. Regenerate all derived metadata and splits

Using the new features, regenerate:

- the derived manifest;
- signer-disjoint leave-one-signer-out splits;
- any cached active intervals or sequence statistics.

Even if the signer assignments do not change, regenerating these artifacts ensures that they reference only Version 2 features.

### 6. Add automatic validation before training

Dataset preparation should fail clearly if it detects mixed sampling configurations. At minimum, validate that:

- exactly 864 expected feature files are present;
- every cache reports the same feature version and frame stride;
- effective sampled fps is within a reasonable tolerance of the selected rate;
- active-interval indices are within the cached sequence length;
- no tensor contains NaN or infinite values;
- feature dimensions are identical;
- every signer, class, and view has the expected number of samples;
- no stale feature files are included in the manifest.

Because video durations differ, cached-frame counts will not be identical. The check should compare effective sampling rate or extraction metadata, not require one exact frame count for every video.

### 7. Strengthen experiment reuse checks

The runner should not reuse a run only because `complete.json` exists. It should compare a stored configuration fingerprint containing at least:

- feature version;
- manifest or dataset hash;
- frame stride and effective fps;
- target sequence length;
- model configuration;
- training condition;
- fold and seed;
- maximum epochs and early-stopping settings;
- relevant code or experiment version.

If the fingerprint differs, the run must be rejected or written to a new directory.

### 8. Write Version 2 results to a new output directory

For example:

```text
outputs/sgsl_adaptation_v2_stride1_posefull
```

This prevents the two old one-epoch runs, or any other Version 1 completion markers, from being silently reused.

### 9. Rerun all three baseline conditions once

Because the model inputs will change, rerun:

1. zero-shot;
2. SgSL scratch;
3. ASL-to-SgSL fine-tuning.

This is a one-time exception to the plan of focusing only on fine-tuning. Zero-shot and scratch must use the same corrected inputs as fine-tuning for the comparison to remain scientifically fair.

After the clean rerun, zero-shot and scratch were frozen as controls.
Subsequent improvement experiments focused on ASL-to-SgSL fine-tuning.

### 10. Validate every completed run before aggregation

Before generating the final summary:

- confirm the expected number of conditions, views, folds, and seeds;
- confirm zero-shot has no training history, as expected;
- reject unexpected one-epoch scratch or fine-tuning histories;
- allow short histories only when early stopping is legitimately possible under the configured patience;
- confirm every run used the same Version 2 feature fingerprint;
- aggregate metrics only after all checks pass.

## Completion criteria

The issue can be considered fixed when all items below are true:

- [x] Frame stride is explicit and saved in extraction metadata.
- [x] A new feature-version identifier is used.
- [x] All 864 landmark caches have been force-regenerated.
- [x] No mixed effective sampling rates are detected.
- [x] Active intervals and tensors pass validation.
- [x] Derived manifests and signer-disjoint splits reference only the new cache.
- [x] New results are written outside `outputs/sgsl_adaptation_v1`.
- [x] Run reuse requires a matching configuration fingerprint.
- [x] Zero-shot, scratch, and FT0 are rerun on exactly the same corrected inputs.
- [x] No unintended one-epoch training runs enter the aggregate.
- [x] The final metrics are recomputed from validated runs only.

## Completed order of work

The following sequence records the work that was completed.

1. Parameterize frame sampling and correct sampling metadata.
2. Add feature-cache and run-configuration validation.
3. Force-build a new Version 2 feature cache at stride 1 with the full pose model.
4. Inspect the Version 2 frame-rate and sequence-length distributions.
5. Regenerate manifests and signer-disjoint splits.
6. Run a small smoke test in a clearly separate smoke-test directory.
7. Run the complete three-condition baseline in the new output directory.
8. Validate all histories and configuration fingerprints.
9. Recompute the final comparison table.
10. Freeze zero-shot and scratch, then continue improving the fine-tuning model.
