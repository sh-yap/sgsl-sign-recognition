# Preprocessing correction: Version 1 to Version 2

This completed experiment record explains why the provisional Version 1 results
were replaced. The corrected V2 baseline contains 144 validated runs; FT1–FT3
added another 144. Later hand-dropout and V3 experiments use the corrected protocol.

## Findings in Version 1

All 864 landmark tensors ultimately became 64-frame model inputs, but their
original temporal sampling was inconsistent:

| Cache group | Files | Cached frames |
|---|---:|---:|
| Quarter-rate extraction | 834 | 18–35; 831 have 18–33 frames |
| Dense extraction | 30 | More than 80 frames |

The dense group belonged to one participant code and the first ten classes,
with all three views. Most clips therefore required heavy interpolation while
those 30 clips were downsampled from much denser observations. Equal final
tensor shapes did not make their information content comparable. This could
bias per-signer/class comparisons and the smaller scratch-versus-transfer gap.

The V1 runner also accepted two one-epoch smoke runs as complete because a
`complete.json` file existed. These were scratch and fine-tuning, front view,
fold 1, seed 42. The old results are retained only as provisional history under
`outputs/sgsl_adaptation_v1/`; they are not the clean baseline.

## Completed corrections

- Extracted all 864 clips again using stride 1, a hash-pinned full pose model,
  and a hash-pinned hand model. Full-rate extraction matches the sampling
  policy of the ASL tensors used to initialize transfer learning.
- Recorded source FPS, sampled FPS, frame stride, model hashes, feature
  version, and source hashes with each cache.
- Created a separate V2 cache, derived manifest, motion intervals,
  interval-cropped active caches, and eight signer-disjoint LOSO folds.
- Validated shapes, finite values, frame-rate metadata, intervals, sample
  counts, cache hashes, and the canonical dataset fingerprint.
- Required matching configuration fingerprints before reusing a completed
  run, including data, code, architecture, seed, fold, optimizer, and runtime.
- Rejected unexpected one-epoch training histories and incomplete matrices
  before aggregation. Zero-shot evaluation correctly has no training history.
- Reran zero-shot, scratch, and FT0 on the same corrected feature set.

The recorded sampling rate is `sampled_fps = source_fps / frame_stride`.
Clip lengths can differ; validation checks the declared extraction policy
rather than requiring equal raw frame counts.

## Reproduce corrected extraction

With controlled source recordings and the research environment available, run
from the repository root:

```powershell
python scripts/data/prepare_sgsl_dataset.py `
  --output-dir dataset/features/sgsl_adaptation_v2_stride1_posefull `
  --frame-stride 1 --pose-model full --force
```

This regenerates V2 features. To validate a received bundle without source
videos, use the same command with `--validate-features-only` instead of `--force`.
Preserve historical caches and use separate output directories for new runs.

The [V2 reports](reports/sgsl_v2/README.md) contain the corrected results.
[FT0–FT3](FINE_TUNING_NEXT_STEPS.md) records the subsequent transfer study,
and [the multi-view record](SIDE_VIEW_EXPERIMENTS.md) covers hand dropout and V3.
See [the reproduction guide](REPRODUCIBILITY.md) for the current end-to-end workflow.
