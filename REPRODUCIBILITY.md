# Reproducibility Scope

## What this folder reproduces by itself

The repository includes every frozen model input and output required to reproduce the submitted baseline from the feature stage onward:

- 298 WLASL training landmark sequences
- 35 WLASL validation landmark sequences
- 35 WLASL test landmark sequences
- 35 SgSL zero-shot landmark sequences
- Both full-frame and 20%-padded WLASL landmark variants
- Frozen manifests and class/split assignments
- Training code, seeds and hyperparameters
- Six model checkpoints
- Predictions, metrics, histories and confusion matrices
- Executed notebook and compatible explanation media

The pipeline was rerun from this standalone directory and reproduced:

- WLASL top-1: 80.0%
- SgSL top-1: 48.6%
- Transfer gap: 31.43 percentage points
- Registered outcome: `sgsl_adaptation_justified`

For exact checkpoint-based evaluation and report regeneration:

```powershell
.\.venv\Scripts\python.exe scripts\feasibility_baseline\train_module_v3_gru.py
.\.venv\Scripts\python.exe scripts\feasibility_baseline\verify_module_v3.py
.\.venv\Scripts\python.exe scripts\feasibility_baseline\build_module_v3_notebook.py --execute
```

The first command reuses the supplied checkpoints and recomputes predictions and metrics from the included landmark tensors.

## Fresh model training

To ignore checkpoints and train all four seed-42 feature comparisons plus seeds 7 and 1337 again:

```powershell
.\.venv\Scripts\python.exe scripts\feasibility_baseline\train_module_v3_gru.py --force-retrain
```

Run this in a separate clone or back up the supplied checkpoints first because it overwrites the registered model files. The seeds and deterministic CPU operations are fixed, but tiny numerical differences can occur across hardware, operating systems or library builds. `requirements.txt` records the package versions used for the submitted execution.

## What requires external raw data

This repository does not contain the 368 selected raw WLASL MP4s or the complete 11,980-video Kaggle WLASL mirror. Consequently, it cannot independently repeat:

1. Raw WLASL video decoding
2. Duplicate fingerprinting from pixels
3. MediaPipe landmark extraction from WLASL frames

The `external/WLASL/...` values retained in audit CSV files are provenance records; the training and notebook scripts do not open those video paths. To repeat raw preprocessing, obtain the processed WLASL mirror separately and use the tools preserved in `Reusable_SgSL_Project_Archive`.

The 35 raw SgSL target videos are not tracked in the team Git handoff. Their
frozen landmark tensors, provenance records, predictions, and metrics remain
available for model-level reproduction. Raw-media reconstruction requires the
separately controlled local data collection.

Therefore, the correct claim is:

> This repository is self-contained for reproducing the frozen-feature modelling, evaluation and report, but not for reconstructing WLASL or SgSL features from the original raw videos.

## Private SgSL adaptation stage

The private processed dataset is prepared and validated as a new, isolated V2
cache with full-rate sampling and the pinned full pose model:

```powershell
python scripts/data/prepare_sgsl_dataset.py --output-dir dataset/features/sgsl_adaptation_v2_stride1_posefull --frame-stride 1 --pose-model full --force
python scripts/data/prepare_sgsl_dataset.py --output-dir dataset/features/sgsl_adaptation_v2_stride1_posefull --frame-stride 1 --pose-model full --validate-features-only
```

Landmark preparation requires `mediapipe` and `av` from `requirements.txt`. It
uses hash-pinned MediaPipe Pose and Hand Tasks models, stores full provenance
with each 75x4 landmark sequence, detects a motion-aware interval for QA, and
writes and validates a versioned interval-cropped cache, eight deterministic
leave-one-signer-out folds, and a dataset fingerprint. The experiment cache
remains outside the code release.

The adaptation matrix is executed with:

```powershell
.\.venv-cuda126\Scripts\Activate.ps1
python scripts/experiments/run_sgsl_experiments.py
```

Each V2 run records a configuration fingerprint covering its data, code,
checkpoint, optimizer, early stopping, seed, device, and library versions.
Completion markers are reused only on an exact match, and aggregation requires
all 144 registered runs. The frozen ASL checkpoint is only used as
initialization or zero-shot reference; no test signer is used for training or
model selection.

The V2 CUDA environment is installed from `requirements-cuda.txt` using the
official PyTorch `2.14.0+cu126` wheels. Deterministic algorithms and
`CUBLAS_WORKSPACE_CONFIG=:4096:8` are required. cuDNN is disabled for PoseGRU
on the verified Windows/RTX 3060 Ti environment because a cuDNN GRU backward
pass in this pinned build aborts during process teardown; the deterministic
ATen CUDA GRU implementation remains on CUDA and exits normally. The selected
backend is recorded in the run fingerprint.
