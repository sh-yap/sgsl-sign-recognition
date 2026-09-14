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
.\.venv\Scripts\python.exe scripts\train_module_v3_gru.py
.\.venv\Scripts\python.exe scripts\verify_module_v3.py
.\.venv\Scripts\python.exe scripts\build_module_v3_notebook.py --execute
```

The first command reuses the supplied checkpoints and recomputes predictions and metrics from the included landmark tensors.

## Fresh model training

To ignore checkpoints and train all four seed-42 feature comparisons plus seeds 7 and 1337 again:

```powershell
.\.venv\Scripts\python.exe scripts\train_module_v3_gru.py --force-retrain
```

Run this in a separate clone or back up the supplied checkpoints first because it overwrites the registered model files. The seeds and deterministic CPU operations are fixed, but tiny numerical differences can occur across hardware, operating systems or library builds. `requirements.txt` records the package versions used for the submitted execution.

## What requires external raw data

This repository does not contain the 368 selected raw WLASL MP4s or the complete 11,980-video Kaggle WLASL mirror. Consequently, it cannot independently repeat:

1. Raw WLASL video decoding
2. Duplicate fingerprinting from pixels
3. MediaPipe landmark extraction from WLASL frames

The `external/WLASL/...` values retained in audit CSV files are provenance records; the training and notebook scripts do not open those video paths. To repeat raw preprocessing, obtain the processed WLASL mirror separately and use the tools preserved in `Reusable_SgSL_Project_Archive`.

The 35 raw SgSL target videos are included for the authorised private school submission.

Therefore, the correct claim is:

> This repository is self-contained for reproducing the frozen-feature modelling, evaluation and report, but not for reconstructing WLASL features from the original raw videos.
