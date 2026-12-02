# Reproduce the project

Run commands from the repository root. Use Python 3.12 for the documented Windows
research setup. The website setup uses Python 3.13 and its separate demo requirements.

## What is available

| Stage | Included in Git | Additional input |
|---|---|---|
| ASL baseline evaluation and training | Code, frozen landmarks, six checkpoints, manifests, predictions, and metrics | None for model-level reproduction |
| V2/V3 SgSL research | Code, experiment settings, and compact result tables | Matching landmark bundle; completed runs for rescoring, or retrain them |
| V3 website inference | Server, interface, six V3 weights, extraction models, Learning references, and 35 teaching videos | None for local inference |
| Qwen Learning feedback | Transport, evidence checks, and replay code | Your server-side Model Studio credentials and model access |
| Raw-media preparation | SgSL splitting and extraction tools | Controlled source recordings; the raw WLASL acquisition pipeline is not included |

See [the artifact inventory](artifacts/README.md) for paths, fingerprints, and
the distinction between the six local demo models and the 48 research runs.

## 1. Install the research environment

For CPU evaluation and tests:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the final V3 study, the recorded CUDA build is cu130. On compatible
NVIDIA hardware, create a separate environment:

```powershell
py -3.12 -m venv .venv-cuda130
.\.venv-cuda130\Scripts\python.exe -m pip install -r requirements-cuda130.txt
```

The base requirements record the research package versions.
`requirements-cuda.txt` selects cu126 for the original RTX 3060 Ti study;
`requirements-cuda130.txt` selects cu130 for the later V3 study.
The later side-view/V3 study used PyTorch `2.14.0+cu130` on an RTX 5050 Laptop
GPU. Use that recorded build/hardware when investigating numerical differences
against those saved results. CUDA runs enforce deterministic algorithms and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`; the GRU uses the deterministic ATen path with
cuDNN disabled. Hardware/library changes can still produce different training
results. The actual runtime and training configuration are fingerprinted per run.

## 2. Evaluate the included ASL baseline

```powershell
.\.venv\Scripts\python.exe scripts/feasibility_baseline/verify_module_v3.py
.\.venv\Scripts\python.exe scripts/feasibility_baseline/train_module_v3_gru.py
```

The training script reuses matching supplied checkpoints and recomputes
predictions and reports. Expected selected-checkpoint Top-1 results are **80.0%
(28/35) on WLASL** and **48.6% (17/35) on SgSL**, a 31.43-point difference.
Inspect `baseline/asl_to_signbank_module_v3/results/` for metrics, histories,
predictions, and confusion matrices. These are earlier transfer-baseline results,
not the final V3 SgSL evaluation.

To retrain the four seed-42 feature comparisons and the two additional selected
seeds, append `--force-retrain`. Use a separate clone because this overwrites
the supplied baseline checkpoints and result files. No notebooks or baseline
demonstration videos are required.

The included inputs comprise 298 WLASL training, 35 validation, 35 test, and 35
SgSL target sequences, with both full-frame and padded landmark variants. The
original source videos are not included. `external/WLASL/...` paths in frozen
audit records are provenance; model evaluation does not open them.

## 3. Reproduce V3 training

Place the selected V3 feature bundle at
`dataset/features/sgsl_hand_extraction_v3_selected/`. It must contain 864 raw
and active landmark sequences, `derived_manifest.csv`, `loso_splits.csv`,
`feature_config.json`, `dataset_fingerprint.json`, and extraction models.
The expected fingerprint is
`45ac65ee3cae77cb8628698fbd1e40afe5fed321f9a511281befadca65816854`.

First inspect the 48-job matrix without training:

```powershell
.\.venv-cuda130\Scripts\python.exe scripts/experiments/run_sgsl_experiments.py `
  --work-dir dataset/features/sgsl_hand_extraction_v3_selected `
  --output-dir outputs/reproduction/v3 `
  --experiments scratch finetune --finetune-variants ft2_hand_dropout `
  --view-regimes all_views --folds 1 2 3 4 5 6 7 8 --seeds 7 42 1337 `
  --epochs 120 --patience 18 --device cuda --feature-only --dry-run
```

Remove the final `--dry-run` to train and evaluate. Each fold holds out a test
signer and the next signer for validation; the other six signers train the
model. Every recording's camera views remain in the same partition. FT2 loads
the included seed-matched ASL initialization. `--feature-only` validates the
received feature bundle without opening private source videos. Completed runs
are reused only when configuration fingerprints match; new output directories
protect the recorded experiment artifacts.

To recreate V3 extraction from source recordings, or repeat the matched V2
control, follow [the extraction protocol](docs/HAND_EXTRACTION_V3_HANDOFF.md).
The original V2 and FT0–FT3 results and commands are recorded in
[the fine-tuning record](FINE_TUNING_NEXT_STEPS.md) and [V2 reports](reports/sgsl_v2/README.md).

## 4. Recompute the six-model ensemble

After all 48 runs finish:

```powershell
.\.venv\Scripts\python.exe scripts/experiments/analyze_runs.py `
  --run-dirs outputs/reproduction/v3 `
  --work-dir dataset/features/sgsl_hand_extraction_v3_selected `
  --methods scratch ft2_hand_dropout --ensembles scratch+ft2_hand_dropout `
  --confusion-method ft2_hand_dropout --device cpu `
  --output-dir outputs/reproduction/v3_analysis
```

This reloads checkpoints and verifies rescored predictions against each run's
saved `test_predictions.csv`. For each held-out fold it averages probabilities
from scratch and FT2 + hand dropout, three seeds each, then aggregates the eight
folds. Compare with [the saved V3 tables](reports/sgsl_v3_hand_extraction/README.md):
Top-1 **77.0%**, Top-3 **92.4%**, macro-F1 **76.1%**; front/left/right Top-1
**88.5% / 70.8% / 71.5%**. Retraining on a different runtime need not reproduce
every decimal exactly. The six retained fold-1 demo checkpoints alone cannot
reproduce an eight-fold research aggregate.

## 5. Run Recognition and Learning

Follow [demo setup](demo/README.md#start) using `demo/requirements.txt`.
The bundled six-model ensemble and cleaned reference landmarks load automatically;
no private dataset or output folders are needed for the website.
Configure Qwen with [Qwen setup](demo/QWEN_SETUP.md); credentials stay on the
server. The Python Learning launcher loads the ignored root `.env` file.
The [Azure recipe](deploy/azure/README.md) uses the same bundled ensemble. Its Qwen key and workspace endpoint come from Container Apps secrets; the Docker build does not read the local `.env`.

## 6. Run automated checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-demo\Scripts\python.exe -m pip install -r demo/requirements-test.txt
.\.venv-demo\Scripts\python.exe -m unittest demo.test_runtime_bundle demo.test_vlm demo.test_recognition demo.test_live demo.test_v3 demo.test_learning -v
```

Core tests use synthetic inputs or included baseline data. The private processed
manifest integration check is skipped when its input is absent. Demo suites
also skip explicitly private fixtures when unavailable. Tests do not call a paid
API or access a real webcam. Browser-specific dependencies and checks are
documented in [the demo guide](demo/README.md#api-and-verification).
