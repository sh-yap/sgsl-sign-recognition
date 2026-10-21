# WLASL-to-SgSL Module Feasibility Baseline

This is the standalone final submission project. It contains only the corrected 35-class experiment; exploratory and failed pilot notebooks are intentionally excluded.

## Research question

Can a pose-based classifier that recognises isolated ASL meanings adequately from WLASL directly recognise meaning-matched canonical Singapore Sign Language demonstrations without SgSL training?

The answer from this experiment is **no, not adequately**:

| Evaluation | Top-1 | Top-3 | Macro-F1 |
|---|---:|---:|---:|
| WLASL held-out test | **80.0% (28/35)** | 100.0% | 73.8% |
| SgSL zero-shot test | **48.6% (17/35)** | 74.3% | 40.5% |

The 31.43-point drop satisfies the registered decision rule and supports proceeding to a small low-resource SgSL adaptation experiment. This remains a cross-language **and** cross-dataset comparison; camera, presenter and source differences prevent attributing the whole gap exclusively to language.

## Open the submission

Open the executed notebook:

`baseline/asl_to_signbank_module_v3/SgSL_Module_Feasibility_Baseline.ipynb`

It contains embedded H.264 comparison videos, so viewing it does not require the old experiment folders or original WLASL files. The `bird` reference and all other displayed clips were normalised to H.264/YUV420p for VS Code/browser compatibility.

## Repository contents

- `baseline/asl_to_signbank_module_v3/metadata/`: frozen manifests and data-quality audit
- `baseline/asl_to_signbank_module_v3/landmarks/`: extracted MediaPipe tensors used by the model
- `baseline/asl_to_signbank_module_v3/checkpoints/`: saved ablation and final-seed models
- `baseline/asl_to_signbank_module_v3/results/`: metrics, predictions, curves and confusion matrices
- `baseline/asl_to_signbank_module_v3/notebook_media/`: six browser-compatible explanation clips
- `baseline/asl_to_signbank_module_v3/notebook_media/`: six small private-review clips used by the executed baseline report
- `scripts/feasibility_baseline/`: frozen baseline training, verification, and notebook generation
- `scripts/data/`: raw-video splitting and V2 feature preparation
- `scripts/experiments/`: V2 validation, training, and experiment-matrix commands
- `scripts/reports/`: documentation-only notebook builders
- `tests/`: fast data-contract and experiment-matrix tests
- `reports/sgsl_v2/`: compact, tracked V2 results and dataset identity


## Run locally

### Live webcam demo

The `demo/` website runs live face/body/hand tracking and the saved three-model
baseline locally. From the repository root:

```sh
python3 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r demo/requirements.txt
.venv-demo/bin/python -m uvicorn demo.server:app --host 127.0.0.1 --port 8000
```

Open **http://localhost:8000**, start the camera, and try a supported sign. Use
live predictions or a timed single-sign capture. See [demo/README.md](demo/README.md)
for Windows commands, testing, input details and limitations. The face mesh is
displayed but is not an input to the saved baseline. Webcam accuracy has not been
measured; the 48.6% result above belongs to the frozen SgSL evaluation.

### Reproduce the submission

From this repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\feasibility_baseline\verify_module_v3.py
.\.venv\Scripts\python.exe scripts\feasibility_baseline\build_module_v3_notebook.py --execute
```

Training can be reproduced from the included frozen landmark tensors:

```powershell
.\.venv\Scripts\python.exe scripts\feasibility_baseline\train_module_v3_gru.py
```

Saved matching checkpoints are reused for exact evaluation. To train all registered runs again from the frozen landmarks, use `--force-retrain` in a separate clone or after backing up the supplied checkpoints.

## Data and repository visibility

WLASL and Sign Bank media have academic/research and source-specific restrictions. The six embedded/display clips are included only so the authorised school submission is reviewable. Keep the GitHub repository **private** unless NTU/SADeaf and the relevant WLASL source terms explicitly permit public redistribution. For a public code-only release, remove `notebook_media` and clear video outputs from the notebook first.

The complete 11,980-video raw WLASL mirror and the 35 selected raw SgSL target videos are not included in the Git handoff. Frozen MediaPipe tensors, manifests and checkpoints are sufficient to rerun the submitted modelling and reporting stages without either raw-video collection. Local raw copies remain outside Git.

See `REPRODUCIBILITY.md` for the precise boundary between model-level and raw-data-level reproduction.

## SgSL adaptation study

The processed private dataset contains 864 clips: eight signers, 35 semantic
classes, and front/left/right clips for each recording. `Full V1` and `Full V2`
retain their variant metadata but share the `full` class index.

Prepare the clean full-rate/full-pose V2 landmark cache and signer-independent
folds. This never overwrites Version 1:

```powershell
python scripts/data/prepare_sgsl_dataset.py `
  --output-dir dataset/features/sgsl_adaptation_v2_stride1_posefull `
  --frame-stride 1 `
  --pose-model full `
  --force
```

Use `--validate-only` to check the 864-row processed manifest without running
MediaPipe. Use `--validate-features-only` to hash and validate all prepared V2
features without extracting them again. Preparation stores pinned extractor
hashes, per-cache provenance, a derived manifest, cached 75-landmark tensors,
motion intervals, versioned interval-cropped active caches, dataset
fingerprints, and eight leave-one-signer-out folds.
The source MP4 files are never rewritten.

After `scripts/experiments/check_sgsl_v2_readiness.py` reports `ready: true`, manually run
the complete front-view and all-view matrix. The preparation workflow itself
does not launch evaluation or training:

```powershell
.\.venv-cuda126\Scripts\Activate.ps1
python scripts/experiments/run_sgsl_experiments.py `
  --work-dir dataset/features/sgsl_adaptation_v2_stride1_posefull `
  --output-dir outputs/sgsl_adaptation_v2_stride1_posefull `
  --experiments zero_shot scratch finetune `
  --view-regimes front all_views `
  --folds 1 2 3 4 5 6 7 8 `
  --seeds 7 42 1337 `
  --epochs 120 `
  --patience 18 `
  --device cuda
```

The dedicated environment is installed from `requirements-cuda.txt` and uses
the official PyTorch `2.14.0+cu126` build. Deterministic algorithms and the
cuBLAS workspace are enforced. cuDNN is deliberately disabled for the GRU on
this Windows/RTX 3060 Ti setup because the pinned build aborts during cuDNN
GRU teardown; PyTorch's deterministic ATen CUDA GRU path remains GPU-only and
exits cleanly. This backend choice is part of every run fingerprint.

Use `--dry-run` with the same arguments to confirm that 144 jobs are scheduled
without launching them. Completed runs are reusable only when their complete
configuration fingerprint matches. Aggregation rejects incomplete matrices and
unexpected one-epoch histories. Version 1 remains available as provisional
evidence under `outputs/sgsl_adaptation_v1/`.

The completed V2 matrix contains 144 validated runs. The executed report is
`notebooks/SgSL_Adaptation_Experiment_Report_V2.ipynb`, and compact result
tables are versioned under `reports/sgsl_v2/`. The large per-run checkpoints
remain local under `outputs/`.

## Team development handoff

Keep this repository private unless all dataset licences and participant
permissions allow public redistribution. Raw videos, processed videos, V2
landmark bundles, and generated experiment directories are intentionally
excluded from Git.

Teammates should obtain the separately shared V2 feature bundle and extract it
to `dataset/features/sgsl_adaptation_v2_stride1_posefull`. They can validate it
without the private source videos:

```powershell
python scripts/data/prepare_sgsl_dataset.py `
  --output-dir dataset/features/sgsl_adaptation_v2_stride1_posefull `
  --frame-stride 1 `
  --pose-model full `
  --validate-features-only
```

Use `--feature-only` when running from that shared bundle. Start model changes
in a new output directory so the registered V2 result is never overwritten:

```powershell
python scripts/experiments/run_sgsl_experiments.py `
  --work-dir dataset/features/sgsl_adaptation_v2_stride1_posefull `
  --output-dir outputs/team_experiments/<experiment-name> `
  --feature-only `
  --dry-run
```

See `artifacts/README.md` for the feature-bundle contract and `scripts/README.md`
for the command map.
