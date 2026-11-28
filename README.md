# Singapore Sign Language Studio

This webcam app recognises 35 Singapore Sign Language (SgSL) signs and lets learners practise a selected sign against a reference. Choose a starting point:

| Goal | Start here |
|---|---|
| Try the app in a browser | [Open the live Azure demo](https://sgsl-demo.salmonforest-e9bd6621.japaneast.azurecontainerapps.io). Allow camera access when prompted; no installation or Azure account is needed. |
| Run the app on your laptop | Follow the [local setup guide](demo/README.md#start). The Docker version runs at `localhost:8014`; the direct Python version runs at `localhost:8012`. Both need the team's private V3 files. |
| Reproduce the research | Start with the [baseline reproduction guide](REPRODUCIBILITY.md). For the later SgSL model, see the [V3 experiment instructions](docs/HAND_EXTRACTION_V3_HANDOFF.md) and [V3 results](reports/sgsl_v3_hand_extraction/README.md). |

**First attempt:** Choose **Launch SgSL studio → Learning**, select a sign and watch its reference video. Choose **Start camera → Record attempt**, perform the sign, then **Finish attempt** to review your feedback. Switch to **Recognition → Capture**, start the camera if needed, and choose **Capture one sign**. Perform the same sign without selecting a target; the app displays a prediction or reports no confident match.

The [Azure deployment guide](deploy/azure/README.md) explains how the locally tested image was published in Japan East. The public demo uses the V3 SgSL checkpoint and landmark-based Learning feedback; optional Qwen review is not configured there.

## Research background: the original zero-shot experiment

Can a pose-based classifier that recognises isolated ASL meanings adequately from WLASL directly recognise meaning-matched canonical Singapore Sign Language demonstrations without SgSL training?

The answer from this experiment is **no, not adequately**:

| Evaluation | Top-1 | Top-3 | Macro-F1 |
|---|---:|---:|---:|
| WLASL held-out test | **80.0% (28/35)** | 100.0% | 73.8% |
| SgSL zero-shot test | **48.6% (17/35)** | 74.3% | 40.5% |

The 48.6% measures the earlier ASL-trained baseline on SgSL clips. It is not the deployed V3 model's accuracy. Live webcam accuracy has not been measured.

The 31.43-point drop satisfies the registered decision rule and supports proceeding to a small low-resource SgSL adaptation experiment. This remains a cross-language **and** cross-dataset comparison; camera, presenter and source differences prevent attributing the whole gap exclusively to language.

## View the baseline notebook

Open the executed notebook:

`baseline/asl_to_signbank_module_v3/SgSL_Module_Feasibility_Baseline.ipynb`

It contains embedded H.264 comparison videos, so viewing it does not require the old experiment folders or original WLASL files. The `bird` reference and all other displayed clips were normalised to H.264/YUV420p for VS Code/browser compatibility.

## Repository contents

- `baseline/asl_to_signbank_module_v3/metadata/`: frozen manifests and data-quality audit
- `baseline/asl_to_signbank_module_v3/landmarks/`: extracted MediaPipe tensors used by the model
- `baseline/asl_to_signbank_module_v3/checkpoints/`: saved ablation and final-seed models
- `baseline/asl_to_signbank_module_v3/results/`: metrics, predictions, curves and confusion matrices
- `baseline/asl_to_signbank_module_v3/notebook_media/`: six browser-compatible private-review clips used by the executed baseline report
- `scripts/feasibility_baseline/`: frozen baseline training, verification, and notebook generation
- `scripts/data/`: raw-video splitting and V2 feature preparation
- `scripts/experiments/`: V2 validation, training, and experiment-matrix commands
- `scripts/reports/`: documentation-only notebook builders
- `tests/`: fast data-contract and experiment-matrix tests
- `reports/sgsl_v2/`: compact, tracked V2 results and dataset identity


## Reproduce the baseline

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

After `scripts/experiments/check_sgsl_v2_readiness.py` reports `ready: true`,
the command below reproduces the original front-view and all-view V2 baseline
matrix. The explicit `ft0_current` selection is required because the runner
also supports the later FT1-FT3 variants. The preparation workflow itself does
not launch evaluation or training:

```powershell
.\.venv-cuda126\Scripts\Activate.ps1
python scripts/experiments/run_sgsl_experiments.py `
  --work-dir dataset/features/sgsl_adaptation_v2_stride1_posefull `
  --output-dir outputs/sgsl_adaptation_v2_stride1_posefull `
  --experiments zero_shot scratch finetune `
  --finetune-variants ft0_current `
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

The completed original V2 baseline matrix contains 144 validated runs:
zero-shot, scratch, and FT0 across both views, eight folds, and three seeds.
The later FT1-FT3 extension contains another 144 validated runs. The executed
original V2 report is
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

## Selected fine-tuning baseline

The completed FT0–FT3 comparison selects `ft2_immediate` as the fine-tuning recipe for continued research. It is the best fine-tuning variant on the primary endpoint, all-view Top-1 (59.41%). The SgSL scratch model remains an important comparator because its all-view Top-1 is higher (61.54%); selecting FT2 does not claim that transfer learning has beaten scratch.

FT2 means:

- retain the seed-matched ASL classifier and backbone;
- freeze 0 epochs, so the complete network is trainable from epoch 1;
- use a global learning rate of `2e-4`;
- use the existing 120-epoch and patience-18 protocol.

The FT2 matrix contains 48 cross-validation checkpoints (`2 view regimes × 8 folds × 3 seeds`). These are evaluation artifacts, not one final deployment model. A later, explicitly documented final-training step is required if one checkpoint is needed for deployment.

Treat `ft2_immediate` as locked. Future changes must be registered as a new variant (for example, `ft2_sideview_augmentation`) and compared against both FT2 and scratch under the same evaluation protocol. Do not modify FT2 in place.

Compact per-run metrics, FT0-FT3 summaries, and signer-clustered paired
comparisons are tracked under `reports/sgsl_v2/`. The machine-readable
selection record is `reports/sgsl_v2/selected_finetune_baseline.json`.
Checkpoints, histories, predictions, and private feature data remain outside
Git; share those privately only when a collaborator needs checkpoint-level or
per-sample error analysis.

The executed fine-tuning report is `notebooks/SgSL_Fine_Tuning_FT0_FT3_Report.ipynb`. Rebuild it with `scripts/reports/build_sgsl_finetuning_report_notebook.py --execute`.

### Reproduce the selected FT2 matrix

From the repository root, after obtaining the private V2 feature bundle and seed-specific ASL checkpoints described in `artifacts/README.md`:

```powershell
.\.venv-cuda126\Scripts\python.exe scripts/experiments/run_sgsl_experiments.py --experiments finetune --finetune-variants ft2_immediate --work-dir dataset/features/sgsl_adaptation_v2_stride1_posefull --output-dir outputs/sgsl_adaptation_v2_finetune_variants --view-regimes front all_views --folds 1 2 3 4 5 6 7 8 --seeds 7 42 1337 --epochs 120 --patience 18 --device cuda --feature-only
```

To regenerate the tracked compact reports from completed artifacts without launching training:

```powershell
python scripts/experiments/export_sgsl_finetune_reports.py
```
