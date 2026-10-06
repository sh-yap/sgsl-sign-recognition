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
- `baseline/asl_to_signbank_module_v3/videos/sgsl/`: 35 authorised raw SgSL target videos used to produce the target landmarks
- `scripts/train_module_v3_gru.py`: corrected preprocessing and GRU training/evaluation
- `scripts/verify_module_v3.py`: executable leakage, split, landmark and notebook checks
- `scripts/build_module_v3_notebook.py`: reproducible executed-notebook generator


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
.\.venv\Scripts\python.exe scripts\verify_module_v3.py
.\.venv\Scripts\python.exe scripts\build_module_v3_notebook.py --execute
```

Training can be reproduced from the included frozen landmark tensors:

```powershell
.\.venv\Scripts\python.exe scripts\train_module_v3_gru.py
```

Saved matching checkpoints are reused for exact evaluation. To train all registered runs again from the frozen landmarks, use `--force-retrain` in a separate clone or after backing up the supplied checkpoints.

## Data and repository visibility

WLASL and Sign Bank media have academic/research and source-specific restrictions. The six embedded/display clips are included only so the authorised school submission is reviewable. Keep the GitHub repository **private** unless NTU/SADeaf and the relevant WLASL source terms explicitly permit public redistribution. For a public code-only release, remove `notebook_media` and clear video outputs from the notebook first.

The complete 11,980-video raw WLASL mirror is not included. The 35 selected SgSL target videos are included for the authorised private submission. Frozen MediaPipe tensors, manifests and checkpoints are sufficient to rerun the submitted modelling and reporting stages without the large WLASL video cache.

See `REPRODUCIBILITY.md` for the precise boundary between model-level and raw-data-level reproduction.
