# Script map

Run commands from the repository root.

| Folder | Purpose | Main commands |
|---|---|---|
| `feasibility_baseline/` | Frozen WLASL-to-SgSL feasibility baseline | `train_module_v3_gru.py`, `verify_module_v3.py`, `build_module_v3_notebook.py` |
| `data/` | Private video splitting, V2 feature preparation, and sanitized packaging | `split_recorded_views.py`, `prepare_sgsl_dataset.py`, `package_sgsl_features.py` |
| `experiments/` | V2 readiness, one-run training, and 144-run orchestration | `check_sgsl_v2_readiness.py`, `train_sgsl_adaptation.py`, `run_sgsl_experiments.py` |
| `reports/` | Documentation-only notebook generation | `build_sgsl_v2_report_notebook.py` |

`experiments/sgsl_adaptation_common.py` contains shared V2 data contracts,
metrics, cache validation, and feature extraction. It is a library module, not
a standalone command.

The V2 code still imports the `PoseGRU` architecture and feature transformation
from `feasibility_baseline/train_module_v3_gru.py`; that baseline file is therefore an
active dependency and must not be deleted as obsolete.

Fast checks:

```powershell
python -m unittest discover -s tests -v
python scripts/experiments/run_sgsl_experiments.py --dry-run
```

Neither command trains a model.
