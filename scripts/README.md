# Script map

Run commands from the repository root.

| Folder | Purpose | Main commands |
|---|---|---|
| `feasibility_baseline/` | Frozen WLASL-to-SgSL feasibility baseline | `train_module_v3_gru.py`, `verify_module_v3.py`, `build_module_v3_notebook.py` |
| `data/` | Private video splitting, V2 feature preparation, and sanitized packaging | `split_recorded_views.py`, `prepare_sgsl_dataset.py`, `package_sgsl_features.py` |
| `experiments/` | Original V2 readiness, variant-aware training, and configurable matrix orchestration | `check_sgsl_v2_readiness.py`, `train_sgsl_adaptation.py`, `run_sgsl_experiments.py` |
| `reports/` | Documentation-only notebook generation | `build_sgsl_v2_report_notebook.py`, `build_sgsl_finetuning_report_notebook.py` |

`experiments/sgsl_adaptation_common.py` contains shared V2 data contracts,
metrics, cache validation, and feature extraction. It is a library module, not
a standalone command.

The V2 code still imports the `PoseGRU` architecture and feature transformation
from `feasibility_baseline/train_module_v3_gru.py`; that baseline file is therefore an
active dependency and must not be deleted as obsolete.

The Learning tab now uses trimmed Signer 04 recordings. The earlier skeleton
demos are preserved in `outputs/skeleton-demo-archive/before-signer04-20261122/`.
Their renderer uses the selected SgSL V3 landmark bundle and the repository's
reviewed SgSL SignBank landmark caches. To regenerate skeleton demos separately,
install NumPy, Pillow and PyAV, then run:

```powershell
python -m scripts.render_learning_references --bundle sgsl_hand_extraction_v3_selected --plan scripts/learning_reference_plan.json --output outputs/skeleton-demo-archive/regenerated
```

Skeleton clips begin and end in a drawn neutral pose. The sign itself follows the chosen
landmarks at their recorded speed. The plan trims post-sign turns. The renderer centers and levels the projected
shoulders and filters short tracking spikes before smoothing wrist and finger
movement. Bed holds the matching handshape using a mirrored median of the
observed contact pose while retaining the inward movement and palm rotation.
Soon uses a front take with two tracked right-hand nods.
During occlusion, its open support hand uses visible geometry from the same take
and follows its measured wrist and palm direction. These edits apply to the reference clips.

Fast checks:

```powershell
python -m unittest discover -s tests -v
python scripts/experiments/run_sgsl_experiments.py --experiments finetune --finetune-variants ft1_head_reset ft2_immediate ft3_discriminative --dry-run
```

Neither command trains a model.

The separate camera-view learning experiment uses
`experiments/train_sgsl_crossview.py` and
`experiments/report_sgsl_crossview.py`. It preserves the published FT2 recipe and
compares grouped-view training with and without a supervised contrastive loss.
See [the experiment protocol](../docs/CROSSVIEW_EXPERIMENT.md) for commands,
controls, split restrictions and the scope of the initial pilot.
