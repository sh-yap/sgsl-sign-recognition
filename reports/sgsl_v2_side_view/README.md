# Side-view robustness results (V2 dataset)

Compact results for `SIDE_VIEW_EXPERIMENTS.md`, in the same spirit as `reports/sgsl_v2/`. No checkpoints, predictions, or private data.

All runs use the all-views regime, 8 leave-one-signer-out folds, 120 epochs and patience 18, on an RTX 5050 Laptop GPU with PyTorch 2.14.0+cu130.

| File | Contents |
|---|---|
| `run_results.csv` | One row per run (80 runs): method, fold, seed, test signer, Top-1/Top-3/Macro-F1, per-view Top-1, best epoch |
| `hand_dropout_vs_baselines.json` | `compare_runs.py` report: `ft2_hand_dropout` vs `scratch` and `ft2_immediate`, 3 seeds, signer-paired |
| `rotation_screen_seed42.json` | `compare_runs.py` report: `ft2_rotation_aug` vs baselines, seed 42 |
| `ensemble_summary.csv` | Single models, seed ensembles, and the scratch + ft2_hand_dropout ensemble |
| `ensemble_comparisons.json` | Ensemble vs single-model paired comparisons |
| `per_sign_accuracy.csv` | `ft2_hand_dropout` Top-1 per sign and per camera view (24 runs) |
| `confused_pairs.csv` | Most frequent true → predicted confusions for `ft2_hand_dropout` |

Source folders (local, not in Git):
- `outputs/team_experiments/rotation_quick`: seed 42 for scratch, ft2_immediate and ft2_rotation_aug
- `outputs/team_experiments/hand_dropout_quick`: seed 42 for ft2_hand_dropout
- `outputs/team_experiments/hand_dropout_seeds`: seeds 7 and 1337 for scratch, ft2_immediate and ft2_hand_dropout

V3 hand-extraction results: `reports/sgsl_v3_hand_extraction/`.
