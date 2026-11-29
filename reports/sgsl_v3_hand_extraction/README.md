# V3 hand extraction results

Compact results for section 8 of `SIDE_VIEW_EXPERIMENTS.md`. No checkpoints, predictions, or private data.

The setup is the same as `reports/sgsl_v2_side_view/` (all views, 8 leave-one-signer-out folds, seeds 7/42/1337, 120 epochs, patience 18, RTX 5050 Laptop GPU, PyTorch 2.14.0+cu130). The only difference is the feature folder: `dataset/features/sgsl_hand_extraction_v3_selected` (configuration D; body landmarks and active intervals copied from V2).

| File | Contents |
|---|---|
| `run_results.csv` | One row per run (48 runs: scratch and ft2_hand_dropout): fold, seed, test signer, Top-1/Top-3/Macro-F1, per-view Top-1, best epoch |
| `hand_extraction_v3_vs_v2.json` | `compare_runs.py` feature comparison: the same recipes on V3 vs V2, signer-paired |
| `ensemble_summary.csv` | Single models, seed ensembles, and the scratch + ft2_hand_dropout ensemble on V3 |
| `ensemble_comparisons.json` | Ensemble vs single-model paired comparisons on V3 |
| `per_sign_accuracy.csv` | `ft2_hand_dropout` Top-1 per sign and per camera view on V3 (24 runs) |
| `confused_pairs.csv` | Most frequent true → predicted confusions for `ft2_hand_dropout` on V3 |
| `ood_summary.csv`, `ood_report.json` | Reject-option results on V3 (861 real test signs, 364 "no sign" clips), same method as `reports/sgsl_v2_ood/` |

The metrics below summarize the completed eight-fold study. The current non-archived local demo folder retains only the six fold-1 models, not all 48 evaluated runs. Full rescoring requires all original runs or retraining; see [the reproduction guide](../../REPRODUCIBILITY.md).

Source run layout (local, not in Git): `outputs/team_experiments/hand_extraction_v3_selected`. V2 baselines: see `reports/sgsl_v2_side_view/README.md`.
