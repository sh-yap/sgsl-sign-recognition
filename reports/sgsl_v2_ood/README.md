# Reject-option (OOD) results (V2 dataset)

Compact results for section 7 of `SIDE_VIEW_EXPERIMENTS.md`. No checkpoints, predictions, or private data.

Produced by `scripts/ood/evaluate_ood.py`:
- Systems: `ft2_hand_dropout` (3-seed ensemble) and `scratch+ft2_hand_dropout` (6-model ensemble).
- Setting: all views, 8 leave-one-signer-out folds.
- Clips: 861 real test signs and 341 "no sign" clips, all passing the demo tracking check.

| File | Contents |
|---|---|
| `ood_summary.csv` | One row per system × score: AUROC right-vs-wrong, risk-coverage accuracies, AURC, AUROC sign-vs-no-sign, FPR@95TPR, and the keep-90% / 85%-accuracy operating points |
| `ood_report.json` | The same summary plus per-fold results and the two-check (kNN + msp) rule |

Leak safety: Mahalanobis/kNN are fitted on training signers only, thresholds are chosen on the validation signer only, and everything is measured on the test signer.
