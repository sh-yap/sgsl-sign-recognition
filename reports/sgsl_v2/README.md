# SgSL adaptation Version 2 results

These compact artifacts document two completed, non-overlapping experiment
matrices without committing the large per-run checkpoints and predictions:

- the original V2 baseline matrix: zero-shot, scratch, and FT0 (144 runs);
- the FT extension matrix: FT1, FT2, and FT3 (another 144 runs).

Together, the tracked reports describe 288 validated runs.

- `run_results.csv`: one row per experiment/view/fold/seed run
- `comparison_summary.csv`: aggregate means and standard deviations
- `comparison_summary.json`: aggregate and paired-comparison statistics
- `report_results_table.csv`: presentation-ready summary
- `dataset_fingerprint.json`: registered feature dataset identity
- `feature_config.json`: registered extraction configuration

The executed narrative report is
`notebooks/SgSL_Adaptation_Experiment_Report_V2.ipynb`.
The executed FT0-FT3 report is `notebooks/SgSL_Fine_Tuning_FT0_FT3_Report.ipynb`.

## Selected fine-tuning baseline

`ft2_immediate` is the selected fine-tuning recipe for continued research. It retains the ASL classifier, freezes zero epochs, and uses a global learning rate of `2e-4`. The selection is based on the all-view Top-1 endpoint across the predefined FT0–FT3 matrices.

- `finetune_variant_runs.csv` / `.json`: one compact metric row per scratch or FT0-FT3 run, including Top-1, Top-3, and Macro-F1.
- `finetune_variant_summary.csv` / `.json`: aggregate FT0-FT3 and scratch results by view, including Top-1, Top-3, and Macro-F1.
- `finetune_variant_pairwise.csv` / `.json`: signer-clustered paired comparisons and bootstrap intervals.
- `selected_finetune_baseline.json`: locked recipe, dataset identity, matrix dimensions, and selection policy.

The 48 FT2 checkpoints are cross-validation evaluation artifacts (`2 views × 8 folds × 3 seeds`), not a single deployment checkpoint. Future changes must use a new registered variant and leave `ft2_immediate` unchanged.
