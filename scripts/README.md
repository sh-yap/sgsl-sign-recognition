# Script map

Run commands from the repository root. See [reproduction instructions](../REPRODUCIBILITY.md)
for environments, required inputs, expected results, and runnable command sequences.

| Path | Purpose | Main commands |
|---|---|---|
| `feasibility_baseline/` | Frozen WLASL-to-SgSL baseline | `train_module_v3_gru.py`, `verify_module_v3.py` |
| `data/` | Split recordings, prepare features, export aggregate metadata | `split_recorded_views.py`, `prepare_sgsl_dataset.py`, `export_submission_metadata.py` |
| `data/package_sgsl_runtime.py` | Export cleaned website models and front references | [Runtime bundle](../artifacts/README.md#rebuild-the-website-bundle) |
| `data/package_sgsl_features.py` | Package the V2 feature handoff | See [artifact scope](../artifacts/README.md#v2-feature-packaging) |
| `extraction/` | V3 hand-extraction audit, pilot, selected cache, and preflight | `hand_extraction_v3.py`; [protocol](../docs/HAND_EXTRACTION_V3_HANDOFF.md) |
| `experiments/` | Train and compare SgSL models; rescore and ensemble predictions | `run_sgsl_experiments.py`, `train_sgsl_adaptation.py`, `compare_runs.py`, `analyze_runs.py` |
| `experiments/export_sgsl_finetune_reports.py` | Regenerate compact FT0–FT3 reports from complete runs | [FT experiment record](../FINE_TUNING_NEXT_STEPS.md) |
| `ood/` | Research rejection analysis, separate from website acceptance policy | `evaluate_ood.py`; [results](../reports/sgsl_v2_ood/README.md) |
| `experiments/train_sgsl_crossview.py` | Separate paired-view/contrastive pilot | [Pilot protocol](../docs/CROSSVIEW_EXPERIMENT.md) |
| `evaluate_landmark_analysis.py` | Evaluate Learning feedback evidence | No API calls by default; `--live` explicitly calls the provider |
| `render_learning_references.py` | Historical skeleton-reference renderer | The current Learning UI uses recorded reference videos |

`experiments/sgsl_adaptation_common.py` is a shared library for feature contracts,
validation, metrics, and preprocessing. The adaptation code imports `PoseGRU`
and feature transformation from `feasibility_baseline/train_module_v3_gru.py`;
that baseline module remains an active dependency.

The historical skeleton renderer reads `learning_reference_plan.json` and writes
only the requested output directory. It is not part of the current website setup.
