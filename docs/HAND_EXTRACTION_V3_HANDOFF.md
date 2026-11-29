# Hand-extraction V3 protocol and completed preparation

Configuration D is the selected exploratory extraction configuration:

- maximum hand-input width: 640 px
- MediaPipe mode: VIDEO
- blinded pilot alias: `candidate_03`

Configuration D was selected using a fixed 96-clip pilot, automatic quality metrics, and qualitative inspection of generated overlays. This was an exploratory selection; the originally proposed 960-row formal annotation screen was not performed.

The extraction tool has four stages: `audit`, `pilot`, `prepare-selected`, and `preflight`. All four stages are complete for configuration D. Neither preparation nor preflight starts classifier training.

## Prepare the selected cache

These are training and extraction commands. To run the webcam app with the already prepared bundle, follow the [local demo setup](../demo/README.md#start) instead.

Open Windows Command Prompt in the root of your own clone (the folder containing `scripts` and `requirements-cuda.txt`). With the private experiment inputs and the project's CUDA training environment in place, run:

```bat
.venv-cuda126\Scripts\python.exe scripts\extraction\hand_extraction_v3.py prepare-selected --output-dir outputs/hand_extraction_v3

.venv-cuda126\Scripts\python.exe scripts\extraction\hand_extraction_v3.py preflight --output-dir outputs/hand_extraction_v3
```

The selected cache is written to `dataset/features/sgsl_hand_extraction_v3_selected`. Its provenance explicitly records configuration D, the exploratory selection basis, that the formal annotation screen was not performed, the reference V2 fingerprint, and the selected-cache fingerprint. Cache writes are atomic and mismatched configuration or source hashes are rejected.

Preparation completed for all 864 clips with zero failures. Full preflight passed, including source hashes, tensors, LOSO partitions, both data-loader recipes, CUDA inference-only smoke, and the two 48-job dry-run matrices. The selected dataset fingerprint is `45ac65ee3cae77cb8628698fbd1e40afe5fed321f9a511281befadca65816854`.

## Reproduce training and held-out testing

Use a new `--output-dir` when retraining to preserve the saved experiment artifacts. The experiment runner trains and evaluates each LOSO fold. The test partition for each fold is the held-out signer, and the result reports aggregate plus front/left/right metrics. First confirm both 48-job matrices with `--dry-run`.

Control using the original V2 hands:

```bat
.venv-cuda126\Scripts\python.exe scripts\experiments\run_sgsl_experiments.py --work-dir dataset/features/sgsl_adaptation_v2_stride1_posefull --output-dir outputs/team_experiments/hand_extraction_v3_control --experiments scratch finetune --finetune-variants ft2_hand_dropout --view-regimes all_views --folds 1 2 3 4 5 6 7 8 --seeds 7 42 1337 --epochs 120 --patience 18 --device cuda --feature-only --dry-run
```

Configuration D:

```bat
.venv-cuda126\Scripts\python.exe scripts\experiments\run_sgsl_experiments.py --work-dir dataset/features/sgsl_hand_extraction_v3_selected --output-dir outputs/team_experiments/hand_extraction_v3_selected --experiments scratch finetune --finetune-variants ft2_hand_dropout --view-regimes all_views --folds 1 2 3 4 5 6 7 8 --seeds 7 42 1337 --epochs 120 --patience 18 --device cuda --feature-only --dry-run
```

Each command must list 48 jobs. Remove only the final `--dry-run` when intentionally starting training. Together they form a matched 96-run comparison. Do not mix configuration-D results into historical reference rows automatically; comparisons must explicitly allow the intended feature-fingerprint difference while still requiring matching samples, folds, seeds, recipes, and runtime settings.

The completed matched comparison is summarized in [the V3 reports](../reports/sgsl_v3_hand_extraction/README.md). To recreate it from complete run artifacts, compare the same recipes across the two feature sets. Folder order matters: control first, configuration D second.

```bat
.venv-cuda126\Scripts\python.exe scripts\experiments\compare_runs.py ^
  --run-dirs outputs\team_experiments\hand_extraction_v3_control outputs\team_experiments\hand_extraction_v3_selected ^
  --targets scratch ft2_hand_dropout ^
  --view-regimes all_views ^
  --allow-feature-difference ^
  --save outputs\team_experiments\hand_extraction_v3_comparison.json
```

The comparison refuses incomplete or mismatched fold/seed/held-out-signer coverage and any non-feature protocol difference. It reports aggregate Top-1 and macro-F1, front/left/right Top-1, and paired held-out-signer deltas with bootstrap confidence intervals.
