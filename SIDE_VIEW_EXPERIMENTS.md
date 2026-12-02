# Side-View Robustness and Reject-Option Experiments

Follow-up to `FINE_TUNING_NEXT_STEPS.md` §9 ("a controlled side-view robustness experiment"). FT2 (`ft2_immediate`) is unchanged; every new idea is a new registered variant, evaluated with the same V2 protocol.

Completed experiment record, integrated into the project. Compact results: [`reports/sgsl_v2_side_view/`](reports/sgsl_v2_side_view/), [`reports/sgsl_v2_ood/`](reports/sgsl_v2_ood/) and [`reports/sgsl_v3_hand_extraction/`](reports/sgsl_v3_hand_extraction/).

## Main findings

| Result | All-view Top-1 | Evidence |
|---|---:|---|
| **Best overall: V3 features, ensemble of scratch + hand dropout (3 seeds each)** | **77.0%** (Top-3 92.4%, front 88.5%, left 70.8%) | +5.1 pts vs the best single model, CI95 [+3.8, +6.3], all 8 signers; 68.6% with V2 features |
| **Best overall with the reject rule (V3 ensemble)** | answers 86.1% of signs at **83.0%** accuracy | rejects **75.3%** of "no sign" clips |
| **V3 hand extraction + `ft2_hand_dropout`** (best single model) | **71.9%** (Top-3 88.5%, front 87.0%, left 63.1%) | +9.3 pts vs the same recipe on V2, CI95 [+6.3, +12.6], all 8 signers |
| **V3 hand extraction, scratch** | 69.8% vs 59.6% on V2 | +10.2 pts, CI95 [+6.3, +14.1], all 8 signers |
| **`ft2_hand_dropout` beats FT2** | 62.7% vs 60.1% | +2.5 pts, CI95 [+0.4, +4.7] |
| **`ft2_hand_dropout` beats scratch**, the first FT variant to do so | 62.7% vs 59.6% | +3.1 pts, CI95 [+0.8, +5.4] |
| **Ensemble: scratch + hand dropout (3 seeds each)** | **68.6%** (Top-3 87.0%, front 80.9%) | +9.1 pts vs scratch, CI95 [+7.5, +10.8], all 8 signers |
| `ft2_rotation_aug` (camera rotation) | 60.1% vs 61.0% | −0.9 pts, CI95 [−3.9, +2.1], no effect (1-seed screen) |
| **Reject rule (kNN + max probability) on the ensemble** | answers 84.9% of signs at **74.9%** accuracy | rejects **70.1%** of "no sign" clips (closed-set control: 0%) |

All-views, 8 held-out signers. CIs are signer-level bootstrap (`paired_comparison`). The hand-dropout and V3 results use seeds 7, 42 and 1337. Sections 2–7 use the V2 features; section 8 repeats the two best recipes on V3 hand extraction (`docs/HAND_EXTRACTION_V3_HANDOFF.md`).

## 1. The problem

Accuracy drops about 13 points once left/right views are included (scratch: 74.3% front-only vs 61.5% all views in `reports/sgsl_v2`). Per view, with FT2 on all views: front 74%, **left 48%**, right 58%.

## 2. Experiment 1: camera rotation (`ft2_rotation_aug`), no effect

**Idea.** During training, rotate the 3D landmarks around the body's vertical axis to simulate other camera angles.

**Implementation** (`scripts/experiments/view_augmentation.py`, `yaw_rotate`):
- MediaPipe hand depth is wrist-relative (hand wrist z = 0), so each hand is first anchored to the pose wrist depth, rotated with the body, then converted back to the wrist-relative convention.
- After rotation, each frame is re-scaled by the new 2D shoulder width, exactly like `shoulder_normalize`.
- Settings: up to ±60°, applied to 50% of training clips, on top of the unchanged baseline augmentation.

**Realism check.** For all 288 recordings, rotating the front clip moves its average posture about 20% closer to the real side clip. The best-matching angles are about −45° (left) and +55° (right).

**Result** (seed 42, all views): 60.1% vs FT2 61.0%. That's −0.9 pts, CI95 [−3.9, +2.1], 4/8 signers better. The side views didn't improve either.

**Why.** The geometry was realistic, but the real side-view problem turned out to be **missing hands**, which rotation can't simulate (section 3).

## 3. Diagnosis: side views lose hands

Measured on the 64-frame model input (after the baseline preprocessing):

| | Both hands visible | More-hidden hand missing | Other hand missing |
|---|---:|---:|---:|
| Front | 58% | 38% | 13% |
| Right | 48% | 44% | 14% |
| **Left** | **34%** | **55%** | **22%** |

Missing hands come in **short stretches** (usually 5–12 of 64 frames) and almost never cover a whole clip. The existing augmentation drops only about 1% of individual points, which doesn't resemble this.

## 4. Experiment 2: hand occlusion (`ft2_hand_dropout`), works

**Idea.** During training, hide one hand for short stretches of frames, the way MediaPipe loses a hand that's turned away or occluded.

**Implementation** (`drop_hand_stretches`):
- On 50% of training clips, pick one hand at random.
- Hide an extra 5–25% of its frames, in stretches of 5–12 frames.
- Hidden points are set to all zeros, which is exactly how an undetected hand looks after preprocessing.
- The body and the other hand are untouched.

**Realism check (before training).** The settings were tuned so that front clips with dropout match the real side views:

| | Both visible | More-hidden missing | Other missing | Stretch length (median) |
|---|---:|---:|---:|---:|
| Front, unchanged | 58% | 38% | 13% | 6 |
| **Front + dropout** | **43%** | **51%** | **20%** | **8** |
| Real side views (average) | 41% | 50% | 18% | 7 |

**Results** (all views, 8 folds × 3 seeds = 24 runs per method):

| Method | Top-1 | Top-3 | Macro-F1 | Front | Left | Right |
|---|---:|---:|---:|---:|---:|---:|
| scratch | 59.6% | 80.5% | 57.5% | 70.0% | 51.5% | 57.2% |
| ft2_immediate | 60.1% | 80.9% | 59.0% | 74.3% | 47.9% | 58.2% |
| **ft2_hand_dropout** | **62.7%** | **82.7%** | **61.6%** | **75.8%** | **52.0%** | **60.2%** |

- vs FT2: **+2.5 pts**, CI95 [+0.4, +4.7], 5/8 signers better.
- vs scratch: **+3.1 pts**, CI95 [+0.8, +5.4], 6/8 signers better.
- Left view improved most against FT2 (+4.1 pts).

## 5. Ensembles

Averaging class probabilities of models tested on the same held-out signer:

| Ensemble | Top-1 | Top-3 | Front | Left | Right | vs single model |
|---|---:|---:|---:|---:|---:|---|
| scratch, 3 seeds | 64.0% | 83.0% | 73.3% | 57.3% | 61.5% | +4.4 [+3.0, +5.7], 8/8 |
| ft2_immediate, 3 seeds | 62.6% | 83.9% | 76.0% | 51.7% | 60.1% | +2.5 [+1.4, +3.5], 7/8 |
| ft2_hand_dropout, 3 seeds | 66.0% | 85.1% | 78.5% | 55.2% | 64.2% | +3.3 [+2.1, +4.6], 8/8 |
| **scratch + ft2_hand_dropout, 3 seeds each** | **68.6%** | **87.0%** | **80.9%** | **60.8%** | **64.2%** | **+9.1 vs scratch** [+7.5, +10.8], 8/8; **+6.0 vs ft2_hand_dropout** [+4.3, +7.7], 8/8 |

Scratch and fine-tuned models make different mistakes, so combining them helps more than adding seeds of one method. The best ensemble averages six models. The website supports this same-fold ensemble, and its local default loads all six packaged checkpoints. The updated Azure deployment recipe uses the same six members; check the running revision via `/api/models`. Live-webcam accuracy and latency have not been established by these offline results.

## 6. Error analysis (`ft2_hand_dropout`, 24 runs, 2,592 test clips)

The 15 most-confused pairs cover only 19% of mistakes, so errors are spread out rather than concentrated in a few look-alike pairs.

**Hardest signs** (Top-1: front / left / right):
- `what` 26%: 46 / 8 / 25
- `soon` 35%: 75 / 12 / 17
- `full` 38%: 60 / 21 / 33
- `before` 39%: 58 / 25 / 33
- `apple` 42%: 83 / 29 / 12

Most of these are fine from the front and fail from the side.

**Most confused pairs:**

| Pair | Count |
|---|---|
| corn → apple | 22× |
| full → year | 17× |
| yes → no | 16× |
| good → before | 16× |
| before → good | 15× |
| apple → corn | 14× |
| soon → bed | 14× |

**`full` has two recorded versions under one class.** On the seed-42 screen, Full V1 was 46% correct and Full V2 only 17%.

## 7. Saying "I don't know" (OOD / reject option)

The classifier has no "unknown" output, so it always names one of the 35 signs, even for wrong guesses or when nobody is signing. This section tests scores that let it decline to answer.

Everything here uses the finished runs above. No new training was needed.

### Questions

- **A. Wrong-answer detection:** on the unseen test signer's real signs, do the scores rank wrong answers below right ones?
- **B. "No sign" detection:** can the scores reject clips where the signer is standing with hands up but not signing?
  - These "no sign" clips are the frames before and after each sign (≥ 16 frames).
  - Only clips that pass the webcam demo's tracking check are used (a hand in ≥ 20% of frames, both shoulders in ≥ 50%), because the demo refuses everything else already.
  - That gives 341 clips, from all 8 signers.
- **C. Unknown signs** (real signs outside the 35) are not covered yet. That needs training with some classes held out.

### Scores compared

`scripts/ood/ood_scores.py`; higher = more confident:
- **From the class probabilities:** max probability (msp), margin, entropy, energy, and ensemble agreement.
- **From the model's 640-d clip embedding:**
  - Mahalanobis (Ledoit-Wolf covariance)
  - kNN cosine distance (k = 10)

### Leak safety

These rules are enforced by assertions in `scripts/ood/evaluate_ood.py`:
- Mahalanobis and kNN are fitted on the **training** signers only.
- Thresholds are chosen on the **validation** signer only.
- Everything is measured once on the **test** signer.
- The "no sign" clips also come from the test signer only.

### Results

All views, 3 seeds, 861 real test signs; 3 real signs fail the tracking check.

| System | Accuracy | A: best AUROC (msp) | A: accuracy if 20% least sure skipped | B: best AUROC (kNN) | B: "no sign" rejected, keeping ~90% of real signs (kNN) |
|---|---:|---:|---:|---:|---:|
| ft2_hand_dropout, 1 seed | 62.2% | 81.5% | 70.9% | 62.5% | 35.5% |
| ft2_hand_dropout, 3 seeds | 66.1% | 83.9% | 75.2% | 78.9% | 46.1% |
| **scratch + ft2_hand_dropout (6 models)** | **68.8%** | **84.1%** | **77.7%** | **87.3%** | **75.4%** |

How the scores compare on the 6-model ensemble:

| Score | A: AUROC | B: AUROC | B: FPR@95%TPR |
|---|---:|---:|---:|
| msp | 84.1% | 69.4% | 85.0% |
| entropy | 83.5% | 73.7% | 82.8% |
| energy | 81.5% | 76.9% | 69.7% |
| agreement | 75.3% | 61.6% | 98.6% |
| Mahalanobis | 68.4% | 54.4% | 78.9% |
| **kNN** | 67.2% | **87.3%** | **35.3%** |

- **Different scores win the two tasks.**
  - Max probability is best at spotting wrong answers.
  - kNN is clearly best at spotting "no sign".
  - The probability scores are often *confidently* wrong on idle clips.
- **Mahalanobis barely beats chance on "no sign"** (54%), despite being a standard method.

### Two-check rule (proposed for the demo)

Answer only if the kNN score **and** the max probability each pass a threshold that keeps 95% of the validation signer's real signs:

| 6-model ensemble | Real signs answered | Accuracy when answering | "No sign" rejected |
|---|---:|---:|---:|
| No rejection rule (research control) | 100% | 68.8% | 0% |
| **kNN + msp rule** | 84.9% | **74.9%** | **70.1%** |

Results: [`reports/sgsl_v2_ood/`](reports/sgsl_v2_ood/).

## 8. Better hand extraction (V3)

**Idea.** Section 3 showed the side-view problem is lost hands. V3 hand extraction (`scripts/extraction/hand_extraction_v3.py`, config D: 640 px hand input and MediaPipe VIDEO mode) re-detects the hands. The body landmarks, active intervals and trim bounds are copied from V2, so **only the hands change**.

**Setup.** The same recipes, protocol, folds, seeds and machine as section 4; the only difference is the feature folder (`dataset/features/sgsl_hand_extraction_v3_selected`). 48 runs: scratch and `ft2_hand_dropout`, 8 folds × 3 seeds.

**Results** (all views, 24 runs per row):

| Features | Method | Top-1 | Top-3 | Macro-F1 | Front | Left | Right |
|---|---|---:|---:|---:|---:|---:|---:|
| V2 | scratch | 59.6% | 80.5% | 57.5% | 70.0% | 51.5% | 57.2% |
| **V3** | scratch | **69.8%** | **88.0%** | **68.1%** | **80.7%** | **64.1%** | **64.5%** |
| V2 | ft2_hand_dropout | 62.7% | 82.7% | 61.6% | 75.8% | 52.0% | 60.2% |
| **V3** | **ft2_hand_dropout** | **71.9%** | **88.5%** | **71.1%** | **87.0%** | **63.1%** | **65.6%** |

- scratch, V3 vs V2: **+10.2 pts** Top-1, CI95 [+6.3, +14.1]; macro-F1 +10.7 [+6.5, +15.0]; **8/8 signers better**.
- ft2_hand_dropout, V3 vs V2: **+9.3 pts** Top-1, CI95 [+6.3, +12.6]; macro-F1 +9.5 [+6.6, +12.9]; **8/8 signers better**.
- **The left view gains most** (about +12 pts), which matches the diagnosis in section 3.
- **The two improvements add up.** Hand dropout still beats scratch on V3 (+2.1 pts), so better extraction and occlusion training fix different parts of the problem.
- This is the largest single gain in the study, bigger than any model change.

**Fairness check.** Between the V2 and V3 runs, the training code changed only in opt-in feature-cache validation (`sgsl_adaptation_common.py`); training itself is identical. `compare_runs.py` checks that everything except the feature set matches (`--feature-baseline-dirs` / `--feature-target-dirs`).

### Ensembles on V3

Same method as section 5. All 48 models were re-scored and matched their saved predictions exactly.

| Ensemble | V2 Top-1 | **V3 Top-1** | V3 Top-3 | V3 Front | V3 Left | V3 Right | vs single model (V3) |
|---|---:|---:|---:|---:|---:|---:|---|
| scratch, 3 seeds | 64.0% | **73.6%** | 90.5% | 84.7% | 68.8% | 67.4% | +3.9 [+2.4, +5.1], 7/8 |
| ft2_hand_dropout, 3 seeds | 66.0% | **76.0%** | 90.9% | 89.6% | 68.4% | 70.1% | +4.1 [+3.3, +4.9], 8/8 |
| **scratch + ft2_hand_dropout, 3 seeds each** | 68.6% | **77.0%** | **92.4%** | **88.5%** | **70.8%** | **71.5%** | **+5.1 vs ft2_hand_dropout** [+3.8, +6.3], 8/8; +7.2 vs scratch [+5.7, +8.7], 8/8 |

### Reject option on V3

Same method and leak-safety rules as section 7. All views, 861 real test signs, 364 "no sign" clips. V3 finds hands more often, so more idle clips pass the demo tracking check than on V2 (341), and the "no sign" numbers are close to comparable, not exactly comparable.

| 6-model ensemble | V2 | **V3** |
|---|---:|---:|
| Accuracy (no rule) | 68.8% | **77.1%** |
| A: wrong-answer AUROC (msp) | 84.1% | **85.9%** |
| A: accuracy if the 20% least sure are skipped | 77.7% | **86.0%** |
| B: "no sign" AUROC (kNN) | 87.3% | **89.4%** |
| **Two-check rule (kNN + msp):** real signs answered | 84.9% | **86.1%** |
| **Two-check rule:** accuracy when answering | 74.9% | **83.0%** |
| **Two-check rule:** "no sign" rejected | 70.1% | **75.3%** |

The conclusions from section 7 hold on V3: max probability is best at spotting wrong answers, kNN is best at spotting "no sign", and Mahalanobis stays near chance on "no sign" (56%).

### Error analysis on V3 (`ft2_hand_dropout`, 24 runs)

- **Hardest signs** (Top-1: front / left / right): `what` 39% (54 / 25 / 38), `write` 43% (79 / **4** / 46), `apple` 46% (71 / 42 / 25), `soon` 46% (83 / 29 / 25), `before` 50% (58 / 38 / 54).
- **Most confused pairs:** full → year 22×, before → good 17×, apple → corn 15×, corn → apple 14×, yes → no 12×.
- The same look-alike pairs as on V2 remain; they are the next target (e.g. the `full` V1/V2 split).

Results: [`reports/sgsl_v3_hand_extraction/`](reports/sgsl_v3_hand_extraction/).

## 9. Limitations

- **Hardware.** All runs used an RTX 5050 Laptop GPU with PyTorch 2.14.0+cu130 (`.venv-cuda130`), not the registered RTX 3060 Ti / cu126 setup. FT2 and scratch were therefore retrained on the same machine and seeds, and every comparison uses only same-machine runs.
  - Reproduced baselines: scratch 59.6% (registered 61.5%), FT2 60.1% (registered 59.4%).
- **Code versions.** The baseline runs and the 3-seed runs come from slightly different code versions, because registering a variant edits `train_sgsl_adaptation.py`. Behaviour of existing variants is unchanged, which the tests check. `compare_runs.py` verifies identical protocol and software.
- **Views covered.** Only the all-views regime was run. The front-only regime of the protocol hasn't been run for the new variants yet.
- **V3 recipes.** Only scratch and `ft2_hand_dropout` were trained on V3; plain FT2 (`ft2_immediate`) was not, since hand dropout already beats it on V2.
- **Rotation evidence.** `ft2_rotation_aug` was screened with seed 42 only.
- **Not a deployment model.** These are cross-validation models, not one model ready for the website; that needs a final training step.
- **OOD thresholds shift for new people.** Thresholds set to keep 90% of the validation signer's real signs kept only about 84% on new signers. Expect to re-tune on webcam data.
- **"No sign" scope.** "No sign" here means idle moments inside recordings. Other webcam negatives (scratching, walking past, partial signs) and unknown signs (case C) are not tested yet.

## 10. Reproduce

```powershell
# Train (8 folds x seeds; finished runs are reused, so a stopped run can be restarted)
.\.venv-cuda130\Scripts\python.exe scripts\experiments\run_sgsl_experiments.py --experiments scratch finetune --finetune-variants ft2_immediate ft2_hand_dropout --view-regimes all_views --folds 1 2 3 4 5 6 7 8 --seeds 7 42 1337 --output-dir outputs/team_experiments/<name> --feature-only --device cuda

# Compare variants signer by signer (can combine several output folders)
.\.venv\Scripts\python.exe scripts\experiments\compare_runs.py --run-dirs outputs/team_experiments/<name> --targets ft2_hand_dropout --baselines scratch ft2_immediate

# V3 features: same training command plus --work-dir dataset/features/sgsl_hand_extraction_v3_selected
# Compare feature sets (each side may span several output folders)
.\.venv\Scripts\python.exe scripts\experiments\compare_runs.py --feature-baseline-dirs <V2 folders> --feature-target-dirs outputs/team_experiments/hand_extraction_v3_selected --targets scratch ft2_hand_dropout --feature-labels V2 V3

# Ensembles + error analysis and OOD on V3: add --work-dir dataset/features/sgsl_hand_extraction_v3_selected to the two commands below
# Ensembles + error analysis (CPU, read-only)
.\.venv\Scripts\python.exe scripts\experiments\analyze_runs.py --run-dirs outputs/team_experiments/<name> --methods scratch ft2_immediate ft2_hand_dropout --ensembles scratch+ft2_hand_dropout --confusion-method ft2_hand_dropout --output-dir outputs/analysis/<name>

# OOD / reject option (CPU, read-only)
.\.venv\Scripts\python.exe scripts\ood\evaluate_ood.py --run-dirs outputs/team_experiments/<name> --systems ft2_hand_dropout scratch+ft2_hand_dropout --output-dir outputs/analysis/ood
```

**Faster training.** Runs can be split across parallel processes by fold (e.g. four PowerShell windows with `--folds 1 2`, `3 4`, `5 6`, `7 8`). Each run is unchanged, so this only saves wall time (48 runs in about 1.5–2 h instead of about 6 h on the RTX 5050).

## 11. Code changes

| File | Change |
|---|---|
| `scripts/experiments/view_augmentation.py` (new) | `yaw_rotate`, `drop_hand_stretches`, and `ViewAugmentedDataset` (training split only) |
| `scripts/experiments/train_sgsl_adaptation.py` | registers `ft2_rotation_aug` and `ft2_hand_dropout`; augmentation settings and `view_augmentation.py` are part of the run fingerprint |
| `scripts/experiments/run_sgsl_experiments.py` | baselines are taken from one source only (this matrix, else the reference results), never mixed; also compares against FT2 |
| `scripts/experiments/compare_runs.py` (new) | signer-paired comparison across output folders, with protocol/software/fold checks; shared `load_run_model`; feature-set comparison (V2 vs V3) with several folders per side |
| `scripts/experiments/analyze_runs.py` (new) | reloads `best.pt`, re-scores and verifies against saved predictions; ensembles and error analysis |
| `scripts/ood/ood_scores.py` (new) | reject-option scores (msp, margin, entropy, energy, agreement, Mahalanobis, kNN) and metrics (AUROC, FPR@95TPR, risk-coverage) |
| `scripts/ood/evaluate_ood.py` (new) | wrong-answer and "no sign" evaluation, validation-calibrated thresholds, two-check rule |
| `tests/test_view_augmentation.py`, `test_compare_runs.py`, `test_analyze_runs.py`, `test_ood.py` | Regression checks for augmentation, paired comparisons, ensembles, and OOD scoring; run the current suite using `python -m unittest discover -s tests -v` |

At this experimental stage, FT0–FT3 and the original V2 reports were retained. The website was updated separately to support V3 inference and Learning feedback.

A clean-up pass (commit `a8d0ee0`) removed duplicated code and made the OOD evaluation about 3× faster. All results were re-checked afterwards and are unchanged (0 of 323 analysis numbers differ; OOD numbers agree to 1e-16).

## 12. Research directions outside the reported experiments

1. Run the front-only regime for `ft2_hand_dropout` to complete the protocol.
2. Split `full` into V1/V2 during training and merge them at prediction.
3. Combine hand dropout and rotation (`ft2_hand_dropout_rotation`).
4. Train a deployment ensemble on all eight signers and evaluate new webcam users. The current website supports V3 extraction and same-fold ensembles; it does not use the research kNN + MSP reject rule.
5. OOD case C: hold out a few signs during training and test whether they are rejected as unknown.
6. Collect webcam "no sign" clips to re-tune and validate the reject thresholds.
