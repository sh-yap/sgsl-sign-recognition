# Side-View Robustness and Reject-Option Experiments

Follow-up to `FINE_TUNING_NEXT_STEPS.md` §9 ("a controlled side-view robustness experiment"). FT2 (`ft2_immediate`) is unchanged; every new idea is a new registered variant, evaluated with the same V2 protocol.

Branch: `skyler-model-ood`. Compact results: [`reports/sgsl_v2_side_view/`](reports/sgsl_v2_side_view/) and [`reports/sgsl_v2_ood/`](reports/sgsl_v2_ood/).

## TL;DR

| Result | All-view Top-1 | Evidence |
|---|---:|---|
| **`ft2_hand_dropout` beats FT2** | 62.7% vs 60.1% | +2.5 pts, CI95 [+0.4, +4.7] |
| **`ft2_hand_dropout` beats scratch**, the first FT variant to do so | 62.7% vs 59.6% | +3.1 pts, CI95 [+0.8, +5.4] |
| **Ensemble: scratch + hand dropout (3 seeds each)** | **68.6%** (Top-3 87.0%, front 80.9%) | +9.1 pts vs scratch, CI95 [+7.5, +10.8], all 8 signers |
| `ft2_rotation_aug` (camera rotation) | 60.1% vs 61.0% | −0.9 pts, CI95 [−3.9, +2.1], no effect (1-seed screen) |
| **Reject rule (kNN + max probability) on the ensemble** | answers 84.9% of signs at **74.9%** accuracy | rejects **70.1%** of "no sign" clips (current demo: 0%) |

All-views, 8 held-out signers. CIs are signer-level bootstrap (`paired_comparison`). The hand-dropout results use seeds 7, 42 and 1337.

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

Scratch and fine-tuned models make different mistakes, so combining them helps more than adding seeds of one method. The best ensemble is 6 small models, which is still fast enough for live webcam use. The demo already averages 3.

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
| No rule (current demo) | 100% | 68.8% | 0% |
| **kNN + msp rule** | 84.9% | **74.9%** | **70.1%** |

Results: [`reports/sgsl_v2_ood/`](reports/sgsl_v2_ood/).

## 8. Limitations

- **Hardware.** All runs used an RTX 5050 Laptop GPU with PyTorch 2.14.0+cu130 (`.venv-cuda130`), not the registered RTX 3060 Ti / cu126 setup. FT2 and scratch were therefore retrained on the same machine and seeds, and every comparison uses only same-machine runs.
  - Reproduced baselines: scratch 59.6% (registered 61.5%), FT2 60.1% (registered 59.4%).
- **Code versions.** The baseline runs and the 3-seed runs come from slightly different code versions, because registering a variant edits `train_sgsl_adaptation.py`. Behaviour of existing variants is unchanged, which the tests check. `compare_runs.py` verifies identical protocol and software.
- **Views covered.** Only the all-views regime was run. The front-only regime of the protocol hasn't been run for the new variants yet.
- **Rotation evidence.** `ft2_rotation_aug` was screened with seed 42 only.
- **Not a deployment model.** These are cross-validation models, not one model ready for the website; that needs a final training step.
- **OOD thresholds shift for new people.** Thresholds set to keep 90% of the validation signer's real signs kept only about 84% on new signers. Expect to re-tune on webcam data.
- **"No sign" scope.** "No sign" here means idle moments inside recordings. Other webcam negatives (scratching, walking past, partial signs) and unknown signs (case C) are not tested yet.

## 9. Reproduce

```powershell
# Train (8 folds x seeds; finished runs are reused, so a stopped run can be restarted)
.\.venv-cuda130\Scripts\python.exe scripts\experiments\run_sgsl_experiments.py --experiments scratch finetune --finetune-variants ft2_immediate ft2_hand_dropout --view-regimes all_views --folds 1 2 3 4 5 6 7 8 --seeds 7 42 1337 --output-dir outputs/team_experiments/<name> --feature-only --device cuda

# Compare variants signer by signer (can combine several output folders)
.\.venv\Scripts\python.exe scripts\experiments\compare_runs.py --run-dirs outputs/team_experiments/<name> --targets ft2_hand_dropout --baselines scratch ft2_immediate

# Ensembles + error analysis (CPU, read-only)
.\.venv\Scripts\python.exe scripts\experiments\analyze_runs.py --run-dirs outputs/team_experiments/<name> --methods scratch ft2_immediate ft2_hand_dropout --ensembles scratch+ft2_hand_dropout --confusion-method ft2_hand_dropout --output-dir outputs/analysis/<name>

# OOD / reject option (CPU, read-only)
.\.venv\Scripts\python.exe scripts\ood\evaluate_ood.py --run-dirs outputs/team_experiments/<name> --systems ft2_hand_dropout scratch+ft2_hand_dropout --output-dir outputs/analysis/ood
```

**Faster training.** Runs can be split across parallel processes by fold (e.g. four PowerShell windows with `--folds 1 2`, `3 4`, `5 6`, `7 8`). Each run is unchanged, so this only saves wall time (48 runs in about 1.5–2 h instead of about 6 h on the RTX 5050).

## 10. Code changes

| File | Change |
|---|---|
| `scripts/experiments/view_augmentation.py` (new) | `yaw_rotate`, `drop_hand_stretches`, and `ViewAugmentedDataset` (training split only) |
| `scripts/experiments/train_sgsl_adaptation.py` | registers `ft2_rotation_aug` and `ft2_hand_dropout`; augmentation settings and `view_augmentation.py` are part of the run fingerprint |
| `scripts/experiments/run_sgsl_experiments.py` | baselines are taken from one source only (this matrix, else the reference results), never mixed; also compares against FT2 |
| `scripts/experiments/compare_runs.py` (new) | signer-paired comparison across output folders, with protocol/software/fold checks; shared `load_run_model` |
| `scripts/experiments/analyze_runs.py` (new) | reloads `best.pt`, re-scores and verifies against saved predictions; ensembles and error analysis |
| `scripts/ood/ood_scores.py` (new) | reject-option scores (msp, margin, entropy, energy, agreement, Mahalanobis, kNN) and metrics (AUROC, FPR@95TPR, risk-coverage) |
| `scripts/ood/evaluate_ood.py` (new) | wrong-answer and "no sign" evaluation, validation-calibrated thresholds, two-check rule |
| `tests/test_view_augmentation.py`, `test_compare_runs.py`, `test_analyze_runs.py`, `test_ood.py` (new) | 54 tests (the whole suite: 69 tests, 67 passing; the 2 failures are pre-existing `S:`-path manifest tests) |

Not changed: FT0–FT3, `scripts/feasibility_baseline/`, `demo/`, `reports/sgsl_v2/`.

A clean-up pass (commit `a8d0ee0`) removed duplicated code and made the OOD evaluation about 3× faster. All results were re-checked afterwards and are unchanged (0 of 323 analysis numbers differ; OOD numbers agree to 1e-16).

## 11. Next steps

1. Run the front-only regime for `ft2_hand_dropout` to complete the protocol.
2. Split `full` into V1/V2 during training and merge them at prediction.
3. Combine hand dropout and rotation (`ft2_hand_dropout_rotation`).
4. Final training on all 8 signers for a deployable scratch + hand-dropout ensemble for the webcam demo, with the kNN + msp reject rule (with Xav).
5. OOD case C: hold out a few signs during training and test whether they are rejected as unknown.
6. Collect webcam "no sign" clips to re-tune and validate the reject thresholds.
7. Improve side-view landmark extraction (fewer lost hands), which addresses the root cause directly.
