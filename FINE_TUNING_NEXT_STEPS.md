# Fine-Tuning Experiment Record: FT0 to FT3

## 1. Completed experiment context

The corrected Version 2 experiment is complete. It uses:

- 864 SgSL clips;
- 35 semantic classes;
- eight signers;
- front, left, and right camera views;
- consistent stride-1 landmark extraction;
- one pinned full pose model and hand model;
- 64-frame GRU inputs;
- leave-one-signer-out evaluation;
- eight test folds;
- three seeds: `7`, `42`, and `1337`;
- deterministic CUDA execution on the NVIDIA RTX 3060 Ti.

The original Version 2 baseline matrix contains:

```text
3 experiments x 2 view regimes x 8 folds x 3 seeds = 144 runs
```

All 144 original baseline runs passed the dataset-fingerprint,
run-fingerprint, history-length, and output-artifact checks. The later FT1-FT3
extension added another 144 validated runs. Version 2 is the clean dataset and
evaluation baseline; Version 1 remains only as provisional historical evidence.

## 2. Original Version 2 baseline results

| Experiment | Front Top-1 | All-view Top-1 | Front Macro-F1 | All-view Macro-F1 |
|---|---:|---:|---:|---:|
| Zero-shot ASL | 23.15% | 13.35% | 17.77% | 11.78% |
| SgSL scratch | **74.31%** | **61.54%** | **68.68%** | **59.61%** |
| FT0 ASL-to-SgSL fine-tuning | 70.14% | 58.29% | 64.14% | 57.31% |

Within the original V2 baseline matrix, the SgSL scratch model was the best
condition. FT0 trailed scratch by:

- **4.17 percentage points** for front-view Top-1 accuracy;
- **3.24 percentage points** for all-view Top-1 accuracy;
- **4.54 percentage points** for front-view Macro-F1;
- **2.30 percentage points** for all-view Macro-F1.

This result motivated the predefined FT1-FT3 extension, which tested whether a
better ASL-to-SgSL adaptation recipe could reduce the observed negative
transfer.

## 3. Main research question

> Can an improved fine-tuning strategy retain useful ASL motion knowledge while adapting sufficiently to SgSL, thereby outperforming the clean SgSL-only scratch baseline?

The scratch control endpoints for this experiment were:

```text
Front Top-1:    74.31%
All-view Top-1: 61.54%
Front Macro-F1: 68.68%
All-view Macro-F1: 59.61%
```

## 4. Relevant model components

The model can be viewed as two main parts:

```text
Landmark sequence
       down
Embedding -> Bidirectional GRU -> Attention and pooling
       down
640-dimensional representation
       down
Final classifier: Linear(640, 35)
       down
Predicted SgSL class
```

### Backbone

The backbone consists of the embedding, GRU, attention, and pooling components. It learns spatial and temporal motion representations.

### Classification head

The final classification layer maps the learned representation to the 35 class scores. Its weights were originally trained to recognise ASL motion patterns.

Resetting the classifier means replacing the weights and bias of the final `Linear(640, 35)` layer with newly initialized values. It does not remove any class and does not discard the pretrained backbone.

### Freezing

Freezing a layer prevents its weights from changing during an optimizer step.

When the backbone is frozen:

- the classifier can still learn;
- the embedding, GRU, and attention remain unchanged.

After the backbone is unfrozen, the entire network can adapt.

## 5. Fine-tuning variants

### FT0: Original fine-tuning baseline

FT0 is the completed Version 2 fine-tuning method.

#### Starting weights

- Load the seed-matched ASL checkpoint.
- Retain the ASL backbone.
- Retain the ASL classification layer.

#### Training schedule

```text
Epochs 1-5:
  Train the classification head.
  Keep embedding, GRU, and attention frozen.

Epoch 6 onward:
  Unfreeze all layers.
  Train the complete model.
```

#### Learning rate

```text
All trainable parameters: 7e-5
```

#### Purpose

FT0 is preserved as the historical transfer-learning reference and was not
rerun during the FT1-FT3 extension.

#### Existing result

```text
Front Top-1:    70.14%
All-view Top-1: 58.29%
```

---

### FT1: Reset the classifier

FT1 retains the pretrained ASL motion backbone but replaces the final ASL classifier.

#### Starting weights

- Load the seed-matched ASL checkpoint.
- Retain the pretrained embedding, GRU, and attention.
- Replace the final `Linear(640, 35)` classifier with a newly initialized layer of the same shape.

The new classifier still predicts the same 35 semantic labels. It simply starts without ASL-specific class boundaries.

#### Training schedule

```text
Epochs 1-5:
  Train the new SgSL classifier.
  Keep the pretrained backbone frozen.

Epoch 6 onward:
  Unfreeze all layers.
  Train the complete model.
```

#### Learning rate

```text
All trainable parameters: 7e-5
```

#### Question tested

> Is the ASL classification layer harmful because ASL and SgSL signs with the same English label have different physical forms?

#### Predefined interpretation

Before results were examined, the interpretation was defined as follows:

- If FT1 beat FT0, the pretrained motion backbone might be useful while the ASL classifier was harmful.
- If FT1 did not beat FT0, resetting only the classifier would be insufficient.

---

### FT2: Immediate full-model adaptation

FT2 retains the entire ASL model but removes the initial freezing period.

#### Starting weights

- Load the seed-matched ASL checkpoint.
- Retain the pretrained backbone.
- Retain the pretrained ASL classifier.

#### Training schedule

```text
Epoch 1 onward:
  Freeze nothing.
  Update embedding, GRU, attention, and classifier together.
```

There is no transition at epoch 6 because the complete network is trainable from the first epoch.

#### Learning rate

```text
All parameters: 2e-4
```

#### Question tested

> Does FT0 underperform because freezing and the small `7e-5` learning rate prevent the ASL representation from adapting quickly enough to SgSL?

#### Predefined interpretation

Before results were examined, the interpretation was defined as follows:

- If FT2 beat FT0, stronger and earlier adaptation would be helpful.
- If FT2 became unstable or performed worse, immediate full-model updates might cause overfitting or catastrophic forgetting.

#### Experimental limitation

FT2 changes two settings at the same time:

1. the freeze duration changes from five epochs to zero;
2. the learning rate changes from `7e-5` to `2e-4`.

It therefore tests whether stronger immediate adaptation helps as a package, but it does not perfectly isolate which of the two changes is responsible.

---

### FT3: New SgSL classifier with discriminative learning rates

FT3 combines a new classifier with immediate but controlled adaptation of the pretrained backbone.

#### Starting weights

- Load the seed-matched ASL checkpoint.
- Retain the pretrained embedding, GRU, and attention.
- Replace the final classifier with a newly initialized `Linear(640, 35)` layer.

#### Training schedule

```text
Epoch 1 onward:
  Freeze nothing.
  Update the complete network.
```

#### Learning rates

Use separate optimizer parameter groups:

```text
Pretrained backbone: 1e-4
New classifier:      7e-4
```

The backbone changes carefully because it may contain useful general motion knowledge. The new classifier learns faster because it starts with random weights and must learn SgSL class boundaries from the beginning.

#### Question tested

> Can the model preserve useful ASL motion features while rapidly learning SgSL-specific class decisions?

#### Predefined interpretation

Before results were examined, the interpretation was defined as follows:

- If FT3 beat scratch, ASL pretraining would be useful when adapted appropriately.
- If FT3 beat FT0 but not scratch, the improved schedule would reduce negative transfer without establishing a transfer-learning advantage.
- If FT3 did not improve over FT0, the ASL representation itself might be poorly matched to SgSL.
## 6. Finalized FT0–FT3 comparison

The FT0–FT3 matrices are complete. Each new variant contains 48 unique evaluation jobs (`2 view regimes × 8 folds × 3 seeds`). The compact, generated reports are tracked under `reports/sgsl_v2/`.

| Variant | Front Top-1 | Front Macro-F1 | All-view Top-1 | All-view Macro-F1 | Status |
|---|---:|---:|---:|---:|---|
| Scratch control | 74.31% | 68.68% | 61.54% | 59.61% | Comparator; highest raw all-view result |
| FT0 current | 70.14% | 64.14% | 58.29% | 57.31% | Completed reference |
| FT1 head reset | 68.87% | 62.68% | 57.64% | 55.84% | Completed |
| **FT2 immediate** | **74.19%** | **68.08%** | **59.41%** | **58.08%** | **Selected fine-tuning baseline** |
| FT3 discriminative | 70.14% | 63.76% | 57.14% | 55.89% | Completed |

FT2 is selected because it is the strongest fine-tuning variant on the primary all-view Top-1 endpoint. Scratch remains a required comparator; FT2 has not surpassed it on the aggregate all-view result.

## 7. Selected FT2 recipe

`ft2_immediate` is a locked training recipe, not one particular fold/seed model:

- retain the seed-matched ASL classifier and backbone;
- freeze zero epochs, so every trainable layer updates from epoch 1;
- use a global learning rate of `2e-4`;
- retain the 120-epoch, patience-18, batch-24 protocol;
- use the existing V2 feature fingerprint, signer folds, seeds, and CUDA determinism.

The 48 FT2 checkpoints are cross-validation evaluation artifacts. They should not be described as one final deployment model. The current demo instead uses fixed fold-1 evaluation checkpoints; this is separate from training a new model on all participants.

Future changes must be registered as new variants, for example `ft2_sideview_augmentation`. Do not modify `ft2_immediate` in place. Compare every future variant against both FT2 and scratch using the same primary endpoint and signer-clustered paired uncertainty.

## 8. Reproduction and report generation

From the repository root, after obtaining the private V2 feature bundle and seed-specific ASL checkpoints described in `artifacts/README.md`:

```powershell
.\.venv-cuda126\Scripts\python.exe scripts/experiments/run_sgsl_experiments.py --experiments finetune --finetune-variants ft2_immediate --work-dir dataset/features/sgsl_adaptation_v2_stride1_posefull --output-dir outputs/sgsl_adaptation_v2_finetune_variants --view-regimes front all_views --folds 1 2 3 4 5 6 7 8 --seeds 7 42 1337 --epochs 120 --patience 18 --device cuda --feature-only
```

The command explicitly selects FT2 and schedules 48 jobs. It does not rerun zero-shot, scratch, or the completed FT0 matrix. To regenerate compact tracked reports from completed artifacts without launching training:

```powershell
python scripts/experiments/export_sgsl_finetune_reports.py
```

The exporter validates 48 unique jobs per new variant, 24 jobs per view, one dataset fingerprint, CUDA execution, variant-specific learning rates and freeze settings, and unique run fingerprints before writing reports.

## 9. Subsequent research stage

The subsequent hand-dropout and V3 studies retained FT2 as their fine-tuning control and scratch as their SgSL-only comparator. Their matched comparisons, ensembles, and rejection experiments are documented in [the multi-view experiment record](SIDE_VIEW_EXPERIMENTS.md). The current demo uses fixed fold-1 evaluation checkpoints; no all-eight-signer deployment retraining is claimed.



