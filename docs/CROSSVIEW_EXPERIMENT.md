# SgSL recognition across camera views

This experiment tests whether explicitly pairing front, left and right views
during training improves recognition from one camera. It extends the frozen FT2
recipe; it does not change FT0–FT3 or the published reports.

## Separate registered pilot (not the final V3 model)

The initial scope is all views, fold 1, seed 42. Train on six signers, select the
epoch on one validation signer, and evaluate once on the remaining test signer.
All three camera views of each recording must stay in the same partition.

Four methods use the same split, preprocessing, model architecture, maximum 120
epochs and early stopping after 18 epochs without validation macro-F1 improvement:

1. Original scratch training (learning rate 7e-4).
2. Original FT2 immediate fine-tuning (learning rate 2e-4).
3. `ft2_paired_ce`: FT2 with batches of eight recordings, each containing all
   three views, for 24 clips per batch. Classification loss only.
4. `ft2_crossview_supcon_v1`: identical grouped batches, plus supervised
   contrastive loss with weight 0.1 and temperature 0.1.

The new loss normalizes the existing 640-dimensional pooled GRU representation.
All same-class clips in the batch are positives, including the matching recording
views; different classes are negatives. An example is not a positive for itself.
This avoids treating another recording of the same sign as a negative. Loss is
classification cross-entropy plus 0.1 times the contrastive term. There is no
additional projection network or inference-time camera fusion.

Both extensions retain FT2's ASL classifier, class weighting, augmentation,
label smoothing 0.05, AdamW weight decay 5e-4 and gradient clipping at 2. They differ
only in the added contrastive objective. Existing landmark augmentation is reused
unchanged; evaluating its linguistic validity is a separate experiment.

The representation is pooled over each clip: exact frame synchronisation between
views is not assumed. Recording IDs, signers, classes, variants, unique sample IDs
and all three views are checked before pairing. The V2 tensor/provenance validator
runs before new training. Checkpoint hashes, dataset identity, code hashes,
versions and split membership are recorded with each run.

No coefficient or temperature tuning is performed using this pilot's test scores.
If a method is changed after inspecting them, register a new version and disclose
the exploratory nature of subsequent comparisons. Keep the original FT2 fixed.

## Run locally

Run from the repository root using an environment containing PyTorch and NumPy.
On macOS, use CPU; this script does not implement MPS.
For the initial CPU comparison, use one CPU thread per process:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-demo/bin/python scripts/experiments/train_sgsl_adaptation.py --experiment scratch --fold 1 --seed 42 --view-regime all_views --epochs 120 --patience 18 --device cpu --output-dir outputs/xavier_cv_pilot/baselines
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-demo/bin/python scripts/experiments/train_sgsl_adaptation.py --experiment finetune --finetune-variant ft2_immediate --fold 1 --seed 42 --view-regime all_views --epochs 120 --patience 18 --device cpu --output-dir outputs/xavier_cv_pilot/baselines
.venv-demo/bin/python scripts/experiments/train_sgsl_crossview.py --method ft2_paired_ce --fold 1 --seed 42
.venv-demo/bin/python scripts/experiments/train_sgsl_crossview.py --method ft2_crossview_supcon_v1 --fold 1 --seed 42
.venv-demo/bin/python scripts/experiments/report_sgsl_crossview.py
```

Use a CUDA-enabled environment and `--device cuda` for NVIDIA hardware. Record
the actual environment; the Mac pilot is not an exact reproduction of the pinned
Windows/CUDA results. Do not install requirements-cuda.txt on a Mac.

The new trainer refuses to overwrite incomplete runs or reuse completed runs with
a different fingerprint. Choose another output directory for a changed recipe.
All generated checkpoints, histories and predictions remain under ignored outputs/.
Original participant videos and features remain under ignored dataset/.

## Evaluation and next decisions

The report compares Top-1, Top-3, macro-F1, per-view accuracy, confusion counts and
agreement across views. Agreement is a diagnostic, not proof of correctness. The
108 test clips correspond to 36 underlying recordings from a single person.
The best epoch and candidate are selected using validation macro-F1, never test
accuracy. No overall improvement is established by one signer and one seed.

After the pilot, run the fixed methods over all eight folds and seeds 7, 42 and
1337. Aggregate by held-out signer and compare paired signer-level differences.
The same people appear across seeds; treating all seeds/views as independent
participants overstates evidence. Preserve scratch and unchanged FT2 controls.

The resulting model still has the original PoseGRU state dictionary and accepts
one 64-frame, 651-feature clip. Browser deployment still requires V2 extraction,
motion trimming, a separately documented final-training policy and new-user
testing. This experiment alone does not enable SgSL recognition in the UI.

## Research basis

This is an application and controlled evaluation of established learning methods
on this SgSL dataset, not a claim to invent contrastive learning:

- [Multi-View Action Recognition Using Contrastive Learning (WACV 2023)](https://openaccess.thecvf.com/content/WACV2023/html/Shah_Multi-View_Action_Recognition_Using_Contrastive_Learning_WACV_2023_paper.html)
- [Supervised Contrastive Learning (2020)](https://arxiv.org/abs/2004.11362)
