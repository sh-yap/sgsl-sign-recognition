# Singapore Sign Language Studio

AAI3001 Computer Vision and Deep Learning, Group 7. This project recognises 35
isolated Singapore Sign Language (SgSL) signs and supports guided practice through
reference videos, landmark comparison, and corrective feedback.

| Goal | Guide |
|---|---|
| Run Recognition and Learning locally | [Demo setup](demo/README.md#start), including the [six-model ensemble](demo/README.md#run-the-six-model-v3-ensemble) and [Qwen setup](demo/QWEN_SETUP.md) |
| Reproduce baseline evaluation, V3 training, and ensemble analysis | [Reproducibility guide](REPRODUCIBILITY.md) |
| Understand the dataset and annotations | [Dataset card](docs/dataset/DATASET_CARD.md), [annotation guide](docs/dataset/ANNOTATION_GUIDE.md), and [ASL source curation](docs/dataset/ASL_SOURCE_DATA.md) |
| Identify required model and feature files | [Artifact inventory](artifacts/README.md) |
| Inspect the final research results | [V3 reports](reports/sgsl_v3_hand_extraction/README.md) and [multi-view experiment record](SIDE_VIEW_EXPERIMENTS.md) |
| Reproduce the hosted deployment | [Azure guide](deploy/azure/README.md) |

## Using the studio

**Recognition:** select SgSL, start the camera, and sign in Live mode, or use
Capture to record one isolated sign. The recogniser returns its top matches when
the tracking and acceptance checks pass. ASL is available under Other sign
languages using the original ASL baseline.

**Learning:** select a target sign, watch its reference video, and record an
attempt. The SgSL recogniser first checks that the attempt matches the target.
Accepted attempts are aligned against front-view reference landmarks. Numerical
evidence is sent to Qwen for corrective feedback, checked against the measurements,
and shown with an annotated replay. Qwen receives numerical evidence rather than
video frames. Configure server-side credentials using [Qwen setup](demo/QWEN_SETUP.md).
If the service is unavailable, the app reports that Qwen analysis is unavailable
and does not substitute local corrective instructions.

The [hosted studio](https://sgsl-demo.salmonforest-e9bd6621.japaneast.azurecontainerapps.io)
is updated by the [Azure deployment script](deploy/azure/README.md), which packages the same six fold-1 checkpoints and binds server-side Qwen secrets. To check the running revision, look for `sgsl.model_count: 6` at `/api/models` and `vlm.enabled: true` at `/api/learning/catalog`.

## Research approach and results

The initial WLASL-trained ASL model achieved 80.0% Top-1 on its 35-clip WLASL
test set and 48.6% on 35 meaning-matched SgSL examples. This motivated training
on SgSL data. The gap also includes differences in recording sources and conditions.

With support from the SIT Sign Language Club, the team collected and manually
verified 288 recordings from eight signers. Front, left, and right views produced
864 labelled clips covering 35 meanings; the `full` class has two variants.
Evaluation uses eight leave-one-signer-out folds: six training signers, one
validation signer, and one test signer per fold, with seeds 7, 42, and 1337.

The pipeline converts MediaPipe pose/hand landmarks into 64-frame, 651-feature
sequences for a bidirectional GRU with attention and pooling. V2 uses IMAGE-mode
hand extraction at width 320. V3 replaces the hand landmarks with VIDEO-mode
extraction at width 640, retaining V2 body landmarks and trimming decisions.
Hand-dropout augmentation simulates stretches of missing hand detections.

| All-view method | Top-1 | Top-3 | Macro-F1 | Front Top-1 | Left Top-1 | Right Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| V3 scratch | 69.8% | 88.0% | 68.1% | 80.7% | 64.1% | 64.5% |
| V3 FT2 + hand dropout | 71.9% | 88.5% | 71.1% | 87.0% | 63.1% | 65.6% |
| **V3 six-model ensemble** | **77.0%** | **92.4%** | **76.1%** | **88.5%** | **70.8%** | **71.5%** |

Scratch means training from random initialization. FT2 immediately fine-tunes
the complete seed-matched ASL model at learning rate `2e-4`. The ensemble averages
class probabilities from three scratch models and three FT2 + hand-dropout models
within each fold. Reported ensemble metrics aggregate the eight held-out folds;
they are not measured live-webcam accuracy or the score of one fold's demo.

The original V2 FT0–FT3 study and the later V2/V3 comparison used different recorded
GPU/software environments. Use the matched rows in the
[multi-view record](SIDE_VIEW_EXPERIMENTS.md) for V2-versus-V3 comparisons.
The separate kNN/MSP rejection experiments are research results; the website uses
provisional score, margin, tracking, and live-stability checks.

## Repository contents

| Path | Contents |
|---|---|
| `baseline/asl_to_signbank_module_v3/` | Included ASL baseline landmarks, checkpoints, frozen manifests, and results |
| `demo/` | Recognition and Learning server, browser interface, and runtime tests |
| `scripts/` | [Data preparation, training, extraction, and analysis commands](scripts/README.md) |
| `reports/` | Tracked V2, hand-dropout, V3 ensemble, and rejection-result tables |
| `docs/` | Dataset documentation, extraction protocol, and separate cross-view pilot |
| `tests/` | Data-contract, training-protocol, comparison, and analysis tests |
| `deploy/azure/` | Local Docker testing and Azure deployment scripts |

The experiment records [preprocessing correction](PREPROCESSING_ISSUE_AND_FIX.md),
[FT0–FT3](FINE_TUNING_NEXT_STEPS.md), and
[side-view robustness](SIDE_VIEW_EXPERIMENTS.md) explain the completed development
stages. Their historical filenames are retained for existing references.

## Data and configuration

The Git repository includes the frozen-feature ASL baseline, compact SgSL research
reports, and a cleaned website runtime bundle with six V3 models, extraction
assets, and 288 front-view Learning references. A fresh download can run both
website tabs after installing demo requirements; complete Learning feedback needs
your own server-side Qwen credentials. Full training bundles and original runs
under `dataset/` and `outputs/` remain excluded. See [the artifact inventory](artifacts/README.md).

The 35 reference videos and thumbnails in `demo/static/assets/learning/` are
included teaching assets. Aggregate dataset documentation excludes individual
names and contact details. Model-input bundles use participant codes for
signer-independent evaluation and are separate from the aggregate documentation.
Raw WLASL redistribution remains subject to its source terms.

Store credentials in a local ignored `.env` file or server-side environment
variables. [.env.example](.env.example) contains placeholders only; the Learning
launcher reads `.env`. Model weights and private dataset directories are not
served as static web assets.
