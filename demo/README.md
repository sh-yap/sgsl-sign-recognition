# AAI3001 · Group 7: Sign Language Studio

A local research demo centred on Singapore Sign Language. **Explore SgSL** is the
default; **Other sign languages** offers a dropdown containing ASL for now.
Both use the same continuously running live studio. The 35 shared meanings come
from the project's SgSL and ASL datasets. Manual capture remains a separate option.

## Start

For a browser-only demo, use the [hosted studio](https://sgsl-demo.salmonforest-e9bd6621.japaneast.azurecontainerapps.io). For either local route below, clone the project with Git and open a terminal in the repository root (the folder containing `demo` and `deploy`).

### 1. Supply the private V3 files

Ask the project team for the matching checkpoint and selected configuration-D feature bundle through the approved private handoff. Place them relative to the repository root as shown. Keep the bundle's directory structure intact; the full raw video dataset is not needed.

| Destination | Required contents |
|---|---|
| `outputs/team_experiments/hand_extraction_v3_selected/ft2_hand_dropout/all_views/fold_01/seed_42/` | `best.pt` and its matching `complete.json` side by side. |
| `sgsl_hand_extraction_v3_selected/` | `dataset_fingerprint.json` and `derived_manifest.csv` directly inside this folder. |
| `sgsl_hand_extraction_v3_selected/models/` | `pose_landmarker_full.task` and `hand_landmarker.task` for webcam extraction. |
| `sgsl_hand_extraction_v3_selected/landmarks/` | The supplied reference archives; Learning uses the matching `<signer>/<label>/<variant>/front.npz` files. |

The teaching videos are separate from these landmark files: the project's clips live under `demo/static/assets/learning/`. The Docker command below includes them. Neither local route needs Azure credentials or a Qwen key.

### 2a. Docker on Windows (same image recipe as Azure)

Start Docker Desktop with the Linux engine running. In PowerShell:

```powershell
docker version
.\deploy\azure\test-local.ps1 -IncludeReferenceVideos
```

Once the script reports both models ready and all 35 video URLs available, open **http://localhost:8014**. Try the [Learning and Recognition walkthrough](../README.md#singapore-sign-language-studio). The script leaves the container running and prints its exact `docker stop` command; use that command when finished or before rerunning on the same port.

### 2b. Direct Python (without Docker)

On Windows with Python 3.12 installed, run in PowerShell:

```powershell
py -3.12 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install -r demo/requirements.txt
.\.venv-demo\Scripts\python.exe -m uvicorn demo.server:app --host 127.0.0.1 --port 8012
```

On macOS/Linux with a compatible Python 3.11–3.13 environment:

```sh
python3 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r demo/requirements.txt
.venv-demo/bin/python -m uvicorn demo.server:app --host 127.0.0.1 --port 8012
```

Open **http://localhost:8012** in Chrome or Edge. Check **http://localhost:8012/health/ready** if the page loads but SgSL is unavailable; a 503 means the backend is not ready. Check the terminal's startup error and the private files above. Press Ctrl+C in the server terminal to stop.

This environment was tested on Apple Silicon with Python 3.13, PyTorch 2.8.0,
MediaPipe 0.10.35, PyAV 18.1.0 and OpenCV contrib 5.0.0.93. Package availability
varies by OS; the PyAV macOS wheel requires macOS 14 or newer. Do not install
multiple OpenCV wheel variants together; they share the `cv2` module.

### Alternative model paths (direct Python only)

- `best.pt` **and its adjacent `complete.json`**, by default from
  `outputs/team_experiments/hand_extraction_v3_selected/ft2_hand_dropout/all_views/fold_01/seed_42/`.
  These trained files are private and are **not supplied by the Git push**.
  Until they are provided, SgSL recognition shows unavailable; the ASL take can still
  be selected. **Start camera remains available** for live preview and landmarks.
- `pose_landmarker_full.task` and `hand_landmarker.task`, by default from
  `dataset/features/sgsl_adaptation_v2_stride1_posefull/models/`. V3 also accepts
  these files in the selected feature bundle's `models/` folder when unpacked as
  `sgsl_hand_extraction_v3_selected/` at the repo root or under `dataset/features/`.

To use a compatible **V3 configuration-D** checkpoint, set `SGSL_CHECKPOINT` to its path.
Set `SGSL_MODEL_DIR` if the two extraction assets live elsewhere. For example:

```sh
SGSL_CHECKPOINT='/absolute/path/to/best.pt' SGSL_MODEL_DIR='/absolute/path/to/models' .venv-demo/bin/python -m uvicorn demo.server:app --host 127.0.0.1 --port 8012
```

Share these artifacts privately. Pulling the repository alone does not supply
newly trained SgSL checkpoints. Missing or incompatible artifacts show an
unavailable-model state; the server never substitutes V2 or the ASL model. The loader
checks class order, feature version, dataset identity, tensor architecture and
matching run metadata and its configuration fingerprint. If a checkpoint hash is
recorded, it verifies that too. The historical feature-version string alone does
not distinguish V2 from V3: the loader also requires configuration D and the
registered selected dataset fingerprint from `docs/HAND_EXTRACTION_V3_HANDOFF.md`.

For a seed ensemble, set `SGSL_CHECKPOINTS` to a JSON array of up to six `best.pt`
paths (each needs its own adjacent `complete.json`). It takes precedence over
`SGSL_CHECKPOINT`. Members must share the same fold, held-out signer, validation
signer, dataset fingerprint and view regime, with distinct recipe/seed pairs.
Supported recipes are `scratch` and `ft2_hand_dropout`. Probabilities are averaged,
as in the research ensemble. Do not mix checkpoints across LOSO folds. Individual
checkpoint accuracies are never averaged and labelled as ensemble accuracy.

For example, with privately shared run folders:

```sh
SGSL_CHECKPOINTS='["/private/seed_7/best.pt","/private/seed_42/best.pt","/private/seed_1337/best.pt"]' .venv-demo/bin/python -m uvicorn demo.server:app --host 127.0.0.1 --port 8012
```

An optional `SGSL_EVALUATION_REPORT` can attach a locally measured held-out
ensemble score to the UI. This JSON report must identify the exact checkpoint
SHA-256 values, dataset fingerprint, fold and held-out/validation signers, use
`ensemble_method: "mean_probabilities"`, and include the measured confusion matrix,
correct/total counts and Top-1. The loader rejects reports for different weights
or inconsistent counts. This score remains a held-out landmark result; webcam
accuracy is not implied. Without a report, no ensemble accuracy is invented.

Get the matching `test_predictions.csv` files and the V3/V2 landmark bundles for
verification, although they are not required just to start inference. No raw videos
are needed to verify cached predictions. Do not edit metadata or relabel V2 weights
to bypass a contract mismatch. An explicit `SGSL_PIPELINE=v2` is retained solely
for historical demos/regression tests; V3 is the default and never falls back.


## Studio identity and local assets

The interface identifies the project as **AAI3001 · Computer Vision · Group 7**,
with the SIT logo in the header and footer. The presentation uses SIT-red accents,
a charcoal landmark illustration and a locally served Manrope font. The hero
illustration is decorative, not a reference sign or active camera feed. Asset
sources and font licensing are in `demo/static/assets/README.md`.

## Studio interface and language selection

The studio uses a desktop controls column for Language and Recognition mode.
Narrow screens move these controls
above the recognition workspace. Model readiness sits beside the active language,
and recent accepted recognitions appear directly below the camera/results. The
studio expands beyond the introduction’s reading width, prioritising a large camera
preview with a compact results column. Signing tips expand inside the results card.


- **Explore SgSL** selects the SgSL recogniser and keeps the Singapore project focus.
- **Other sign languages** opens one language dropdown: American Sign Language
  (ASL). There is no paired-take or comparison workflow.
- Switching languages keeps the camera on, closes the old recognition stream and
  opens a new one for the selected model. Late messages from the old stream are ignored.
- The camera preview works even if the selected model is missing or metadata
  cannot load. In preview-only mode, no recognition frames are sent.
- Search the vocabulary to see supported meanings. Use the Learning tab to select
  a sign for guided practice.
- The notebook keeps the last six accepted predictions in browser memory. Unknown
  and stabilizing results are never added. An unchanged live label is deduplicated
  until it changes or recognition is rejected / hands leave the frame.
- Clear history removes notebook entries without stopping the live camera.
- Research notes identify the loaded weights and their actual saved/verified
  held-out score. Offline dataset metrics do not measure continuous live accuracy.

## Learning: guided SgSL practice

Open **Learning**, select a sign, then **Start camera** and **Record attempt**. After
signing, choose **Finish attempt**; recording also stops after five seconds.
Switching back to Recognition closes the practice camera.

- Learning uses the existing SgSL V3 recognizer and its acceptance checks. A
  different or uncertain recognized sign receives no teaching comparison.
- Accepted attempts are aligned with front-facing landmark examples for the
  selected sign variant. Recognition and similarity scores remain local;
  similarity numbers are descriptive and appear under **Similarity details**.
- Qwen landmark text analysis receives compact numerical evidence, including
  finger and thumb-pair trajectories, tracking quality, and aligned time windows.
  It receives no video frames or photos. See [QWEN_SETUP.md](QWEN_SETUP.md) for
  setup, request limits, and model details.
- The server checks each proposed correction against the named hand, finger,
  action, cited interval, and available measurements. Compatible findings in
  the same hand and interval can form one natural teaching instruction. All
  accepted corrections remain selectable. If Qwen is unavailable, local
  landmark feedback remains available and is labelled separately.
- Replay shows the recorded attempt with tracked shoulders, arms, and hands.
  It slows only at the selected correction interval, without pausing. The
  reference video remains available under **Watch reference again**.
  Replay, correction selection, and exporting analysis make no API request.
- The first reviewed teaching profiles are Apple, Dog, and Family in
  `scripts/learning_teaching_profiles.json`. They are marked for instructor
  review. The landmark comparison is available across the catalogue, but
  teaching accuracy across all signs has not been independently validated.
- The selected V3 bundle needs `derived_manifest.csv`, `dataset_fingerprint.json`,
  and `landmarks/` together in `sgsl_hand_extraction_v3_selected/` at the repo
  root or under `dataset/features/`. Set `SGSL_LEARNING_FEATURE_DIR` if it lives
  elsewhere. Raw reference videos are not required for landmark comparison.

Learning includes Signer 04 recordings and preview images for all 35 signs in
`demo/static/assets/learning/`. Each recording plays at its original speed and
ends before the signer turns toward the next camera angle. Full uses the
one-handed Full V1 recording. Trim ranges are recorded in `signer04-trims.json`
alongside the clips; frame ranges are zero-based and inclusive. Reference clips
have no audio. The previous skeleton videos and posters are preserved locally in
`outputs/skeleton-demo-archive/before-signer04-20261122/`, with a checksum manifest.

To replace a video, set `SGSL_LEARNING_MEDIA_DIR` to a dedicated local directory
containing clips cleared for the demo audience. Name each MP4 by its app label
(e.g. `family.mp4`). Local clips take precedence. No audio is recorded from the
learner, and their capture is processed in memory by the local server.

For example, place approved MP4 files in `dataset/learning_media/` and, from
the repo root in PowerShell, run:

```powershell
$env:SGSL_LEARNING_MEDIA_DIR = (Resolve-Path '.\dataset\learning_media').Path
.\.venv-demo\Scripts\python.exe -m uvicorn demo.server:app --host 127.0.0.1 --port 8012
```

## Continuous live recognition

1. Select SgSL, or choose ASL under Other sign languages.
2. Leave Recognition mode on **Live · always on** and start the camera.
3. Keep your shoulders and hands visible, and sign. Recognition updates continuously
   from recent movement; only accepted words and their top-three scores are shown. There is no countdown, recording
   button, gesture-ending pause requirement or gesture-duration limit.
4. **Pause live** pauses recognition while leaving the camera preview on.
   **Resume live** reconnects it. **Stop camera** closes both camera and stream.
5. Hiding or leaving the tab stops the camera as before. Reopen it when you return.

Live mode never constructs a MediaRecorder. It uses a WebSocket with one acknowledged
frame at a time, so slow processing does not queue stale camera frames:

```text
SgSL: webcam → unmirrored JPEG frame (at most width 640) → local /api/live
       → V2 reference pose/hands IMAGE at width 320
       → V3 VIDEO hands at width 640, tracked continuously for this connection
       → recent selected + reference landmark histories
       → original V3 reference-derived trimming / 64-frame preprocessing / ensemble
ASL:  browser Holistic → raw 75×4 body/hand landmark frame → local /api/live
       → recent landmark history → original ASL preprocessing / 3-seed ensemble
```

The server retains approximately three seconds of landmarks, with at least 16
samples for the classifier and a strict maximum of 180. It evaluates at most once
every 500 ms of input time; actual cadence also depends on frame extraction and
computer speed. Recent frames roll out as new ones arrive. There is no maximum
session duration. Three consecutive frames without adequate shoulder/hand tracking
clear stale context and display a waiting-for-hands state instead of a class label.

The client waits for an acknowledgement before sending another frame. Stop, pause,
mode changes and language changes close the connection; the server releases its
VIDEO tracker and landmark history. SgSL live inference works even if the optional
browser overlay fails. ASL needs browser Holistic because that is its model input.
WebSocket/frame errors leave the preview on and offer Resume live to reconnect.

**Streaming is a runtime adaptation:** V3 training/manual capture reset VIDEO hand
tracking for every isolated clip. Continuous live mode keeps that tracking state
across frames, and classifies rolling history rather than a complete isolated clip.
Assets, thresholds, sizes, packing and feature preprocessing remain the V3 contract,
but the saved clip accuracy does not validate this streaming profile. It still has
35 closed-set meanings, no trained background/unknown class, and does not translate
sentences. Empty-frame tracking gates and score hints are heuristics.

## Manual capture one sign

Select **Manual · capture one sign** to use a separate 2-second countdown and
3-second capture. This retains the original per-clip extraction and bounded HTTP
inference path. Cancel capture invalidates pending results without closing the
camera. The manual progress bar is hidden entirely in live mode.

The preview is mirrored; all classifier inputs remain unmirrored. Face mesh is a
preview aid and never enters either recogniser. Browser overlays use pinned Holistic
assets from jsDelivr; trained models and Python extraction assets are local.

## Image and landmark handling

Live SgSL sends individual JPEG camera frames, not video recordings. Live ASL sends
body/hand landmarks. The server keeps only a bounded recent landmark history in
memory and clears it when the stream closes. Images are discarded after extraction.
Manual SgSL sends a bounded WebM/MP4 clip; manual ASL sends the collected Holistic
landmarks. Captures, images and landmarks are never written to disk or logged.
No audio is captured. No private dataset or model folders are served as static assets.

Bind to 127.0.0.1 for this local demo. If deployed remotely, camera data would go to
that host and the local-only wording and deployment safeguards must be updated.
Manual capture limits remain 12 MB, 180 frames, six seconds and 1080p. Live frames
have a 2 MB encoded limit and 32–1280 pixels per side; ASL frame JSON is limited
to 32 KB. Slow inference is handled by backpressure, rather than a recording timeout.

## Matching the V3 manual-capture training pipeline

```text
Raw camera stream → bounded WebM/MP4 gesture clip → local Python server
 → V2 reference: every frame, RGB width 320, pose full + IMAGE hands
 → V3 hands: every original frame, RGB width 640, HandLandmarker VIDEO mode
 → new VIDEO hand tracker for every capture (no state leakage between clips)
 → preserve V2 body points; replace only the 42 hand points with V3 detections
 → motion-MAD active interval from V2 reference, inclusive with 8% padding
 → fixed detection-based inner trim from V2 reference hands, as during V3 preparation
 → normalise/interpolate the V3 active clip, then apply those fixed inner bounds
 → resample to 64 frames → original 651 coordinates/velocity/hand-local features
 → V3 checkpoint(s) → top three scores
```

The selected configuration is D: at most 640-pixel hand input, two hands, VIDEO
mode, detection/presence/tracking thresholds all 0.30. Timestamp handling matches
training: PTS milliseconds rounded to integers, each at least the previous value
plus one; missing PTS falls back to the frame index and source FPS (or 30).
The original model-asset hashes and handedness packing are retained. There are no
new crops, assignment fixes, smoothing, or inference-time hand-dropout augmentation.

V3 training reused frozen V2 body landmarks and **both** V2 trimming decisions.
New webcam clips have no precomputed reference cache, so the demo first reproduces
the V2 reference in memory and derives the same two intervals from it. It must not
recompute either trim from improved V3 hands. The subsequent normalisation and
interpolation happen before fixed inner trimming, as in `LandmarkDataset`.

Extraction parity is checked against `hand_extraction_v3.extract_one(..., 'D', ...)`
on the same decoded clip with the same reference. This validates implementation
in this environment, not identical behaviour on every operating system, camera or
MediaPipe build. Actual trained-checkpoint parity requires Skyler's private artifacts.

## ASL baseline input

The pinned browser Holistic tracker packs 33 pose, 21 left-hand and 21 right-hand
landmarks as `[x,y,z,confidence]`, leaving missing points zero. Anatomical left/right
are not swapped for the mirrored preview. Face landmarks never enter either model.
The server uses the original `BaselinePredictor`, its unchanged 64-frame
preprocessing and 651-feature representation, and averages its three seed outputs.

This preserves the baseline's classifier and feature preprocessing, but browser
Holistic uses a full webcam view and approximately 12.5 fps tracking; the offline
ASL data used its original extraction/cropping setup (`bbox20`). It is not an exact
reproduction of offline feature extraction. Manual SgSL re-extracts every video frame with
its V2-reference/V3-hand pipeline, while ASL uses browser-tracked samples from its own capture window. The language menu is a
qualitative demo of model responses, **not a controlled benchmark of transfer**.
A fair quantitative comparison needs both models evaluated with a defined protocol
on the same held-out recordings and verified preprocessing.

## Model interpretation

The default requested model is **V3 ft2_hand_dropout, all views, fold 1, seed 42**.
It is selected as a fixed demo fold/seed, not chosen by searching for the highest
test score. Its score is read only from the actual loaded `complete.json`.
The cross-fold research ensemble results describe different evaluation units;
they are not a metric for this single-fold webcam demo. No trained V3 files were
included in the code push, and missing files leave SgSL disabled.

This is an evaluation checkpoint, not a final model trained on every participant.
It has no learned unknown or idle class, does not translate sentences and does not
assess whether signing is linguistically correct. Model scores are not calibrated
probabilities of correctness. The demo rejection policy and hand/shoulder tracking
gates are heuristics, not validated detection of unknown signs. Actual webcam accuracy
and rejection performance still need evaluation. The separate research OOD methods
(kNN, Mahalanobis, etc.) are not enabled by this prototype policy.

## Unknown / no confident match

The existing weights and 35-way model outputs are unchanged. A separate backend
acceptance policy adds `decision` to all prediction responses, for SgSL and ASL:

- Highest model score must be **at least 0.50**.
- Its lead over second place must be **at least 0.20** (20 percentage points).
  This rejects close calls even when the highest score reaches 50%.
- In live mode the same label must pass **3 consecutive prediction updates**.
  This is usually about 1 second after the first qualifying update, depending on
  processing speed. It does not record a clip, stop the camera or impose a gesture limit.
- Manual capture checks each completed clip once, without the live stability rule.
- A failing score or margin immediately returns `decision.state="unknown"` with
  `decision.label=null`, clears the previous displayed word/scores/highlight, and
  resets the live candidate. Tracking failures have their own prompt. A qualifying
  candidate awaiting stability displays "Reading your sign…".
- Only `decision.state="accepted"` and its `decision.label` may enter the recognised
  word UI or history. Raw `top3` remains available in the API for research and is
  not an acceptance decision. Missing decisions fail closed in the browser.
- Each live connection has independent state. Pause/resume, a new connection,
  missing tracking or a gap over 2.5 seconds between predictions resets stability.

These are **provisional, uncalibrated defaults**. A high-scoring unsupported sign
can still pass; a difficult supported sign can be rejected. "Unknown" means
"no confident match", not proof that the sign lies outside the vocabulary. There
is no new learned 36th class, no retraining, and no claim of improved dataset accuracy.
The former 0.70 cutoff was too restrictive for the demo; 0.50 is a more permissive
prototype setting, not a threshold calibrated on held-out test data. It may accept
more incorrect or unsupported gestures. Unknown messages show the failing score
or lead requirement without presenting the raw candidate as a recognised word.

Override the defaults before starting the server (values are fractions, not percentages):

```sh
SGSL_ACCEPT_SCORE=0.50 SGSL_ACCEPT_MARGIN=0.20 SGSL_STABLE_UPDATES=3 \
ASL_ACCEPT_SCORE=0.50 ASL_ACCEPT_MARGIN=0.20 ASL_STABLE_UPDATES=3 \
.venv-demo/bin/python -m uvicorn demo.server:app --host 127.0.0.1 --port 8012
```

The `ASL_*` settings are independent of `SGSL_*`; they currently share defaults,
not separately tuned thresholds. `/api/models`, `/api/model`, the WebSocket ready
message and Research notes expose the active policy. Model score and margin must
be finite values in [0,1]; stable updates must be an integer from 1 to 10.

## API and verification

- `WS /api/live?language=sgsl|asl`: continuous recognition. The ready message names
  the expected input. SgSL frames are an 8-byte little-endian float64 timestamp in
  milliseconds followed by JPEG bytes. ASL sends `{"timestamp_ms":123,"frame":[...]}`
  with one 75×4 frame. Each input gets one response (`warming_up`, `tracking`,
  `idle`, or `prediction`); wait for it before sending the next. Invalid inputs
  receive an error and close. Results include processing time and streaming profile.
- `GET /api/models`: independent readiness and metadata for both models. A missing
  SgSL checkpoint does not disable ASL; an unavailable ASL baseline does not disable SgSL.
- `GET /api/model`: SgSL checkpoint identity, vocabulary and actual run metrics.
- `POST /api/predict/asl`: raw browser Holistic landmarks with
  `{"feature_version":"holistic_browser_v1","landmark_stage":"raw","frames":[...]}`.
  V2 payloads are rejected by this endpoint; each pipeline has a separate contract.
- `POST /api/capture`: binary `video/webm` or `video/mp4` body; configured extraction and inference (V3 by default).
- `POST /api/predict`: testing endpoint for raw V3 + aligned V2 reference landmarks:
  `{"feature_version":"sgsl_hand_extraction_v3_D_capture_v1","landmark_stage":"raw","frames":[...],"reference_frames":[...]}`.
  V2-only and Holistic inputs are rejected. Bodies/frame counts must match exactly.
  This JSON endpoint allows 4 MB; video limits are unchanged.

```sh
.venv-demo/bin/python -m pip install -r demo/requirements-test.txt
.venv-demo/bin/python -m unittest demo.test_recognition demo.test_live demo.test_v3 demo.test_demo -v
.venv-demo/bin/python -m pip install -r demo/requirements-browser.txt
.venv-demo/bin/python -m playwright install chromium
.venv-demo/bin/python -m unittest demo.test_studio demo.test_v3_browser -v
# Historical browser suite: start an explicit V2 server on 8013 in another terminal:
# SGSL_PIPELINE=v2 SGSL_CHECKPOINT=outputs/xavier_cv_pilot/baselines/ft2_immediate/all_views/fold_01/seed_42/best.pt .venv-demo/bin/python -m uvicorn demo.server:app --host 127.0.0.1 --port 8013
SGSL_DEMO_URL=http://127.0.0.1:8013 .venv-demo/bin/python -m unittest demo.test_browser -v
```

V3 checks cover extraction parity, per-clip tracker reset, fixed-reference
preprocessing parity, checkpoint contracts, ensemble averaging, separate model
availability and HTTP wiring. Test-only random weights are created in temporary
folders to exercise contracts; they are never deployed or used to claim accuracy.

Historical backend regression checks cover all 108 saved V2 FT2 predictions and intervals, 35 saved ASL
test predictions and 35 original zero-shot predictions, independent model readiness, video extraction parity, HTTP inference, malformed/oversized inputs,
checkpoint contracts and private file routes. V2 checks require the private bundle
and checkpoint; video parity also needs the processed reference clip.
Browser tests use a video-backed fake camera, never a real webcam. They cover
recording, real inference, countdown/capture cancellation, stale responses,
stop/restart, tab hiding, missing models, denied permission and responsive layout.
Additional checks exercise the live WebSocket, bounded rolling history, empty-frame
handling, transport backpressure, continuous predictions beyond the old gesture
limit, pause/resume, stale results, model switching and manual capture. Synthetic tracker
fixtures verify lifecycle behaviour only; they do not measure webcam recognition accuracy.

References: [MediaRecorder](https://developer.mozilla.org/en-US/docs/Web/API/MediaRecorder),
[MediaPipe Python Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python),
[PyAV file-like inputs](https://pyav.org/docs/stable/api/_globals.html).

## Verify Skyler's supplied checkpoints

After receiving genuine trained artifacts, run:

```sh
.venv-demo/bin/python -m demo.verify_v3 --checkpoint /private/run/best.pt
```

Repeat `--checkpoint` for each ensemble member. The command checks every member's
saved held-out top-three predictions, scores, clip and fixed trim intervals,
landmark hashes, and recorded accuracy. It needs the V3 selected landmark bundle
and its V2 reference bundle under `dataset/features/`, or explicit `--work-dir`
and `--reference-work-dir` paths. It performs inference only and writes nothing.
It does not infer an ensemble accuracy from member results or validate webcam accuracy.

## Language context

- [SADeaf: sign languages and systems used in Singapore](https://sadeaf.org.sg/about-deafness/about-sign-language/)
- [NAD: learning American Sign Language](https://nad.org/knowledge-hub/american-sign-language/learning-american-sign-language/)

The studio tests use test-only live responses to verify backpressure, continuous
updates, deduplicated history, language selection and responsive layout. Backend
streaming tests check bounds and cleanup. Real-model smoke checks use explicit
video fixtures, never a real webcam; they do not establish live recognition accuracy.
