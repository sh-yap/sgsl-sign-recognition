# Sign studio: live SgSL and ASL comparison

A local research demo for 35 shared meanings, with **SgSL**, **ASL**, and
**Compare both** options. SgSL defaults to the V3 configuration-D capture pipeline and requires V3-trained weights;
ASL uses the original WLASL-trained three-seed baseline ensemble. Live mode
automatically captures isolated gestures; manual three-second capture remains available.

## Start

From the repository root, with Python 3.11–3.13:

```sh
python3 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r demo/requirements.txt
.venv-demo/bin/python -m uvicorn demo.server:app --host 127.0.0.1 --port 8012
```

Open **http://localhost:8012** in Chrome or Edge. On Windows, use
`.venv-demo\Scripts\python.exe` in place of `.venv-demo/bin/python`.

This environment was tested on Apple Silicon with Python 3.13, PyTorch 2.8.0,
MediaPipe 0.10.35, PyAV 18.1.0 and OpenCV contrib 5.0.0.93. Package availability
varies by OS; the PyAV macOS wheel requires macOS 14 or newer. Do not install
multiple OpenCV wheel variants together; they share the `cv2` module.

The server needs local private model artifacts, not the entire video dataset:

- `best.pt` **and its adjacent `complete.json`**, by default from
  `outputs/team_experiments/hand_extraction_v3_selected/ft2_hand_dropout/all_views/fold_01/seed_42/`.
  These trained files are private and are **not supplied by the Git push**.
  Until they are provided, SgSL/Compare recognition shows unavailable; ASL can still
  be selected. **Start camera remains available** for live preview and landmarks.
- `pose_landmarker_full.task` and `hand_landmarker.task`, by default from
  `dataset/features/sgsl_adaptation_v2_stride1_posefull/models/`.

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

Get the matching `test_predictions.csv` files and the V3/V2 landmark bundles for
verification, although they are not required just to start inference. No raw videos
are needed to verify cached predictions. Do not edit metadata or relabel V2 weights
to bypass a contract mismatch. An explicit `SGSL_PIPELINE=v2` is retained solely
for historical demos/regression tests; V3 is the default and never falls back.


## Studio interface

The camera works independently of model readiness. If the selected weights are
missing (or model metadata cannot load), Start camera enables **Preview only**:
live video and landmark overlays, with no recordings or prediction requests.
Manual capture stays disabled. Switching to an available model enables recognition
without reopening the camera; switching to an unavailable model cancels pending
recognition and keeps the camera preview running. Stop camera releases it.

- Capture progress is directly below the camera; the recognition status and three
  steps show when to get ready, sign, and wait for processing.
- Search **The vocabulary** and select a word to set a practice target. This is
  only a reminder: it never enters a model request and never grades your signing.
- **Recent results** holds the latest six completed predictions, labelled by model
  and the target at capture time. It lives only in browser memory. Clear removes
  the history; reloading removes both history and the selected target. Camera and
  model changes retain the history, with each result's original model label.
- SgSL and ASL results have separate colours and explicit uncertain-match labels.
  The 40% hint remains an unvalidated heuristic, not an OOD rejection threshold.
- **About the models & evaluation** expands to show the loaded checkpoint's metrics
  and identify the actual pipeline. Missing V3 artifacts show setup instructions;
  the aggregate research metrics are never displayed as live webcam accuracy.
- Face overlay starts off; hands/body overlay starts on. Overlays can be toggled
  without affecting recognition. Desktop and mobile layouts share the same controls.

## Live recognition and comparison

1. Select **SgSL**, **ASL**, or **Compare both · same gesture**.
2. Leave Recognition on **Live · automatic capture**, start the camera and allow access.
3. Keep shoulders visible and hold still until **Ready · perform one sign** appears.
4. Perform one short gesture, then pause. The system captures it automatically and
   shows the top three matches after the gesture finishes and processing completes.
5. Wait for Ready before the next sign. **Pause live** cancels and switches to manual;
   **Stop camera** releases the camera. Changing model or mode clears old results
   and invalidates pending responses. Hiding the tab stops the camera.

Compare mode evaluates the **same time window** through both pipelines and displays
separate results. It does not identify which language you are signing or translate
between ASL and SgSL. Shared labels represent meanings, not identical gestures.
The models' scores are uncalibrated and cannot be compared as confidence in which
model is right. Different saved test sets also prevent ranking their accuracy:
SgSL displays its loaded run's saved held-out score (or no ensemble score when
not separately verified); the ASL ensemble's saved result is 80% on 35 WLASL
clips. Neither number is webcam accuracy.

### Gesture boundaries

`demo/static/motion.js` measures hand landmark motion relative to the shoulders.
It requires 700 ms of quiet tracking before arming, at least 160 ms above the
start threshold (0.25 shoulder-widths/second), then ends a gesture after a 700 ms
pause below the continuation threshold (0.12), with at least 1.4 seconds after
onset. Changing hand visibility alone does not trigger movement.

The browser rotates independent idle recordings about once per second and discards
them locally. On movement it keeps the current recording, including up to roughly
one second of pre-roll, and submits only after the ending pause. Rotation introduces
a short gap between recordings, so boundary timing is approximate. A capture that
reaches 4.8 seconds without finishing is discarded, rather than classifying a
truncated sign. Only one inference is active at a time; signs made while processing
are not queued. After each result the quiet period is required again, preventing
repeated classification of a held pose. Tracking failure pauses automatic capture.

These are **untuned heuristics**, not learned gesture boundaries or an unknown-sign
model. They can mistake unrelated hand movement for signing and can miss very slow,
short or static signs. Manual capture is the fallback. Live recognition means
predictions after each gesture, not per-frame labels or continuous sentence translation.

## Manual capture one sign

1. Select **Manual · capture one sign** and start the camera. Keep shoulders and hands visible.
2. Choose **Capture one sign**. Wait for the two-second countdown.
3. Perform one complete gesture during the three-second capture window.
4. Wait for the top three predictions, then capture again if needed.
5. **Cancel capture** cancels the countdown, recording or pending result. **Stop camera**
   also releases the camera. Hiding or leaving the tab stops it automatically.

The preview is mirrored; the captured camera stream and classifier input are not.
Browser Holistic tracking provides the overlays, automatic gesture boundaries, and
ASL landmarks. It is **not** the input to the SgSL classifier, which re-extracts V2
reference and V3 landmarks from the video. Live mode and ASL need the tracker; manual SgSL capture
works if tracking assets fail to load. Internet access is needed to download the
pinned Holistic assets from jsDelivr; model inference and both extraction passes are local.

## Video handling

For SgSL (including Compare mode), **the browser sends a short video without audio
to the local Python server**, which decodes it and extracts landmarks in memory.
ASL-only mode sends body/hand landmarks, not video; its temporary browser recording
is discarded. Live mode sends each detected gesture automatically; idle buffers
are discarded without an inference request. The application
does not write captures, images or extracted landmarks to disk or log their contents.
The original video bytes are discarded after processing. No dataset files or
checkpoints are served as static assets. Face landmarks are preview-only.

Bind the server to `127.0.0.1` for local use. This is not a hardened hosted service.
If hosted elsewhere, the captured video would go to that host; the local-only UI
wording and deployment safeguards must be updated before such a deployment.
Cancellation ignores late results; already-started server extraction may finish
before its memory is released. Captures are limited to 12 MB, 180 decoded frames,
six seconds, 1080p resolution and one active capture per server worker.

## Matching the V3 training pipeline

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
reproduction of offline feature extraction. SgSL re-extracts every video frame with
its V2-reference/V3-hand pipeline, while ASL uses tracked samples from the same capture window. Compare mode is a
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
probabilities of correctness. The 40% low-score hint and hand/shoulder tracking
gates are heuristics, not validated acceptance thresholds. Actual webcam accuracy
still needs evaluation with new recordings and people excluded from training.
The research OOD/reject-option thresholds are not enabled here: deploying them
requires matching calibration artifacts and a validated runtime decision rule.

## API and verification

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
.venv-demo/bin/python -m unittest demo.test_v3 demo.test_demo -v
.venv-demo/bin/python -m pip install -r demo/requirements-browser.txt
.venv-demo/bin/python -m playwright install chromium
.venv-demo/bin/python -m unittest demo.test_v3_browser -v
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
Additional checks exercise real ASL and comparison requests, deterministic motion
boundaries, idle suppression, repeated gestures, long-gesture rejection, tracking
failure and language switching while a response is pending. Synthetic tracker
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
