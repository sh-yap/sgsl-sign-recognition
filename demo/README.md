# Webcam baseline demo

A local website with live face, body and hand landmarks and predictions from the
existing 35-class baseline. The Python server loads the three submitted checkpoints;
it does not train a new model or modify experiment artifacts.

## Run on macOS / Linux

From the repository root, using Python 3.11–3.13:

```sh
python3 -m venv .venv-demo
.venv-demo/bin/python -m pip install -r demo/requirements.txt
.venv-demo/bin/python -m uvicorn demo.server:app --host 127.0.0.1 --port 8000
```

Open **http://localhost:8000** in Chrome or Edge and click **Start camera**. Allow
camera access when prompted. The first start needs internet access to download the
pinned MediaPipe JavaScript, WebAssembly and model assets from jsDelivr. A working
WebGL implementation is required; enable browser graphics acceleration if tracking
cannot initialize. There is no Node/npm build step.

The demo has its own dependencies so it can run without installing the notebook
environment from the root `requirements.txt`. It was tested with Python 3.13 on
Apple Silicon, PyTorch 2.8.0 and NumPy 2.3.3. Other platforms may have small floating
point differences.

### Windows PowerShell

```powershell
py -3.13 -m venv .venv-demo
.\.venv-demo\Scripts\python.exe -m pip install -r demo\requirements.txt
.\.venv-demo\Scripts\python.exe -m uvicorn demo.server:app --host 127.0.0.1 --port 8000
```

## Try a sign

1. Frame one person with their face, shoulders and full hand movements visible.
2. With **Live predictions** enabled, perform one complete sign and pause. The page
   scores the trailing three seconds, updating at most about once a second.
3. For a bounded clip, choose **Capture one sign**. This disables live predictions,
   gives a two-second countdown, and collects three seconds of landmarks. It does
   not save a video. Check **Live predictions** to resume rolling predictions.
4. **Stop camera** releases the camera, clears landmarks and predictions, and
   cancels pending prediction requests. Leaving or hiding the page also stops it.

Both anatomical hands have distinct overlay colours. The preview is mirrored for
convenience; classifier input is **not mirrored or swapped**. Either hand may be
absent for a one-handed sign. Tracking without a visible hand or shoulders does
not produce a prediction. Face-mesh and body/hand overlays can be toggled without
changing the model inputs.

## Model contract

- Browser extractor: `@mediapipe/holistic@0.5.1675471629`, model complexity 1,
  smoothing enabled, detection/tracking threshold 0.5, selfie mode off.
- Each frame: 33 normalized pose landmarks, 21 left-hand landmarks, then 21
  right-hand landmarks, each `[x, y, z, confidence]`. Pose uses visibility;
  detected hands use confidence 1. Missing landmarks are all zeros.
- Requests contain only those 75 landmarks, never video frames or face meshes.
- `demo/inference.py` imports `preprocess`, `make_features`, and `PoseGRU` directly
  from `scripts/feasibility_baseline/train_module_v3_gru.py`. This preserves short-gap interpolation,
  shoulder normalization, trimming, 64-frame resampling, velocity, and hand-local
  features (651 features per time step).
- The selected `coords_velocity_handlocal_bbox20` configuration uses seeds 7, 42
  and 1337. Inference averages **softmax probabilities**, matching the baseline.
- Webcam extraction uses the **full frame**, matching the SgSL target path. The
  `bbox20` suffix refers to the selected WLASL training extraction variant; there
  is no WLASL bounding box available on the live webcam.
- The backend validates dimensions, finite normalized coordinates and confidence
  values; requests are limited to 16–180 frames and 2 MB. It suppresses predictions
  when fewer than 20% of frames have a hand or fewer than 50% have both shoulders
  visible. These are demo tracking checks, not calibrated recognition thresholds.

Architecture and API:

```text
Webcam → browser MediaPipe → 3-second landmark window
       → POST /api/predict → original preprocessing → 3-model CPU ensemble
       → top-three labels and scores → browser
```

`GET /api/model` supplies the ordered vocabulary and saved experiment metrics.
`POST /api/predict` accepts `{"frames": [[[x, y, z, confidence], ...], ...]}`.
The backend serves only the demo's static directory; it does not expose the raw
dataset, checkpoints or repository files. Frames are processed in memory and are
not logged or persisted. Requests for the tracker assets go to jsDelivr; landmark
requests go to the local Python server.

## Interpretation and limitations

The model was trained on isolated **ASL** clips and evaluated without SgSL training.
Its saved SgSL result is 17/35 (48.6%); this is not measured webcam accuracy.
The classifier always ranks the same 35 meanings, has no learned unknown/idle
class, and does not translate continuous signing or sentences. Visible hands at
rest can still produce a word. A high score does not establish that a sign is
correct. The UI's low-score hint at 40% is only a heuristic.

The face mesh is an overlay only. Facial expression features are not part of the
saved model. Browser extraction, lighting, frame rate, signer and window timing
can all differ from the frozen evaluation data. The original raw-data extractor
is not in this repository, so browser landmarks are not claimed to be bitwise
equivalent to its output. Frozen-tensor inference is checked separately.

This branch provides a **local demo**, not a hosted deployment. Camera access
requires localhost or HTTPS. Opening it on a phone via a plain HTTP LAN address
will generally not allow the camera. Remote deployment also needs a Python model
service; uploading these static files alone is insufficient.

## Checks

```sh
.venv-demo/bin/python -m pip install -r demo/requirements-test.txt
.venv-demo/bin/python -m unittest demo.test_demo -v
```

The regression suite checks all 35 saved SgSL top-three label orders and top-score
parity (tolerance `2e-6`), real HTTP inference, empty tracking, invalid input,
payload size limits, metadata and static routes. No checkpoints are overwritten.

For browser acceptance checks, leave the demo server running in another terminal:

```sh
.venv-demo/bin/python -m pip install -r demo/requirements-browser.txt
.venv-demo/bin/python -m playwright install chromium
.venv-demo/bin/python -m unittest demo.test_browser -v
```

These checks use the real MediaPipe tracker and an included bird video as a fake
camera. They cover live predictions, capture, stop/restart, tab hiding, payload
shape, denied permission, server failure and responsive layout. No real webcam is
opened. Accelerated WebGL and internet access are required. On macOS the test
selects Chromium's Metal renderer to avoid slow software rendering. An alternative
server URL can be set with `SGSL_DEMO_URL`.

Manual/browser acceptance: start and stop; denied camera permission; one timed
capture; live predictions; lost tracking; overlay toggles; tab hidden; mobile
layout; and no video or face meshes in `/api/predict` requests. Tests can use an
existing local reference clip as a simulated camera without opening a real webcam.

References: [MediaPipe Holistic](https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/holistic.md),
[FastAPI static files](https://fastapi.tiangolo.com/tutorial/static-files/),
[FastAPI lifespan testing](https://fastapi.tiangolo.com/advanced/testing-events/).
