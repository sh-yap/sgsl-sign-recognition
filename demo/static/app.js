import { packLandmarks } from './landmarks.js';

const $ = (id) => document.getElementById(id);
const video = $('video');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');
const MEDIAPIPE = 'https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629';
const WINDOW_MS = 3000;
const SAMPLE_MS = 50;
let metadata, detector, stream, loopTimer, watchdog, frameInFlight;
let running = false, starting = false, session = 0, predictionEpoch = 0;
let buffer = [], capture = null, request = null;
let lastVideoTime = -1, lastResult = 0, lastValidTracking = 0, lastPrediction = 0;
let lastFrameTime = 0, smoothFps = 0;

function notice(message = '') {
  $('notice').textContent = message;
  $('notice').hidden = !message;
}

function clearScores(title, message) {
  $('top-label').textContent = title;
  $('prediction-note').textContent = message;
  $('scores').replaceChildren();
  document.querySelectorAll('.sign-chip.active').forEach((chip) => chip.classList.remove('active'));
}

function cancelPrediction() {
  predictionEpoch++;
  request?.abort();
  request = null;
}

function progress(elapsed = 0, label = 'Waiting for camera') {
  const seconds = Math.max(0, Math.min(3, elapsed / 1000));
  $('buffer').value = seconds;
  $('buffer-value').textContent = `${seconds.toFixed(1)} / 3 s`;
  $('buffer-label').textContent = label;
}

function track(id, detected) {
  $(id).classList.toggle('detected', detected);
  $(id).querySelector('b').textContent = detected ? 'Tracked' : '—';
}

function drawConnections(points, connections, color, width = 2) {
  if (!points || !connections) return;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  for (const [a, b] of connections) {
    const p = points[a], q = points[b];
    if (!p || !q || (p.visibility ?? 1) < .5 || (q.visibility ?? 1) < .5) continue;
    ctx.moveTo(p.x * canvas.width, p.y * canvas.height);
    ctx.lineTo(q.x * canvas.width, q.y * canvas.height);
  }
  ctx.stroke();
}

function drawPoints(points, color) {
  if (!points) return;
  ctx.fillStyle = color;
  for (const p of points) {
    if ((p.visibility ?? 1) < .5) continue;
    ctx.beginPath();
    ctx.arc(p.x * canvas.width, p.y * canvas.height, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function onResults(results) {
  if (!running) return;
  const now = performance.now();
  lastResult = now;
  if (lastFrameTime) smoothFps = smoothFps ? .85 * smoothFps + .15 * 1000 / (now - lastFrameTime) : 1000 / (now - lastFrameTime);
  lastFrameTime = now;
  $('fps').textContent = `${Math.round(smoothFps)} fps`;
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    // Keep the canvas and video at the same aspect ratio at every viewport size.
    $('viewport').style.aspectRatio = `${canvas.width} / ${canvas.height}`;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(results.image, 0, 0, canvas.width, canvas.height);
  if ($('show-face').checked) drawConnections(results.faceLandmarks, window.FACEMESH_TESSELATION, '#85baff55', .6);
  if ($('show-hands').checked) {
    drawConnections(results.poseLandmarks, window.POSE_CONNECTIONS, '#d6e5fb99');
    drawConnections(results.leftHandLandmarks, window.HAND_CONNECTIONS, '#69f0c0');
    drawConnections(results.rightHandLandmarks, window.HAND_CONNECTIONS, '#85baff');
    drawPoints(results.leftHandLandmarks, '#69f0c0');
    drawPoints(results.rightHandLandmarks, '#85baff');
  }
  const left = !!results.leftHandLandmarks?.length;
  const right = !!results.rightHandLandmarks?.length;
  const shoulders = (results.poseLandmarks?.[11]?.visibility ?? 0) >= .5 && (results.poseLandmarks?.[12]?.visibility ?? 0) >= .5;
  track('track-face', !!results.faceLandmarks?.length);
  track('track-left', left);
  track('track-right', right);
  track('track-body', shoulders);
  if (shoulders && (left || right)) lastValidTracking = now;
  const frame = { time: now, landmarks: packLandmarks(results) };

  if (capture) {
    const elapsed = now - capture.start;
    if (elapsed < 0) {
      $('capture-banner').textContent = `Get ready · ${Math.ceil(-elapsed / 1000)}`;
    } else if (elapsed < WINDOW_MS) {
      $('capture-banner').textContent = `Sign now · ${Math.ceil((WINDOW_MS - elapsed) / 1000)}`;
      capture.frames.push(frame);
      progress(elapsed, 'Capturing your sign');
    } else {
      const frames = capture.frames;
      capture = null;
      $('capture-banner').hidden = true;
      $('capture').disabled = false;
      progress(WINDOW_MS, 'Capture complete');
      void predict(frames, false);
    }
    return;
  }
  if (!$('live').checked) return;
  buffer.push(frame);
  buffer = buffer.filter((entry) => now - entry.time <= WINDOW_MS).slice(-metadata.max_frames);
  const elapsed = buffer.length > 1 ? now - buffer[0].time : 0;
  progress(elapsed, 'Live sign window');
  if (now - lastValidTracking > 600) {
    if (request) cancelPrediction();
    clearScores('Waiting for a sign', 'Keep your shoulders and at least one hand in view.');
    $('inference-info').textContent = 'No prediction while tracking is missing.';
    return;
  }
  if (elapsed >= WINDOW_MS - 250 && now - lastPrediction >= 900 && !request) {
    lastPrediction = now;
    void predict(buffer.slice(), true);
  }
}

async function predict(frames, live) {
  if (frames.length < metadata.min_frames) {
    clearScores('Too few frames', 'Tracking was too slow. Try again in better lighting or close other busy tabs.');
    return;
  }
  const epoch = predictionEpoch;
  const controller = new AbortController();
  request = controller;
  const timeout = setTimeout(() => controller.abort(), 10000);
  try {
    const response = await fetch('/api/predict', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
      body: JSON.stringify({ frames: frames.slice(-metadata.max_frames).map((entry) => entry.landmarks) }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'The model could not process this sign.');
    if (!running || epoch !== predictionEpoch) return;
    notice();
    if (result.status !== 'ok') {
      clearScores('Tracking incomplete', result.message);
      $('inference-info').textContent = 'Try another complete sign with your upper body in view.';
      return;
    }
    const top = result.top3[0];
    $('top-label').textContent = displayName(top.label);
    $('prediction-note').textContent = top.score < .4 ? 'Low model score. Treat this match as uncertain.' : 'Best match among the 35 baseline signs.';
    $('scores').replaceChildren(...result.top3.map(({ label, score }) => {
      const row = document.createElement('div'); row.className = 'score-row';
      const text = document.createElement('div'); text.className = 'score-text';
      const name = document.createElement('span'); name.textContent = displayName(label);
      const value = document.createElement('span'); value.textContent = `${(score * 100).toFixed(1)}%`;
      text.append(name, value);
      const track = document.createElement('div'); track.className = 'score-track';
      const fill = document.createElement('div'); fill.className = 'score-fill'; fill.style.width = `${score * 100}%`;
      track.append(fill); row.append(text, track); return row;
    }));
    document.querySelectorAll('.sign-chip').forEach((chip) => chip.classList.toggle('active', chip.dataset.label === top.label));
    $('inference-info').textContent = `${live ? 'Live window' : 'Captured sign'} · ${result.quality.frames} frames · ${result.inference_ms} ms model time · ${new Date().toLocaleTimeString()}`;
  } catch (error) {
    if (epoch !== predictionEpoch || !running) return;
    clearScores('Prediction unavailable', 'The camera is still tracking. Check that the local server is running.');
    notice(error.name === 'AbortError' ? 'The model took too long to respond. Try capturing again.' : error.message);
  } finally {
    clearTimeout(timeout);
    if (request === controller) request = null;
  }
}

function displayName(name) {
  return name.charAt(0).toUpperCase() + name.slice(1);
}

async function loadDetector() {
  if (detector) {
    // A stopped session may still have one WASM call finishing. Do not reset
    // the graph or submit another frame until it has returned.
    await frameInFlight?.catch(() => {});
    detector.reset();
    return;
  }
  if (!window.Holistic) await new Promise((resolve, reject) => {
    const script = document.createElement('script');
    const timer = setTimeout(() => { script.remove(); reject(new Error('Tracking download timed out. Check your internet connection and try again.')); }, 30000);
    script.src = `${MEDIAPIPE}/holistic.js`; script.crossOrigin = 'anonymous';
    script.onload = () => { clearTimeout(timer); resolve(); };
    script.onerror = () => { clearTimeout(timer); script.remove(); reject(new Error('Could not download face and hand tracking. Check your internet connection and try again.')); };
    document.head.append(script);
  });
  const candidate = new window.Holistic({ locateFile: (file) => `${MEDIAPIPE}/${file}` });
  candidate.setOptions({
    selfieMode: false, modelComplexity: 1, smoothLandmarks: true,
    enableSegmentation: false, refineFaceLandmarks: false,
    minDetectionConfidence: .5, minTrackingConfidence: .5,
  });
  candidate.onResults(onResults);
  try {
    await candidate.initialize();
    detector = candidate;
  } catch (error) {
    await candidate.close().catch(() => {});
    throw error;
  }
}

async function loop(token) {
  if (!running || session !== token) return;
  const startedAt = performance.now();
  try {
    if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
      lastVideoTime = video.currentTime;
      frameInFlight = detector.send({ image: video });
      await frameInFlight;
    }
  } catch (error) {
    if (session !== token) return;
    stopCamera();
    notice('Tracking stopped. Try restarting the camera in Chrome or Edge with graphics acceleration enabled.');
    return;
  } finally {
    frameInFlight = null;
  }
  if (running && session === token) loopTimer = setTimeout(() => void loop(token), Math.max(0, SAMPLE_MS - (performance.now() - startedAt)));
}

async function startCamera() {
  if (running || starting) return;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    notice('Camera access needs localhost or HTTPS. Open http://localhost:8000 on this computer.');
    return;
  }
  starting = true;
  const token = ++session;
  $('start').disabled = true;
  $('start').textContent = 'Starting…';
  $('camera-status').textContent = 'Preparing tracking…';
  notice('Loading face and hand tracking. The first start downloads model files and may take a moment.');
  try {
    await loadDetector();
    if (session !== token) return;
    $('camera-status').textContent = 'Waiting for camera permission…';
    const acquired = await navigator.mediaDevices.getUserMedia({ audio: false, video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user', frameRate: { ideal: 24 } } });
    if (session !== token) { acquired.getTracks().forEach((track) => track.stop()); return; }
    stream = acquired;
    video.srcObject = stream;
    await video.play();
    if (session !== token) return;
    running = true;
    lastResult = performance.now(); lastValidTracking = 0; lastFrameTime = 0; smoothFps = 0; lastVideoTime = -1;
    buffer = []; lastPrediction = 0;
    $('camera-empty').hidden = true;
    $('camera-status').textContent = 'Tracking live';
    $('stop').disabled = false; $('capture').disabled = false;
    clearScores('Watching your hands', 'Perform one sign at a time, keeping your shoulders in view.');
    progress(0, $('live').checked ? 'Collecting your sign' : 'Ready to capture');
    notice();
    stream.getVideoTracks()[0].addEventListener('ended', () => {
      if (session === token) { stopCamera(); notice('The camera was disconnected. Connect it and start again.'); }
    });
    watchdog = setInterval(() => {
      if (performance.now() - lastResult > 15000) { stopCamera(); notice('No camera frames received for 15 seconds. Restart the camera to try again.'); }
    }, 1000);
    void loop(token);
  } catch (error) {
    if (session !== token) return;
    stopCamera();
    const messages = {
      NotAllowedError: 'Camera permission was denied. Allow camera access in your browser settings, then try again.',
      NotFoundError: 'No camera was found. Connect a camera and try again.',
      NotReadableError: 'The camera is busy or unavailable. Close other camera apps and try again.',
    };
    notice(messages[error.name] || `Could not start tracking: ${error.message}`);
  } finally {
    starting = false;
    $('start').textContent = 'Start camera';
    $('start').disabled = running || !metadata;
  }
}

function stopCamera() {
  session++; running = false;
  clearTimeout(loopTimer); clearInterval(watchdog);
  cancelPrediction();
  stream?.getTracks().forEach((track) => track.stop()); stream = null;
  video.pause(); video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  capture = null; buffer = [];
  $('capture-banner').hidden = true;
  $('camera-empty').hidden = false;
  $('camera-status').textContent = 'Camera off';
  $('fps').textContent = '— fps';
  $('start').disabled = starting || !metadata;
  $('stop').disabled = true; $('capture').disabled = true;
  for (const id of ['track-face', 'track-left', 'track-right', 'track-body']) track(id, false);
  progress();
  clearScores('Ready when you are', 'Start the camera and perform one sign at a time.');
  $('inference-info').textContent = 'Predictions use the most recent 3 seconds.';
}

$('start').addEventListener('click', startCamera);
$('stop').addEventListener('click', () => { stopCamera(); notice(); });
$('capture').addEventListener('click', () => {
  cancelPrediction();
  $('live').checked = false;
  buffer = [];
  capture = { start: performance.now() + 2000, frames: [] };
  $('capture').disabled = true;
  $('capture-banner').hidden = false;
  $('capture-banner').textContent = 'Get ready · 2';
  clearScores('Get ready', 'After the countdown, perform one complete sign in 3 seconds.');
  progress(0, 'Preparing capture');
});
$('live').addEventListener('change', () => {
  cancelPrediction(); buffer = []; capture = null;
  $('capture-banner').hidden = true;
  $('capture').disabled = !running;
  progress(0, running ? ($('live').checked ? 'Collecting your sign' : 'Ready to capture') : 'Waiting for camera');
  clearScores('Ready when you are', $('live').checked ? 'Perform one sign at a time.' : 'Choose Capture one sign to begin a timed capture.');
});
window.addEventListener('pagehide', stopCamera);
document.addEventListener('visibilitychange', () => {
  if (document.hidden && (running || starting)) { stopCamera(); notice('Camera paused because this tab was hidden. Start it again when you are ready.'); }
});

try {
  const response = await fetch('/api/model', { signal: AbortSignal.timeout(10000) });
  if (!response.ok) throw new Error('Baseline could not be loaded.');
  metadata = await response.json();
  $('model-status').textContent = `${metadata.classes.length}-sign baseline ready`;
  $('model-status').classList.add('ready');
  $('sgsl-accuracy').textContent = `${(metadata.sgsl_top1 * 100).toFixed(1)}%`;
  $('signs').replaceChildren(...metadata.classes.map((label) => {
    const chip = document.createElement('span'); chip.className = 'sign-chip';
    chip.dataset.label = label; chip.textContent = displayName(label); return chip;
  }));
  $('start').disabled = false;
} catch (error) {
  $('model-status').textContent = 'Baseline unavailable';
  notice('Could not connect to the baseline. Start the local Python server, then reload this page.');
}
