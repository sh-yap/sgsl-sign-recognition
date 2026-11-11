import {MotionGate, packHolistic} from './motion.js';
const $ = id => document.getElementById(id);
const video = $('video'), canvas = $('overlay'), ctx = canvas.getContext('2d');
const MEDIAPIPE = 'https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629';
const SAMPLE_MS = 80, MAX_AUTO_MS = 4800;
const gate = new MotionGate();
let models, metadata, detector, stream, loopTimer, frameInFlight, overlayLoading;
let running = false, starting = false, trackerReady = false, session = 0, predictionEpoch = 0;
let trackingError = false;
let capture = null, request = null, busy = false, autoTimer = null;
let lastVideoTime = -1, lastResult = 0, lastFrameTime = 0, smoothFps = 0, submittedAt = 0;
let practiceTarget = '';
const recentResults = [];
const selection = () => $('language').value;
const languages = () => selection() === 'compare' ? ['sgsl', 'asl'] : [selection()];
const isLive = () => $('capture-mode').value === 'live';
const needsTracker = () => isLive() || languages().includes('asl');
const languageName = code => code === 'sgsl' ? 'SgSL' : 'ASL';
function notice(message = '') {
  $('notice').textContent = message; $('notice').hidden = !message;
}
function displayName(name) { return name.charAt(0).toUpperCase() + name.slice(1); }
function cardState(prefix, state, label) {
  $(prefix ? 'comparison-result' : 'primary-result').dataset.state = state;
  $(prefix + 'result-tag').textContent = label;
}
function clearScores(title = 'Ready when you are', message = 'Start the camera and perform one sign at a time.') {
  for (const prefix of ['', 'asl-']) {
    $(prefix + 'top-label').textContent = title;
    $(prefix + 'prediction-note').textContent = message;
    $(prefix + 'scores').replaceChildren();
    cardState(prefix, 'empty', title === 'Reading your sign…' ? 'Processing' : 'Waiting');
  }
  document.querySelectorAll('.sign-chip.active').forEach(chip => chip.classList.remove('active'));
}
function progress(elapsed = 0, label = 'Waiting for camera') {
  const max = isLive() ? MAX_AUTO_MS / 1000 : 3;
  const seconds = Math.max(0, Math.min(max, elapsed / 1000));
  $('buffer').max = max; $('buffer').value = seconds;
  $('buffer-value').textContent = `${seconds.toFixed(1)} / ${max} s`;
  if ($('buffer-label').textContent !== label) $('buffer-label').textContent = label;
}
function controls() {
  $('start').disabled = running || starting;
  $('stop').disabled = !running && !starting;
  $('capture').disabled = !metadata || !running || busy || isLive() || (needsTracker() && !trackerReady);
  $('cancel').disabled = !busy && !(running && isLive());
  $('cancel').textContent = isLive() ? 'Pause live' : 'Cancel capture';
  $('capture').hidden = isLive();
  $('start').hidden = running;
  $('cancel').hidden = !metadata || (!running && !starting);
  const phase = starting ? 'permission' : !running ? 'off' : !metadata ? 'preview'
    : request ? 'processing' : capture?.signing || (capture?.startedAt && !capture.auto) ? 'signing'
    : busy ? 'countdown' : needsTracker() && !trackerReady ? (trackingError ? 'tracking-error' : 'tracking')
    : isLive() && gate.phase !== 'ready' ? 'settling' : 'ready';
  const phaseLabels = {preview:'Preview only', permission:'Camera permission', off:'Camera off',
    processing:'Processing', signing:'Capturing', countdown:'Get ready', tracking:'Loading tracking', 'tracking-error':'Tracking unavailable', settling:'Hold still', ready:'Ready to sign'};
  if ($('session-state').dataset.phase !== phase) {
    $('session-state').dataset.phase = phase;
    $('session-state').textContent = phaseLabels[phase];
    ['prepare', 'sign', 'result'].forEach(step => $('step-' + step).classList.toggle('active', !!metadata && running &&
      (step === 'sign' ? phase === 'signing' : step === 'result' ? phase === 'processing' : !['signing','processing'].includes(phase))));
  }
  $('mode-help').textContent = !metadata ? 'Camera preview is available. Recognition needs model files.' : isLive() ? 'Sign, pause, then wait for your result.' : 'A 2-second countdown. A 3-second capture.';
  $('capture-help').textContent = !metadata ? 'Start camera to see the live preview and landmarks. Recognition is unavailable for the selected model; no gestures will be recorded or sent.' : isLive()
    ? 'Hold still until Ready appears. Perform one short sign, then pause for the result. Wait for Ready before signing again.'
    : 'Choose Capture one sign. Wait for the 2-second countdown, then make one complete sign during the 3-second window.';
}
function cancelCapture() {
  predictionEpoch++;
  request?.abort(); request = null;
  if (capture) {
    capture.cancelled = true;
    clearInterval(capture.interval); clearTimeout(capture.startTimer); clearTimeout(capture.stopTimer);
    if (capture.recorder?.state !== 'inactive') capture.recorder?.stop();
    capture.chunks.length = 0; capture.frames.length = 0; capture = null;
  }
  busy = false; gate.reset();
  $('capture-banner').hidden = true; controls();
}
function trackingFailed(message) {
  trackerReady = false; trackingError = true;
  for (const id of ['track-face', 'track-left', 'track-right', 'track-body']) track(id, false);
  if (needsTracker()) { cancelCapture(); clearScores('Tracking unavailable', 'Your camera preview is still on. Restart the camera to retry landmark tracking.'); }
  $('fps').textContent = 'Tracking unavailable'; notice(message); controls();
}
function onResults(results) {
  if (!running) return;
  const now = performance.now(); lastResult = now; trackerReady = true; trackingError = false;
  if (lastFrameTime) smoothFps = smoothFps ? .85 * smoothFps + .15 * 1000 / (now - lastFrameTime) : 1000 / (now - lastFrameTime);
  lastFrameTime = now; $('fps').textContent = `${Math.round(smoothFps)} fps tracking`;
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    $('viewport').style.aspectRatio = `${canvas.width} / ${canvas.height}`;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if ($('show-face').checked) drawConnections(results.faceLandmarks, window.FACEMESH_TESSELATION, '#85baff55', .6);
  if ($('show-hands').checked) {
    drawConnections(results.poseLandmarks, window.POSE_CONNECTIONS, '#d6e5fb99');
    drawConnections(results.leftHandLandmarks, window.HAND_CONNECTIONS, '#69f0c0');
    drawConnections(results.rightHandLandmarks, window.HAND_CONNECTIONS, '#85baff');
    drawPoints(results.leftHandLandmarks, '#69f0c0'); drawPoints(results.rightHandLandmarks, '#85baff');
  }
  track('track-face', !!results.faceLandmarks?.length);
  track('track-left', !!results.leftHandLandmarks?.length);
  track('track-right', !!results.rightHandLandmarks?.length);
  track('track-body', (results.poseLandmarks?.[11]?.visibility ?? 0) >= .5 && (results.poseLandmarks?.[12]?.visibility ?? 0) >= .5);
  if (capture?.startedAt && !capture.cancelled && submittedAt >= capture.startedAt && capture.frames.length < 180) {
    capture.frames.push(packHolistic(results));
  }
  if (isLive() && !busy && capture?.auto) {
    const event = gate.sample(results, now);
    if (event === 'ready') progress(0, 'Ready · perform one sign');
    if (event === 'start' && capture?.auto) {
      capture.target = practiceTarget;
      capture.signing = true; busy = true; controls();
      clearScores('Watching your sign…', 'Pause after your gesture to see the prediction.');
      $('capture-banner').hidden = false; $('capture-banner').textContent = 'Signing · pause when finished';
    }
  } else if (isLive() && capture?.signing && gate.sample(results, now) === 'finish') finishAuto();
  controls();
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
      submittedAt = performance.now();
      frameInFlight = detector.send({ image: video });
      await frameInFlight;
    }
  } catch (error) {
    if (session !== token) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    trackingFailed('Tracking stopped. Restart the camera to retry landmarks.');
    return;
  } finally {
    frameInFlight = null;
  }
  if (running && session === token) loopTimer = setTimeout(() => void loop(token), Math.max(0, SAMPLE_MS - (performance.now() - startedAt)));
}


async function startCamera() {
  if (running || starting) return;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    notice('Use Chrome or Edge on localhost or HTTPS with camera recording support.'); return;
  }
  starting = true; trackerReady = false; trackingError = false;
  const token = ++session;
  $('camera-status').textContent = 'Waiting for camera permission…'; controls(); notice();
  try {
    const acquired = await navigator.mediaDevices.getUserMedia({audio: false, video: {
      width: {ideal: 640, max: 1280}, height: {ideal: 480, max: 1280},
      facingMode: 'user', frameRate: {ideal: 24, max: 30},
    }});
    if (session !== token) { acquired.getTracks().forEach(t => t.stop()); return; }
    stream = acquired; video.srcObject = stream; video.hidden = false; await video.play();
    if (session !== token) return;
    running = true; lastFrameTime = 0; lastResult = 0; smoothFps = 0; lastVideoTime = -1;
    $('viewport').style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    $('camera-empty').hidden = true; $('camera-status').textContent = 'Camera on';
    resetMode(); $('fps').textContent = 'Loading tracking…';
    stream.getVideoTracks()[0].addEventListener('ended', () => {
      if (session === token) { stopCamera(); notice('The camera was disconnected. Start it again to continue.'); }
    });
    overlayLoading ??= loadDetector().finally(() => { overlayLoading = null; });
    overlayLoading.then(() => { if (running && session === token) void loop(token); })
      .catch(() => { if (running && session === token) trackingFailed('Could not load tracking. Check your connection and restart the camera. Live camera preview still works.'); });
    autoTimer = setInterval(autoTick, 100);
  } catch (error) {
    if (session !== token) return;
    stopCamera(); notice(error.name === 'NotAllowedError' ? 'Camera permission was denied. Allow access in browser settings and try again.' : `Could not open the camera: ${error.message}`);
  } finally { starting = false; controls(); }
}
function stopCamera() {
  session++; running = false; trackerReady = false;
  clearTimeout(loopTimer); clearInterval(autoTimer); autoTimer = null; cancelCapture();
  stream?.getTracks().forEach(t => t.stop()); stream = null;
  video.pause(); video.srcObject = null; video.hidden = true;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  $('camera-empty').hidden = false; $('camera-status').textContent = 'Camera off'; $('fps').textContent = '— fps';
  for (const id of ['track-face', 'track-left', 'track-right', 'track-body']) track(id, false);
  clearScores(); progress(); $('inference-info').textContent = 'One gesture at a time. Pause between signs.'; controls();
}
function resetMode() {
  cancelCapture(); notice();
  if (!metadata) {
    clearScores('Camera preview', 'You can turn on the camera and see live landmarks. This model needs its trained files before it can recognise signs.');
    progress(0, running ? 'Preview only · recognition unavailable' : 'Start camera to preview');
    $('inference-info').textContent = 'Preview only: no gestures are recorded or sent.';
    return;
  }
  progress(0, running ? (isLive() ? 'Hold still briefly to get ready' : 'Ready to capture') : 'Waiting for camera');
  clearScores(isLive() ? 'Ready for live recognition' : 'Ready to capture', isLive()
    ? 'Hold still briefly, perform one sign, then pause. Predictions appear after each gesture.'
    : 'Choose Capture one sign. You will have two seconds to get ready.');
  $('inference-info').textContent = 'One gesture at a time. Pause between signs.';
}
function newCapture(auto = false) {
  const chosen = languages();
  const mime = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find(type => MediaRecorder.isTypeSupported(type));
  if (!mime) throw new Error('This browser cannot record a supported clip. Try Chrome or Edge.');
  const recorder = new MediaRecorder(stream, {mimeType: mime, videoBitsPerSecond: 1200000});
  const state = {recorder, chunks: [], frames: [], cancelled: false, bytes: 0, auto, signing: false,
    epoch: predictionEpoch, languages: chosen, startedAt: 0, target: practiceTarget};
  capture = state;
  recorder.ondataavailable = ({data}) => {
    if (state.cancelled || !data.size) return;
    state.bytes += data.size;
    if (state.bytes > 12000000) { cancelCapture(); notice('Capture too large. Reduce the camera resolution.'); return; }
    state.chunks.push(data);
  };
  recorder.onerror = () => {
    if (state.epoch !== predictionEpoch) return;
    cancelCapture(); notice('Capture interrupted. Restart the camera and try again.');
  };
  recorder.onstop = () => {
    clearInterval(state.interval); clearTimeout(state.startTimer); clearTimeout(state.stopTimer);
    if (state.cancelled || state.epoch !== predictionEpoch || !running) { state.chunks.length = 0; state.frames.length = 0; return; }
    if (capture === state) capture = null;
    $('capture-banner').hidden = true;
    if (state.auto && !state.signing) { state.chunks.length = 0; state.frames.length = 0; return; }
    const blob = new Blob(state.chunks, {type: recorder.mimeType || mime}); state.chunks.length = 0;
    progress(performance.now() - state.startedAt, 'Gesture complete');
    void predict(blob, state);
  };
  return state;
}
function beginCapture() {
  if (!metadata || !running || busy || isLive() || (needsTracker() && !trackerReady)) return;
  cancelCapture(); notice();
  let state;
  try { state = newCapture(); } catch (error) { notice(error.message); return; }
  busy = true; controls();
  clearScores('Get ready', 'After the countdown, perform one complete sign in three seconds.');
  progress(0, 'Preparing capture'); $('capture-banner').hidden = false; $('capture-banner').textContent = 'Get ready · 2';
  const readyAt = performance.now() + 2000;
  state.interval = setInterval(() => {
    if (capture !== state || state.cancelled) return;
    const elapsed = performance.now() - readyAt;
    $('capture-banner').textContent = elapsed < 0 ? `Get ready · ${Math.ceil(-elapsed / 1000)}` : `Sign now · ${Math.max(1, Math.ceil((3000 - elapsed) / 1000))}`;
    if (elapsed >= 0) progress(elapsed, 'Capturing your sign');
    controls();
  }, 100);
  state.startTimer = setTimeout(() => {
    if (state.cancelled || state.epoch !== predictionEpoch || !running) return;
    try { state.recorder.start(250); state.startedAt = performance.now();
      state.stopTimer = setTimeout(() => { if (state.recorder.state !== 'inactive') state.recorder.stop(); }, 3000);
    } catch (error) { cancelCapture(); notice(`Capture could not start: ${error.message}`); }
  }, 2000);
}
function finishAuto() {
  if (!capture?.auto || !capture.signing || capture.recorder.state !== 'recording') return;
  gate.phase = 'waiting'; capture.recorder.stop();
}
function autoTick() {
  if (!running) return;
  const now = performance.now();
  if (trackerReady && now - lastResult > 2000) { trackingFailed('Tracking stalled. Restart the camera to retry.'); return; }
  if (!isLive() || !metadata || !trackerReady) return;
  if (busy && !capture) return; // Wait for inference; never queue repeated clips.
  if (!capture) {
    try { const state = newCapture(true); state.recorder.start(250); state.startedAt = now; }
    catch (error) { $('capture-mode').value = 'manual'; cancelCapture(); notice(error.message); }
    return;
  }
  if (!capture.auto || capture.recorder.state !== 'recording') return;
  const elapsed = now - capture.startedAt;
  if (capture.signing) {
    progress(elapsed, 'Signing · pause to recognise');
    if (elapsed >= MAX_AUTO_MS) {
      cancelCapture(); clearScores('Gesture too long', 'Use one short sign, then pause. Waiting for you to hold still again.');
      progress(0, 'Hold still to try again');
    }
  } else if (elapsed >= 1000 && gate.highSince === null) {
    // Each pre-roll is an independent, decodable recording, never a slice of
    // arbitrary WebM chunks. Idle clips are discarded without a request.
    capture.recorder.stop();
  }
}
function scoreRows(values) {
  return values.map(({label, score}) => {
    const row = document.createElement('div'); row.className = 'score-row';
    const text = document.createElement('div'); text.className = 'score-text';
    const name = document.createElement('span'); name.textContent = displayName(label);
    const value = document.createElement('span'); value.textContent = `${(score * 100).toFixed(1)}%`;
    text.append(name, value);
    const bar = document.createElement('div'); bar.className = 'score-track';
    const fill = document.createElement('div'); fill.className = 'score-fill'; fill.style.width = `${score * 100}%`;
    bar.append(fill); row.append(text, bar); return row;
  });
}
function renderResult(result, language, prefix) {
  if (result.language !== language) throw new Error('Unexpected prediction language. Restart the server.');
  if (result.status !== 'ok') {
    cardState(prefix, 'error', 'Try again');
    $(prefix + 'top-label').textContent = 'Tracking incomplete'; $(prefix + 'prediction-note').textContent = result.message; return;
  }
  const top = result.top3[0];
  cardState(prefix, top.score < .4 ? 'uncertain' : 'result', top.score < .4 ? 'Uncertain' : 'Top match');
  $(prefix + 'top-label').textContent = displayName(top.label);
  $(prefix + 'prediction-note').textContent = top.score < .4 ? 'Uncertain match. Try a clear, complete gesture.'
    : `Best ${languageName(language)} model match. Check against your intended sign.`;
  $(prefix + 'scores').replaceChildren(...scoreRows(result.top3));
  if (!prefix) document.querySelectorAll('.sign-chip').forEach(chip => chip.classList.toggle('active', chip.dataset.label === top.label));
}
async function predict(blob, state) {
  const controller = new AbortController(); request = controller; busy = true;
  const timeout = setTimeout(() => controller.abort(), 60000);
  clearScores('Reading your sign…', 'Processing the captured gesture.');
  $('inference-info').textContent = 'Processing locally · pause until ready for the next sign'; controls();
  const started = performance.now();
  try {
    const outcomes = await Promise.allSettled(state.languages.map(async language => {
      if (language === 'asl' && state.frames.length < 16) throw new Error('Too few tracked frames for ASL. Try a longer gesture or manual capture.');
      const response = await fetch(language === 'sgsl' ? '/api/capture' : '/api/predict/asl', {
        method: 'POST', signal: controller.signal,
        headers: {'Content-Type': language === 'sgsl' ? blob.type : 'application/json'},
        body: language === 'sgsl' ? blob : JSON.stringify({feature_version: 'holistic_browser_v1', landmark_stage: 'raw', frames: state.frames}),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || 'Could not process the sign.');
      return result;
    }));
    if (!running || state.epoch !== predictionEpoch) return;
    let summary = [];
    outcomes.forEach((outcome, index) => {
      const language = state.languages[index], prefix = index ? 'asl-' : '';
      if (outcome.status === 'rejected') {
        cardState(prefix, 'error', 'Unavailable');
        $(prefix + 'top-label').textContent = 'Prediction unavailable';
        $(prefix + 'prediction-note').textContent = outcome.reason.name === 'AbortError' ? 'Processing timed out. Wait a moment and try again.' : outcome.reason.message;
      } else {
        renderResult(outcome.value, language, prefix);
        summary.push(`${languageName(language)}: ${outcome.value.quality.frames} frames${outcome.value.active_interval ? ` → ${outcome.value.active_interval.frames} active` : ''}`);
      }
    });
    $('inference-info').textContent = `${summary.join(' · ') || 'No prediction'} · ${((performance.now() - started) / 1000).toFixed(1)} s processing`;
    rememberResult(outcomes, state);
  } catch (error) {
    if (state.epoch === predictionEpoch && running) { clearScores('Prediction unavailable', error.message); }
  } finally {
    clearTimeout(timeout); state.frames.length = 0;
    if (request === controller) { request = null; busy = false; gate.reset(); progress(0, isLive() ? 'Hold still briefly for the next sign' : 'Ready to capture'); controls(); }
  }
}
function updateModel() {
  cancelCapture();
  const chosen = languages();
  metadata = chosen.every(code => models?.[code]?.ready) ? models[chosen[0]] : null;
  $('comparison-result').hidden = selection() !== 'compare';
  $('workspace').classList.toggle('comparing', selection() === 'compare');
  $('comparison-note').hidden = selection() !== 'compare';
  $('result-language').textContent = languageName(chosen[0]) + ' MODEL';
  $('primary-result').dataset.language = chosen[0];
  $('model-status').textContent = metadata ? (selection() === 'compare' ? 'Both models ready' : `${languageName(chosen[0])} model ready`) : (chosen.includes('sgsl') && models?.sgsl?.pipeline === 'v3' && !models.sgsl.ready ? 'SgSL V3 unavailable' : 'Selected model unavailable');
  $('model-status').classList.toggle('ready', !!metadata);
  $('model-heading').textContent = selection() === 'compare' ? 'SgSL fine-tuned model + ASL baseline' : (chosen[0] === 'sgsl' ? 'SgSL fine-tuned model' : 'ASL baseline');
  const sg = models?.sgsl, asl = models?.asl;
  const pipelineLabel = sg?.pipeline === 'v3' ? 'V3 · configuration D' : 'V2 · explicit legacy mode';
  if (chosen.includes('sgsl')) $('model-heading').textContent = `SgSL ${sg?.pipeline === 'v3' ? 'V3' : 'V2'} model${selection() === 'compare' ? ' + ASL baseline' : ''}`;
  $('pipeline-note').textContent = sg?.pipeline === 'v3'
    ? (sg.ready ? 'SgSL uses V3 configuration D: 640-pixel VIDEO hand tracking, with V2 body landmarks and reference trimming. Reported cross-fold results are not this demo’s webcam accuracy.'
      : 'V3 is selected, but its trained model files are unavailable. Supply a V3 best.pt and matching complete.json, then restart the server. The demo does not fall back to V2.')
    : 'Explicit legacy V2 mode is enabled. This session is not running the V3 model.';
  $('model-detail').textContent = chosen.map(code => code === 'sgsl' && sg?.ready
    ? `SgSL: ${pipelineLabel} · ${sg.model_name.replaceAll('_', ' ')} · ${sg.view_regime.replaceAll('_', ' ')} · fold ${sg.fold} · ${sg.model_count > 1 ? `${sg.model_count}-model ensemble, seeds ${sg.seeds.join(', ')}` : `seed ${sg.seed}`}`
    : code === 'asl' && asl?.ready ? `ASL: WLASL baseline · ${asl.seeds.length}-seed ensemble` : `${languageName(code)} unavailable`).join(' | ');
  $('evaluation-note').textContent = chosen.map(code => code === 'sgsl' && sg?.ready
    ? (typeof sg.test_top1 === 'number' ? `SgSL: ${(sg.test_top1 * 100).toFixed(2)}% on ${sg.test_clips} held-out clips from one signer.` : 'SgSL: ensemble accuracy has not been verified for these loaded members; individual checkpoint scores are not an ensemble score.')
    : code === 'asl' && asl?.ready ? `ASL: ${(asl.wlasl_top1 * 100).toFixed(2)}% on 35 WLASL test clips.` : '').join(' ') + ' Different test sets; these numbers do not rank the models. Webcam accuracy is unmeasured.';
  const vocabulary = metadata?.classes || models?.sgsl?.classes || models?.asl?.classes || [];
  if (!vocabulary.includes(practiceTarget)) practiceTarget = '';
  $('signs').replaceChildren(...vocabulary.map(label => {
    const chip = document.createElement('button'); chip.type = 'button'; chip.className = 'sign-chip';
    chip.dataset.label = label; chip.textContent = displayName(label);
    chip.addEventListener('click', () => { practiceTarget = practiceTarget === label ? '' : label; updatePractice(); });
    return chip;
  }));
  updatePractice(); filterVocabulary();
  resetMode();
  if (!metadata) { notice(chosen.filter(code => !models?.[code]?.ready).map(code => models?.[code]?.error || `${languageName(code)} model unavailable.`).join(' ') + ' Live camera preview is available. Select ASL for recognition if its baseline is loaded.'); }
  controls();
}
function updatePractice() {
  $('practice-target').textContent = practiceTarget ? displayName(practiceTarget) : 'Free practice';
  $('clear-target').hidden = !practiceTarget;
  document.querySelectorAll('.sign-chip').forEach(chip => chip.setAttribute('aria-pressed', String(chip.dataset.label === practiceTarget)));
}
function filterVocabulary() {
  const query = $('sign-search').value.trim().toLowerCase();
  const chips = [...document.querySelectorAll('.sign-chip')];
  let count = 0;
  chips.forEach(chip => { chip.hidden = !chip.dataset.label.includes(query); if (!chip.hidden) count++; });
  $('vocabulary-count').textContent = query ? `${count} of ${chips.length}` : `${chips.length} meanings`;
  $('no-signs').hidden = count > 0;
}
function rememberResult(outcomes, state) {
  // A practice target is a UI reminder only: it never enters either API request.
  if (!outcomes.some(outcome => outcome.status === 'fulfilled' && outcome.value.status === 'ok')) return;
  recentResults.unshift({time: new Date(), target: state.target, results: outcomes.map((outcome, index) => ({
    language: state.languages[index], top: outcome.status === 'fulfilled' && outcome.value.status === 'ok' ? outcome.value.top3[0] : null,
  }))});
  recentResults.splice(6);
  renderHistory();
}
function renderHistory() {
  $('history-empty').hidden = recentResults.length > 0;
  $('clear-history').disabled = recentResults.length === 0;
  $('history-list').replaceChildren(...recentResults.map(entry => {
    const row = document.createElement('li');
    const meta = document.createElement('div'); meta.className = 'history-meta';
    const target = document.createElement('span'); target.textContent = entry.target ? `Target: ${displayName(entry.target)}` : 'Free practice';
    const time = document.createElement('time'); time.dateTime = entry.time.toISOString();
    time.textContent = entry.time.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
    meta.append(target, time);
    const results = document.createElement('div'); results.className = 'history-models';
    entry.results.forEach(({language, top}) => {
      const item = document.createElement('span');
      const model = document.createElement('small'); model.dataset.language = language; model.textContent = languageName(language);
      const label = document.createElement('span'); label.textContent = top ? displayName(top.label) : 'Unavailable';
      const score = document.createElement('em'); score.textContent = top ? `${(top.score * 100).toFixed(0)}%${top.score < .4 ? ' · uncertain' : ''}` : '';
      item.append(model, label, score); results.append(item);
    });
    row.append(meta, results); return row;
  }));
}
$('sign-search').addEventListener('input', filterVocabulary);
$('clear-target').addEventListener('click', () => { practiceTarget = ''; updatePractice(); });
$('clear-history').addEventListener('click', () => { recentResults.length = 0; renderHistory(); });
document.querySelectorAll('a[href="#model-info"]').forEach(link => link.addEventListener('click', () => { $('model-info').open = true; }));
$('start').addEventListener('click', startCamera);
$('stop').addEventListener('click', () => { stopCamera(); notice(); });
$('capture').addEventListener('click', beginCapture);
$('cancel').addEventListener('click', () => {
  $('capture-mode').value = 'manual'; cancelCapture();
  clearScores('Capture cancelled', 'Live recognition paused. Use manual capture or select Live again.');
  progress(0, 'Ready to capture'); $('inference-info').textContent = 'Cancelled results will not be displayed.';
});
$('language').addEventListener('change', updateModel);
$('capture-mode').addEventListener('change', resetMode);
window.addEventListener('pagehide', stopCamera);
document.addEventListener('visibilitychange', () => {
  if (document.hidden && (running || starting)) { stopCamera(); notice('Camera paused because this tab was hidden. Start it again when ready.'); }
});
controls();
try {
  const response = await fetch('/api/models', {signal: AbortSignal.timeout(10000)});
  if (!response.ok) throw new Error('Models unavailable');
  models = await response.json(); updateModel();
} catch (error) {
  metadata = null; $('model-status').textContent = 'Models unavailable';
  resetMode();
  notice('Could not load model information. Camera preview is still available. Check the local server and reload for recognition.'); controls();
}
