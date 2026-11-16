import {packHolistic} from './motion.js';
import {LiveChannel} from './live.js';
import {createLearning} from './learning.js?v=learning-preview-12';
const $ = id => document.getElementById(id);
const video = $('video'), canvas = $('overlay'), ctx = canvas.getContext('2d');
const MEDIAPIPE = 'https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629';
const SAMPLE_MS = 80;
let models, metadata, detector, stream, loopTimer, frameInFlight, overlayLoading;
let running = false, starting = false, trackerReady = false, trackingError = false;
let session = 0, predictionEpoch = 0, capture = null, request = null, busy = false;
let monitorTimer = null, lastVideoTime = -1, lastResult = 0, lastFrameTime = 0, smoothFps = 0, submittedAt = 0;
let experience = 'sgsl';
let liveChannel = null, livePaused = false, liveState = 'off';
let lastLiveRecorded = '';
let activeTab = 'recognition';
const learning = createLearning();
const recentResults = [];
const selection = () => $('language').value;
const languages = () => [selection()];
const isLive = () => $('capture-mode').value === 'live';
const needsTracker = () => selection() === 'asl';
const languageName = code => code === 'sgsl' ? 'SgSL' : 'ASL';
function notice(message = '') { $('notice').textContent = message; $('notice').hidden = !message; }
function displayName(name) { return name.charAt(0).toUpperCase() + name.slice(1); }
function isAccepted(result) {
  return result.status === 'ok' && result.decision?.state === 'accepted'
    && !!result.decision.label && result.decision.label === result.top3?.[0]?.label;
}
function cardState(prefix, state, label) { $('primary-result').dataset.state = state; $('result-tag').textContent = label; }
function clearScores(title = 'Ready when you are', message = 'Start the camera to explore sign recognition.') {
  $('top-label').textContent = title; $('prediction-note').textContent = message;
  $('scores').replaceChildren();cardState('', 'empty', title === 'Reading your sign…' ? 'Processing' : 'Waiting');
  document.querySelectorAll('.sign-chip.active').forEach(chip => chip.classList.remove('active'));
}
function progress(elapsed = 0, label = 'Waiting for camera') {
  $('buffer').hidden = isLive();
  if (isLive()) {
    $('buffer-value').textContent = running ? livePaused ? 'Paused' : 'Always on' : 'Camera off';
    $('buffer-label').textContent = label;
  } else {
    const seconds = Math.max(0, Math.min(3, elapsed / 1000));
    $('buffer').max = 3; $('buffer').value = seconds;
    $('buffer-value').textContent = `${seconds.toFixed(1)} / 3 s`;
    if ($('buffer-label').textContent !== label) $('buffer-label').textContent = label;
  }
}
function controls() {
  document.querySelectorAll('input[name="recognition-mode"]').forEach(input => { input.checked = input.value === $('capture-mode').value; });
  $('start').disabled = running || starting; $('start').hidden = running;
  $('stop').disabled = !running && !starting;
  $('capture').hidden = isLive();
  $('capture').disabled = !metadata || !running || busy || isLive() || !window.MediaRecorder || (needsTracker() && !trackerReady);
  $('cancel').hidden = !metadata || (!running && !starting);
  $('cancel').disabled = !running || (!isLive() && !busy);
  $('cancel').textContent = isLive() ? livePaused ? 'Resume live' : 'Pause live' : 'Cancel capture';
  $('buffer').hidden = isLive();
  const phase = starting ? 'permission' : !running ? 'off' : !metadata ? 'preview'
    : !isLive() ? request ? 'processing' : capture?.startedAt ? 'signing' : busy ? 'countdown' : 'ready'
    : livePaused ? liveState === 'error' ? 'error' : 'paused'
    : needsTracker() && !trackerReady ? trackingError ? 'tracking-error' : 'tracking'
    : liveState === 'idle' ? 'idle' : liveState === 'warming_up' ? 'warming_up' : liveState === 'prediction' || liveState === 'tracking' ? 'live' : 'connecting';
  const labels = {permission:'Camera permission',off:'Camera off',preview:'Preview only',processing:'Processing',signing:'Capturing',countdown:'Get ready',ready:'Ready to capture',
    paused:'Live paused',error:'Live disconnected',tracking:'Loading tracking','tracking-error':'Tracking unavailable',idle:'Waiting for hands',warming_up:'Reading movement',live:'Live recognition',connecting:'Connecting live…'};
  $('studio').dataset.phase = phase;
  if ($('session-state').dataset.phase !== phase) {
    $('session-state').dataset.phase = phase; $('session-state').textContent = labels[phase];
    ['prepare','sign','result'].forEach(step => $('step-'+step).classList.toggle('active', !!metadata && running &&
      (step === 'result' ? ['live','processing'].includes(phase) : step === 'sign' ? ['idle','warming_up','signing'].includes(phase) : !['live','processing','idle','warming_up','signing'].includes(phase))));
  }
  $('mode-help').textContent = !metadata ? 'Camera preview is available while the model is being connected.' : isLive() ? 'Continuous recognition. Keep signing.' : 'Two seconds to get ready. Three seconds to sign.';
  $('capture-help').textContent = !metadata ? 'Explore the live camera and landmarks. Recognition will be available when this language’s model is connected.' : isLive()
    ? 'Keep the camera on and your hands in view. Predictions update continuously from your recent movement. Pause live only when you want a break.'
    : 'Choose Capture one sign, wait for the countdown, then make one complete sign during the capture window.';
  if (isLive()) {
    const text = !running ? 'Start camera for live recognition' : !metadata ? 'Preview only · recognition unavailable' : livePaused ? 'Live recognition paused'
      : phase === 'idle' ? 'Live · waiting for your hands' : phase === 'warming_up' ? 'Live · reading recent movement' : phase === 'live' ? 'Live · identifying signs' : 'Live · connecting';
    progress(0, text);
  }
}
function stopLive() {
  const channel = liveChannel; liveChannel = null; channel?.stop(); liveState = 'off';
  lastLiveRecorded = '';
}
function cancelCapture() {
  predictionEpoch++; request?.abort(); request = null; stopLive();
  if (capture) {
    capture.cancelled = true; clearInterval(capture.interval);clearTimeout(capture.startTimer);clearTimeout(capture.stopTimer);
    if (capture.recorder?.state !== 'inactive') capture.recorder?.stop();
    capture.chunks.length = 0;capture.frames.length = 0;capture = null;
  }
  busy = false; $('capture-banner').hidden = true;controls();
}
function trackingFailed(message) {
  trackerReady = false; trackingError = true;
  for (const id of ['track-face','track-left','track-right','track-body']) track(id, false);
  if (needsTracker()) {
    cancelCapture();livePaused = true;liveState = 'error';
    clearScores('Tracking unavailable', 'Your preview is still on. Restart the camera to retry ASL landmark tracking.');
  }
  $('fps').textContent = 'Overlay unavailable';notice(message);controls();
}
function onResults(results) {
  if (!running) return;
  const now = performance.now();lastResult = now;trackerReady = true;trackingError = false;
  if (lastFrameTime) smoothFps = smoothFps ? .85 * smoothFps + .15 * 1000 / (now - lastFrameTime) : 1000 / (now - lastFrameTime);
  lastFrameTime = now;$('fps').textContent = `${Math.round(smoothFps)} fps tracking`;
  if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
    canvas.width = video.videoWidth;canvas.height = video.videoHeight;$('viewport').style.aspectRatio = `${canvas.width} / ${canvas.height}`;
  }
  ctx.clearRect(0,0,canvas.width,canvas.height);
  if ($('show-face').checked) drawConnections(results.faceLandmarks,window.FACEMESH_TESSELATION,'#85baff55',.6);
  if ($('show-hands').checked) {
    drawConnections(results.poseLandmarks,window.POSE_CONNECTIONS,'#d6e5fb99');
    drawConnections(results.leftHandLandmarks,window.HAND_CONNECTIONS,'#69f0c0');
    drawConnections(results.rightHandLandmarks,window.HAND_CONNECTIONS,'#85baff');
    drawPoints(results.leftHandLandmarks,'#69f0c0');drawPoints(results.rightHandLandmarks,'#85baff');
  }
  track('track-face',!!results.faceLandmarks?.length);track('track-left',!!results.leftHandLandmarks?.length);track('track-right',!!results.rightHandLandmarks?.length);
  track('track-body',(results.poseLandmarks?.[11]?.visibility ?? 0) >= .5 && (results.poseLandmarks?.[12]?.visibility ?? 0) >= .5);
  if (capture?.startedAt && !capture.cancelled && submittedAt >= capture.startedAt && capture.frames.length < 180) capture.frames.push(packHolistic(results));
  if (isLive() && !livePaused && selection() === 'asl') liveChannel?.sendLandmarks(packHolistic(results), now);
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
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) { notice('Use localhost or HTTPS with camera access enabled.');return; }
  starting = true;trackerReady = false;trackingError = false;livePaused = false;
  const token = ++session;$('camera-status').textContent = 'Waiting for camera permission…';controls();notice();
  try {
    const acquired = await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:640,max:1280},height:{ideal:480,max:1280},facingMode:'user',frameRate:{ideal:24,max:30}}});
    if (session !== token) { acquired.getTracks().forEach(t=>t.stop());return; }
    stream = acquired;video.srcObject = stream;video.hidden = false;await video.play();
    if (session !== token) return;
    running = true;lastFrameTime = 0;lastResult = 0;smoothFps = 0;lastVideoTime = -1;
    $('viewport').style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
    $('camera-empty').hidden = true;$('camera-status').textContent = 'Camera on';resetMode();$('fps').textContent = 'Loading overlay…';
    stream.getVideoTracks()[0].addEventListener('ended',()=>{if(session===token){stopCamera();notice('The camera was disconnected. Start it again to continue.');}});
    overlayLoading ??= loadDetector().finally(()=>{overlayLoading=null;});
    overlayLoading.then(()=>{if(running&&session===token)void loop(token);}).catch(()=>{
      if(running&&session===token)trackingFailed(needsTracker()?'Could not load ASL tracking. Restart the camera to retry.':'The preview overlay could not load. SgSL live recognition can still use the camera.');
    });
    monitorTimer = setInterval(monitor,100);monitor();
  } catch(error) {
    if(session!==token)return;stopCamera();notice(error.name==='NotAllowedError'?'Camera permission was denied. Allow access in browser settings and try again.':`Could not open the camera: ${error.message}`);
  } finally {starting=false;controls();}
}
function stopCamera() {
  session++;running=false;trackerReady=false;clearTimeout(loopTimer);clearInterval(monitorTimer);monitorTimer=null;cancelCapture();
  stream?.getTracks().forEach(t=>t.stop());stream=null;video.pause();video.srcObject=null;video.hidden=true;
  ctx.clearRect(0,0,canvas.width,canvas.height);$('camera-empty').hidden=false;$('camera-status').textContent='Camera off';$('fps').textContent='— fps';
  for(const id of ['track-face','track-left','track-right','track-body'])track(id,false);
  clearScores();progress();$('inference-info').textContent='Start your camera when you’re ready.';controls();
}
function resetMode() {
  cancelCapture();livePaused=false;notice();
  clearScores(!metadata?'Make yourself at home.':isLive()?'Your live studio.':'Ready to capture',!metadata
    ?'Camera preview is available. Recognition will appear when the selected model is connected.'
    :isLive()?'Start the camera and sign naturally. Predictions refresh while you keep signing.':'Choose Capture one sign when you are ready.');
  progress(0,running?'Ready to capture':'Waiting for camera');
  $('inference-info').textContent=isLive()?'Continuous recognition · no countdown or gesture time limit':'One captured gesture at a time.';controls();
}
function monitor() {
  if(!running)return;
  if(trackerReady&&performance.now()-lastResult>2000)trackingFailed(needsTracker()?'ASL tracking stalled. Restart the camera to retry.':'The preview overlay stalled. SgSL live recognition continues independently.');
  if(isLive()&&metadata&&!livePaused&&!liveChannel&&(!needsTracker()||trackerReady))startLive();
}
function startLive() {
  const language=selection();liveState='connecting';
  const channel=new LiveChannel({language,video,onMessage:result=>{
    if(liveChannel!==channel||!running||!isLive()||selection()!==language)return;
    liveState=result.type;
    if(result.type==='idle') {
      clearScores('Ready for your hands.',result.message);lastLiveRecorded='';
    } else if(result.type==='prediction') {
      renderResult(result,language,'');
      $('inference-info').textContent=`Live update · ${(result.frame_processing_ms/1000).toFixed(2)} s processing`;
      if(isAccepted(result)) {
        const label=result.decision.label;
        if(label!==lastLiveRecorded) {
          rememberResult([{status:'fulfilled',value:result}],{languages:[language]});lastLiveRecorded=label;
        }
      } else if(result.decision?.state!=='stabilizing') {
        lastLiveRecorded='';
      }
    }
    controls();
  },onError:message=>{
    if(liveChannel!==channel)return;liveChannel=null;livePaused=true;liveState='error';
    clearScores('Live paused', 'Resume live to reconnect recognition. Your camera preview is still on.');notice(message);controls();
  }});
  liveChannel=channel;channel.start();controls();
}
function newCapture() {
  const chosen = languages();
  const mime = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find(type => MediaRecorder.isTypeSupported(type));
  if (!mime) throw new Error('This browser cannot record a supported clip. Try Chrome or Edge.');
  const recorder = new MediaRecorder(stream, {mimeType: mime, videoBitsPerSecond: 1200000});
  const state = {recorder, chunks: [], frames: [], cancelled: false, bytes: 0,
    epoch: predictionEpoch, languages: chosen, startedAt: 0};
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
  // Raw candidates remain research data. Only a server-accepted decision may
  // become the displayed word, vocabulary highlight or notebook entry.
  if (!isAccepted(result)) {
    $(prefix + 'scores').replaceChildren();
    document.querySelectorAll('.sign-chip.active').forEach(chip => chip.classList.remove('active'));
  }
  if (result.status !== 'ok') {
    cardState(prefix, 'error', 'Try again');
    $(prefix + 'top-label').textContent = 'Tracking incomplete'; $(prefix + 'prediction-note').textContent = result.message; return;
  }
  if (!isAccepted(result)) {
    const checking = result.decision?.state === 'stabilizing';
    const policy = models?.[language]?.acceptance_policy;
    const lowScore = result.decision?.reason === 'low_score'
      && Number.isFinite(result.decision.score) && Number.isFinite(policy?.min_score);
    const closeScores = result.decision?.reason === 'ambiguous'
      && Number.isFinite(result.decision.margin) && Number.isFinite(policy?.min_margin);
    cardState(prefix, checking ? 'stabilizing' : 'unknown', checking ? 'Checking match' : 'No confident match');
    $(prefix + 'top-label').textContent = checking ? 'Reading your sign…' : 'Unknown';
    $(prefix + 'prediction-note').textContent = checking
      ? 'Checking for a consistent match. Keep signing naturally.'
      : lowScore
        ? `Highest model score: ${(result.decision.score * 100).toFixed(1)}%. Needs at least ${(policy.min_score * 100).toFixed(0)}%. Keep signing or try again.`
        : closeScores
          ? `The top two matches are only ${(result.decision.margin * 100).toFixed(1)} percentage points apart. Needs a ${(policy.min_margin * 100).toFixed(0)}-point lead. Keep signing or try again.`
          : 'No confident match among the 35 supported meanings. Keep signing or try again.';
    return;
  }
  const top = result.top3[0];
  cardState(prefix, 'result', 'Top match');
  $(prefix + 'top-label').textContent = displayName(top.label);
  $(prefix + 'prediction-note').textContent = `Best ${languageName(language)} model match.`;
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
    if (request === controller) { request = null; busy = false; progress(0, isLive() ? 'Hold still briefly for the next sign' : 'Ready to capture'); controls(); }
  }
}
function updateModel() {
  cancelCapture();
  const chosen = languages();
  metadata = chosen.every(code => models?.[code]?.ready) ? models[chosen[0]] : null;
  $('result-language').textContent = languageName(chosen[0]) + ' MODEL';
  $('primary-result').dataset.language = chosen[0];
  $('model-status').textContent = metadata ? `${languageName(chosen[0])} recognition ready` : `${languageName(chosen[0])} · camera preview available`;
  $('model-status').classList.toggle('ready', !!metadata);
  $('model-heading').textContent = chosen[0] === 'sgsl' ? 'SgSL recogniser' : 'ASL baseline';
  const sg = models?.sgsl, asl = models?.asl;
  const pipelineLabel = sg?.pipeline === 'v3' ? 'V3 · configuration D' : 'V2 · explicit legacy mode';
  if (chosen.includes('sgsl')) $('model-heading').textContent = `SgSL ${sg?.pipeline === 'v3' ? 'V3' : 'V2'} model`;
  $('pipeline-note').textContent = sg?.pipeline === 'v3'
    ? (sg.ready ? 'SgSL uses V3 configuration D: 640-pixel VIDEO hand tracking, with V2 body landmarks and reference trimming. Reported cross-fold results are not this demo’s webcam accuracy.'
      : 'V3 is selected, but its trained model files are unavailable. Supply a V3 best.pt and matching complete.json, then restart the server. The demo does not fall back to V2.')
    : 'Explicit legacy V2 mode is enabled. This session is not running the V3 model.';
  $('model-detail').textContent = chosen.map(code => code === 'sgsl' && sg?.ready
    ? `SgSL: ${pipelineLabel} · ${sg.model_name.replaceAll('_', ' ')} · ${sg.view_regime.replaceAll('_', ' ')} · fold ${sg.fold} · ${sg.model_count > 1 ? `${sg.model_count}-model ensemble, seeds ${[...new Set(sg.seeds)].join(', ')}` : `seed ${sg.seed}`}`
    : code === 'asl' && asl?.ready ? `ASL: WLASL baseline · ${asl.seeds.length}-seed ensemble` : `${languageName(code)} unavailable`).join(' | ');
  $('evaluation-note').textContent = chosen.map(code => code === 'sgsl' && sg?.ready
    ? (typeof sg.test_top1 === 'number' ? `SgSL: ${(sg.test_top1 * 100).toFixed(2)}% on ${sg.test_clips} held-out clips from one signer.` : 'SgSL: ensemble accuracy has not been verified for these loaded members; individual checkpoint scores are not an ensemble score.')
    : code === 'asl' && asl?.ready ? `ASL: ${(asl.wlasl_top1 * 100).toFixed(2)}% on 35 WLASL test clips.` : '').join(' ') + ' Different test sets; these numbers do not rank the models. Webcam accuracy is unmeasured.';
  $('model-error').textContent = chosen.filter(code => !models?.[code]?.ready).map(code => models?.[code]?.error || `${languageName(code)} model unavailable.`).join(' ');
  const policy = models?.[chosen[0]]?.acceptance_policy;
  $('acceptance-detail').textContent = policy?.enabled
    ? `Unknown rejection is enabled: score ≥ ${(policy.min_score * 100).toFixed(0)}%, lead over second choice ≥ ${(policy.min_margin * 100).toFixed(0)} percentage points, and ${policy.stable_updates} consecutive matching updates in live mode. Manual capture checks each clip once. These settings are provisional and uncalibrated; an unsupported sign can still pass.`
    : 'Acceptance settings could not be loaded. Predictions without an explicit accepted decision are displayed as Unknown.';
  const vocabulary = metadata?.classes || models?.sgsl?.classes || models?.asl?.classes || [];
  $('signs').replaceChildren(...vocabulary.map(label => {
    const chip = document.createElement('span'); chip.className = 'sign-chip';
    chip.dataset.label = label; chip.textContent = displayName(label);
    return chip;
  }));
  filterVocabulary(); syncExperience();
  resetMode();
  if (!metadata) notice(`${languageName(chosen[0])} recognition is awaiting its trained model. You can still turn on the camera and explore live landmarks. Setup information is in Research notes below.`);
  controls();
}
function syncExperience() {
  $('studio').dataset.language=selection();
  $('other-languages').hidden=experience!=='other';
  $('explore-sgsl').setAttribute('aria-pressed',String(experience==='sgsl'));
  $('explore-other').setAttribute('aria-pressed',String(experience==='other'));
  $('active-language-name').textContent=selection()==='sgsl'?'Singapore Sign Language':'American Sign Language';
  $('active-language-code').textContent=selection()==='sgsl'?'SG':'ASL';
  $('experience-description').textContent=experience==='other'
    ?'Explore another sign language. Choose ASL below and use the same live studio.'
    :'Start with SgSL. Turn on the live camera and sign naturally. Predictions update while you keep signing.';
}
function chooseExperience(value) {
  chooseTab('recognition');
  const language=value==='other'?$('other-language').value:'sgsl';
  if(experience===value&&selection()===language){syncExperience();return;}
  experience=value;$('language').value=language;
  if(models)updateModel();else syncExperience();
}
function chooseTab(value, focus = false) {
  if (activeTab !== value) {
    activeTab = value;
    for (const tab of ['recognition', 'learning']) {
      const selected = tab === value;
      $(`${tab}-tab`).setAttribute('aria-selected', String(selected));
      $(`${tab}-tab`).tabIndex = selected ? 0 : -1;
      $(`${tab}-panel`).hidden = !selected;
    }
    $('experience-description').hidden = value === 'learning';
    $('learning-description').hidden = value !== 'learning';
    if (value === 'learning') { stopCamera(); learning.open(); }
    else { learning.close(); resetMode(); }
  }
  if (focus) $(`${value}-tab`).focus();
}
function filterVocabulary() {
  const query=$('sign-search').value.trim().toLowerCase(),chips=[...document.querySelectorAll('.sign-chip')];let count=0;
  chips.forEach(chip=>{chip.hidden=!chip.dataset.label.includes(query);if(!chip.hidden)count++;});
  $('vocabulary-count').textContent=query?`${count} of ${chips.length}`:`${chips.length} meanings`;$('no-signs').hidden=count>0;
}
function rememberResult(outcomes, state) {
  if (!outcomes.some(outcome => outcome.status === 'fulfilled' && isAccepted(outcome.value))) return;
  recentResults.unshift({time: new Date(), results: outcomes.map((outcome, index) => ({
    language: state.languages[index], top: outcome.status === 'fulfilled' && isAccepted(outcome.value) ? outcome.value.top3[0] : null,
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
    const time = document.createElement('time'); time.dateTime = entry.time.toISOString();
    time.textContent = entry.time.toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
    meta.append(time);
    const results = document.createElement('div'); results.className = 'history-models';
    entry.results.forEach(({language, top}) => {
      const item = document.createElement('span');
      const model = document.createElement('small'); model.dataset.language = language; model.textContent = languageName(language);
      const label = document.createElement('span'); label.textContent = top ? displayName(top.label) : 'Unavailable';
      const score = document.createElement('em'); score.textContent = top ? `${(top.score * 100).toFixed(0)}%` : '';
      item.append(model, label, score); results.append(item);
    });
    row.append(meta, results); return row;
  }));
}
$('sign-search').addEventListener('input',filterVocabulary);
$('clear-history').addEventListener('click',()=>{recentResults.length=0;renderHistory();});
document.querySelectorAll('[data-experience]').forEach(element=>element.addEventListener('click',()=>chooseExperience(element.dataset.experience)));
document.querySelectorAll('[data-open-learning]').forEach(element => element.addEventListener('click', () => chooseTab('learning', true)));
for (const tab of ['recognition', 'learning']) {
  const button = $(`${tab}-tab`);
  button.addEventListener('click', () => chooseTab(tab));
  button.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    chooseTab(event.key === 'Home' ? 'recognition' : event.key === 'End' ? 'learning' :
      tab === 'recognition' ? 'learning' : 'recognition', true);
  });
}
if (location.hash === '#learning-panel') chooseTab('learning');
window.addEventListener('hashchange', () => {
  if (location.hash === '#learning-panel') chooseTab('learning');
  else if (location.hash === '#studio') chooseTab('recognition');
});
$('other-language').addEventListener('change',()=>chooseExperience('other'));
$('language').addEventListener('change',()=>{experience=selection()==='sgsl'?'sgsl':'other';updateModel();});
$('start').addEventListener('click',startCamera);
$('stop').addEventListener('click',()=>{stopCamera();notice();});
$('capture').addEventListener('click',beginCapture);
$('cancel').addEventListener('click',()=>{
  if(isLive()) {
    if(livePaused){livePaused=false;liveState='connecting';notice();monitor();}
    else{stopLive();livePaused=true;cardState('','empty','Paused');}
    controls();
  } else {cancelCapture();clearScores('Capture cancelled','Choose Capture one sign when you are ready.');progress(0,'Ready to capture');}
});
$('capture-mode').addEventListener('change',resetMode);
document.querySelectorAll('input[name="recognition-mode"]').forEach(input => input.addEventListener('change', () => {
  if (!input.checked || input.value === $('capture-mode').value) return;
  $('capture-mode').value = input.value;
  resetMode();
}));
window.addEventListener('pagehide',()=>{stopCamera();learning.pause();});
document.addEventListener('visibilitychange',()=>{
  if (!document.hidden) return;
  learning.pause();
  if (running || starting) { stopCamera();notice('Camera paused because this tab was hidden. Start it again when ready.'); }
});
controls();
try {
  const response=await fetch('/api/models',{signal:AbortSignal.timeout(10000)});if(!response.ok)throw new Error('Models unavailable');
  models=await response.json();updateModel();
} catch(error) {
  metadata=null;$('model-status').textContent='Models unavailable';resetMode();
  notice('Could not load model information. Camera preview is still available. Check the local server and reload for recognition.');controls();
}
