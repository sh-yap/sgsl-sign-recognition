import {visible, frameIndex, prepareReplay, sampleAt, automaticRate} from './review.mjs?v=replay-5';
const $ = id => document.getElementById(`learning-${id}`);
const name = label => label ? label[0].toUpperCase() + label.slice(1) : '';
const REFERENCE_ASSETS = '/static/assets/learning/';
const REFERENCE_VERSION = 'v=neutral-rest-6';
const REFERENCE_NOTES = {
  bed: 'Both hands use the same handshape and come together at the fingertips.',
  before: 'Watch the right hand sweep down from behind the left hand.',
  brother: 'After the forehead movement, watch the highlighted index fingers meet.',
  dog: 'Keep the highlighted index finger extended as the thumb rubs against the middle finger.',
  family: 'Watch the highlighted index fingers as both hands arc out.',
  full: 'This example shows the one-handed Full V1 variant.',
  soon: 'The open support hand is reconstructed from visible frames in the same take.',
  white: 'This view is angled slightly to show the hand moving away from the chest.',
};
const FINGER_CONNECTIONS = {
  thumb: [[0, 1], [1, 2], [2, 3], [3, 4]],
  index: [[0, 5], [5, 6], [6, 7], [7, 8]],
  middle: [[0, 9], [9, 10], [10, 11], [11, 12]],
  ring: [[0, 13], [13, 14], [14, 15], [15, 16]],
  pinky: [[0, 17], [17, 18], [18, 19], [19, 20]],
};

export function createLearning() {
  const preview = $('video'), reference = $('reference-video'), select = $('sign');
  let active = false, catalog = null, loading = null, catalogFailed = false;
  let stream = null, phase = 'idle', epoch = 0, attempt = null;
  let reviewUrl = null, reviewState = null, reviewTimer = null, reviewFull = false;
  let overlayFrame = null, overlayResize = null;
  let retainedAttempt = null, retryAllowed = false;
  const progressByTarget = new Map();

  function clearReview() {
    clearInterval(reviewTimer); reviewTimer = null; reviewState = null; reviewFull = false;
    if (overlayFrame !== null) {
      if ($('attempt-review').cancelVideoFrameCallback) $('attempt-review').cancelVideoFrameCallback(overlayFrame);
      else cancelAnimationFrame(overlayFrame);
      overlayFrame = null;
    }
    overlayResize?.disconnect(); overlayResize = null;
    const reviewAttempt = $('attempt-review'), correctionVideo = $('correction-video');
    const overlay = $('attempt-overlay');
    reviewAttempt.pause(); correctionVideo.pause();
    reviewAttempt.removeAttribute('src'); correctionVideo.removeAttribute('src');
    reviewAttempt.load(); correctionVideo.load();
    if (reviewUrl) { URL.revokeObjectURL(reviewUrl); reviewUrl = null; }
    $('correction').hidden = true;
    $('correction-status').textContent = '';
    $('correction-progress').textContent = '';
    $('overlay-legend').hidden = true;
    $('overlay-toggle').hidden = true;
    $('error-timeline').hidden = true;
    $('error-timeline').replaceChildren();
    $('correction-guide').checked = true;
    overlay.hidden = true;
    overlay.width = overlay.height = 0;
  }

  function status(message) {
    $('status').textContent = message;
  }

  function result(title, detail) {
    clearReview();
    $('result-title').textContent = title;
    $('result-note').textContent = detail;
    $('metrics').replaceChildren();
    $('metrics').hidden = $('score-note').hidden = true;
    $('score-details').hidden = true;
    $('review-source').hidden = true;
    $('review-diagnostics').hidden = true;
    $('review-evidence').replaceChildren();
    if ($('export-analysis')) $('export-analysis').hidden = true;
  }

  function controls() {
    const busy = phase !== 'idle';
    $('retry-review').hidden = !retainedAttempt || !retryAllowed;
    $('retry-review').disabled = busy;
    select.disabled = !catalog || busy;
    $('start').hidden = !!stream;
    $('start').disabled = !select.value || !catalog?.ready || busy || !window.MediaRecorder;
    $('record').hidden = phase === 'recording';
    $('record').disabled = !stream || !select.value || !catalog?.ready || busy;
    $('finish').hidden = phase !== 'recording';
    $('finish').disabled = phase !== 'recording' || !attempt?.canFinish;
    $('cancel').hidden = !['countdown', 'recording', 'processing'].includes(phase);
    $('stop').hidden = !stream && phase !== 'opening';
    $('camera-empty').hidden = !!stream;
  }

  function readyStatus() {
    if (catalogFailed) status('Could not load the practice catalog. Reopen Learning to retry.');
    else if (!catalog) status('Loading practice signs…');
    else if (!catalog.ready) status('The SgSL model isn’t ready yet. Check model setup in Research notes.');
    else if (!window.MediaRecorder) status('This browser can’t record an attempt. Try Chrome or Edge.');
    else if (!select.value) status('Choose a sign to begin.');
    else if (!stream) status('Start your camera when you’re ready.');
    else status('Camera ready. Select Record attempt when you’re ready to sign.');
  }

  function showReference() {
    const item = catalog?.signs.find(sign => sign.label === select.value);
    const slug = item && encodeURIComponent(item.label);
    const bundledUrl = slug && `${REFERENCE_ASSETS}${slug}.mp4`;
    const url = active && (item?.video_url || bundledUrl);
    reference.pause();
    reference.removeAttribute('src');
    reference.removeAttribute('poster');
    if (url && url === bundledUrl) {
      reference.poster = `${REFERENCE_ASSETS}${slug}-poster.webp?${REFERENCE_VERSION}`;
      reference.src = `${url}?${REFERENCE_VERSION}`;
    } else if (url) {
      reference.src = url;
    }
    reference.load();
    if (url) {
      reference.hidden = false;
      $('reference-empty').hidden = true;
      $('reference-note').hidden = false;
      $('reference-note').textContent = (url === bundledUrl && REFERENCE_NOTES[item.label]) ||
        `Watch the reference for ${name(item.label)}, then try it yourself.`;
    } else {
      showReferencePlaceholder('Choose an SgSL sign', 'The reference video will appear here.');
    }
    $('examples-note').hidden = !item || item.comparison_available;
    $('examples-note').textContent = 'Comparison examples are unavailable for this sign. The app can still check for a confident match.';
  }

  function showReferencePlaceholder(title, detail) {
    reference.hidden = $('reference-note').hidden = true;
    $('reference-empty').hidden = false;
    $('reference-empty-title').textContent = title;
    $('reference-empty-detail').textContent = detail;
  }

  async function loadCatalog() {
    if (catalog || loading) return;
    catalogFailed = false;
    readyStatus();
    loading = (async () => {
      try {
        const response = await fetch('/api/learning/catalog', {cache: 'no-store', signal: AbortSignal.timeout(10000)});
        if (!response.ok) throw new Error('Catalog unavailable');
        catalog = await response.json();
        select.append(...catalog.signs.map(({label}) => new Option(name(label), label)));
      } catch {
        catalogFailed = true;
      } finally {
        loading = null;
        controls();
        if (active) { showReference(); readyStatus(); }
      }
    })();
    await loading;
  }

  async function startCamera() {
    if (!active || phase !== 'idle' || stream || !select.value || !catalog?.ready) return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      status('Open the studio on localhost or HTTPS to allow camera access.');
      return;
    }
    const token = ++epoch;
    phase = 'opening'; controls(); status('Waiting for camera permission…');
    try {
      const acquired = await navigator.mediaDevices.getUserMedia({audio: false,
        video: {width: {ideal: 640, max: 1280}, height: {ideal: 480, max: 1280},
                facingMode: 'user', frameRate: {ideal: 24, max: 30}}});
      if (epoch !== token || !active) { acquired.getTracks().forEach(track => track.stop()); return; }
      stream = acquired;
      preview.srcObject = stream; preview.hidden = false;
      await preview.play();
      if (epoch !== token || !active) return;
      stream.getVideoTracks()[0]?.addEventListener('ended', () => {
        if (stream === acquired) { stopCamera(); status('Camera disconnected. Start it again to continue.'); }
      });
      phase = 'idle'; controls(); readyStatus();
    } catch (error) {
      if (epoch !== token) return;
      stopCamera();
      status(error.name === 'NotAllowedError' ? 'Camera permission was denied. Allow access and try again.' : 'Could not open the camera. Check whether another app is using it.');
    }
  }

  function clearTimers(state) {
    clearTimeout(state.start);
    clearTimeout(state.end);
    clearInterval(state.tick);
  }

  function cancelAttempt() {
    const state = attempt;
    attempt = null;
    if (state) {
      clearTimers(state);
      state.controller?.abort();
      state.progressController?.abort();
      clearTimeout(state.progressTimer);
      state.chunks.length = 0;
      if (state.recorder?.state && state.recorder.state !== 'inactive') state.recorder.stop();
    }
    phase = 'idle'; $('countdown').hidden = true;
    $('review-request-status').textContent = '';
    controls();
  }

  function stopCamera() {
    ++epoch;
    if (attempt) result('Attempt cancelled', 'Start the camera to record another attempt.');
    cancelAttempt();
    stream?.getTracks().forEach(track => track.stop());
    stream = null;
    preview.pause(); preview.srcObject = null; preview.hidden = true;
    controls(); readyStatus();
  }

  function record() {
    if (!active || phase !== 'idle' || !stream || !catalog?.ready || !select.value) return;
    retainedAttempt = null; retryAllowed = false;
    reference.pause();
    const mimeType = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find(type => MediaRecorder.isTypeSupported(type));
    if (!mimeType) { status('This browser can’t record a supported video. Try Chrome or Edge.'); return; }
    const state = {target: select.value, chunks: [], bytes: 0, canFinish: false};
    attempt = state;
    phase = 'countdown'; controls();
    result('Waiting for your attempt', `Practising ${name(state.target)}.`);
    status(`Get ready. Recording starts in ${catalog.countdown_seconds} seconds.`);
    const starts = performance.now() + catalog.countdown_seconds * 1000;
    const banner = $('countdown'); banner.hidden = false;
    banner.textContent = `Get ready · ${catalog.countdown_seconds}`;
    state.tick = setInterval(() => {
      if (attempt !== state) return;
      if (phase === 'countdown') banner.textContent = `Get ready · ${Math.max(1, Math.ceil((starts - performance.now()) / 1000))}`;
      if (phase === 'recording') {
        const elapsed = performance.now() - state.recordedAt;
        banner.textContent = `Sign now · ${Math.max(1, Math.ceil(catalog.capture_seconds - elapsed / 1000))} s`;
        if (!state.canFinish && elapsed >= 750) { state.canFinish = true; controls(); }
      }
    }, 100);
    state.start = setTimeout(() => {
      if (attempt !== state) return;
      try {
        const recorder = state.recorder = new MediaRecorder(stream, {mimeType, videoBitsPerSecond: 1200000});
        recorder.ondataavailable = ({data}) => {
          if (attempt !== state || !data.size) return;
          state.bytes += data.size;
          if (state.bytes > 12000000) { cancelAttempt(); status('The clip is too large. Try a shorter attempt.'); return; }
          state.chunks.push(data);
        };
        recorder.onerror = () => {
          if (attempt === state) { cancelAttempt(); status('Recording was interrupted. Try again.'); }
        };
        recorder.onstop = () => {
          clearTimers(state);
          if (attempt !== state) return;
          const clip = new Blob(state.chunks, {type: recorder.mimeType || mimeType});
          state.chunks.length = 0;
          void submit(state, clip);
        };
        recorder.start(250);
        state.recordedAt = performance.now();
        phase = 'recording'; controls();
        status(`Sign now. Select Finish attempt when done, or wait for recording to end after ${catalog.capture_seconds} seconds.`);
        state.end = setTimeout(finish, catalog.capture_seconds * 1000);
      } catch {
        cancelAttempt(); status('Recording could not start. Restart your camera and try again.');
      }
    }, catalog.countdown_seconds * 1000);
  }

  function finish() {
    if (phase !== 'recording' || attempt?.recorder.state !== 'recording') return;
    clearTimers(attempt);
    phase = 'processing'; $('countdown').hidden = true;
    controls(); status('Comparing your attempt…');
    attempt.recorder.stop();
  }

  function reviewWindows() {
    if (!reviewState?.focus || reviewFull) return null;
    const focus = reviewState.focus;
    const learner = $('attempt-review'), target = $('correction-video');
    if (!(learner.duration > 0) || !(target.duration > 0)) return null;
    const learnerStart = Math.max(0, Math.min(learner.duration, learner.duration * focus.learner_window[0]));
    const learnerEnd = Math.max(learnerStart + .2, Math.min(learner.duration, learner.duration * focus.learner_window[1]));
    const targetStart = Math.max(0, Math.min(target.duration, target.duration * focus.reference_window[0]));
    const targetEnd = Math.max(targetStart + .2, Math.min(target.duration, target.duration * focus.reference_window[1]));
    return {learner, target, learnerStart, learnerEnd, targetStart, targetEnd};
  }

  function overlayGeometry(video, canvas) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!(width > 0) || !(height > 0) || !(video.videoWidth > 0) || !(video.videoHeight > 0)) return null;
    const scale = Math.min(width / video.videoWidth, height / video.videoHeight);
    return {width, height, scale,
      left: (width - video.videoWidth * scale) / 2,
      top: (height - video.videoHeight * scale) / 2};
  }

  function resizeOverlayCanvas() {
    const canvas = $('attempt-overlay'), video = $('attempt-review');
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!(width > 0) || !(height > 0)) return;
    const ratio = window.devicePixelRatio || 1;
    const pixelWidth = Math.max(1, Math.round(width * ratio));
    const pixelHeight = Math.max(1, Math.round(height * ratio));
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth; canvas.height = pixelHeight;
    }
    canvas.dataset.videoReady = video.videoWidth > 0 && video.videoHeight > 0 ? 'true' : 'false';
  }

  function overlayPoint(point, geometry, video) {
    if (!visible(point, .5) || !geometry || !video.videoWidth || !video.videoHeight) return null;
    return [geometry.left + point[0] * video.videoWidth * geometry.scale,
      geometry.top + point[1] * video.videoHeight * geometry.scale];
  }

  function currentReviewFrame(time = $('attempt-review').currentTime) {
    const review = reviewState?.review, video = $('attempt-review');
    if (!review?.frames?.length || !video || !Number.isFinite(video.currentTime)) return null;
    const timestamps = reviewState.replay.timestamps;
    const index = frameIndex(timestamps, time);
    return Math.abs(time - timestamps[index]) <= .1 ? reviewState.replay.frames[index] || null : null;
  }

  function errorAt(time) {
    return (reviewState?.replay?.errors || []).find(error => time >= error.start && time <= error.end) || null;
  }

  function drawSegment(context, points, connections, geometry, video, colour, width = 2) {
    context.save(); context.strokeStyle = colour; context.lineWidth = width; context.lineCap = 'round'; context.lineJoin = 'round';
    for (const [a, b] of connections || []) {
      const first = overlayPoint(points?.[a], geometry, video), second = overlayPoint(points?.[b], geometry, video);
      if (!first || !second || !(points[a]?.[2] >= .35) || !(points[b]?.[2] >= .35)) continue;
      context.beginPath(); context.moveTo(first[0], first[1]); context.lineTo(second[0], second[1]); context.stroke();
    }
    context.restore();
  }

  function drawExpected(context, guide, time, geometry, video) {
    if (guide?.guide_type === 'evidence_only') return;
    if (!guide?.samples?.length) return;
    const sample = sampleAt(reviewState.replay.samples, time);
    if (!sample) return;
    const actual = sample.actual || {}, expected = sample.expected || {};
    const frame = currentReviewFrame(time);
    const arm = reviewState.replay.arms[guide.hand];
    const trackedWrist = arm && frame?.pose?.[arm[2]];
    // A guide computed for a different side or an occluded wrist must not
    // draw a connector across the body.
    if (!visible(trackedWrist) || !visible(actual.wrist) || !visible(expected.wrist) ||
        Math.hypot(trackedWrist[0] - actual.wrist[0], trackedWrist[1] - actual.wrist[1]) > .08) return;
    const elbow = overlayPoint(expected.elbow, geometry, video), wrist = overlayPoint(expected.wrist, geometry, video),
      shoulder = overlayPoint(expected.shoulder, geometry, video);
    if (!shoulder || !elbow || !wrist) return;
    const type = guide.guide_type || 'target_region';
    context.save(); context.strokeStyle = '#54d98b'; context.lineWidth = 4; context.setLineDash(type === 'movement_trail' ? [9, 7] : []); context.lineCap = 'round';
    if (type === 'movement_trail') {
      const path = reviewState.replay.samples.filter(item => Math.abs(item.time - time) <= .3)
        .map(item => overlayPoint(item.expected?.wrist, geometry, video)).filter(Boolean);
      if (path.length > 1) { context.beginPath(); context.moveTo(path[0][0], path[0][1]); for (const point of path.slice(1)) context.lineTo(point[0], point[1]); context.stroke(); }
    } else if (type === 'angle_wedge') {
      context.beginPath(); context.moveTo(shoulder[0], shoulder[1]); context.lineTo(elbow[0], elbow[1]); context.lineTo(wrist[0], wrist[1]); context.stroke();
    } else if (type === 'direction') {
      context.setLineDash([8, 6]); context.beginPath(); context.moveTo(shoulder[0], shoulder[1]); context.lineTo(wrist[0], wrist[1]); context.stroke();
    }
    context.setLineDash([]); context.fillStyle = '#54d98b'; context.beginPath(); context.arc(wrist[0], wrist[1], type === 'target_region' ? 12 : 7, 0, Math.PI * 2); context.stroke(); context.fill();
    const current = overlayPoint(actual.wrist, geometry, video);
    if (current) {
      context.strokeStyle = '#ffd36c'; context.lineWidth = 3; context.setLineDash([6, 5]);
      context.beginPath(); context.moveTo(current[0], current[1]); context.lineTo(wrist[0], wrist[1]); context.stroke();
      if (type === 'direction') {
        const angle = Math.atan2(wrist[1] - current[1], wrist[0] - current[0]);
        context.setLineDash([]); context.fillStyle = '#ffd36c'; context.beginPath(); context.moveTo(wrist[0], wrist[1]);
        context.lineTo(wrist[0] - 10 * Math.cos(angle - .5), wrist[1] - 10 * Math.sin(angle - .5));
        context.lineTo(wrist[0] - 10 * Math.cos(angle + .5), wrist[1] - 10 * Math.sin(angle + .5)); context.closePath(); context.fill();
      }
    }
    context.restore();
  }

  function drawArmHighlight(context, frame, hand, geometry, video, flagged = false) {
    const points = frame?.pose || [];
    // Anatomical pose sides stay stable even if hand/wrist association is
    // ambiguous for a frame, so the full shoulder-to-wrist arm remains shown.
    const stable = reviewState?.replay?.arms?.[hand];
    const handVisible = visible(frame?.hands?.[hand]?.[0]);
    const indices = stable || (handVisible && (hand === 'left' ? [11, 13, 15] : hand === 'right' ? [12, 14, 16] : null));
    if (!indices) return;
    const handWrist = frame?.hands?.[hand]?.[0];
    if (visible(handWrist) && visible(points[indices[2]]) &&
        Math.hypot(handWrist[0] - points[indices[2]][0], handWrist[1] - points[indices[2]][1]) > .1) return;
    const path = indices.map(index => overlayPoint(points[index], geometry, video));
    if (path.some(point => !point)) return;
    context.save(); context.strokeStyle = flagged ? '#ff6b61' : '#d6e6df'; context.lineWidth = flagged ? 5 : 3; context.lineCap = 'round';
    context.beginPath(); context.moveTo(path[0][0], path[0][1]); context.lineTo(path[1][0], path[1][1]); context.lineTo(path[2][0], path[2][1]); context.stroke();
    context.restore();
  }

  function drawOverlay(mediaTime = $('attempt-review').currentTime) {
    if (!Number.isFinite(mediaTime)) mediaTime = $('attempt-review').currentTime;
    const canvas = $('attempt-overlay'), video = $('attempt-review');
    const context = canvas.getContext('2d');
    if (!context) return;
    resizeOverlayCanvas();
    const ratio = window.devicePixelRatio || 1;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    context.setTransform(ratio, 0, 0, ratio, 0, 0); context.clearRect(0, 0, width, height);
    const review = reviewState?.review;
    if (!review?.available || !(video.duration > 0)) return;
    const geometry = overlayGeometry(video, canvas);
    if (!geometry) return;
    const timestamp = mediaTime;
    const frame = currentReviewFrame(timestamp);
    const error = errorAt(timestamp);
    const highlight = reviewState?.review?.guide?.hand;
    context.save();
    context.beginPath(); context.rect(geometry.left, geometry.top,
      video.videoWidth * geometry.scale, video.videoHeight * geometry.scale); context.clip();
    // Neutral pose rendering must not depend on hand detection/association.
    // Draw each tracked segment independently, including when a wrist is hidden.
    drawSegment(context, frame?.pose, [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]],
      geometry, video, '#d6e6df', 3);
    for (const [hand, points] of Object.entries(frame?.hands || {})) {
      drawSegment(context, points, review.hand_connections, geometry, video,
        '#73b9e8', 2.5);
      if (error && hand === highlight) {
        const marked = new Set([review.guide?.finger, ...(review.guide?.fingers || []),
          review.guide?.observed_finger, review.guide?.related_finger]);
        for (const finger of marked) {
          if (FINGER_CONNECTIONS[finger]) {
            drawSegment(context, points, FINGER_CONNECTIONS[finger], geometry, video, '#ff6b61', 5);
          }
        }
      }
      for (const point of points || []) {
        const screen = overlayPoint(point, geometry, video);
        if (!screen || !(point?.[2] >= .35)) continue;
        context.fillStyle = error && hand === highlight && points.indexOf(point) === 0 ? '#ff6b61' : '#73b9e8';
        context.beginPath(); context.arc(screen[0], screen[1], error && hand === highlight && points.indexOf(point) === 0 ? 4 : 2.5, 0, Math.PI * 2); context.fill();
      }
    }
    if (highlight && error && !review.guide?.finger) drawArmHighlight(context, frame, highlight, geometry, video, true);
    if ($('correction-guide').checked && error && review.guide_available) drawExpected(context, review.guide, timestamp, geometry, video);
    context.restore();
  }

  function setupOverlay() {
    const canvas = $('attempt-overlay');
    const review = reviewState?.review;
    if (!review?.available) return;
    canvas.hidden = false; $('overlay-legend').hidden = false; $('overlay-toggle').hidden = false;
    $('overlay-legend').innerHTML = '<span><i class="learning-legend-dot learning-legend-neutral"></i>Tracked landmarks</span><span><i class="learning-legend-dot learning-legend-expected"></i>Intended position</span><span><i class="learning-legend-dot learning-legend-actual"></i>Needs adjustment</span>';
    $('overlay-toggle').querySelector('input').disabled = !review.guide_available;
    $('overlay-toggle').title = review.guide_available ? '' : (review.guide_reason || 'Detailed guide unavailable');
    const timeline = $('error-timeline'); timeline.replaceChildren(); timeline.hidden = !(review.errors || []).length;
    for (const error of review.errors || []) {
      const button = document.createElement('button'); button.type = 'button'; button.textContent = `${error.component || 'movement'} · ${error.hand || ''}`;
      if (error.finger) button.textContent += ` · ${error.finger === 'pinky' ? 'little finger' : error.finger}`;
      button.addEventListener('click', playReviewWindow);
      timeline.append(button);
    }
    resizeOverlayCanvas(); drawOverlay();
    overlayResize?.disconnect();
    if (window.ResizeObserver) {
      overlayResize = new ResizeObserver(() => { resizeOverlayCanvas(); drawOverlay(); });
      overlayResize.observe(canvas);
    }
    if (overlayFrame === null) {
      const video = $('attempt-review');
      const animate = (_now, metadata) => {
        if (!reviewState) return;
        const time = metadata?.mediaTime ?? video.currentTime;
        updateGuidedPlayback(time);
        drawOverlay(time);
        overlayFrame = video.requestVideoFrameCallback
          ? video.requestVideoFrameCallback(animate) : requestAnimationFrame(animate);
      };
      overlayFrame = video.requestVideoFrameCallback
        ? video.requestVideoFrameCallback(animate) : requestAnimationFrame(animate);
    }
  }

  function updateGuidedPlayback(time) {
    if (!reviewState) return;
    const video = $('attempt-review'), replay = reviewState.replay;
    const rate = reviewState.autoSlow ? automaticRate(time, replay.slowWindows) : 1;
    if (video.playbackRate !== rate) video.playbackRate = rate;
  }

  function playReviewWindow(fromStart = false) {
    if (!reviewState) return;
    reviewFull = fromStart === true;
    const video = $('attempt-review'), replay = reviewState.replay;
    const error = replay.errors[0];
    const start = reviewFull ? 0 : Math.max(0, (error?.start || 0) - .4);
    $('playback-note').textContent = replay.errors.length
      ? 'Plays at 1x, slows to 0.25x at the flagged moment, then continues at 1x without pausing.'
      : 'Plays at normal speed. No supported adjustment was identified.';
    video.currentTime = start;
    updateGuidedPlayback(start);
    void video.play().catch(() => {});
  }

  function showFullReview() {
    playReviewWindow(true);
  }

  function progressText(target, payload) {
    const focus = payload.focus;
    const previous = progressByTarget.get(target);
    const currentScore = focus && payload.component_scores ? payload.component_scores[focus.key] : null;
    let text = '';
    if (previous?.key && payload.component_scores && Number.isFinite(payload.component_scores[previous.key])) {
      const delta = payload.component_scores[previous.key] - previous.score;
      if (delta >= .08) text = 'That adjustment improved compared with your previous attempt.';
      else if (delta <= -.08) text = 'That adjustment moved further from the previous attempt. Watch the loop once more and try again.';
      else text = 'This component is still close to your previous attempt. Focus on the highlighted interval.';
    }
    if (focus && Number.isFinite(currentScore)) progressByTarget.set(target, {key: focus.key, score: currentScore});
    else if (payload.outcome === 'within_range' || payload.outcome === 'assessment_limited') progressByTarget.delete(target);
    return text;
  }

  function showCorrectionReview(target, payload, clip, progressNote = '', selectedOnly = false) {
    const focus = payload.focus || {hand: null, phase: '',
      message: payload.analysis?.feedback_message || (payload.outcome === 'no_clear_adjustment' ? 'No clear adjustment identified in the analysis.' : payload.outcome === 'tracking_unclear' ? 'Tracking unclear for this detail. Keep your signing hand fully visible and try the complete sign again.' :
        payload.outcome === 'assessment_limited' ? 'The analysis could not establish a usable correction. See Review details for the reason.' :
        payload.feedback_source === 'qwen_text' ? 'No clear adjustment was found in this attempt. Keep practising the complete sign.' :
        payload.outcome === 'within_range' ? 'Nice work! Your handshape and movement were within the reference range for the visual features we could assess. Try it once more to build consistency.'
        : 'Detailed comparison unavailable for some components.')};
    const item = catalog?.signs.find(sign => sign.label === target);
    if (!clip?.size || (!payload.focus && !payload.review?.available)) return;
    clearReview();
    reviewUrl = URL.createObjectURL(clip);
    const review = payload.review || {
      available: true, guide_available: Boolean(focus.overlay), frames: [], timestamps: [],
      errors: focus.overlay ? [{component: focus.component, hand: focus.hand,
        start_time: focus.learner_window?.[0] || 0, end_time: focus.learner_window?.[1] || 1}] : [],
      guide: focus.overlay,
    };
    reviewState = {focus, target, review, replay: prepareReplay(review), autoSlow: true};
    const learner = $('attempt-review'), correctionVideo = $('correction-video');
    learner.src = reviewUrl;
    if (item?.correction_video_url) correctionVideo.src = `${item.correction_video_url}?${REFERENCE_VERSION}`;
    learner.load(); correctionVideo.load();
    $('correction-heading').textContent = `${name(target)} · ${payload.focus ? 'targeted correction' : 'attempt review'}`;
    $('correction').querySelector('.eyebrow').textContent = payload.focus
      ? (payload.adjustment_count > 1 ? `${payload.adjustment_count} ADJUSTMENTS FOUND` : 'ONE THING TO TRY')
      : 'ATTEMPT REVIEW';
    const statusLabels = {
      try_adjustment: 'Try adjustment',
      within_range: 'Nice work — within range',
      assessment_limited: 'Detailed comparison unavailable',
      tracking_unclear: 'Tracking unclear',
      no_clear_adjustment: 'No clear adjustment found',
    };
    const profileAvailable = payload.range_assessment?.teaching_profile?.available;
    const focusLabel = focus.finger ? ' · finger configuration' : '';
    const statusLabel = payload.analysis?.status === 'feedback_rejected' && payload.outcome === 'assessment_limited'
      ? 'Feedback needs review' : statusLabels[payload.outcome] || 'Review result';
    $('correction-status').textContent = `${statusLabel}${focusLabel}`;
    $('correction-phase').textContent = focus.hand ? `${name(focus.hand)} hand · ${focus.phase}` : 'Attempt analysis';
    $('correction-message').textContent = focus.message || (profileAvailable
      ? 'Follow the highlighted requirement, then try the sign again.'
      : 'Detailed comparison unavailable for some components.');
    $('correction-progress').textContent = progressNote;
    $('correction-full').textContent = 'View full attempt';
    $('correction-slow').textContent = 'Turn off error slow motion';
    $('correction').hidden = false;
    let selector = $('finding-selector');
    if (!selector) {
      selector = document.createElement('div'); selector.id = 'learning-finding-selector';
      selector.setAttribute('role', 'group'); selector.setAttribute('aria-label', 'Supported corrections');
      $('correction-message').before(selector);
    }
    selector.replaceChildren();
    const choices = payload.findings || [];
    const initialLimit = payload.initial_finding_limit || 3;
    let expanded = Boolean(payload.show_all_findings) || choices.findIndex(item => item.id === payload.selected_finding_id) >= initialLimit;
    const choiceButtons = [];
    for (const [index, finding] of choices.entries()) {
      const button = document.createElement('button'); button.type = 'button';
      const featureLabel = {finger_extension: 'finger shape', finger_spacing: 'finger spacing', thumb_contact: 'thumb position', hand_location: 'hand position', movement_extent: 'movement size', movement_direction: 'movement direction'}[finding.focus.feature] || 'adjustment';
      button.textContent = finding.focus.fingers?.length > 1
        ? `${name(finding.focus.hand)} hand: ${finding.focus.fingers.map(finger => finger === 'pinky' ? 'little' : finger).join(', ')} fingers`
        : `${name(finding.focus.hand)} ${finding.focus.finger === 'pinky' ? 'little finger' : finding.focus.finger || 'hand'}: ${featureLabel}`;
      if (finding.focus.feature === 'finger_coordination') {
        button.textContent = `${name(finding.focus.hand)} hand: thumb + ${finding.focus.related_finger} (instead of ${finding.focus.observed_finger})`;
      }
      button.setAttribute('aria-pressed', String(finding.id === payload.selected_finding_id));
      button.hidden = !expanded && index >= initialLimit && finding.id !== payload.selected_finding_id;
      button.addEventListener('click', () => {
        const next = {...payload, focus: finding.focus, selected_finding_id: finding.id, show_all_findings: expanded,
          review: {...payload.review, guide: finding.guide, errors: finding.errors, guide_available: true}};
        $('result-note').textContent = finding.focus.message;
        showCorrectionReview(target, next, clip, '', true);
      });
      selector.append(button);
      choiceButtons.push(button);
    }
    if (choices.length > initialLimit) {
      const more = document.createElement('button'); more.type = 'button'; more.dataset.action = 'more-corrections';
      const updateMore = () => { const remaining = choices.filter((item,index) => index >= initialLimit && item.id !== payload.selected_finding_id).length; more.textContent = expanded ? 'Show fewer corrections' : `Show additional corrections (${remaining})`; more.setAttribute('aria-expanded', String(expanded)); };
      updateMore();
      more.addEventListener('click', () => {
        expanded = !expanded;
        choiceButtons.forEach((button,index) => { button.hidden = !expanded && index >= initialLimit && choices[index].id !== payload.selected_finding_id; });
        updateMore();
      });
      selector.append(more);
    }
    selector.hidden = (payload.findings || []).length < 2;
    const ready = () => { setupOverlay(); playReviewWindow(!selectedOnly); };
    learner.addEventListener('loadedmetadata', ready, {once: true});
    if (learner.readyState >= 1) ready();
  }

  function feedback(payload, clip) {
    retryAllowed = payload.vlm_assessment?.status === 'unavailable';
    const target = name(payload.target);
    if (payload.state === 'tracking') {
      result('Couldn’t see the sign clearly', 'Face the camera and keep your shoulders and signing hands visible throughout the attempt.');
    } else if (payload.state === 'no_movement') {
      result('No clear signing movement detected', 'Wait for “Sign now”, then perform the whole sign once before finishing.');
    } else if (payload.state === 'uncertain') {
      result('No confident match', 'The model wasn’t sure what it saw, so it didn’t score the attempt. Try again from the front.');
    } else if (payload.state === 'different_sign') {
      result('Another sign was a closer match', `You chose ${target}. The model’s closest accepted match was ${name(payload.recognised)}. Review the selected sign and try again.`);
    } else if (payload.state === 'no_reference') {
      result(`Recognised as ${target}`, 'There aren’t usable comparison examples for this sign yet, so no similarity scores are shown.');
    } else if (payload.state === 'assessed') {
      const retryProgress = progressText(target, payload);
      const focusText = payload.focus?.message || retryProgress || payload.analysis?.feedback_message ||
        (payload.outcome === 'tracking_unclear' ? 'Tracking unclear for this detail. Keep your signing hand fully visible and try again.' :
         payload.outcome === 'assessment_limited' ? 'The analysis could not establish a usable correction. See Review details for the reason.' :
         payload.feedback_source === 'qwen_text' ? 'No clear adjustment was found in this attempt. Keep practising the complete sign.' :
        (payload.outcome === 'within_range' ? 'Nice work! Your handshape and movement were within the reference range for the visual features we could assess. Try it once more to build consistency.' :
         payload.outcome === 'assessment_limited' ? 'Detailed comparison is unavailable because the reference or tracking evidence was insufficient.' :
         'Try the highlighted adjustment, then record another attempt.'));
      result(`Your attempt at ${target}`, focusText);
      const visual = payload.vlm_assessment || {};
      $('review-source').hidden = false;
      $('retry-review').textContent = 'Retry Qwen analysis (new API request)';
      $('review-source').textContent = payload.feedback_source === 'qwen_text'
        ? visual.status === 'feedback_rejected' ? 'Qwen responded - feedback needs review' : 'Feedback from Qwen'
        : 'Qwen analysis unavailable - showing local landmark feedback.';
      if (visual.status === 'unavailable' && visual.response_received) {
        $('review-source').textContent = `Qwen responded, but its answer could not be used.${payload.focus ? ' Showing landmark-based feedback.' : ''}`;
      }
      let exportButton = $('export-analysis');
      if (!exportButton) {
        exportButton = document.createElement('button'); exportButton.type = 'button';
        exportButton.id = 'learning-export-analysis'; exportButton.textContent = 'Export analysis details';
        $('review-diagnostics').after(exportButton);
        exportButton.addEventListener('click', () => {
          if (!retainedAttempt?.analysis) return;
          const url = URL.createObjectURL(new Blob([JSON.stringify(retainedAttempt.analysis, null, 2)], {type: 'application/json'}));
          const link = document.createElement('a'); link.href = url; link.download = 'landmark-analysis.json'; link.click();
          setTimeout(() => URL.revokeObjectURL(url), 1000);
        });
      }
      exportButton.hidden = payload.analysis?.mode !== 'text';
      $('review-diagnostics').hidden = false;
      const rejected = (visual.rejected_findings || []).map(item => `${item.finger || 'finding'}: ${item.reason}`).join('; ');
      $('review-diagnostics-text').textContent = [
        `Review: ${visual.status || 'disabled'}.`, visual.model ? `Model: ${visual.model}.` : '',
        visual.reason || '', rejected ? `Evidence checks: ${rejected}.` : '',
        visual.feedback_diagnostics ? `Feedback accepted: ${visual.feedback_diagnostics.accepted}; withheld: ${visual.feedback_diagnostics.rejected}.` : '',
        visual.feedback_diagnostics?.returned !== undefined ? `Returned: ${visual.feedback_diagnostics.returned}; validated: ${visual.feedback_diagnostics.validated}; grouped: ${visual.feedback_diagnostics.grouped}; initially shown: ${visual.feedback_diagnostics.initially_displayed}; additional available: ${visual.feedback_diagnostics.additional_available}.` : '',
        visual.attempts ? `API attempts: ${visual.attempts}.` : '',
        visual.finish_reason ? `Finish reason: ${visual.finish_reason}.` : '',
        visual.output_token_limit ? `Output limit: ${visual.output_token_limit} tokens.` : '',
        visual.input_transmission ? `Request limit: ${Math.round(visual.input_transmission.request_limit_bytes / 1024)} KiB. All components retained; ${visual.input_transmission.trace_samples} trajectory samples per component. Repeated signer detail compacted; full evidence is in the export.` : '',
        visual.output_limit_policy === 'provider_default' ? 'No application token cap; provider limits apply.' : '',
        visual.parse_error ? `Response error: ${visual.parse_error}.` : '',
        visual.usage && Object.keys(visual.usage).length ? `Provider-reported tokens: ${JSON.stringify(visual.usage)}.` :
          visual.response_received ? 'Provider token usage was not returned; usage is unknown.' : '',
      ].filter(Boolean).join(' ');
      if (visual.response_text) {
        const response = document.createElement('details');
        const title = document.createElement('summary'); title.textContent = 'Returned AI response (unverified)';
        const body = document.createElement('pre'); body.style.whiteSpace = 'pre-wrap';
        body.textContent = visual.response_text;
        response.append(title, body); $('review-evidence').append(response);
      }
      for (const item of payload.inspection_summary || []) {
        const line = document.createElement('p');
        line.textContent = `Qwen inspected: ${item.hand} ${item.component}: ${item.status}.`;
        $('review-evidence').append(line);
      }
      for (const finding of payload.findings || []) {
        const line = document.createElement('p');
        line.textContent = `${finding.focus.message} (${finding.id === payload.selected_finding_id ? 'Selected' : 'Supported; selectable above'})`;
        $('review-evidence').append(line);
      }
      for (const check of visual.validation || []) {
        const detail = document.createElement('details');
        const title = document.createElement('summary');
        const finger = check.finger === 'pinky' ? 'little finger' : check.finger;
        const label = {evidence_link_invalid: 'Evidence link needs correction', instruction_inconsistent: 'Instruction needs correction', numerical_claim_invalid: 'Numerical claim inconsistent', conflicting_findings: 'Conflicting advice', tracking_unclear: 'Tracking unclear', measurement_contradiction: 'Adjustment opposes measurements', measurement_unclear: 'Adjustment direction unclear', measurement_ambiguous: 'Different joints need different adjustments', non_signing_interval: 'Outside the signing action', coordination_underspecified: 'No finger substitution specified'}[check.error_code] ||
          {model_assessment: 'Qwen model assessment', grouped: 'Grouped with related correction', duplicate: 'Duplicate adjustment', supported: 'Supported', contradicted: 'Contradicting evidence', not_established: 'Could not verify', tracking_unclear: 'Tracking unclear', supporting: 'Supported', contradicting: 'Contradicting evidence', unclear: 'Could not verify'}[check.status] || 'Could not verify';
        title.textContent = `${name(check.hand)} ${finger || (check.feature || 'detail').replaceAll('_', ' ')} · ${label}`;
        const observation = document.createElement('p');
        observation.textContent = `Observed: ${(check.observed_state || 'unspecified').replaceAll('_', ' ')}. Intended: ${(check.expected_state || 'unspecified').replaceAll('_', ' ')}. ${check.difference || ''}`;
        const explanation = document.createElement('p'); explanation.textContent = check.summary || check.reason;
        if (check.source === 'local') explanation.textContent = `Local measurement check (not Qwen analysis). ${explanation.textContent}`;
        const advice = document.createElement('p'); advice.textContent = `Proposed advice: ${check.instruction || 'None'}`;
        detail.append(title, observation, explanation, advice);
        if (check.displayed_instruction && check.displayed_instruction !== check.instruction) {
          const normalized = document.createElement('p'); normalized.textContent = `Displayed advice: ${check.displayed_instruction}`; detail.append(normalized);
        }
        for (const note of check.evidence_resolution || []) {
          const line = document.createElement('p'); line.textContent = note; detail.append(line);
        }
        for (const note of check.instruction_checks || []) {
          const line = document.createElement('p'); line.textContent = note; detail.append(line);
        }
        if (check.direction_check) {
          const direction = document.createElement('pre'); direction.style.whiteSpace = 'pre-wrap';
          direction.textContent = JSON.stringify(check.direction_check, null, 2); detail.append(direction);
        }
        if (check.frames?.length) {
          const measurements = document.createElement('pre'); measurements.style.whiteSpace = 'pre-wrap';
          const selected = [check.frames[0], check.frames.find(frame => frame.supports) || check.frames.find(frame => frame.contradicts), check.frames.at(-1)].filter(Boolean);
          measurements.textContent = JSON.stringify({units: check.units, tracking_coverage: check.coverage,
            example_moments: [...new Map(selected.map(frame => [frame.learner_frame, frame])).values()]}, null, 2);
          detail.append(measurements);
        }
        $('review-evidence').append(detail);
      }
      const metrics = [['overall', 'Overall similarity', 'Similarity to the closest recorded example.'],
        ['movement', 'Movement', 'The path traced by your hands.'],
        ['location', 'Hand location', 'Where your hands were relative to your shoulders.'],
        ['handshape', 'Handshape', 'The shape made by your fingers.']];
      for (const [key, title, detail] of metrics) {
        const score = payload.similarity[key];
        const level = {close: 'Close match', partial: 'Some similarity', different: 'Different from example'}[payload.bands[key]];
        const card = document.createElement('div'); card.className = 'learning-metric';
        const heading = document.createElement('h4'); heading.textContent = title;
        const value = document.createElement('strong'); value.textContent = `${Math.round(score * 100)}/100`;
        const meter = document.createElement('meter'); meter.min = 0; meter.max = 100; meter.value = score * 100;
        meter.setAttribute('aria-label', `${title} similarity out of 100`);
        const caption = document.createElement('p'); caption.textContent = level;
        const description = document.createElement('small'); description.textContent = detail;
        card.append(heading, value, meter, caption, description);
        $('metrics').append(card);
      }
      $('score-details-body').append($('metrics'));
      $('metrics').hidden = $('score-note').hidden = false;
      $('score-details').hidden = false;
      showCorrectionReview(payload.target, payload, clip, retryProgress);
    } else {
      result('Practice feedback unavailable', 'Try another attempt.');
    }
  }

  async function submit(state, clip) {
    retainedAttempt = {target: state.target, clip, retryId: state.retryId};
    const controller = state.controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 150000);
    const reviewId = crypto.randomUUID();
    const progressController = state.progressController = new AbortController();
    $('review-request-status').textContent = 'Preparing your recorded attempt for review…';
    const poll = async () => {
      if (attempt !== state || controller.signal.aborted) return;
      try {
        const response = await fetch(`/api/learning/progress/${reviewId}`, {
          cache: 'no-store', signal: progressController.signal,
        });
        if (response.ok) {
          const event = await response.json();
          if (attempt === state && event.status !== 'finished') {
            $('review-request-status').textContent = event.message || 'Reviewing your attempt…';
            status(event.message || 'Reviewing your attempt…');
          }
        }
      } catch { /* The main request remains authoritative if progress is unavailable. */ }
      if (attempt === state && !progressController.signal.aborted) state.progressTimer = setTimeout(poll, 750);
    };
    state.progressTimer = setTimeout(poll, 500);
    try {
      if (!clip.size) throw new Error('The recording was empty. Try the full countdown and capture.');
      const url = state.retryId ? `/api/learning/retry/${encodeURIComponent(state.retryId)}` : `/api/learning/assess/${encodeURIComponent(state.target)}`;
      const response = await fetch(url, {
        method: 'POST', headers: {'Content-Type': state.retryId ? 'application/json' : clip.type, 'X-Review-Id': reviewId},
        body: state.retryId ? undefined : clip, signal: controller.signal,
      });
      // A crashed worker or reverse proxy can return plain text/HTML instead
      // of JSON. Parse defensively so the learner sees a useful HTTP error.
      const responseText = await response.text();
      let payload;
      try { payload = responseText ? JSON.parse(responseText) : {}; }
      catch { throw new Error(response.ok ? 'The server returned an invalid response.' : `Server error (${response.status}).`); }
      if (!response.ok) throw new Error(payload.detail || 'The attempt couldn’t be processed.');
      if (attempt === state) {
        retainedAttempt.retryId = payload.analysis_retry_id || null;
        retainedAttempt.analysis = payload.analysis || payload.vlm_assessment;
        feedback(payload, clip);
      }
    } catch (error) {
      if (attempt === state) retryAllowed = true;
      if (attempt === state) result('Couldn’t assess this attempt', error.name === 'AbortError' ? 'Processing timed out. Please try again.' : error.message);
    } finally {
      clearTimeout(timeout);
      clearTimeout(state.progressTimer);
      progressController.abort();
      if (attempt === state) $('review-request-status').textContent = '';
      if (attempt === state) { attempt = null; phase = 'idle'; controls(); readyStatus(); }
    }
  }

  select.addEventListener('change', () => {
    retainedAttempt = null; retryAllowed = false;
    progressByTarget.clear();
    result('Ready when you are', 'Your feedback will appear after your attempt.');
    showReference(); controls(); readyStatus();
  });
  reference.addEventListener('error', () => {
    if (!active || !reference.getAttribute('src')) return;
    showReferencePlaceholder('Reference video unavailable', 'You can still practise this sign.');
  });
  $('start').addEventListener('click', startCamera);
  $('retry-review').addEventListener('click', () => {
    if (!active || phase !== 'idle' || !retainedAttempt || !retryAllowed) return;
    const state = {target: retainedAttempt.target, chunks: [], retryId: retainedAttempt.retryId};
    const clip = retainedAttempt.clip;
    attempt = state; phase = 'processing'; controls();
    status('Retrying analysis of the same attempt…');
    void submit(state, clip);
  });
  $('record').addEventListener('click', record);
  $('finish').addEventListener('click', finish);
  $('cancel').addEventListener('click', () => {
    cancelAttempt(); result('Attempt cancelled', 'Record another attempt when you’re ready.'); readyStatus();
  });
  $('stop').addEventListener('click', stopCamera);
  $('correction-loop').addEventListener('click', playReviewWindow);
  $('correction-full').addEventListener('click', showFullReview);
  $('correction-slow').addEventListener('click', () => {
    if (!reviewState) return;
    reviewState.autoSlow = !reviewState.autoSlow;
    $('correction-slow').textContent = reviewState.autoSlow ? 'Turn off error slow motion' : 'Turn on error slow motion';
    updateGuidedPlayback($('attempt-review').currentTime);
  });
  for (const event of ['seeked', 'loadeddata', 'pause']) $('attempt-review').addEventListener(event, () => {
    updateGuidedPlayback($('attempt-review').currentTime);
    drawOverlay();
  });
  $('correction-guide').addEventListener('change', drawOverlay);
  $('correction-next').addEventListener('click', () => {
    $('correction-message').focus?.();
    status(stream ? 'Camera ready. Record another attempt when you’re ready.' : 'Start your camera to try the correction.');
    if (stream) $('record').focus();
  });
  return {
    open() { active = true; controls(); showReference(); readyStatus(); void loadCatalog(); },
    close() { active = false; retainedAttempt = null; retryAllowed = false; stopCamera(); clearReview(); showReference(); },
    pause() { if (active) { stopCamera(); reference.pause(); } },
  };
}
