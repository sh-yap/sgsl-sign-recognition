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

export function createLearning() {
  const preview = $('video'), reference = $('reference-video'), select = $('sign');
  let active = false, catalog = null, loading = null, catalogFailed = false;
  let stream = null, phase = 'idle', epoch = 0, attempt = null;

  function status(message) {
    $('status').textContent = message;
  }

  function result(title, detail) {
    $('result-title').textContent = title;
    $('result-note').textContent = detail;
    $('metrics').replaceChildren();
    $('metrics').hidden = $('score-note').hidden = true;
  }

  function controls() {
    const busy = phase !== 'idle';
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
      state.chunks.length = 0;
      if (state.recorder?.state && state.recorder.state !== 'inactive') state.recorder.stop();
    }
    phase = 'idle'; $('countdown').hidden = true;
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

  function feedback(payload) {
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
      result(`Your attempt at ${target}`, `Compared with ${payload.examples_compared} usable front-facing ${payload.examples_compared === 1 ? 'example' : 'examples'}. These scores describe the closest example.`);
      const metrics = [['overall', 'Overall match', 'Average of the three comparisons.'],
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
      $('metrics').hidden = $('score-note').hidden = false;
    } else {
      result('Practice feedback unavailable', 'Try another attempt.');
    }
  }

  async function submit(state, clip) {
    const controller = state.controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 60000);
    try {
      if (!clip.size) throw new Error('The recording was empty. Try the full countdown and capture.');
      const response = await fetch(`/api/learning/assess/${encodeURIComponent(state.target)}`, {
        method: 'POST', headers: {'Content-Type': clip.type}, body: clip, signal: controller.signal,
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || 'The attempt couldn’t be processed.');
      if (attempt === state) feedback(payload);
    } catch (error) {
      if (attempt === state) result('Couldn’t assess this attempt', error.name === 'AbortError' ? 'Processing timed out. Please try again.' : error.message);
    } finally {
      clearTimeout(timeout);
      if (attempt === state) { attempt = null; phase = 'idle'; controls(); readyStatus(); }
    }
  }

  select.addEventListener('change', () => {
    result('Ready when you are', 'Your feedback will appear after your attempt.');
    showReference(); controls(); readyStatus();
  });
  reference.addEventListener('error', () => {
    if (!active || !reference.getAttribute('src')) return;
    showReferencePlaceholder('Reference video unavailable', 'You can still practise this sign.');
  });
  $('start').addEventListener('click', startCamera);
  $('record').addEventListener('click', record);
  $('finish').addEventListener('click', finish);
  $('cancel').addEventListener('click', () => {
    cancelAttempt(); result('Attempt cancelled', 'Record another attempt when you’re ready.'); readyStatus();
  });
  $('stop').addEventListener('click', stopCamera);
  return {
    open() { active = true; controls(); showReference(); readyStatus(); void loadCatalog(); },
    close() { active = false; stopCamera(); showReference(); },
    pause() { if (active) { stopCamera(); reference.pause(); } },
  };
}
