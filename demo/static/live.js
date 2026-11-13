// Continuous, backpressured camera transport. At most one frame is outstanding;
// slow inference never pauses the preview or builds a queue of stale frames.
export class LiveChannel {
  constructor({language, video, onMessage, onError}) {
    Object.assign(this, {language, video, onMessage, onError});
    this.closed = false; this.ready = false; this.pending = false;
    this.canvas = document.createElement('canvas');
    this.context = this.canvas.getContext('2d');
  }
  start() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    this.socket = new WebSocket(`${protocol}//${location.host}/api/live?language=${this.language}`);
    this.socket.onmessage = event => {
      if (this.closed) return;
      clearTimeout(this.deadline); this.pending = false;
      try {
        const result = JSON.parse(event.data);
        if (result.type === 'error') throw new Error(result.message);
        if (result.language && result.language !== this.language) throw new Error('Live recognition returned the wrong language.');
        if (result.type === 'ready') this.ready = true;
        this.onMessage(result);
        if (this.language === 'sgsl') this.scheduleImage();
      } catch (error) { this.fail(error.message); }
    };
    this.socket.onerror = () => this.fail('Could not connect to live recognition. Check the local server, then resume live.');
    this.socket.onclose = () => { if (!this.closed) this.fail('Live recognition disconnected. Resume live to reconnect.'); };
    this.deadline = setTimeout(() => this.fail('Live recognition did not connect. Check the local server.'), 12000);
  }
  scheduleImage() {
    clearTimeout(this.timer);
    if (!this.closed) this.timer = setTimeout(() => void this.sendImage(), Math.max(0, 80 - (performance.now() - (this.lastSent || 0))));
  }
  async sendImage() {
    if (this.closed || !this.ready || this.pending) return;
    if (this.video.readyState < 2 || !this.video.videoWidth) { this.scheduleImage(); return; }
    const width = Math.min(640, this.video.videoWidth);
    const height = Math.max(32, Math.round(this.video.videoHeight * width / this.video.videoWidth));
    if (this.canvas.width !== width || this.canvas.height !== height) { this.canvas.width = width; this.canvas.height = height; }
    const timestamp = performance.now();
    this.context.drawImage(this.video, 0, 0, width, height);
    try {
      const blob = await new Promise(resolve => this.canvas.toBlob(resolve, 'image/jpeg', .82));
      if (!blob) throw new Error('The camera frame could not be read.');
      const pixels = new Uint8Array(await blob.arrayBuffer());
      if (this.closed) return;
      const packet = new Uint8Array(8 + pixels.length);
      new DataView(packet.buffer).setFloat64(0, timestamp, true); packet.set(pixels, 8);
      this.send(packet);
    } catch (error) { this.fail(error.message); }
  }
  sendLandmarks(frame, timestamp) {
    if (this.language !== 'asl' || this.closed || !this.ready || this.pending) return;
    this.send(JSON.stringify({timestamp_ms: timestamp, frame}));
  }
  send(value) {
    if (this.closed || this.pending || this.socket?.readyState !== WebSocket.OPEN) return;
    this.pending = true; this.lastSent = performance.now();
    this.socket.send(value);
    this.deadline = setTimeout(() => this.fail('Live processing stopped responding. Resume live to reconnect.'), 12000);
  }
  fail(message) {
    if (this.closed) return;
    this.stop(); this.onError(message);
  }
  stop() {
    this.closed = true; this.ready = false;
    clearTimeout(this.timer); clearTimeout(this.deadline);
    if (this.socket) {
      this.socket.onmessage = this.socket.onclose = this.socket.onerror = null;
      try { this.socket.close(); } catch (_) { /* An already-closed socket needs no cleanup. */ }
    }
    this.canvas.width = this.canvas.height = 0;
  }
}
