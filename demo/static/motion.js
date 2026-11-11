// Heuristic gesture boundaries, not a learned sign/background classifier.
// Coordinates are relative to the shoulders; changing tracker visibility is
// not counted as motion. Reset after every result and require a quiet pause.
export class MotionGate {
  constructor() { this.reset(); }
  reset() {
    this.phase = 'settling'; this.previous = null;
    this.quietSince = null; this.highSince = null; this.lastMotion = null;
  }
  sample(results, now) {
    const pose = results.poseLandmarks;
    const shoulders = pose?.[11]?.visibility >= .5 && pose?.[12]?.visibility >= .5;
    const scale = shoulders ? Math.hypot(pose[11].x - pose[12].x, pose[11].y - pose[12].y) : 0;
    const valid = shoulders && scale > .06;
    const center = valid ? [(pose[11].x + pose[12].x) / 2, (pose[11].y + pose[12].y) / 2] : [0, 0];
    const hands = [results.leftHandLandmarks, results.rightHandLandmarks].map(points =>
      valid && points?.length === 21 ? points.map(p => [(p.x - center[0]) / scale, (p.y - center[1]) / scale]) : null);
    const dt = this.previous ? (now - this.previous.now) / 1000 : 0;
    const speeds = [];
    if (valid && dt > .02 && dt < .4) hands.forEach((hand, side) => {
      const prior = this.previous.hands[side];
      if (hand && prior) speeds.push(hand.reduce((sum, p, i) => sum + Math.hypot(p[0] - prior[i][0], p[1] - prior[i][1]), 0) / 21 / dt);
    });
    const speed = Math.max(0, ...speeds);
    this.previous = {hands, now};
    if (this.phase === 'settling') {
      if (!valid || speed > .12) this.quietSince = null;
      else this.quietSince ??= now;
      if (this.quietSince !== null && now - this.quietSince >= 700) {
        this.phase = 'ready'; return 'ready';
      }
    } else if (this.phase === 'ready') {
      if (valid && speed > .25) this.highSince ??= now;
      else this.highSince = null;
      if (this.highSince !== null && now - this.highSince >= 160) {
        this.phase = 'signing'; this.started = now; this.lastMotion = now; return 'start';
      }
    } else if (this.phase === 'signing') {
      if (valid && speed > .12) this.lastMotion = now;
      if (now - this.started >= 1400 && now - this.lastMotion >= 700) {
        this.phase = 'waiting'; return 'finish';
      }
    }
    return null;
  }
}

export function packHolistic(results) {
  const frames = Array.from({length: 75}, () => [0, 0, 0, 0]);
  for (const [points, offset, pose] of [[results.poseLandmarks, 0, true],
    [results.leftHandLandmarks, 33, false], [results.rightHandLandmarks, 54, false]]) {
    points?.slice(0, pose ? 33 : 21).forEach((p, i) => {
      frames[offset + i] = [p.x, p.y, p.z, pose ? (p.visibility ?? 0) : 1];
    });
  }
  return frames;
}
