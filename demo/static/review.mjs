// Pure replay helpers: calculated once per attempt, independent of render rate.
export function visible(point, confidence = .5) {
  return Array.isArray(point) && Number.isFinite(point[0]) && Number.isFinite(point[1]) &&
    point[0] >= 0 && point[0] <= 1 && point[1] >= 0 && point[1] <= 1 &&
    (point.length < 3 || point[2] >= confidence);
}

export function frameIndex(timestamps, time) {
  let low = 0, high = timestamps.length - 1;
  while (low <= high) {
    const mid = (low + high) >> 1;
    if (timestamps[mid] <= time + .0001) low = mid + 1;
    else high = mid - 1;
  }
  return Math.max(0, high);
}

export function stableArms(frames) {
  const result = {};
  for (const hand of ['left', 'right']) {
    const votes = [0, 0];
    for (const frame of frames || []) {
      const wrist = frame.hands?.[hand]?.[0];
      const a = frame.pose?.[15], b = frame.pose?.[16];
      if (!visible(wrist) || !visible(a) || !visible(b)) continue;
      const distance = point => Math.hypot(point[0] - wrist[0], point[1] - wrist[1]);
      const da = distance(a), db = distance(b);
      if (Math.min(da, db) > .1 || Math.abs(da - db) < .04) continue;
      votes[da < db ? 0 : 1] += 1;
    }
    const total = votes[0] + votes[1];
    result[hand] = total >= 3 && Math.max(...votes) / total >= .8
      ? (votes[0] > votes[1] ? [11, 13, 15] : [12, 14, 16]) : null;
  }
  if (result.left && result.right && result.left[2] === result.right[2]) {
    result.left = result.right = null;
  }
  return result;
}

export function prepareReplay(review) {
  const timestamps = review.timestamps || [];
  const duration = timestamps.at(-1) || 0;
  const errors = (review.errors || []).map(error => ({...error,
    start: error.start_seconds ?? error.start_time * duration,
    end: error.end_seconds ?? error.end_time * duration,
  }));
  const samples = (review.guide?.samples || []).map(sample => ({...sample,
    time: timestamps[sample.learner_frame] ?? sample.learner_time * duration,
  })).filter(sample => Number.isFinite(sample.time));
  const arms = stableArms(review.frames);
  const frames = (review.frames || []).map(frame => ({...frame, pose: [...(frame.pose || [])]}));
  // Suppress isolated pose jumps; smooth only nearby, already valid samples.
  // Never interpolate a missing limb or carry its old position into later frames.
  for (const indices of [[11, 13, 15], [12, 14, 16]]) {
    for (let i = 0; i < frames.length; i += 1) {
      for (const joint of indices) {
        const point = review.frames[i]?.pose?.[joint];
        if (!visible(point)) { frames[i].pose[joint] = null; continue; }
        const neighbours = [i - 1, i + 1].filter(index => index >= 0 && index < frames.length &&
          Math.abs(timestamps[index] - timestamps[i]) <= .1 && visible(review.frames[index]?.pose?.[joint]));
        const distance = index => Math.hypot(point[0] - review.frames[index].pose[joint][0],
          point[1] - review.frames[index].pose[joint][1]);
        if (neighbours.length === 2 && neighbours.every(index => distance(index) > .12)) {
          frames[i].pose[joint] = null; continue;
        }
        const nearby = neighbours.filter(index => distance(index) < .06).map(index => review.frames[index].pose[joint]);
        if (nearby.length === 2) {
          const median = axis => [point[axis], ...nearby.map(item => item[axis])].sort((a, b) => a - b)[1];
          frames[i].pose[joint] = [median(0), median(1), point[2]];
        }
      }
    }
  }
  // Whole-gesture metrics can span the entire attempt. Slow only a short
  // inspection window around their strongest evidence, never that whole span.
  const slowWindows = errors.map(error => {
    const evidence = samples.filter(sample => sample.time >= error.start && sample.time <= error.end);
    const peak = evidence.reduce((best, sample) => !best || sample.error > best.error ? sample : best, null);
    const centre = peak?.time ?? (error.start + error.end) / 2;
    return {start: Math.max(error.start, centre - .35), end: Math.min(error.end, centre + .35)};
  });
  return {timestamps, duration, errors, slowWindows, samples, arms, frames};
}

export function sampleAt(samples, time) {
  let best = null;
  for (const sample of samples) {
    if (!best || Math.abs(sample.time - time) < Math.abs(best.time - time)) best = sample;
  }
  // Never bridge a missing section or reuse a stale correction.
  return best && Math.abs(best.time - time) <= .1 ? best : null;
}

export function automaticRate(time, errors, normalRate = 1) {
  return errors.some(error => time >= error.start && time <= error.end)
    ? .25 : normalRate;
}
