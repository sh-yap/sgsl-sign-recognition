// Contract shared with the frozen tensors: pose, anatomical left hand, right hand.
// Mirror the display with CSS only; never flip coordinates or swap hands here.
export function packLandmarks(results) {
  const frame = Array.from({ length: 75 }, () => [0, 0, 0, 0]);
  for (const [points, offset, count, isPose] of [
    [results.poseLandmarks, 0, 33, true],
    [results.leftHandLandmarks, 33, 21, false],
    [results.rightHandLandmarks, 54, 21, false],
  ]) {
    points?.slice(0, count).forEach((point, index) => {
      const confidence = isPose ? (point.visibility ?? 0) : 1;
      if ([point.x, point.y, point.z, confidence].every(Number.isFinite) && confidence > 0) {
        frame[offset + index] = [point.x, point.y, point.z, Math.min(1, confidence)];
      }
    });
  }
  return frame;
}
