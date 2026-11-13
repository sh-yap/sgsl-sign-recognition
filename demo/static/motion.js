// Pack browser Holistic body/hand landmarks for ASL inference.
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
