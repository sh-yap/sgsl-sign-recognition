import test from 'node:test';
import assert from 'node:assert/strict';
import {visible, frameIndex, stableArms, prepareReplay, sampleAt, automaticRate} from './static/review.mjs';

function frame(swap = false, missing = false) {
  const pose = Array(33).fill(null);
  pose[15] = [.2, .5, .9]; pose[16] = [.8, .5, .9];
  return {pose, hands: {right: missing ? [] : [[swap ? .8 : .2, .5, 1]]}};
}

test('one clip association survives transient reversed or missing hand labels', () => {
  const frames = [...Array.from({length: 10}, () => frame()), frame(true), frame(false, true)];
  assert.deepEqual(stableArms(frames).right, [11, 13, 15]);
  assert.equal(stableArms([frame(), frame(true)]).right, null);
});

test('revisiting a timestamp always selects the same decoded frame without future-frame jitter', () => {
  const times = [0, .033, .071, .102];
  assert.equal(frameIndex(times, .06), 1);
  assert.deepEqual([.06, .102, .06].map(time => frameIndex(times, time)), [1, 3, 1]);
});

test('guide uses decoded frame timestamps rather than video duration fractions', () => {
  const replay = prepareReplay({timestamps: [0, .1, .9, 1.1], frames: [],
    errors: [{start_time: .2, end_time: .8, start_seconds: .1, end_seconds: .9}],
    guide: {samples: [{learner_frame: 2, learner_time: .5}]}});
  assert.equal(replay.samples[0].time, .9);
  assert.equal(replay.errors[0].start, .1);
  assert.equal(sampleAt(replay.samples, .9), replay.samples[0]);
  assert.equal(sampleAt(replay.samples, 1.1), null);
});

test('automatic playback slows only inside the error and recovers afterwards', () => {
  const errors = [{start: 1, end: 2}];
  assert.equal(automaticRate(.5, errors), 1);
  assert.equal(automaticRate(.8, errors), 1);
  assert.equal(automaticRate(1.5, errors), .25);
  assert.equal(automaticRate(2.4, errors), 1);
});

test('whole-clip error does not slow the whole four-second replay', () => {
  const replay = prepareReplay({timestamps: [0, 1, 2, 3, 4], frames: [],
    errors: [{start_seconds: 0, end_seconds: 4}], guide: {samples: []}});
  assert.ok(replay.slowWindows[0].end - replay.slowWindows[0].start <= .71);
  assert.deepEqual([0, 1, 2, 3, 4].map(time => automaticRate(time, replay.slowWindows)), [1, 1, .25, 1, 1]);
});

test('neutral shoulder and arm tracks remain available without either hand detected', () => {
  const pose = Array(33).fill(null);
  for (const index of [11, 12, 13, 14, 15, 16]) pose[index] = [.4, .4, .9];
  const replay = prepareReplay({timestamps: [0, .033, .066],
    frames: Array.from({length: 3}, () => ({pose, hands: {}}))});
  assert.equal(replay.arms.left, null);
  for (const frame of replay.frames) for (const index of [11, 12, 13, 14, 15, 16]) assert.ok(visible(frame.pose[index]));
});

test('invalid and offscreen landmarks are not drawable', () => {
  for (const point of [null, [NaN, .2], [-.1, .2], [.2, 1.1], [.2, .2, .2]]) assert.equal(visible(point), false);
  assert.equal(visible([.2, .3, .8]), true);
});

test('prepared tracks suppress isolated jumps without changing the assessment data', () => {
  const frames = Array.from({length: 5}, () => frame());
  for (const item of frames) {
    item.pose[11] = [.3, .3, .9]; item.pose[13] = [.25, .4, .9];
  }
  frames[2].pose[13] = [.9, .9, .9];
  const review = {timestamps: [0, .033, .066, .099, .132], frames};
  const replay = prepareReplay(review);
  assert.equal(replay.frames[2].pose[13], null);
  assert.deepEqual(review.frames[2].pose[13], [.9, .9, .9]);
  assert.deepEqual(prepareReplay(review), replay);
});
