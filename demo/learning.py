"""Compare one SgSL practice attempt with local, front-view V3 examples."""

from collections import defaultdict
from itertools import combinations
import json
import logging
import os
import warnings
from pathlib import Path

import numpy as np

from demo.inference import BASELINE, ROOT
from demo.v3 import V3_DATASET_FINGERPRINT, v3_bundle_paths
from demo.vlm import teaching_assessor_from_env, VLMUnavailable, VLM_VERSION
from demo.comparison import assess_components, reference_key, VERSION as COMPARISON_VERSION
from demo.landmark_analysis import build_evidence, interpret_findings
from demo.temporal import temporal_alignment
from demo.feedback_contract import finding_rank
from time import monotonic
from uuid import uuid4
from scripts.experiments.sgsl_adaptation_common import read_csv, sha256_file, sha256_value
from demo.runtime_bundle import RUNTIME, runtime_manifest


COUNTDOWN_SECONDS = 2
CAPTURE_SECONDS = 5
BUNDLED_MEDIA = ROOT / 'demo/static/assets/learning'
STEPS = 40
MIN_COVERAGE = .60
METRICS = ('movement', 'location', 'handshape')
CORRECTION_VERSION = 'landmark_text_v7'
RANGE_VERSION = 'landmark_ranges_v1'
OVERLAY_VERSION = 'landmark_overlay_v2'
CORRECTION_MIN_CONFIDENCE = .75
CORRECTION_MIN_RUN = 4
HAND_NAMES = ('left', 'right')
# Heuristic distance scales, in shoulder widths (movement/location) or palm lengths (shape).
SCALES = np.array([.35, .45, .65])
TIPS = (4, 8, 12, 16, 20)
SHAPE_PAIRS = (tuple((0, tip) for tip in TIPS) + tuple(combinations(TIPS, 2))
               + tuple((tip - 3, tip) for tip in TIPS))
SIGNERS = {f'signer_{i:02d}' for i in range(1, 9)}
MIN_RANGE_SIGNERS = 5
RANGE_ACCEPTANCE_TARGET = .875
RANGE_EXPANSIONS = (1.0, 1.25, 1.5, 2.0)
TEACHING_PROFILE_VERSION = 'teaching_profiles_v1'
TEACHING_PROFILE_PATH = ROOT / 'scripts/learning_teaching_profiles.json'
FINGER_NAMES = ('thumb', 'index', 'middle', 'ring', 'pinky')
FINGER_JOINTS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
                 (13, 14, 15, 16), (17, 18, 19, 20))


def describe(raw, aspect):
    """Sample positions, paths and finger geometry without filling missing hands with zeros."""
    indices = np.rint(np.linspace(0, len(raw) - 1, STEPS)).astype(int)
    frames = raw[indices]
    left, right = frames[:, 11], frames[:, 12]
    xy = np.array([aspect, 1.])
    xyz = np.array([aspect, 1., aspect])
    centre = (left[:, :2] + right[:, :2]) / 2
    width = np.linalg.norm((left[:, :2] - right[:, :2]) * xy, axis=1)
    body = (left[:, 3] >= .5) & (right[:, 3] >= .5) & (width >= .03)
    a, b = zip(*SHAPE_PAIRS)
    locations, shapes, visible = [], [], []
    for offset in (33, 54):
        hand = frames[:, offset:offset + 21]
        points = hand[:, :, :3] * xyz
        palm = np.linalg.norm(points[:, 9] - points[:, 0], axis=1)
        valid = body & (hand[:, :, 3] > 0).all(axis=1) & (palm >= .01)
        location = (hand[:, 0, :2] - centre) * xy / np.where(body, width, 1)[:, None]
        shape = np.linalg.norm(points[:, a] - points[:, b], axis=2) / np.where(valid, palm, 1)[:, None]
        locations.append(location)
        shapes.append(shape)
        visible.append(valid)
    return np.stack(locations, axis=1), np.stack(shapes, axis=1), np.stack(visible, axis=1)


def _finger_features(raw, aspect):
    """Return hand-local, scale-normalised finger configuration features.

    Each finger is represented by three explainable values: tip-to-palm
    distance, tip-to-MCP distance and the mean bend angle at PIP/DIP.  The
    values are deliberately hand-local so a camera distance or body pose
    change does not become a finger correction.  Missing landmarks remain
    NaN and are never imputed.
    """
    indices = np.rint(np.linspace(0, len(raw) - 1, STEPS)).astype(int)
    frames = np.asarray(raw)[indices]
    xyz = np.array([aspect, 1., aspect], dtype=np.float32)
    output = np.full((STEPS, 2, 5, 3), np.nan, dtype=np.float32)
    for slot, offset in enumerate((33, 54)):
        hand = frames[:, offset:offset + 21, :3] * xyz
        confidence = frames[:, offset:offset + 21, 3]
        wrist = hand[:, 0]
        palm = np.linalg.norm(hand[:, 9] - wrist, axis=1)
        palm_ok = (palm > .01) & (confidence[:, 0] >= .35)
        for finger, (mcp_i, pip_i, dip_i, tip_i) in enumerate(FINGER_JOINTS):
            points_ok = (confidence[:, [0, mcp_i, pip_i, dip_i, tip_i]] >= .35).all(axis=1) & palm_ok
            tip_palm = np.linalg.norm(hand[:, tip_i] - wrist, axis=1) / np.maximum(palm, .01)
            tip_mcp = np.linalg.norm(hand[:, tip_i] - hand[:, mcp_i], axis=1) / np.maximum(palm, .01)
            v1 = hand[:, mcp_i] - hand[:, pip_i]
            v2 = hand[:, dip_i] - hand[:, pip_i]
            v3 = hand[:, pip_i] - hand[:, dip_i]
            v4 = hand[:, tip_i] - hand[:, dip_i]
            n1 = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
            n2 = np.linalg.norm(v3, axis=1) * np.linalg.norm(v4, axis=1)
            angle_pip = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, axis=1) /
                                                     np.maximum(n1, 1e-6), -1., 1.)))
            angle_dip = np.degrees(np.arccos(np.clip(np.sum(v3 * v4, axis=1) /
                                                     np.maximum(n2, 1e-6), -1., 1.)))
            bend = (angle_pip + angle_dip) / 2.
            values = np.stack((tip_palm, tip_mcp, bend), axis=-1)
            values[~points_ok] = np.nan
            output[:, slot, finger] = values
    return {'indices': indices, 'values': output,
            'valid': np.isfinite(output).all(axis=-1)}


def _profile_requirement_state(requirement):
    state = str(requirement.get('state', '')).strip().lower()
    if state in ('extended', 'open', 'straight'):
        return 'extended'
    if state in ('curled', 'closed', 'bent'):
        return 'curled'
    return None


def _sample_raw(raw):
    indices = np.rint(np.linspace(0, len(raw) - 1, STEPS)).astype(int)
    return raw[indices], indices


def _body_features(raw, aspect):
    """Return explainable body-motion features on the same 40-step timeline."""
    frames, indices = _sample_raw(raw)
    xy = np.array([aspect, 1.], dtype=np.float32)
    pose = frames[:, :33, :2] * xy
    confidence = frames[:, :33, 3]
    shoulders = pose[:, [11, 12]]
    shoulder_ok = (confidence[:, [11, 12]] >= .4).all(axis=1)
    centre = shoulders.mean(axis=1)
    width = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1)
    body_ok = shoulder_ok & (width >= .03)
    centre = np.where(body_ok[:, None], centre, np.nan)
    width = np.where(body_ok, width, np.nan)
    wrists = pose[:, [15, 16]]
    elbows = pose[:, [13, 14]]
    shoulder_points = shoulders
    wrist_ok = confidence[:, [15, 16]] >= .4
    elbow_ok = confidence[:, [13, 14]] >= .4
    wrist_valid = wrist_ok & body_ok[:, None] & np.isfinite(wrists).all(axis=2)
    elbow_valid = elbow_ok & body_ok[:, None] & np.isfinite(elbows).all(axis=2)
    wrist_rel = (wrists - centre[:, None]) / width[:, None, None]
    wrist_rel[~wrist_valid] = np.nan
    elbow_rel = (elbows - centre[:, None]) / width[:, None, None]
    elbow_rel[~elbow_valid] = np.nan

    velocity = np.diff(wrist_rel, axis=0, prepend=wrist_rel[:1])
    velocity[~wrist_valid] = np.nan
    angles = np.full((STEPS, 2), np.nan, dtype=np.float32)
    for slot in range(2):
        vector_a = shoulder_points[:, slot] - elbows[:, slot]
        vector_b = wrists[:, slot] - elbows[:, slot]
        norm_a = np.linalg.norm(vector_a, axis=1)
        norm_b = np.linalg.norm(vector_b, axis=1)
        valid = elbow_valid[:, slot] & wrist_valid[:, slot] & (norm_a > .01) & (norm_b > .01)
        cosine = np.sum(vector_a * vector_b, axis=1) / np.maximum(norm_a * norm_b, 1e-6)
        angles[valid, slot] = np.degrees(np.arccos(np.clip(cosine[valid], -1., 1.)))
    return {
        'indices': indices,
        'wrist': wrist_rel,
        'elbow_rel': elbow_rel,
        'velocity': velocity,
        'elbow': angles,
        'valid': wrist_valid,
        'screen_shoulder': frames[:, [11, 12], :2].copy(),
        'screen_elbow': frames[:, [13, 14], :2].copy(),
        'screen_wrist': frames[:, [15, 16], :2].copy(),
        'screen_valid': (confidence[:, [11, 12]] >= .4).all(axis=1),
    }


def _nan_median(values, axis=0):
    with warnings.catch_warnings(), np.errstate(invalid='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        result = np.nanmedian(values, axis=axis)
    return result


def _nan_mad(values, axis=0):
    median = _nan_median(values, axis=axis)
    with np.errstate(invalid='ignore'):
        return _nan_median(np.abs(values - np.expand_dims(median, axis=axis)), axis=axis)


def _longest_run(mask, minimum=CORRECTION_MIN_RUN):
    indexes = np.flatnonzero(mask)
    if not len(indexes):
        return None
    runs = np.split(indexes, np.flatnonzero(np.diff(indexes) > 1) + 1)
    runs = [run for run in runs if len(run) >= minimum]
    return max(runs, key=len) if runs else None


def _window(indices):
    if indices is None or not len(indices):
        return [0., 1.]
    pad = 2 / max(1, STEPS - 1)
    return [round(float(max(0., indices[0] / (STEPS - 1) - pad)), 4),
            round(float(min(1., indices[-1] / (STEPS - 1) + pad)), 4)]


def _phase(window):
    middle = sum(window) / 2
    return 'beginning' if middle < .34 else 'end' if middle > .66 else 'middle'


def _direction(vector):
    if not np.isfinite(vector).all() or np.linalg.norm(vector) < .02:
        return 'the expected direction'
    x, y = vector
    parts = []
    if abs(x) >= .35 * abs(y): parts.append('right' if x > 0 else 'left')
    if abs(y) >= .35 * abs(x): parts.append('down' if y > 0 else 'up')
    return ' and '.join(parts) if parts else 'the expected direction'


def has_sign_activity(description):
    """Conservative idle check that also allows signs driven mainly by fingers."""
    locations, shapes, visible = description
    for hand in range(2):
        valid = visible[:, hand]
        if valid.sum() < 6:
            continue
        location_range = np.diff(np.percentile(locations[valid, hand], [10, 90], axis=0), axis=0)
        shape_range = np.diff(np.percentile(shapes[valid, hand], [10, 90], axis=0), axis=0)
        if np.linalg.norm(location_range) >= .10 or np.sqrt(np.mean(shape_range ** 2)) >= .12:
            return True
    return False


def centred_paths(locations, visible):
    result = locations.copy()
    for hand in range(2):
        valid = visible[:, hand]
        if valid.any():
            result[:, hand] -= np.median(locations[valid, hand], axis=0)
    return result


def alignment(cost):
    """Banded dynamic time warping: permit local tempo changes with fixed endpoints."""
    size = len(cost)
    accumulated = np.full((size + 1, size + 1), np.inf)
    accumulated[0, 0] = 0.
    steps = np.zeros((size, size), dtype=np.uint8)
    band = size // 5
    for i in range(1, size + 1):
        for j in range(max(1, i - band), min(size, i + band) + 1):
            options = (accumulated[i - 1, j - 1], accumulated[i - 1, j] + .05,
                       accumulated[i, j - 1] + .05)
            move = min(range(3), key=options.__getitem__)
            accumulated[i, j] = cost[i - 1, j - 1] + options[move]
            steps[i - 1, j - 1] = move
    pairs = []
    i = j = size - 1
    while i >= 0 and j >= 0:
        pairs.append((i, j))
        step = steps[i, j]
        i -= step != 2
        j -= step != 1
    return np.asarray(pairs[::-1]).T


def _compare_detail(attempt, example):
    loc_a, shape_a, visible_a = attempt
    loc_b, shape_b, visible_b = example
    expected = visible_b.mean(axis=0) >= MIN_COVERAGE
    if not expected.any() or np.any(visible_a.mean(axis=0)[expected] < MIN_COVERAGE):
        return None
    path_a, path_b = centred_paths(loc_a, visible_a), centred_paths(loc_b, visible_b)

    def distance(a, b, rms=False):
        squared = (a[:, None, expected] - b[None, :, expected]) ** 2
        return np.sqrt(squared.mean(axis=-1) if rms else squared.sum(axis=-1))

    differences = np.stack((distance(path_a, path_b), distance(loc_a, loc_b),
                            distance(shape_a, shape_b, rms=True)), axis=-1)
    valid = visible_a[:, None, expected] & visible_b[None, :, expected]
    # Missing data influences alignment but never becomes a measured pose or a score.
    cost = np.where(valid, np.minimum((differences / SCALES).mean(axis=-1), 3.), 3.).mean(axis=-1)
    i, j = alignment(cost)
    matched = valid[i, j]
    for hand in range(int(expected.sum())):
        seen = matched[:, hand]
        if min(len(np.unique(i[seen])), len(np.unique(j[seen]))) / STEPS < MIN_COVERAGE:
            return None
    distances = differences[i, j]
    scores = np.exp(-(distances * matched[:, :, None]).sum(axis=(0, 1)) / matched.sum() / SCALES)
    return {'scores': scores, 'path_i': i, 'path_j': j, 'matched': matched,
            'expected': expected, 'distances': distances}


def compare(attempt, example):
    detail = _compare_detail(attempt, example)
    return None if detail is None else detail['scores']


def _teaching_alignment(attempt, example, active_hands=()):
    """Align teaching phases using reliably shared hands, never invisible inactive hands.

    Individual proposed features still require their own tracked joints. This
    helper does not change recognition, similarity, or the original compare().
    """
    eligible = np.array([not active_hands or hand in active_hands for hand in HAND_NAMES])
    common = eligible & (attempt[2].mean(axis=0) >= MIN_COVERAGE) & (example[2].mean(axis=0) >= MIN_COVERAGE)
    if not common.any():
        return None
    return _compare_detail((attempt[0], attempt[1], attempt[2] & common),
                           (example[0], example[1], example[2] & common))


def score_band(score):
    return 'close' if score >= .75 else 'partial' if score >= .50 else 'different'


def _finite_percentile(values, percentile, fallback):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, percentile)) if len(values) else float(fallback)


def _path_length(feature, valid):
    if len(feature) < 2:
        return 0.
    pairs = valid[1:] & valid[:-1] & np.isfinite(feature[1:]).all(axis=1) & np.isfinite(feature[:-1]).all(axis=1)
    return float(np.linalg.norm(feature[1:] - feature[:-1], axis=1)[pairs].sum())


def _correction_message(code, hand, phase, expected=None, actual=None):
    hand_name = hand if hand else 'non-dominant'
    if code == 'HAND_TOO_HIGH':
        return f'Lower your {hand_name} hand slightly during the {phase} of the sign.'
    if code == 'HAND_TOO_LOW':
        return f'Raise your {hand_name} hand slightly during the {phase} of the sign.'
    if code == 'HAND_TOO_LEFT':
        return f'Move your {hand_name} hand slightly to the right during the {phase} of the sign.'
    if code == 'HAND_TOO_RIGHT':
        return f'Move your {hand_name} hand slightly to the left during the {phase} of the sign.'
    if code == 'REVERSE_DIRECTION':
        return f'Move your {hand_name} hand {expected} rather than {actual} during the {phase} of the sign.'
    if code == 'MOVE_TOO_SHORT':
        return f'Make the {hand_name} hand movement slightly longer during the sign.'
    if code == 'MOVE_TOO_LONG':
        return f'Make the {hand_name} hand movement slightly shorter during the sign.'
    if code == 'BEND_ELBOW_MORE':
        return f'Bend your {hand_name} elbow slightly more during the {phase} of the sign.'
    if code == 'STRAIGHTEN_ELBOW':
        return f'Keep your {hand_name} elbow slightly straighter during the {phase} of the sign.'
    if code == 'KEEP_OTHER_HAND_STILL':
        return f'Keep your {hand_name} hand still while the other hand performs the sign.'
    return 'Try to follow the highlighted movement more closely.'


def _round_point(point):
    point = np.asarray(point, dtype=float)
    return ([round(float(value), 5) for value in point]
            if point.shape == (2,) and np.isfinite(point).all() else None)


def _screen_from_relative(relative, body, index, aspect, slot):
    if relative is None or not np.isfinite(relative).all():
        return None
    shoulders = body['screen_shoulder'][index]
    if not body['screen_valid'][index] or not np.isfinite(shoulders).all():
        return None
    scale = np.array([aspect, 1.], dtype=np.float32)
    scaled_shoulders = shoulders * scale
    width = float(np.linalg.norm(scaled_shoulders[0] - scaled_shoulders[1]))
    if width < .03:
        return None
    scaled = scaled_shoulders.mean(axis=0) + np.asarray(relative) * width
    return _round_point(scaled / scale)


def _overlay_trace(attempt_features, reference_features, profile, detail, focus, aspect,
                   learner_offset=0, total_frames=None, ranges=None):
    """Build a small, privacy-preserving landmark trace for browser canvas drawing."""
    if not focus or not reference_features:
        return None
    try:
        slot = HAND_NAMES.index(focus['hand'])
    except (KeyError, ValueError):
        return None
    path_i, path_j = detail['path_i'], detail['path_j']
    lower, upper = focus.get('learner_window', [0., 1.])
    grouped = {}
    for index, reference_index in zip(path_i, path_j):
        normalized = float(index) / max(1, STEPS - 1)
        if lower - .001 <= normalized <= upper + .001:
            grouped.setdefault(int(index), []).append(int(reference_index))
    if len(grouped) < 2:
        return None

    reference_wrist = np.stack([
        features['wrist'][:, slot] - profile['wrist'][:, slot]
        for features in reference_features
    ])
    reference_elbow = np.stack([
        features['elbow_rel'][:, slot] - profile['elbow_rel'][:, slot]
        for features in reference_features
    ])
    wrist_spread = np.nanpercentile(np.abs(reference_wrist), 90, axis=0)
    elbow_spread = np.nanpercentile(np.abs(reference_elbow), 90, axis=0)
    wrist_spread = np.where(np.isfinite(wrist_spread), np.maximum(wrist_spread, .04), .08)
    elbow_spread = np.where(np.isfinite(elbow_spread), np.maximum(elbow_spread, .04), .08)
    total_frames = max(1, int(total_frames or len(attempt_features['indices']) + learner_offset))
    samples = []
    for index in sorted(grouped):
        reference_index = int(round(float(np.median(grouped[index]))))
        reference_index = max(0, min(STEPS - 1, reference_index))
        actual_wrist = attempt_features['screen_wrist'][index, slot]
        actual_elbow = attempt_features['screen_elbow'][index, slot]
        # Keep the shoulder anchor side-specific.  Using the midpoint makes the
        # guide visibly drift across the torso, especially for close-up hands.
        actual_shoulder = attempt_features['screen_shoulder'][index, slot, 0:2]
        if (not attempt_features['valid'][index, slot]
                or not attempt_features['screen_valid'][index]
                or not np.isfinite(actual_wrist).all()):
            continue
        desired = profile['wrist'][reference_index, slot]
        if focus.get('component') == 'location' and ranges and 'location_low' in ranges:
            # Show the smallest adjustment into the acceptable envelope,
            # rather than pointing all the way to the median signer pose.
            desired = np.clip(attempt_features['wrist'][index, slot],
                              ranges['location_low'][reference_index, slot],
                              ranges['location_high'][reference_index, slot])
        expected_wrist = _screen_from_relative(desired,
                                               attempt_features, index, aspect, slot)
        expected_elbow = _screen_from_relative(profile['elbow_rel'][reference_index, slot],
                                               attempt_features, index, aspect, slot)
        if expected_wrist is None:
            continue
        body_width = float(np.linalg.norm(
            (attempt_features['screen_shoulder'][index, 0]
             - attempt_features['screen_shoulder'][index, 1]) * np.array([aspect, 1.])))
        scale = np.array([body_width / max(aspect, 1e-6), body_width])
        actual_rel = attempt_features['wrist'][index, slot]
        expected_rel = profile['wrist'][reference_index, slot]
        error = float(np.linalg.norm(actual_rel - expected_rel)) if np.isfinite(actual_rel).all() else 0.
        sample_index = int(attempt_features['indices'][index])
        samples.append({
            'learner_frame': learner_offset + sample_index,
            'learner_time': round(float((learner_offset + sample_index) / max(1, total_frames - 1)), 5),
            'reference_frame': reference_index,
            'reference_time': round(float(reference_index / max(1, STEPS - 1)), 5),
            'actual': {'shoulder': _round_point(actual_shoulder),
                       'elbow': _round_point(actual_elbow),
                       'wrist': _round_point(actual_wrist)},
            'expected': {'shoulder': _round_point(actual_shoulder),
                         'elbow': expected_elbow,
                         'wrist': expected_wrist},
            'tolerance': {'wrist': [round(float(value), 5) for value in wrist_spread[reference_index] * scale],
                          'elbow': [round(float(value), 5) for value in elbow_spread[reference_index] * scale]},
            'error': round(error, 5),
        })
    if len(samples) < 2:
        return None
    code = focus.get('code')
    guide_type = ('movement_trail' if code in ('MOVE_TOO_SHORT', 'MOVE_TOO_LONG')
                  else 'direction' if code == 'REVERSE_DIRECTION'
                  else 'angle_wedge' if code in ('BEND_ELBOW_MORE', 'STRAIGHTEN_ELBOW')
                  else 'target_region')
    return {'version': OVERLAY_VERSION, 'component': focus.get('component'),
            'hand': focus.get('hand'), 'finger': focus.get('finger'), 'code': code,
            'guide_type': guide_type, 'samples': samples}


def _review_frames(raw, aspect, metadata=None):
    """Return a compact, timestamped landmark stream for the browser canvas.

    The learner video remains the only image asset.  The browser receives 2-D
    landmarks and confidence values so it can render a synchronized skeleton
    without persisting or generating an annotated video on the server.
    """
    metadata = metadata or {}
    timestamps = np.asarray(metadata.get('timestamps', ()), dtype=float)
    if len(timestamps) != len(raw):
        fps = float(metadata.get('fps') or 30.)
        timestamps = np.arange(len(raw), dtype=float) / max(fps, 1.)
    timestamps -= timestamps[0] if len(timestamps) else 0.
    frames = []
    for frame in np.asarray(raw):
        pose = frame[:33, :].copy()
        hands = {'left': frame[33:54, :].copy(), 'right': frame[54:75, :].copy()}
        def points(values):
            return [[round(float(point[0]), 5), round(float(point[1]), 5),
                     round(float(point[3]), 3)] if np.isfinite(point[:2]).all() else None
                    for point in values]
        frames.append({'pose': points(pose), 'hands': {key: points(value) for key, value in hands.items()}})
    return {
        'available': bool(frames), 'version': OVERLAY_VERSION,
        'video_width': int(metadata.get('video_width') or 0),
        'video_height': int(metadata.get('video_height') or 0),
        'timestamps': [round(float(value), 5) for value in timestamps],
        'frames': frames,
        'pose_connections': [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
                             [11, 23], [12, 24], [23, 24], [23, 25], [25, 27],
                             [24, 26], [26, 28]],
        'hand_connections': [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6],
                             [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12],
                             [0, 13], [13, 14], [14, 15], [15, 16], [0, 17],
                             [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17]]
    }


def _review_payload(raw, aspect, metadata, focus, overlay, records_count):
    review = _review_frames(raw, aspect, metadata)
    review['guide_available'] = bool(overlay and (overlay.get('guide_type') == 'evidence_only'
                                                 or records_count >= MIN_RANGE_SIGNERS))
    review['guide_reason'] = None if review['guide_available'] else (
        f'At least {MIN_RANGE_SIGNERS} distinct signer references are needed for a calibrated intended guide.'
        if records_count < MIN_RANGE_SIGNERS else 'The movement was not tracked reliably enough for a guide.')
    review['errors'] = []
    if focus:
        review['errors'].append({
            'id': focus.get('key', focus.get('code', 'focus')),
            'code': focus.get('code'), 'component': focus.get('component'),
            'hand': focus.get('hand'), 'finger': focus.get('finger'), 'message': focus.get('message'),
            'start_time': round(float(focus.get('learner_window', [0., 0.])[0]), 5),
            'end_time': round(float(focus.get('learner_window', [0., 1.])[1]), 5),
            'reference_window': focus.get('reference_window'),
            'confidence': focus.get('confidence'),
        })
    review['guide'] = overlay if review['guide_available'] else None
    stamps = review['timestamps']
    for error in review['errors']:
        if stamps:
            error['start_seconds'] = stamps[min(len(stamps) - 1, round(error['start_time'] * (len(stamps) - 1)))]
            error['end_seconds'] = stamps[min(len(stamps) - 1, round(error['end_time'] * (len(stamps) - 1)))]
    return review


def _vlm_overlay(raw, aspect, metadata, focus):
    """Create a timestamped hand guide for a validated VLM finding."""
    if not focus:
        return None
    review = _review_frames(raw, aspect, metadata)
    samples = []
    for frame_id in focus.get('learner_frame_ids', ()):
        if not 0 <= frame_id < len(review['frames']):
            continue
        frame = review['frames'][frame_id]
        hand = frame.get('hands', {}).get(focus.get('hand')) or []
        pose = frame.get('pose') or []
        if not hand or not hand[0] or not pose:
            continue
        timestamp = review['timestamps'][frame_id]
        shoulder_index = 11 if focus.get('hand') == 'left' else 12
        elbow_index = 13 if focus.get('hand') == 'left' else 14
        samples.append({
            'learner_frame': frame_id,
            'learner_time': round(float(timestamp / max(.001, review['timestamps'][-1])), 5),
            'reference_frame': (focus.get('reference_frame_ids') or [0])[0],
            'reference_time': 0.,
            'actual': {'shoulder': pose[shoulder_index] if pose[shoulder_index] else None,
                       'elbow': pose[elbow_index] if pose[elbow_index] else None,
                       'wrist': hand[0]},
            'expected': {'shoulder': pose[shoulder_index] if pose[shoulder_index] else None,
                         'elbow': pose[elbow_index] if pose[elbow_index] else None,
                         'wrist': hand[0]},
            'tolerance': {'wrist': [.08, .08], 'elbow': [.12, .12]},
            'error': 1.,
        })
    if len(samples) < 2:
        return None
    return {'version': f'{OVERLAY_VERSION}+{VLM_VERSION}',
            'component': focus.get('component'), 'hand': focus.get('hand'),
            'finger': focus.get('finger'), 'fingers': focus.get('fingers', []), 'code': focus.get('code'),
            'related_finger': focus.get('related_finger'), 'feature': focus.get('feature'),
            'observed_finger': focus.get('observed_finger'),
            # Qwen identifies observed evidence; it does not supply a
            # calibrated replacement pose. Do not draw the actual wrist as
            # a green "intended" target.
            'guide_type': 'evidence_only',
            'samples': samples}


def _aligned_reference_features(records, features, representative):
    """Warp each reference onto the representative DTW timeline before pooling."""
    if not records:
        return {key: np.empty((0, STEPS) + np.asarray(features[0][key]).shape[1:], dtype=float)
                for key in ('wrist', 'elbow_rel', 'velocity', 'elbow')} if features else {}
    rep_index = next((index for index, record in enumerate(records)
                      if record is representative), 0)
    rep_description = records[rep_index]['description']
    aligned = {key: [] for key in ('wrist', 'elbow_rel', 'velocity', 'elbow')}
    for record, feature in zip(records, features):
        if record is representative:
            target = mapping = np.arange(STEPS)
        else:
            detail = _compare_detail(rep_description, record['description'])
            if detail is None:
                continue
            target, mapping = detail['path_i'], detail['path_j']
        for key in aligned:
            values = np.full_like(feature[key], np.nan)
            for target_index in range(STEPS):
                source = mapping[target == target_index]
                if len(source):
                    values[target_index] = _nan_median(feature[key][source], axis=0)
            aligned[key].append(values)
    return {key: np.stack(values) for key, values in aligned.items() if values}


def _aligned_profile(records, features, representative):
    values = _aligned_reference_features(records, features, representative)
    return {key: _nan_median(value, axis=0) for key, value in values.items()}


def _range_envelope(values, expansion, floor):
    """Return robust lower/upper limits around a set of signer trajectories."""
    values = np.asarray(values, dtype=float)
    centre = _nan_median(values, axis=0)
    with warnings.catch_warnings(), np.errstate(invalid='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        low = np.nanpercentile(values, 10, axis=0)
        high = np.nanpercentile(values, 90, axis=0)
    spread = np.maximum(centre - low, high - centre) * expansion
    spread = np.maximum(spread, np.asarray(floor, dtype=float))
    return centre - spread, centre + spread


def _range_profile(records, features, representative):
    """Build a per-phase acceptable envelope and calibrate its expansion."""
    aligned = _aligned_reference_features(records, features, representative)
    signer_ids = {record['row'].get('signer') for record in records
                  if record.get('row', {}).get('signer')}
    support = len(signer_ids) or len(records)
    profile = {key: _nan_median(value, axis=0) for key, value in aligned.items()}
    result = {'version': RANGE_VERSION, 'support': support,
              'enabled': support >= MIN_RANGE_SIGNERS,
              'calibration': 'leave_one_signer_out',
              'acceptance_target': RANGE_ACCEPTANCE_TARGET, 'components': {}}
    if not aligned or not result['enabled']:
        return profile, result

    # Leave-one-signer-out calibration chooses the narrowest envelope that
    # accepts the configured reference target. This prevents one fixed pose
    # from becoming the definition of correctness.
    expansion = RANGE_EXPANSIONS[-1]
    if support >= MIN_RANGE_SIGNERS:
        for candidate in RANGE_EXPANSIONS:
            accepted = 0
            for held_out in range(len(aligned['wrist'])):
                pool = np.delete(aligned['wrist'], held_out, axis=0)
                centre = _nan_median(pool, axis=0)
                low, high = _range_envelope(pool, candidate, [.18, .18])
                sample = aligned['wrist'][held_out]
                valid = np.isfinite(sample).all(axis=-1)
                accepted += int(valid.any() and np.all((sample[valid] >= low[valid]) & (sample[valid] <= high[valid])))
            if accepted / max(1, len(aligned['wrist'])) >= RANGE_ACCEPTANCE_TARGET:
                expansion = candidate
                break
    location_low, location_high = _range_envelope(aligned['wrist'], expansion, [.18, .18])
    elbow_low, elbow_high = _range_envelope(aligned['elbow'], expansion, [15.])
    # Movement distance is calibrated from signer-level smoothed paths.
    distances = np.asarray([_path_length(item[:, slot], np.isfinite(item[:, slot]).all(axis=1))
                            for item in aligned['wrist'] for slot in range(2)], dtype=float).reshape(-1, 2)
    with warnings.catch_warnings(), np.errstate(invalid='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        distance_low = np.nanpercentile(distances, 10, axis=0) * .80
        distance_high = np.nanpercentile(distances, 90, axis=0) * 1.20
    distance_low = np.maximum(distance_low, .05)
    # Direction tolerance is phase-specific and based on observed signer spread.
    direction = np.zeros((STEPS, 2, 2), dtype=float)
    direction_tolerance = np.full((STEPS, 2), 45., dtype=float)
    for step in range(STEPS):
        for slot in range(2):
            vectors = aligned['velocity'][:, step, slot]
            vectors = vectors[np.isfinite(vectors).all(axis=1) & (np.linalg.norm(vectors, axis=1) > .02)]
            if len(vectors):
                direction[step, slot] = _nan_median(vectors, axis=0)
                angles = np.degrees(np.arccos(np.clip(
                    np.sum(vectors * direction[step, slot], axis=1) /
                    np.maximum(np.linalg.norm(vectors, axis=1) * np.linalg.norm(direction[step, slot]), 1e-6), -1., 1.)))
                direction_tolerance[step, slot] = max(30., float(np.percentile(angles, 90) * expansion))
    result['expansion'] = expansion
    result['components'] = {
        'location': {'enabled': True, 'support': support},
        'elbow_angle': {'enabled': True, 'support': support},
        'movement_distance': {'enabled': True, 'support': support},
        'movement_direction': {'enabled': True, 'support': support},
        'stillness': {'enabled': True, 'support': support},
    }
    result['location_low'], result['location_high'] = location_low, location_high
    result['elbow_low'], result['elbow_high'] = elbow_low, elbow_high
    result['distance_low'], result['distance_high'] = distance_low, distance_high
    result['stillness_high'] = distance_high
    result['direction'], result['direction_tolerance'] = direction, direction_tolerance
    return profile, result


def _make_corrections(attempt_raw, records, best_record, detail, aspect,
                      learner_offset=0, total_frames=None, timestamps=None, hand_policy=None,
                      validated_components=None, teaching_profile=None):
    """Convert aligned landmark differences into one learner-facing correction."""
    expected_slots = np.flatnonzero(detail['expected'])
    if not len(expected_slots):
        return {'outcome': 'close_match', 'focus': None, 'component_scores': {}}
    attempt_features = _body_features(attempt_raw, aspect)
    reference_features = [_body_features(record['raw'], record['aspect']) for record in records]
    profile, ranges = _range_profile(records, reference_features, best_record)
    if validated_components is not None:
        for component, state in ranges.get('components', {}).items():
            if component not in validated_components:
                continue
            passed = validated_components[component].get('enabled', False)
            state.update(validated_components[component])
            state['enabled'] = passed
    if not profile:
        profile = {key: _nan_median(np.stack([features[key] for features in reference_features]), axis=0)
                   for key in ('wrist', 'elbow_rel', 'velocity', 'elbow')}
    path_i, path_j = detail['path_i'], detail['path_j']
    matched = detail['matched']
    candidates = []
    component_scores = {}
    agreement = min(1., ranges.get('support', len(records)) / 8.)
    profile_requirements = list((teaching_profile or {}).get('requirements', ()))
    finger_component = ranges.setdefault('components', {}).setdefault('finger_configuration', {
        'enabled': bool(profile_requirements) and ranges.get('support', 0) >= 5,
        'support': ranges.get('support', len(records)),
        'reason': None if profile_requirements and ranges.get('support', 0) >= 5
                  else 'No reviewed finger requirements or enough distinct signer references.'
    })

    def add_candidate(key, code, hand, run_i, run_j, severity, score, expected=None, actual=None,
                      message=None, finger=None):
        if run_i is None or severity <= 0:
            return
        if not ranges.get('enabled'):
            return
        if code in ('KEEP_OTHER_HAND_STILL', 'MOVE_TOO_SHORT', 'MOVE_TOO_LONG') and hand in HAND_NAMES:
            # Total travel is a clip-level statistic, not an error at every
            # frame. Localize its strongest motion difference for replay.
            slot = HAND_NAMES.index(hand)
            differences = np.linalg.norm(attempt_features['velocity'][path_i, slot] -
                                         profile['velocity'][path_j, slot], axis=1)
            permitted = np.isin(path_i, run_i) & np.isfinite(differences)
            if not permitted.any():
                return
            peak = int(np.argmax(np.where(permitted, differences, -np.inf)))
            sample_frames = attempt_features['indices']
            times = (np.asarray(timestamps)[sample_frames] if timestamps is not None and len(timestamps) == len(attempt_raw)
                     else sample_frames / 30.)
            local = permitted & (np.abs(times[path_i] - times[path_i[peak]]) <= .30)
            run_i, run_j = path_i[local], path_j[local]
            if len(np.unique(run_i)) < CORRECTION_MIN_RUN:
                return
        if hand in HAND_NAMES:
            slot = HAND_NAMES.index(hand)
            # Never turn an off-screen/occluded interval into a specific
            # correction.  A visible, stable track is required for at least
            # 80% of the aligned learner samples.
            coverage = float(np.mean(attempt_features['valid'][:, slot]))
            if coverage < .80:
                return
            if timestamps is not None and len(timestamps) >= len(attempt_raw) and len(run_i):
                sample_indices = np.rint(np.linspace(0, len(attempt_raw) - 1, STEPS)).astype(int)
                run_frames = sample_indices[np.asarray(run_i, dtype=int)]
                elapsed = float(timestamps[run_frames[-1]] - timestamps[run_frames[0]])
                if elapsed < .20:
                    return
        component = key.split('.')[1]
        if ranges.get('components') and not ranges['components'].get(component, {'enabled': False}).get('enabled', False):
            return
        confidence = min(1., .70 + .30 * agreement * min(1., len(run_i) / 8.))
        if confidence < CORRECTION_MIN_CONFIDENCE:
            return
        learner_window, reference_window = _window(run_i), _window(run_j)
        phase = _phase(learner_window)
        candidates.append({
            'key': key, 'code': code, 'component': key.split('.')[1], 'hand': hand,
            'finger': finger,
            'phase': phase, 'severity': round(float(min(1., severity)), 3),
            'confidence': round(float(confidence), 3),
            'message': message or _correction_message(code, hand, phase, expected, actual),
            'learner_window': learner_window, 'reference_window': reference_window,
            'score': round(float(max(0., min(1., score))), 3),
        })

    for position, slot in enumerate(expected_slots):
        hand = HAND_NAMES[slot]
        active_policy = (hand_policy or {}).get('active_hands', [])
        if active_policy and hand not in active_policy:
            continue
        valid = matched[:, position]
        actual_wrist = attempt_features['wrist'][path_i, slot]
        target_wrist = profile['wrist'][path_j, slot]
        valid &= np.isfinite(actual_wrist).all(axis=1) & np.isfinite(target_wrist).all(axis=1)
        if valid.any():
            location_error = np.linalg.norm(actual_wrist - target_wrist, axis=1)
            tolerance = np.maximum(.18, np.maximum(
                np.abs(ranges.get('location_high', profile['wrist'] + .18)[path_j, slot] - profile['wrist'][path_j, slot]),
                np.abs(profile['wrist'][path_j, slot] - ranges.get('location_low', profile['wrist'] - .18)[path_j, slot])))
            location_error = np.where(valid, location_error, np.nan)
            normalized_error = np.max(np.abs(actual_wrist - target_wrist) /
                                      np.maximum(tolerance, .001), axis=-1)
            component_score = 1. - min(1., _finite_percentile(normalized_error, 75, 1.) )
            component_scores[f'{hand}.location'] = round(float(component_score), 3)
            violation = valid & (normalized_error > 1.)
            run = _longest_run(violation)
            if run is not None:
                diff = np.nanmedian((actual_wrist - target_wrist)[run], axis=0)
                if abs(diff[1]) >= abs(diff[0]):
                    code = 'HAND_TOO_HIGH' if diff[1] < 0 else 'HAND_TOO_LOW'
                else:
                    code = 'HAND_TOO_LEFT' if diff[0] < 0 else 'HAND_TOO_RIGHT'
                add_candidate(f'{hand}.location', code, hand, path_i[run], path_j[run],
                              float(np.nanmean(normalized_error[run]) - 1.), component_score)
        actual_elbow = attempt_features['elbow'][path_i, slot]
        target_elbow = profile['elbow'][path_j, slot]
        elbow_valid = valid & np.isfinite(actual_elbow) & np.isfinite(target_elbow)
        if elbow_valid.any():
            elbow_error = np.abs(actual_elbow - target_elbow)
            tolerance = np.maximum(15., np.maximum(
                ranges.get('elbow_high', profile['elbow'] + 15.)[path_j, slot] - profile['elbow'][path_j, slot],
                profile['elbow'][path_j, slot] - ranges.get('elbow_low', profile['elbow'] - 15.)[path_j, slot]))
            elbow_error = np.where(elbow_valid, elbow_error, np.nan)
            elbow_ratio = elbow_error / np.maximum(tolerance, 1.)
            elbow_score = 1. - min(1., _finite_percentile(elbow_ratio, 75, 1.))
            component_scores[f'{hand}.elbow_angle'] = round(float(elbow_score), 3)
            run = _longest_run(elbow_valid & (elbow_error > tolerance))
            if run is not None:
                difference = float(np.nanmedian((actual_elbow - target_elbow)[run]))
                code = 'STRAIGHTEN_ELBOW' if difference > 0 else 'BEND_ELBOW_MORE'
                add_candidate(f'{hand}.elbow_angle', code, hand, path_i[run], path_j[run],
                              float(np.nanmean(elbow_ratio[run]) - 1.), elbow_score)

        actual_velocity = attempt_features['velocity'][path_i, slot]
        target_velocity = profile['velocity'][path_j, slot]
        speed_a = np.linalg.norm(actual_velocity, axis=1)
        speed_b = np.linalg.norm(target_velocity, axis=1)
        motion_valid = valid & (speed_a > .02) & (speed_b > .02)
        if motion_valid.any():
            cosine = np.sum(actual_velocity * target_velocity, axis=1) / np.maximum(speed_a * speed_b, 1e-6)
            direction_error = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
            direction_error = np.where(motion_valid, direction_error, np.nan)
            direction_score = 1. - min(1., _finite_percentile(direction_error, 75, 90.) / 90.)
            component_scores[f'{hand}.movement_direction'] = round(float(direction_score), 3)
            direction_limit = ranges.get('direction_tolerance', np.full((STEPS, 2), 45.))[path_j, slot]
            run = _longest_run(motion_valid & (direction_error > direction_limit))
            if run is not None:
                expected_direction = _direction(np.nanmean(target_velocity[run], axis=0))
                actual_direction = _direction(np.nanmean(actual_velocity[run], axis=0))
                code = 'REVERSE_DIRECTION' if float(np.nanmean(cosine[run])) < 0 else 'REVERSE_DIRECTION'
                add_candidate(f'{hand}.movement_direction', code, hand, path_i[run], path_j[run],
                              float(np.nanmean(direction_error[run] / np.maximum(direction_limit[run], 1.)) - 1.), direction_score,
                              expected_direction, actual_direction)

        attempt_length = _path_length(attempt_features['wrist'][:, slot], attempt_features['valid'][:, slot])
        reference_lengths = [_path_length(features['wrist'][:, slot], features['valid'][:, slot])
                             for features in reference_features]
        finite_lengths = [value for value in reference_lengths if np.isfinite(value) and value > .05]
        if finite_lengths:
            low_length = max(.05, float(ranges.get('distance_low', np.array([np.percentile(finite_lengths, 10) * .80] * 2))[slot]))
            high_length = float(ranges.get('distance_high', np.array([np.percentile(finite_lengths, 90) * 1.20] * 2))[slot])
            reference_length = float(np.median(finite_lengths))
            if attempt_length < low_length:
                distance_score = max(0., min(1., attempt_length / low_length))
                add_candidate(f'{hand}.movement_distance', 'MOVE_TOO_SHORT', hand, path_i, path_j,
                              min(1., (low_length - attempt_length) / max(low_length, .05)), distance_score)
            elif attempt_length > high_length:
                distance_score = max(0., min(1., high_length / attempt_length))
                add_candidate(f'{hand}.movement_distance', 'MOVE_TOO_LONG', hand, path_i, path_j,
                              min(1., (attempt_length - high_length) / max(high_length, .05)), distance_score)
            else:
                distance_score = 1.
            component_scores[f'{hand}.movement_distance'] = round(float(distance_score), 3)

    # Finger requirements are profile-driven, while their numeric acceptable
    # envelopes are still learned from all reviewed references.  A single
    # reference never becomes the answer: the 10th/90th percentile spread is
    # expanded and floored before a mismatch can be reported.
    if profile_requirements and finger_component.get('enabled'):
        attempt_fingers = _finger_features(attempt_raw, aspect)
        reference_fingers = [_finger_features(record['raw'], record['aspect']) for record in records]
        requirement_statuses = []

        # Build a per-reference aligned tensor on the best-reference timeline.
        aligned_refs = []
        for record, values in zip(records, reference_fingers):
            if record is best_record:
                target_i, source_j = np.arange(STEPS), np.arange(STEPS)
            else:
                ref_detail = _compare_detail(best_record['description'], record['description'])
                if ref_detail is None:
                    continue
                target_i, source_j = ref_detail['path_i'], ref_detail['path_j']
            aligned = np.full((STEPS, 2, 5, 3), np.nan, dtype=float)
            for target in range(STEPS):
                source = source_j[target_i == target]
                if len(source):
                    aligned[target] = _nan_median(values['values'][source], axis=0)
            aligned_refs.append(aligned)
        if aligned_refs:
            ref_tensor = np.stack(aligned_refs)
            for requirement in profile_requirements:
                hand = requirement.get('hand')
                finger_name = str(requirement.get('finger', '')).lower()
                state = _profile_requirement_state(requirement)
                if hand not in HAND_NAMES or finger_name not in FINGER_NAMES or not state:
                    continue
                active_policy = (hand_policy or {}).get('active_hands', [])
                if active_policy and hand not in active_policy:
                    continue
                slot = HAND_NAMES.index(hand)
                finger = FINGER_NAMES.index(finger_name)
                # Tip-to-palm and bend are complementary; requiring both to
                # agree suppresses false positives caused by one noisy joint.
                actual = attempt_fingers['values'][:, slot, finger]
                expected = _nan_median(ref_tensor[:, :, slot, finger], axis=0)
                with warnings.catch_warnings(), np.errstate(invalid='ignore'):
                    warnings.simplefilter('ignore', RuntimeWarning)
                    low = np.nanpercentile(ref_tensor[:, :, slot, finger], 10, axis=0)
                    high = np.nanpercentile(ref_tensor[:, :, slot, finger], 90, axis=0)
                spread = np.maximum(expected - low, high - expected)
                spread = np.maximum(spread * max(1., float((teaching_profile or {}).get('range_expansion', 1.25))),
                                     np.array([.10, .10, 12.]))
                low, high = expected - spread, expected + spread
                # A curled finger should stay below the observed extension
                # envelope; an extended finger should stay above it.  Either
                # the tip-to-palm or bend channel may provide the evidence;
                # requiring both made a genuine straight index invisible when
                # one joint angle was numerically flat.
                if state == 'curled':
                    violation = ((actual[:, 0] > high[:, 0]) | (actual[:, 2] > high[:, 2]))
                    ratio = np.maximum((actual[:, 0] - high[:, 0]) / spread[:, 0],
                                       (actual[:, 2] - high[:, 2]) / spread[:, 2])
                    code = 'FINGER_TOO_EXTENDED'
                    default_message = f'Curl your {hand} {finger_name} finger so it stays folded during the sign.'
                else:
                    violation = ((actual[:, 0] < low[:, 0]) | (actual[:, 2] < low[:, 2]))
                    ratio = np.maximum((low[:, 0] - actual[:, 0]) / spread[:, 0],
                                       (low[:, 2] - actual[:, 2]) / spread[:, 2])
                    code = 'FINGER_TOO_CURLED'
                    default_message = f'Extend your {hand} {finger_name} finger during the sign.'
                valid = np.isfinite(actual).all(axis=1) & np.isfinite(expected).all(axis=1)
                violation &= valid
                ratio = np.where(valid, ratio, np.nan)
                component_key = f'{hand}.{finger_name}.finger_configuration'
                component_score = 1. - min(1., _finite_percentile(ratio, 75, 0.))
                component_scores[component_key] = round(float(component_score), 3)
                run = _longest_run(violation)
                requirement_statuses.append({
                    'id': requirement.get('id', f'{hand}.{finger_name}.{state}'),
                    'hand': hand, 'finger': finger_name, 'expected_state': state,
                    'status': 'needs_adjustment' if run is not None else 'within_range',
                    'evidence': round(float(np.mean(valid)), 3),
                    'range': {'tip_to_palm': [round(_finite_percentile(low[:, 0], 50, 0.), 4),
                                               round(_finite_percentile(high[:, 0], 50, 0.), 4)],
                              'bend_angle': [round(_finite_percentile(low[:, 2], 50, 0.), 2),
                                             round(_finite_percentile(high[:, 2], 50, 0.), 2)]},
                })
                if run is not None:
                    severity = max(0., _finite_percentile(ratio[run], 50, 0.))
                    message = requirement.get('message') or default_message
                    add_candidate(f'{hand}.finger_configuration.{finger_name}', code, hand,
                                  path_i[run], path_j[run], severity, component_score,
                                  message=message, finger=finger_name)
        finger_component['requirements'] = requirement_statuses

    # Hand detection coverage is NOT a sign's hand-usage definition. An
    # invisible second hand must not turn a two-handed sign into a one-handed
    # sign; one-handed signs do not automatically require the other hand still.
    active_hands = (hand_policy or {}).get('active_hands', [])
    stillness_required = ((hand_policy or {}).get('require_inactive_hand_still') is True
                          and len(active_hands) == 1 and active_hands[0] in HAND_NAMES)
    ranges.get('components', {}).get('stillness', {}).update({
        'enabled': stillness_required,
        'reason': None if stillness_required else 'No explicit inactive-hand stillness requirement for this sign variant.'})
    if stillness_required:
        inactive = 1 - HAND_NAMES.index(active_hands[0])
        # Require real hand evidence as well as pose tracking. Pose models can
        # confidently extrapolate a wrist that is outside the camera view.
        hand = attempt_raw[:, 33 + 21 * inactive:54 + 21 * inactive]
        wrist = attempt_raw[:, 15 + inactive]
        tracked = ((hand[:, :, 3] > 0).all(axis=1) & (wrist[:, 3] >= .5)
                   & (hand[:, :, :2] >= 0).all(axis=(1, 2)) & (hand[:, :, :2] <= 1).all(axis=(1, 2))
                   & (wrist[:, :2] >= 0).all(axis=1) & (wrist[:, :2] <= 1).all(axis=1)
                   & (np.linalg.norm(hand[:, 0, :2] - wrist[:, :2], axis=1) < .08))
        extra_length = _path_length(attempt_features['wrist'][:, inactive], attempt_features['valid'][:, inactive])
        stillness_limit = max(.20, float(ranges.get('stillness_high', np.array([.20, .20]))[inactive]))
        still_score = 1. - min(1., extra_length / max(stillness_limit, .05))
        component_scores[f'{HAND_NAMES[inactive]}.stillness'] = round(float(still_score), 3)
        if tracked.mean() >= .80 and extra_length > stillness_limit:
            add_candidate(f'{HAND_NAMES[inactive]}.stillness', 'KEEP_OTHER_HAND_STILL', HAND_NAMES[inactive],
                          path_i, path_j, min(1., (extra_length - stillness_limit) / max(stillness_limit, .05)), still_score)

    candidates.sort(key=lambda candidate: (candidate['severity'] * candidate['confidence'], candidate['confidence']), reverse=True)
    focus = candidates[0] if candidates else None
    if focus:
        focus['overlay'] = _overlay_trace(attempt_features, reference_features, profile,
                                          detail, focus, aspect, learner_offset, total_frames, ranges)
    required = ('location', 'elbow_angle', 'movement_distance', 'movement_direction')
    complete = ranges.get('enabled') and all(ranges.get('components', {}).get(key, {}).get('enabled') for key in required)
    outcome = 'try_adjustment' if focus else ('within_range' if complete else 'assessment_limited')
    return {'outcome': outcome, 'focus': focus, 'component_scores': component_scores,
            'range_assessment': {'version': ranges.get('version', RANGE_VERSION),
                                 'support': ranges.get('support', len(records)),
                                 'enabled': bool(ranges.get('enabled')),
                                 'calibration': ranges.get('calibration'),
                                 'acceptance_target': ranges.get('acceptance_target'),
                                 'expansion': ranges.get('expansion'),
                                 'variant': best_record.get('row', {}).get('variant') or 'default',
                                 'flagged_components': sorted({candidate['component'] for candidate in candidates}),
                                 'components': ranges.get('components', {})}}


class LearningCatalog:
    """No learner clips or source footage are persisted or exposed by the catalog."""

    def __init__(self):
        labels = read_csv(BASELINE / 'metadata/selected_classes.csv')
        self.classes = sorted(row['normalized_gloss'] for row in labels)
        self.rows = defaultdict(list)
        self.loaded_examples = {}
        self.loaded_reference_records = {}
        self.vlm = teaching_assessor_from_env()
        features = os.environ.get('SGSL_LEARNING_FEATURE_DIR')
        self.directory = (Path(features).expanduser().resolve() if features else
                          next((path for path in v3_bundle_paths() if (path / 'derived_manifest.csv').is_file()), None))
        media = os.environ.get('SGSL_LEARNING_MEDIA_DIR')
        self.media = Path(media).expanduser().resolve() if media else None
        if self.directory is not None:
            try:
                self.load_manifest()
            except (OSError, ValueError, KeyError, TypeError):
                logging.warning('Learning reference bundle is incomplete or incompatible. Comparison is unavailable.')
                self.rows.clear()

    def load_manifest(self):
        identity = json.loads((self.directory / 'dataset_fingerprint.json').read_text(encoding='utf-8-sig'))
        manifest = self.directory / 'derived_manifest.csv'
        rows = read_csv(manifest)
        runtime = identity.get('format') == 'sgsl_runtime_references_v1'
        source_fingerprint = identity.get('source_dataset_fingerprint') if runtime else identity.get('dataset_fingerprint')
        if self.directory.resolve() == (RUNTIME / 'features').resolve():
            runtime_manifest()
        if (source_fingerprint != V3_DATASET_FINGERPRINT
                or identity['derived_manifest_sha256'] != sha256_file(manifest)
                or (runtime and (identity.get('reference_count') != len(rows)
                                 or identity.get('reference_fingerprint') != sha256_value(rows)))):
            raise ValueError('Expected the selected V3 feature bundle and its original manifest.')
        for row in rows:
            label, signer, variant = row['label'], row['signer'], row['variant'] or 'default'
            if (label not in self.classes or row['view'] != 'front' or row['hand_extraction_configuration'] != 'D'
                    or signer not in SIGNERS or variant not in ('default', 'v1', 'v2')):
                continue
            path = (self.directory / 'landmarks' / signer / label / variant / 'front.npz').resolve()
            if path.is_relative_to(self.directory) and path.is_file():
                self.rows[label].append((path, row))

    def video(self, label):
        if label not in self.classes:
            return None
        for directory in (self.media, BUNDLED_MEDIA):
            if directory is None:
                continue
            path = (directory / f'{label}.mp4').resolve()
            if path.parent == directory and path.is_file():
                return path
        return None

    def options(self):
        signs = []
        for label in self.classes:
            signers_by_variant = defaultdict(set)
            for _, row in self.rows.get(label, ()):
                if row.get('signer'):
                    signers_by_variant[row.get('variant') or 'default'].add(row['signer'])
            range_available = any(len(signers) >= MIN_RANGE_SIGNERS
                                  for signers in signers_by_variant.values())
            path = self.video(label)
            url = None
            if path:
                url = (f'/static/assets/learning/{path.name}' if path.parent == BUNDLED_MEDIA
                       else f'/api/learning/reference/{label}')
            bundled = BUNDLED_MEDIA / f'{label}.mp4'
            correction = bundled.is_file()
            profile = self.teaching_profile(label, {'row': {'variant': 'default'}})
            signs.append({'label': label, 'comparison_available': bool(self.rows.get(label)),
                          'range_available': range_available, 'video_url': url,
                          'correction_available': correction,
                          'correction_video_url': f'/static/assets/learning/{label}.mp4' if correction else None,
                          'teaching_profile_available': bool(profile.get('requirements')),
                          'teaching_profile_version': profile.get('version'),
                          'teaching_requirements': [item.get('id') for item in profile.get('requirements', ())]})
        return signs

    def reference_records(self, label):
        if not hasattr(self, 'loaded_reference_records'):
            self.loaded_reference_records = {}
        if label in self.loaded_reference_records:
            return self.loaded_reference_records[label]
        records = []
        for path, row in getattr(self, 'rows', {}).get(label, ()):
            try:
                if sha256_file(path) != row['landmark_sha256']:
                    continue
                with np.load(path, allow_pickle=False) as archive:
                    raw = archive['landmarks']
                start, end = int(row['reference_trim_start_frame']), int(row['reference_trim_end_frame'])
                width, height = float(row['output_width']), float(row['output_height'])
                if (raw.ndim != 3 or raw.shape[1:] != (75, 4) or not np.isfinite(raw).all()
                        or not 0 <= start <= end < len(raw) or end - start < 5 or width <= 0 or height <= 0):
                    continue
                trimmed = raw[start:end + 1]
                description = describe(trimmed, width / height)
                if (description[2].mean(axis=0) >= MIN_COVERAGE).any():
                    records.append({'raw': trimmed, 'aspect': width / height, 'description': description, 'row': row})
            except (OSError, ValueError, KeyError):
                logging.warning('Skipping an unreadable learning example.')
        self.loaded_reference_records[label] = records
        return records

    def examples(self, label):
        if label in self.loaded_examples:
            return self.loaded_examples[label]
        examples = [record['description'] for record in self.reference_records(label)]
        self.loaded_examples[label] = examples
        return examples

    def hand_policy(self, label, record):
        try:
            plan = json.loads((ROOT / 'scripts/learning_reference_plan.json').read_text(encoding='utf-8'))
            policy = plan.get(label, {})
            variant = (record or {}).get('row', {}).get('variant') or 'default'
            # A teaching clip policy belongs only to that labelled variant.
            if f'__{variant}__' not in policy.get('sample_id', ''):
                policy = {}
            profile = self.teaching_profile(label, record)
            if profile.get('active_hands') and not policy.get('active_hands'):
                policy = {**policy, 'active_hands': profile['active_hands']}
            return policy
        except (OSError, ValueError):
            return {}

    def teaching_profile(self, label, record=None):
        """Load the reviewed, learning-only requirements for one sign variant."""
        try:
            payload = json.loads(TEACHING_PROFILE_PATH.read_text(encoding='utf-8'))
            variant = ((record or {}).get('row', {}).get('variant') or 'default')
            sign = payload.get('signs', {}).get(label, {})
            variants = sign.get('variants', {})
            profile = variants.get(variant) or variants.get('default')
            if not profile:
                return {}
            profile = dict(profile)
            profile['review_status'] = sign.get('review_status', 'needs_instructor_review')
            profile['version'] = payload.get('version', TEACHING_PROFILE_VERSION)
            profile['minimum_reference_signers'] = int(payload.get('minimum_reference_signers', 5))
            profile['range_expansion'] = float(payload.get('range_expansion', 1.25))
            profile['sign'] = label
            profile['variant'] = variant
            return profile
        except (OSError, ValueError, TypeError):
            return {}

    def validated_components(self, records, policy, teaching_profile=None):
        """Suppress correction types that regularly flag held-out references.

        This is a conservative consistency gate, not a claim of instructor-
        validated correctness. Cache it against immutable loaded reference arrays.
        """
        cache = getattr(self, 'loaded_correction_validation', None)
        if cache is None:
            self.loaded_correction_validation = cache = {}
        key = (tuple(id(record['raw']) for record in records), json.dumps(policy, sort_keys=True),
               json.dumps(teaching_profile or {}, sort_keys=True))
        if key in cache:
            return cache[key]
        failures = defaultdict(int)
        evaluated = 0
        for held in records:
            signer = held.get('row', {}).get('signer')
            pool = [record for record in records if record is not held and
                    (not signer or record.get('row', {}).get('signer') != signer)]
            scores = [(record, _compare_detail(held['description'], record['description'])) for record in pool]
            scores = [(record, detail) for record, detail in scores if detail is not None]
            # With the five-signer minimum, a held-out fold necessarily has
            # four references left in its calibration pool.
            if len(pool) < max(3, MIN_RANGE_SIGNERS - 1) or not scores:
                continue
            best, detail = max(scores, key=lambda item: float(np.mean(item[1]['scores'])))
            output = _make_corrections(held['raw'], pool, best, detail, held['aspect'], hand_policy=policy,
                                       teaching_profile=teaching_profile)
            evaluated += 1
            for component in output.get('range_assessment', {}).get('flagged_components', []):
                failures[component] += 1
        states = {}
        components = ('location', 'elbow_angle', 'movement_distance', 'movement_direction')
        if (teaching_profile or {}).get('requirements'):
            components += ('finger_configuration',)
        for component in components:
            acceptance = 1. - failures[component] / max(1, evaluated)
            enabled = evaluated >= MIN_RANGE_SIGNERS and acceptance >= RANGE_ACCEPTANCE_TARGET
            states[component] = {'enabled': enabled, 'evaluated_signers': evaluated,
                                 'reference_acceptance': round(acceptance, 4),
                                 'reason': None if enabled else 'This correction type failed the held-out-reference consistency check.'}
        cache[key] = states
        return states

    def numerical_evidence(self, raw, aspect, metadata, interval, records, hands):
        start, end = int(interval['trim_start']), int(interval['trim_end'])
        stamps = (metadata or {}).get('timestamps', [])
        if len(stamps) != len(raw):
            stamps = np.arange(len(raw)) / max(1., float((metadata or {}).get('fps') or 30))
        aligned = {}
        for record in records:
            mapping = temporal_alignment(raw[start:end + 1], aspect, record['raw'], record['aspect'], hands)
            if mapping is None:
                continue
            for i in range(start, end + 1):
                j = int(mapping[i-start])
                aligned.setdefault(i, []).append({'raw': record['raw'][j], 'aspect': record['aspect'],
                    'signer': record['row'].get('signer'), 'record': record, 'local_frame': j})
        return {'timestamps': np.asarray(stamps).tolist(), 'aligned_reference_lookup': aligned,
                'alignment_method': 'identity_free_banded_dtw_v2'}

    def component_calibration(self, target, records):
        try:
            report = json.loads((ROOT / 'demo/learning_calibration.json').read_text(encoding='utf-8'))
            variant = records[0]['row'].get('variant') or 'default'
            entry = report['signs'][target][variant]
            if report['version'] == COMPARISON_VERSION and entry['reference_key'] == reference_key(records):
                return entry['components']
        except (OSError, ValueError, KeyError, IndexError):
            pass
        return {}

    @staticmethod
    def _validated_vlm_focus(vlm_result, raw, metadata, profile, review_frames,
                             reference_frame_range=None):
        """Convert one VLM finding into the existing deterministic replay contract."""
        findings = (vlm_result or {}).get('findings', [])
        if not isinstance(findings, list):
            return None
        total = max(1, len(raw) - 1)
        timestamps = np.asarray((metadata or {}).get('timestamps', ()), dtype=float)
        valid_hands = set(HAND_NAMES)
        valid_fingers = set(FINGER_NAMES)
        allowed = {'finger_configuration', 'handshape', 'location', 'movement'}
        candidates = []
        for finding in findings:
            if not isinstance(finding, dict) or finding.get('assessable') is False:
                continue
            hand = str(finding.get('hand', '')).lower()
            finger = str(finding.get('finger', '')).lower() or None
            component = str(finding.get('component', '')).lower()
            learner_ids = [int(value) for value in finding.get('learner_frame_ids', [])
                           if isinstance(value, (int, float)) and 0 <= int(value) < len(raw)]
            reference_ids = [int(value) for value in finding.get('reference_frame_ids', [])
                             if isinstance(value, (int, float))]
            confidence = float(finding.get('confidence', 0.))
            if (hand not in valid_hands or component not in allowed or
                    (component == 'finger_configuration' and finger not in valid_fingers) or
                    len(learner_ids) < 2 or len(reference_ids) < 1 or confidence < .65):
                continue
            learner_ids = sorted(set(learner_ids))
            if timestamps.size == len(raw):
                start_seconds = float(timestamps[learner_ids[0]])
                end_seconds = float(timestamps[learner_ids[-1]])
            else:
                start_seconds, end_seconds = learner_ids[0] / 30., learner_ids[-1] / 30.
            if end_seconds <= start_seconds or (end_seconds - start_seconds < .25 and finding.get('verification_status') != 'model_assessment'):
                continue
            instruction = str(finding.get('instruction', '')).strip()
            difference = str(finding.get('difference', '')).strip()
            if not instruction or len(instruction) > 240 or not difference or len(difference) > 240:
                continue
            # Keep provider prose in the voice of an educator.  If the model
            # leaks implementation vocabulary, reject that correction instead
            # of substituting a local instruction.
            forbidden = ('reference', 'landmark',
                         'model confidence', 'as an ai', 'prompt')
            if any(term in instruction.casefold() for term in forbidden):
                continue
            phase = _phase([start_seconds / max(0.001, timestamps[-1] if timestamps.size else total / 30.),
                            end_seconds / max(0.001, timestamps[-1] if timestamps.size else total / 30.)])
            if reference_frame_range is None:
                reference_start = 0
                reference_end = max(STEPS - 1, max(reference_ids))
            else:
                reference_start, reference_end = reference_frame_range
                reference_start = int(reference_start)
                reference_end = max(reference_start + 1, int(reference_end))
            ref_window = [round(float(max(0, min(1, (min(reference_ids) - reference_start) /
                                                   (reference_end - reference_start)))), 4),
                          round(float(max(0, min(1, (max(reference_ids) - reference_start) /
                                                   (reference_end - reference_start)))), 4)]
            if ref_window[1] <= ref_window[0]:
                ref_window = [0., 1.]
            candidate = {
                'key': f'vlm.{component}.{hand}.{finger or "general"}',
                'code': 'VLM_FINGER' if component == 'finger_configuration' else 'VLM_DIFFERENCE',
                'component': component, 'hand': hand, 'finger': finger,
                'fingers': [value for value in finding.get('fingers', []) if value in valid_fingers],
                'phase': phase,
                'feature': finding.get('feature'), 'related_finger': finding.get('related_finger'),
                'observed_state': finding.get('observed_state'), 'expected_state': finding.get('expected_state'),
                'observed_finger': finding.get('observed_finger'),
                'severity': round(min(1., max(0., confidence)), 3),
                'confidence': round(min(1., max(0., confidence)), 3),
                'message': instruction, 'evidence': difference,
                'learner_frame_ids': learner_ids, 'reference_frame_ids': reference_ids,
                'learner_window': [round(learner_ids[0] / total, 4), round(learner_ids[-1] / total, 4)],
                'reference_window': ref_window, 'score': round(max(0., 1. - confidence), 3),
            }
            candidates.append(candidate)
        return max(candidates, key=lambda item: (item['component'] == 'finger_configuration',
                                                item['severity'], item['confidence']), default=None)

    def assess(self, target, result, raw, aspect, metadata=None, progress=None, prepared=None):
        if result['status'] != 'ok':
            return {'state': 'tracking', 'target': target}
        # Idle detection needs usable tracking somewhere in the capture. The stricter
        # comparison check below applies to the trimmed sign so pauses do not lower it.
        whole = describe(raw, aspect)
        if whole[2].any(axis=1).sum() < 6:
            return {'state': 'tracking', 'target': target}
        if not has_sign_activity(whole):
            return {'state': 'no_movement', 'target': target}
        decision = result['decision']
        if decision['state'] != 'accepted':
            return {'state': 'uncertain', 'target': target}
        if decision['label'] != target:
            return {'state': 'different_sign', 'target': target, 'recognised': decision['label']}
        records = self.reference_records(target)
        examples = [record['description'] for record in records] if records else self.examples(target)
        if not examples:
            return {'state': 'no_reference', 'target': target}
        interval = result['active_interval']
        active = raw[interval['trim_start']:interval['trim_end'] + 1]
        if len(active) < 6:
            return {'state': 'tracking', 'target': target}
        attempt = describe(active, aspect)
        details = []
        if records:
            details = [(record, detail) for record in records
                       if (detail := _compare_detail(attempt, record['description'])) is not None]
        else:
            details = [(None, {'scores': score}) for example in examples
                       if (score := compare(attempt, example)) is not None]
        if not details:
            return {'state': 'tracking', 'target': target}
        # Compare within a single recording variant.  Mixing incompatible
        # signer variants produces a blurred median guide and misleading
        # corrections, so the best-scoring variant owns the feedback pass.
        if records and details:
            variant_scores = defaultdict(list)
            for record, detail in details:
                variant_scores[record['row'].get('variant') or 'default'].append((record, detail))
            selected_variant = max(variant_scores,
                                   key=lambda key: np.mean([np.mean(item[1]['scores'])
                                                            for item in variant_scores[key]]))
            details = variant_scores[selected_variant]
            records = [record for record in records
                       if (record['row'].get('variant') or 'default') == selected_variant]
        best_record, best_detail = max(details, key=lambda item: np.mean(item[1]['scores']))
        best = best_detail['scores']
        similarity = dict(zip(METRICS, best))
        similarity['overall'] = float(best.mean())
        teaching_profile = self.teaching_profile(target, best_record) if best_record is not None else {}
        hands = self.hand_policy(target, best_record).get('active_hands', HAND_NAMES) if best_record else HAND_NAMES
        numeric = self.numerical_evidence(raw, aspect, metadata, interval, records, hands)
        calibration = self.component_calibration(target, records)
        assessment = assess_components(raw, aspect, numeric, hands, calibration)
        candidates = assessment['candidates']
        correction = {'outcome': 'unavailable', 'focus': None, 'component_scores': {},
                      'component_assessment': assessment, 'feedback_source': 'unavailable'}
        assessor = getattr(self, 'vlm', None)
        vlm_assessment = {'status': 'unavailable', 'version': VLM_VERSION,
                          'reason': 'Qwen analysis is not configured or is unavailable.',
                          'model': getattr(assessor, 'model', None), 'findings': [], 'validation': []}
        selected = []
        if assessor is not None and assessor.enabled:
            try:
                evidence = prepared or build_evidence(raw, aspect, numeric, hands)
                vlm_assessment = assessor.assess(target, teaching_profile.get('variant', 'default'),
                    [], [], evidence['payload'], **({'progress': progress} if progress else {}))
                supported, checks = interpret_findings(vlm_assessment, evidence)
                # A successful text assessment owns its findings. Local diagnoses stay separate.
                selected = supported
                correction['feedback_source'] = 'qwen_text'
                correction['outcome'] = ('try_adjustment' if supported else
                    'tracking_unclear' if vlm_assessment.get('outcome') == 'tracking_unclear' else
                    'assessment_limited' if checks else
                    'within_range' if vlm_assessment.get('outcome') == 'within_range' else 'no_clear_adjustment')
                rejected=[{'finger': c.get('finger'), 'reason': c.get('reason'),'error_code':c.get('error_code')} for c in checks if c['status']=='not_established']
                if not supported and checks and all(c.get('error_code')=='tracking_unclear' for c in checks):
                    correction['outcome']='tracking_unclear'
                if supported:
                    message=None
                elif checks:
                    codes={c.get('error_code') for c in checks}
                    message=('Hand tracking was unclear for these details. Keep the affected hand visible and try again.' if codes=={'tracking_unclear'} else
                        'The proposed adjustments did not agree consistently with the measured finger movements. No correction was selected; Review details explains why.' if codes<={'measurement_contradiction','measurement_unclear','measurement_ambiguous','non_signing_interval'} else
                        'Qwen returned feedback, but its evidence links or instructions could not be validated. Review details explains each rejected finding.')
                else: message=('Nice work! Your handshape and movement were within the reference range for the visual features we could assess. Try it once more to build consistency.' if correction['outcome']=='within_range' else
                    'Qwen did not identify a clear adjustment in the assessed components.')
                vlm_assessment.update(status='applied' if supported else 'feedback_rejected' if checks else 'completed', mode='text',
                    validation=checks, evidence=evidence['payload'],feedback_message=message,
                    feedback_diagnostics={'returned':len(vlm_assessment.get('findings',[])),'validated':len(checks),
                        'accepted':len(supported),'accepted_proposals':sum(c['status'] in ('model_assessment','grouped','duplicate') for c in checks),
                        'rejected':len(rejected),'grouped':sum(c['status']=='grouped' for c in checks),
                        'duplicates':sum(c['status']=='duplicate' for c in checks),'discarded_before_validation':0},
                    rejected_findings=rejected)
            except (VLMUnavailable, ValueError, TypeError, KeyError, IndexError) as exc:
                vlm_assessment = {'status': 'unavailable', 'version': VLM_VERSION,
                    'model': getattr(assessor, 'model', None), 'findings': [], 'reason': str(exc),
                    'attempts': getattr(exc, 'attempts', 0), 'retryable': getattr(exc, 'retryable', False),
                    **getattr(exc, 'diagnostics', {})}
        selected.sort(key=finding_rank, reverse=True)
        public_findings = []
        for finding in selected:
            focus = self._validated_vlm_focus({'findings': [finding]}, raw, metadata, teaching_profile, None)
            if focus is None:
                continue
            focus['key'] = finding['id']
            focus['overlay'] = _vlm_overlay(raw, aspect, metadata, focus)
            replay = _review_payload(raw, aspect, metadata, focus, focus['overlay'], len(records))
            public_findings.append({'id': finding['id'], 'source': finding['source'],
                'verification_status': finding.get('verification_status', 'supported'), 'focus': focus,
                'supporting_findings':finding.get('supporting_findings',[]),
                'guide': replay['guide'], 'errors': replay['errors']})
        correction['findings'] = public_findings
        correction['adjustment_count'] = sum(1+len(item['supporting_findings']) for item in public_findings)
        # Every supported correction is available immediately. Related fingers
        # share one instruction and replay, so there is no arbitrary three-item
        # display cutoff hiding an accepted difference.
        correction['initial_finding_limit']=len(public_findings)
        if vlm_assessment.get('mode')=='text':
            counts=vlm_assessment.setdefault('feedback_diagnostics',{})
            counts.update(replay_available=len(public_findings),initially_displayed=len(public_findings),
                additional_available=0,
                replay_unavailable=[f['id'] for f in selected if f['id'] not in {p['id'] for p in public_findings}])
        correction['selected_finding_id'] = public_findings[0]['id'] if public_findings else None
        correction['focus'] = public_findings[0]['focus'] if public_findings else None
        if public_findings:
            correction['outcome'] = 'try_adjustment'
        summary = vlm_assessment.get('inspection_summary', [])
        correction['inspection_summary'] = [item for item in summary if isinstance(item, dict)
            and item.get('hand') in HAND_NAMES and item.get('status') in ('examined', 'unclear', 'not_visible')
            and isinstance(item.get('component'), str)] if isinstance(summary, list) else []
        correction['local_assessment'] = {'outcome': assessment['outcome']}
        vlm_assessment.setdefault('validation', [])
        vlm_assessment['provider'] = getattr(assessor, 'provider', 'qwen_text')
        vlm_assessment['provider_name'] = getattr(assessor, 'display_name', 'Qwen')
        correction['vlm_assessment'] = vlm_assessment
        if correction['focus']:
            active_span = max(1, len(active) - 1)
            capture_span = max(1, len(raw) - 1)
            if not correction['focus'].get('learner_frame_ids'):
                window = correction['focus']['learner_window']
                correction['focus']['learner_window'] = [
                    round(float((int(interval['trim_start']) + value * active_span) / capture_span), 4)
                    for value in window
                ]
        correction['review'] = _review_payload(
            raw, aspect, metadata, correction.get('focus'),
            correction.get('focus', {}).get('overlay') if correction.get('focus') else None,
            len(records) if best_record is not None else 0)
        # Do not expose the legacy nested overlay as the primary contract.  It
        # remains for older clients, while the review object is authoritative.
        correction.setdefault('range_assessment', {})['teaching_profile'] = {
            'version': teaching_profile.get('version'),
            'sign': teaching_profile.get('sign', target),
            'variant': teaching_profile.get('variant', 'default'),
            'requirements': [requirement.get('id') for requirement in teaching_profile.get('requirements', ())],
            'available': bool(teaching_profile.get('requirements')),
        }
        payload = {'state': 'assessed', 'target': target, 'examples_compared': len(details),
                'similarity': {key: round(float(value), 4) for key, value in similarity.items()},
                'bands': {key: score_band(value) for key, value in similarity.items()},
                'feedback_version': CORRECTION_VERSION, **correction}
        if getattr(assessor, 'mode', '') == 'text':
            payload['analysis'] = {**vlm_assessment, 'mode': 'text'}
            cache = getattr(self, '_analysis_cache', {})
            cache = {k: v for k, v in cache.items() if monotonic() - v['created'] < 180}
            while len(cache) >= 8:
                cache.pop(next(iter(cache)))
            if 'evidence' in locals() and isinstance(evidence, dict) and 'payload' in evidence:
                key = uuid4().hex
                cache[key] = {'created': monotonic(), 'target': target, 'result': result, 'raw': raw,
                    'aspect': aspect, 'metadata': metadata, 'prepared': evidence}
                payload['analysis_retry_id'] = key
                payload['analysis'] = {**vlm_assessment, 'mode': 'text', 'evidence': evidence['payload']}
            self._analysis_cache = cache
        return payload

    def retry_analysis(self, key, progress=None):
        entry = getattr(self, '_analysis_cache', {}).get(key)
        if entry is None or monotonic() - entry['created'] >= 180:
            raise ValueError('Saved measurements expired. Record another attempt.')
        return self.assess(entry['target'], entry['result'], entry['raw'], entry['aspect'],
                           entry['metadata'], progress, prepared=entry['prepared'])
