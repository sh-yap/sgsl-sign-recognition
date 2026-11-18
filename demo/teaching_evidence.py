"""Sign-independent, temporally aligned checks for visual teaching proposals.

These checks corroborate a proposal; absence of support is never a correctness
grade. No sign names or English instruction parsing are used here.
"""
import numpy as np

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
JOINTS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
          (13, 14, 15, 16), (17, 18, 19, 20))
STATES = {
    'finger_extension': {('extended', 'curled'): 1, ('curled', 'extended'): -1},
    'finger_spacing': {('spread', 'together'): 1, ('together', 'spread'): -1},
    'thumb_contact': {('separated', 'touching'): 1, ('touching', 'separated'): -1},
    'hand_location': {('too_high', 'lower'): ('y', -1), ('too_low', 'higher'): ('y', 1),
                      ('too_left', 'right'): ('x', -1), ('too_right', 'left'): ('x', 1)},
    'movement_extent': {('too_short', 'larger'): -1, ('too_long', 'smaller'): 1},
}
FEATURE_COMPONENT = {'finger_extension': 'finger_configuration', 'finger_spacing': 'finger_configuration',
                     'thumb_contact': 'finger_configuration', 'hand_location': 'location',
                     'movement_extent': 'movement', 'movement_direction': 'movement'}


def _hand(frame, aspect, hand, required):
    slot = 0 if hand == 'left' else 1
    points = np.asarray(frame)[33 + 21 * slot:54 + 21 * slot]
    required = sorted(set([0, 9, *required]))
    if (len(points) != 21 or not np.isfinite(points[required]).all() or
            (points[required, 3] < .35).any() or
            (points[required, :2] < 0).any() or (points[required, :2] > 1).any()):
        return None
    xyz = points[:, :3] * [aspect, 1., aspect]
    palm = np.linalg.norm(xyz[9] - xyz[0])
    return (xyz, palm) if palm >= .01 else None


def _wrist(frame, aspect, hand):
    pose = np.asarray(frame)
    if not np.isfinite(pose[[11, 12]]).all() or (pose[[11, 12], 3] < .4).any():
        return None
    hand_points = _hand(frame, aspect, hand, [0])
    if hand_points is None:
        return None
    shoulders = pose[[11, 12], :2] * [aspect, 1.]
    width = np.linalg.norm(shoulders[0] - shoulders[1])
    if width < .03:
        return None
    return (hand_points[0][0, :2] - shoulders.mean(axis=0)) / width


def _metric(frame, aspect, finding):
    feature, finger, other = finding['feature'], finding.get('finger'), finding.get('related_finger')
    hand = finding['hand']
    if feature == 'hand_location':
        wrist = _wrist(frame, aspect, hand)
        return None if wrist is None else np.array([wrist[0 if finding['expected_state'] in ('left', 'right') else 1]])
    if finger not in FINGERS:
        return None
    joints = JOINTS[FINGERS.index(finger)]
    required = list(joints)
    if feature in ('finger_spacing', 'thumb_contact'):
        if other not in FINGERS or finger == other:
            return None
        required += list(JOINTS[FINGERS.index(other)])
    value = _hand(frame, aspect, hand, required)
    if value is None:
        return None
    xyz, palm = value
    if feature in ('finger_spacing', 'thumb_contact'):
        other_tip = JOINTS[FINGERS.index(other)][-1]
        return np.array([np.linalg.norm(xyz[joints[-1]] - xyz[other_tip]) / palm])
    mcp, pip, dip, tip = xyz[list(joints)]
    lengths = [np.linalg.norm(pip - mcp), np.linalg.norm(dip - pip), np.linalg.norm(tip - dip)]
    if min(lengths) < .025 * palm or max(lengths) > 1.5 * palm:
        return None
    def angle(a, b):
        return np.degrees(np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1., 1.)))
    return np.array([np.linalg.norm(tip - xyz[0]) / palm, np.linalg.norm(tip - mcp) / palm,
                     (angle(mcp - pip, dip - pip) + angle(pip - dip, tip - dip)) / 2])


def _run(mask, ids, timestamps):
    indexes = np.flatnonzero(mask)
    if not len(indexes):
        return None
    runs = np.split(indexes, np.flatnonzero(np.diff(indexes) > 1) + 1)
    runs = [r for r in runs if len(r) >= 2 and timestamps[ids[r[-1]]] - timestamps[ids[r[0]]] >= .25]
    return max(runs, key=len) if runs else None


def validate_proposal(finding, raw, aspect, evidence):
    """Return supporting/contradicting/unclear evidence with reproducible measurements."""
    feature = finding.get('feature', '')
    observed, expected = finding.get('observed_state', ''), finding.get('expected_state', '')
    detail = {'feature': feature, 'hand': finding.get('hand'), 'finger': finding.get('finger'),
              'observed_state': observed, 'expected_state': expected,
              'difference': finding.get('difference', ''), 'instruction': finding.get('instruction', ''),
              'status': 'unclear', 'reason': '', 'frames': []}
    def finish(reason, summary, status='unclear'):
        detail.update(reason=reason, summary=summary, status=status)
        return detail
    if feature not in FEATURE_COMPONENT or finding.get('hand') not in ('left', 'right'):
        return finish('unsupported_feature', 'This type of visual difference cannot yet be verified from the tracked points.')
    if feature in STATES and (observed, expected) not in STATES[feature]:
        return finish('invalid_structured_states', 'The proposed observed and intended states are missing or incompatible.')
    if feature in ('finger_extension', 'finger_spacing', 'thumb_contact'):
        if finding.get('finger') not in FINGERS:
            return finish('unknown_finger', 'The proposed correction does not identify a tracked finger.')
        if feature in ('finger_spacing', 'thumb_contact') and (
                finding.get('related_finger') not in FINGERS or finding['finger'] == finding['related_finger']):
            return finish('unknown_related_finger', 'A spacing or contact correction must identify both fingers.')
        if feature == 'thumb_contact' and 'thumb' not in (finding['finger'], finding['related_finger']):
            return finish('unknown_related_finger', 'A thumb contact correction must identify the thumb.')
    ids = list(range(min(finding['learner_frame_ids']), max(finding['learner_frame_ids']) + 1))
    aligned = evidence.get('aligned_reference_lookup', {})
    stamps = np.asarray(evidence.get('timestamps', []), dtype=float)
    if len(stamps) != len(raw):
        return finish('missing_timestamps', 'The recording timing is unavailable for a persistent correction.')
    if not aligned:
        return finish('missing_alignment', 'Corresponding reference moments are unavailable for this correction.')
    supports, contradicts, usable = [], [], []
    units = 'degrees' if feature == 'movement_direction' else 'shoulder widths' if feature in ('hand_location', 'movement_extent') else 'palm lengths'
    detail['units'] = 'palm lengths, palm lengths, degrees' if feature == 'finger_extension' else units
    actual_path, reference_paths = [], {}
    if feature in ('movement_extent', 'movement_direction'):
        for index in ids:
            a = _wrist(raw[index], aspect, finding['hand'])
            actual_path.append(a)
            for ref in aligned.get(index, []):
                reference_paths.setdefault(ref['signer'], {})[index] = _wrist(ref['raw'], ref['aspect'], finding['hand'])
        def path_length(path):
            if len(path) < 2 or any(p is None for p in path):
                return None
            # Resample both paths on the same timeline to avoid counting tracker
            # jitter as additional movement simply because one clip has more frames.
            values = np.array(path)
            sample = np.rint(np.linspace(0, len(values) - 1, min(12, len(values)))).astype(int)
            return float(np.linalg.norm(np.diff(values[sample], axis=0), axis=1).sum())
        extent_a = path_length(actual_path)
        extent_refs = [path_length([path.get(i) for i in ids]) for path in reference_paths.values()]
    for position, index in enumerate(ids):
        refs = aligned.get(index, [])
        if feature == 'movement_extent':
            actual = None if extent_a is None else np.array([extent_a])
            values = [np.array([x]) for x in extent_refs if x is not None]
            direction, floor = STATES[feature][(observed, expected)], np.array([.12])
        elif feature == 'movement_direction':
            if observed not in ('left', 'right', 'up', 'down', 'reversed', 'different') or expected not in ('left', 'right', 'up', 'down', 'reference_direction'):
                return finish('invalid_structured_states', 'The proposed movement direction is not verifiable in this camera view.')
            lo, hi = max(0, position - 2), min(len(ids) - 1, position + 2)
            dt = stamps[ids[hi]] - stamps[ids[lo]]
            def velocity(path):
                a, b = path.get(ids[lo]), path.get(ids[hi])
                return None if a is None or b is None or dt <= 0 else (b - a) / dt
            av = velocity(dict(zip(ids, actual_path)))
            errors = []
            if av is not None and np.linalg.norm(av) > .1:
                for path in reference_paths.values():
                    rv = velocity(path)
                    if rv is not None and np.linalg.norm(rv) > .1:
                        axes = {'left': np.array([-1., 0]), 'right': np.array([1., 0]),
                                'up': np.array([0., -1.]), 'down': np.array([0., 1.])}
                        if expected in axes and np.dot(rv / np.linalg.norm(rv), axes[expected]) < .65:
                            continue
                        if observed in axes and np.dot(av / np.linalg.norm(av), axes[observed]) < .65:
                            continue
                        cosine = np.dot(av, rv) / (np.linalg.norm(av) * np.linalg.norm(rv))
                        errors.append(float(np.degrees(np.arccos(np.clip(cosine, -1., 1.)))))
            actual = np.array([min(errors)]) if errors else None
            values, direction, floor = [np.array([0.]) for _ in errors], 1, np.array([120. if observed == 'reversed' else 45.])
        else:
            actual = _metric(raw[index], aspect, finding)
            by_signer = {}
            for ref in refs:
                value = _metric(ref['raw'], ref['aspect'], finding)
                if value is not None:
                    by_signer.setdefault(ref['signer'], value)
            values = list(by_signer.values())
            direction = STATES[feature][(observed, expected)]
            if feature == 'hand_location':
                direction = direction[1]
            floor = np.array([.10, .10, 12.]) if feature == 'finger_extension' else np.array([.12])
        valid = actual is not None and np.isfinite(actual).all() and len(values) >= evidence.get('minimum_signers', 1)
        if valid:
            pool = np.array(values)
            centre = np.median(pool, axis=0)
            # Every usable example is an acceptable observation. Do not trim
            # away a minority signer and then call that same example an error.
            low, high = pool.min(axis=0), pool.max(axis=0)
            spread = np.maximum(np.maximum(centre - low, high - centre) * evidence.get('expansion', 1.25), floor)
            lower, upper = np.maximum(0., centre - spread), centre + spread
            if feature == 'hand_location':
                lower = centre - spread
            if feature == 'finger_extension':
                upper[2] = min(180., upper[2])
            signed = (actual - centre) * direction
            votes = 2 if feature == 'finger_extension' else 1
            support = int(np.sum(signed > spread)) >= votes
            contradiction = int(np.sum(signed < -spread)) >= votes
            detail['frames'].append({'learner_frame': index, 'time': round(float(stamps[index]), 4),
                                     'actual': np.round(actual, 4).tolist(),
                                     'expected_low': np.round(lower, 4).tolist(),
                                     'expected_high': np.round(upper, 4).tolist(),
                                     'reference_signers': len(values), 'supports': bool(support),
                                     'contradicts': bool(contradiction)})
        else:
            support = contradiction = False
        usable.append(valid); supports.append(support); contradicts.append(contradiction)
    detail['coverage'] = round(float(np.mean(usable)), 3)
    if np.mean(usable) < evidence.get('required_coverage', 0.):
        return finish('tracking_unclear', 'The proposed interval has insufficient reliable measurements.')
    run = _run(supports, ids, stamps)
    if run is not None:
        detail['supported_interval'] = [ids[run[0]], ids[run[-1]]]
        return finish('aligned_difference', 'Aligned measurements support this correction for at least 0.25 seconds.', 'supporting')
    if _run(contradicts, ids, stamps) is not None:
        return finish('opposite_measured_difference', 'The aligned measurements indicate the opposite adjustment; this suggestion was withheld.', 'contradicting')
    if np.mean(usable) < .6:
        return finish('tracking_unclear', 'Too few reliable finger or hand points were available to verify this suggestion.')
    return finish('difference_not_established', 'Tracking was available, but a persistent difference outside the reference range was not established.')
