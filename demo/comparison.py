"""Learning-only comparison-first assessment. No sign-specific error rules."""
import hashlib
import json

import numpy as np

from demo.teaching_evidence import FINGERS, FEATURE_COMPONENT, STATES, validate_proposal

VERSION = 'component_ranges_v2'
EXPANSIONS = (1., 1.25, 1.5, 2.)


def reference_key(records):
    rows = sorted((r['row'].get('landmark_sha256', ''), r['row'].get('signer', ''),
                   r['row'].get('reference_trim_start_frame'), r['row'].get('reference_trim_end_frame'))
                  for r in records)
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def specifications(hands):
    for hand in hands:
        for finger in FINGERS:
            yield dict(feature='finger_extension', hand=hand, finger=finger)
        for a, b in zip(FINGERS, FINGERS[1:]):
            yield dict(feature='finger_spacing', hand=hand, finger=a, related_finger=b)
        for finger in FINGERS[1:]:
            yield dict(feature='thumb_contact', hand=hand, finger='thumb', related_finger=finger)
        for axis in ('x', 'y'):
            yield dict(feature='hand_location', hand=hand, finger='', axis=axis)
        for feature in ('movement_extent', 'movement_direction'):
            yield dict(feature=feature, hand=hand, finger='')


def component_key(spec):
    return '.'.join(str(spec.get(k) or '') for k in ('hand', 'feature', 'finger', 'related_finger', 'axis'))


def instruction(spec):
    hand = spec['hand']; finger = spec.get('finger', '').replace('pinky', 'little')
    other = spec.get('related_finger', '').replace('pinky', 'little')
    expected = spec['expected_state']
    if spec['feature'] == 'finger_extension':
        action = 'Curl' if expected == 'curled' else 'Extend'
        return f'{action} your {hand} {finger} finger while keeping the rest of the handshape steady.'
    if spec['feature'] == 'finger_spacing':
        action = 'Bring' if expected == 'together' else 'Move'
        relation = 'closer together' if expected == 'together' else 'farther apart'
        return f'{action} your {hand} {finger} and {other} fingers {relation} during the highlighted section.'
    if spec['feature'] == 'thumb_contact':
        relation = 'closer to' if expected == 'touching' else 'farther from'
        return f'Move your {hand} thumb {relation} your {other} finger during the highlighted section.'
    if spec['feature'] == 'hand_location':
        if expected in ('higher', 'lower'):
            return f'Move your {hand} hand {expected} during the highlighted section.'
        # Horizontal displacement is relative to the unmirrored shoulder axis.
        inward = (hand == 'right' and expected == 'right') or (hand == 'left' and expected == 'left')
        return f'Move your {hand} hand {"toward" if inward else "away from"} the centre of your chest during the highlighted section.'
    if spec['feature'] == 'movement_extent':
        return f'Move your {hand} hand through a {"wider" if expected == "larger" else "smaller"} path during the highlighted section.'
    return f'Follow the demonstrated direction with your {hand} hand during the highlighted section.'


def assess_components(raw, aspect, evidence, hands, calibration, minimum_signers=5):
    """Scan each supported component independently of provider proposals."""
    ids = sorted(evidence.get('aligned_reference_lookup', {}))
    checks, candidates = [], []
    for spec in specifications(hands):
        key = component_key(spec)
        setting = calibration.get(key, {})
        if not setting.get('enabled') or not ids:
            checks.append(dict(id=key, **spec, status='unavailable', reason=setting.get('reason', 'Not calibrated.')))
            continue
        # At least five distinct valid examples must support each measured moment.
        aligned = {i: refs for i, refs in evidence['aligned_reference_lookup'].items()
                   if len({r['signer'] for r in refs}) >= minimum_signers}
        ev = {**evidence, 'aligned_reference_lookup': aligned, 'expansion': setting['expansion'], 'minimum_signers': minimum_signers}
        pairs = list(STATES.get(spec['feature'], {}))
        if spec['feature'] == 'hand_location':
            pairs = [p for p in pairs if (p[1] in ('left', 'right')) == (spec['axis'] == 'x')]
        if spec['feature'] == 'movement_direction':
            pairs = [('different', 'reference_direction')]
        evaluations = []
        for observed, expected in pairs:
            finding = {**spec, 'observed_state': observed, 'expected_state': expected,
                       'learner_frame_ids': [ids[0], ids[-1]]}
            measured = validate_proposal(finding, raw, aspect, ev)
            # Count valid metric support, not just nominal aligned signer count.
            frames = measured['frames']
            evaluations.append(measured)
            if measured['status'] == 'supporting':
                interval = measured['supported_interval']
                moments = [f for f in frames if interval[0] <= f['learner_frame'] <= interval[1]]
                deviations = [max(abs(np.asarray(f['actual']) - (np.asarray(f['expected_low']) + f['expected_high']) / 2) /
                                  np.maximum((np.asarray(f['expected_high']) - f['expected_low']) / 2, .001)) for f in moments]
                candidate = {**finding, 'id': key, 'component': FEATURE_COMPONENT[spec['feature']],
                             'learner_frame_ids': interval, 'reference_frame_ids': [0],
                             'instruction': instruction(finding), 'difference': 'A persistent difference was measured during the highlighted section.',
                             'confidence': .9, 'assessable': True, 'measurement': measured,
                             'severity': float(np.median(deviations)),
                             'duration': float(evidence['timestamps'][interval[1]] - evidence['timestamps'][interval[0]])}
                candidates.append(candidate)
                break
        found = next((c for c in candidates if c['id'] == key), None)
        coverage = min((v.get('coverage', 0) for v in evaluations), default=0)
        if found:
            state = 'needs_adjustment'
        elif coverage < .9:
            state = 'tracking_unclear'
        else:
            frames = evaluations[0].get('frames', [])
            inside = [not f['supports'] and not f['contradicts'] for f in frames]
            state = 'within_range' if inside and np.mean(inside) >= .9 else 'unavailable'
        checks.append(dict(id=key, **spec, status=state, coverage=coverage,
                           reason=None if state == 'within_range' else evaluations[-1].get('reason'),
                           measurement=evaluations[0] if evaluations else {}))
    candidates.sort(key=lambda c: (c['component'] == 'finger_configuration', c['severity'], c['duration']), reverse=True)
    enabled = [c for c in checks if calibration.get(c['id'], {}).get('enabled')]
    outcome = ('try_adjustment' if candidates else 'tracking_unclear' if any(c['status'] == 'tracking_unclear' for c in enabled)
               else 'within_range' if enabled and all(c['status'] == 'within_range' for c in enabled) else 'assessment_limited')
    return dict(version=VERSION, outcome=outcome, components=checks, candidates=candidates[:3])
