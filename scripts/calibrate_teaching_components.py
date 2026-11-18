"""Calibrate comparison-first components on held-out signers, without API calls."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.learning import LearningCatalog
from demo.comparison import VERSION, EXPANSIONS, assess_components, specifications, component_key, reference_key
from demo.teaching_evidence import FINGERS, JOINTS


def synthetic_probe():
    """Software sensitivity check, deliberately separate from webcam accuracy."""
    detected, controls = 0, 0
    for hand, offset in [('left', 33), ('right', 54)]:
        reference = np.zeros((40, 75, 4))
        reference[:, offset] = [.5, .55, 0, 1]
        for n, joints in enumerate(JOINTS):
            x = .46 + .02 * n
            for j, (px, py) in zip(joints, [(x, .45), (x, .42), (x+.01, .45), (x+.015, .47)]):
                reference[:, offset+j] = [px, py, 0, 1]
        evidence = {'timestamps': (np.arange(40)/30).tolist(), 'aligned_reference_lookup': {
            i: [{'raw': reference[i], 'aspect': 4/3, 'signer': str(n)} for n in range(5)] for i in range(40)}}
        for finger, joints in zip(FINGERS, JOINTS):
            spec = dict(feature='finger_extension', hand=hand, finger=finger)
            settings = {component_key(spec): {'enabled': True, 'expansion': 1.25}}
            output = assess_components(reference, 4/3, evidence, [hand], settings)
            controls += int(output['outcome'] == 'within_range')
            actual = reference.copy()
            x = reference[0, offset+joints[0], 0]
            for j, y in zip(joints, [.45, .41, .37, .33]):
                actual[12:23, offset+j] = [x, y, 0, 1]
            output = assess_components(actual, 4/3, evidence, [hand], settings)
            detected += int(bool(output['candidates']) and output['candidates'][0]['finger'] == finger
                            and output['candidates'][0]['learner_frame_ids'] == [12, 22])
    return {'type': 'constructed_landmarks_only', 'raised_finger_cases': 10,
            'detected_and_localized': detected, 'unchanged_controls': 10,
            'controls_within_range': controls, 'real_webcam_accuracy': 'not_established'}


def calibrate(catalog, records, hands):
    keys = [component_key(s) for s in specifications(hands)]
    signers = {r['row'].get('signer') for r in records if r['row'].get('signer')}
    counts = {k: [] for k in keys}
    if len(signers) >= 5:
        for signer in sorted(signers):
            held = next(r for r in records if r['row'].get('signer') == signer)
            pool = [r for r in records if r['row'].get('signer') != signer]
            interval = {'trim_start': 0, 'trim_end': len(held['raw']) - 1}
            numeric = catalog.numerical_evidence(held['raw'], held['aspect'],
                {'fps': held['row'].get('output_fps') or 30}, interval, pool, hands)
            fold = {k: {} for k in keys}
            for expansion in EXPANSIONS:
                settings = {k: {'enabled': True, 'expansion': expansion} for k in keys}
                output = assess_components(held['raw'], held['aspect'], numeric, hands, settings, minimum_signers=4)
                for component in output['components']:
                    measured = component.get('measurement', {})
                    frames = measured.get('frames', [])
                    # Calibrate on observable moments; runtime still requires
                    # 90% coverage before declaring the attempt within range.
                    usable = measured.get('coverage', 0) >= .6
                    inside = sum(not f['supports'] and not f['contradicts'] for f in frames) / max(1, len(frames))
                    state = ('needs_adjustment' if component['status'] == 'needs_adjustment' else
                             'within_range' if usable and inside >= .9 else
                             'outside_range' if usable else 'tracking_unclear')
                    fold[component['id']][expansion] = state
            for k in keys:
                counts[k].append(fold[k])
    settings = {}
    for k in keys:
        selected = None
        for expansion in EXPANSIONS:
            states = [f[expansion] for f in counts[k] if f[expansion] != 'tracking_unclear']
            if len(states) >= 5 and sum(s == 'within_range' for s in states) / len(states) >= .9:
                selected = expansion
                break
        all_states = [f[selected or EXPANSIONS[-1]] for f in counts[k]]
        states = [s for s in all_states if s != 'tracking_unclear']
        settings[k] = {'enabled': selected is not None, 'expansion': selected or EXPANSIONS[-1],
            'signers': len(signers), 'evaluated_signers': len(states),
            'reference_acceptance': sum(s == 'within_range' for s in states) / max(1, len(states)),
            'false_corrections': sum(s == 'needs_adjustment' for s in states),
            'tracking_unclear': sum(s == 'tracking_unclear' for s in all_states),
            'reason': None if selected else 'Insufficient usable signers or failed held-out consistency.'}
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--signs', nargs='+', default=['apple', 'dog', 'family'])
    parser.add_argument('--output', type=Path, default=ROOT / 'demo/learning_calibration.json')
    args = parser.parse_args()
    catalog = LearningCatalog()
    report = {'version': VERSION, 'evaluation': 'leave_one_signer_out', 'acceptance_target': .9,
              'real_webcam_accuracy_verified': False, 'synthetic_evaluation': synthetic_probe(), 'signs': {}}
    for label in args.signs:
        records = catalog.reference_records(label)
        variants = {}
        for variant in sorted({r['row'].get('variant') or 'default' for r in records}):
            group = [r for r in records if (r['row'].get('variant') or 'default') == variant]
            hands = catalog.hand_policy(label, group[0]).get('active_hands', ('left', 'right'))
            settings = calibrate(catalog, group, hands)
            variants[variant] = {'reference_key': reference_key(group), 'components': settings}
            print(label, variant, sum(c['enabled'] for c in settings.values()), '/', len(settings), flush=True)
        report['signs'][label] = variants
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
