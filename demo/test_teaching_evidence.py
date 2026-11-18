import unittest
import numpy as np

from demo.teaching_evidence import FINGERS, JOINTS, validate_proposal
from demo.test_learning import body_clip
from demo.learning import describe, _compare_detail, _teaching_alignment


def hand_clip(hand='left', extended=()):
    raw = body_clip()
    offset = 33 if hand == 'left' else 54
    for index in range(len(raw)):
        shift = .06 * index / (len(raw) - 1)
        raw[index, offset:offset + 21] = 0
        raw[index, offset] = (.5 + shift, .55, 0, 1)
        for finger, joints in enumerate(JOINTS):
            x = .46 + .02 * finger + shift
            points = ((x, .45), (x, .42), (x + .01, .45), (x + .015, .47))
            if FINGERS[finger] in extended:
                points = ((x, .45), (x, .41), (x, .37), (x, .33))
            for joint, (px, py) in zip(joints, points):
                raw[index, offset + joint] = (px, py, 0, 1)
    return raw


def evidence_for(reference, stamps=None, others=()):
    return {'timestamps': np.arange(len(reference)) / 30 if stamps is None else stamps,
            'aligned_reference_lookup': {
                i: [{'raw': ref[i], 'aspect': 4 / 3, 'signer': f'signer_{n}'}
                    for n, ref in enumerate([reference, *others])]
                for i in range(len(reference))}}


def proposal(feature='finger_extension', **kwargs):
    return {'feature': feature, 'hand': 'left', 'finger': 'pinky',
            'observed_state': 'extended', 'expected_state': 'curled',
            'learner_frame_ids': [8, 30], **kwargs}


class TeachingEvidenceTests(unittest.TestCase):
    def test_inactive_hand_tracking_does_not_exclude_usable_reference_alignment(self):
        actual = hand_clip('right')
        actual[:, 33:54] = 0
        reference = hand_clip('right')
        reference[:, 33:54] = hand_clip('left')[:, 33:54]
        a, b = describe(actual, 4 / 3), describe(reference, 4 / 3)
        self.assertIsNone(_compare_detail(a, b))
        self.assertIsNotNone(_teaching_alignment(a, b, ['right']))
        self.assertIsNone(_teaching_alignment(a, b, ['left']))
    def test_extension_checks_all_fingers_on_both_hands_without_sign_rules(self):
        for hand in ('left', 'right'):
            for finger in FINGERS:
                with self.subTest(hand=hand, finger=finger):
                    reference, actual = hand_clip(hand), hand_clip(hand, [finger])
                    result = validate_proposal(proposal(hand=hand, finger=finger), actual, 4 / 3, evidence_for(reference))
                    self.assertEqual(result['status'], 'supporting')

    def test_short_error_survives_correct_frames_in_same_cited_interval(self):
        reference = hand_clip()
        actual = reference.copy()
        extended = hand_clip(extended=['pinky'])
        actual[12:23] = extended[12:23]
        result = validate_proposal(proposal(), actual, 4 / 3, evidence_for(reference))
        self.assertEqual(result['status'], 'supporting')
        self.assertEqual(result['supported_interval'], [12, 22])

    def test_instruction_wording_does_not_reverse_the_structured_adjustment(self):
        reference = hand_clip(extended=['pinky'])
        result = validate_proposal(proposal(observed_state='curled', expected_state='extended',
            instruction='Extend your little finger while keeping your index finger curled.'),
            hand_clip(), 4 / 3, evidence_for(reference))
        self.assertEqual(result['status'], 'supporting')

    def test_opposite_evidence_is_distinct_from_unclear_tracking(self):
        reference = hand_clip(extended=['pinky'])
        actual = hand_clip()
        opposite = validate_proposal(proposal(), actual, 4 / 3, evidence_for(reference))
        self.assertEqual(opposite['status'], 'contradicting')
        actual[:, 50:54, 3] = 0
        unseen = validate_proposal(proposal(), actual, 4 / 3, evidence_for(reference))
        self.assertEqual(unseen['status'], 'unclear')
        self.assertEqual(unseen['reason'], 'tracking_unclear')

    def test_aligned_frames_own_validation_instead_of_unrelated_citations(self):
        reference = hand_clip(extended=['pinky'])
        evidence = evidence_for(reference)
        evidence['reference_lookup'] = {0: {'raw': hand_clip()[0], 'aspect': 4 / 3}}
        result = validate_proposal(proposal(reference_frame_ids=[0]), reference, 4 / 3, evidence)
        self.assertEqual(result['reason'], 'difference_not_established')

    def test_reference_variation_is_an_envelope_not_one_fixed_finger_pose(self):
        curled, extended = hand_clip(), hand_clip(extended=['pinky'])
        result = validate_proposal(proposal(), extended, 4 / 3, evidence_for(curled, others=[extended]))
        self.assertEqual(result['status'], 'unclear')
        self.assertEqual(result['frames'][0]['reference_signers'], 2)
        minority = validate_proposal(proposal(), extended, 4 / 3,
            evidence_for(curled, others=[curled, curled, curled, curled, extended]))
        self.assertEqual(minority['status'], 'unclear')

    def test_spacing_and_thumb_contact_use_the_two_named_fingers(self):
        reference = hand_clip()
        actual = reference.copy()
        actual[:, 41, 0] -= .12
        spaced = validate_proposal(proposal('finger_spacing', finger='index', related_finger='middle',
            observed_state='spread', expected_state='together'), actual, 4 / 3, evidence_for(reference))
        self.assertEqual(spaced['status'], 'supporting')
        reference[:, 37] = reference[:, 41]
        actual = reference.copy()
        actual[:, 37, 0] -= .15
        contact = validate_proposal(proposal('thumb_contact', finger='thumb', related_finger='index',
            observed_state='separated', expected_state='touching'), actual, 4 / 3, evidence_for(reference))
        self.assertEqual(contact['status'], 'supporting')

    def test_hand_location_and_movement_extent_and_direction(self):
        reference = hand_clip()
        actual = reference.copy()
        actual[:, 33:54, 1] -= .15
        location = validate_proposal(proposal('hand_location', finger='', observed_state='too_high', expected_state='lower'),
                                     actual, 4 / 3, evidence_for(reference))
        self.assertEqual(location['status'], 'supporting')
        reference[:, 33:54, 0] += np.linspace(0, .16, len(reference))[:, None]
        actual = reference.copy()
        actual[:, 33:54, 0] -= np.linspace(0, .2, len(actual))[:, None]
        extent = validate_proposal(proposal('movement_extent', finger='', observed_state='too_short', expected_state='larger'),
                                   actual, 4 / 3, evidence_for(reference))
        self.assertEqual(extent['status'], 'supporting')
        actual = reference.copy()
        actual[:, 33:54, 0] -= np.linspace(0, .4, len(actual))[:, None]
        direction = validate_proposal(proposal('movement_direction', finger='', observed_state='left', expected_state='right'),
                                      actual, 4 / 3, evidence_for(reference))
        self.assertEqual(direction['status'], 'supporting')

    def test_one_frame_spike_and_missing_structured_states_do_not_produce_advice(self):
        reference = hand_clip()
        actual = reference.copy(); actual[15] = hand_clip(extended=['pinky'])[15]
        self.assertEqual(validate_proposal(proposal(), actual, 4 / 3, evidence_for(reference))['status'], 'unclear')
        result = validate_proposal(proposal(observed_state='', expected_state=''), actual, 4 / 3, evidence_for(reference))
        self.assertEqual(result['reason'], 'invalid_structured_states')


if __name__ == '__main__':
    unittest.main()
