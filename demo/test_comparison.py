import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from demo.comparison import assess_components, component_key, specifications
from demo.learning import LearningCatalog
from demo.test_teaching_evidence import hand_clip, evidence_for
from demo.vlm import VLMUnavailable


class ComparisonTests(unittest.TestCase):
    def settings(self, hands=('left',)):
        return {component_key(s): {'enabled': True, 'expansion': 1.25} for s in specifications(hands)
                if s['feature'] == 'finger_extension'}

    def evidence(self, reference):
        return evidence_for(reference, others=[reference.copy() for _ in range(4)])

    def test_all_fingers_are_independently_detected_and_control_is_positive(self):
        for hand in ('left', 'right'):
            reference = hand_clip(hand)
            settings = self.settings([hand])
            ev = self.evidence(reference)
            control = assess_components(reference, 4/3, ev, [hand], settings)
            self.assertEqual(control['outcome'], 'within_range')
            for finger in ('thumb', 'index', 'middle', 'ring', 'pinky'):
                actual = reference.copy()
                actual[12:23] = hand_clip(hand, [finger])[12:23]
                result = assess_components(actual, 4/3, ev, [hand], settings)
                self.assertEqual(result['outcome'], 'try_adjustment')
                self.assertEqual(result['candidates'][0]['finger'], finger)
                self.assertEqual(result['candidates'][0]['learner_frame_ids'], [12, 22])

    def test_missing_tracking_is_not_success_and_spike_is_not_a_correction(self):
        reference = hand_clip(); ev = self.evidence(reference)
        actual = reference.copy(); actual[:, 33:54] = 0
        self.assertEqual(assess_components(actual, 4/3, ev, ['left'], self.settings())['outcome'], 'tracking_unclear')
        actual = reference.copy(); actual[15] = hand_clip(extended=['pinky'])[15]
        self.assertFalse(assess_components(actual, 4/3, ev, ['left'], self.settings())['candidates'])
        self.assertEqual(assess_components(reference, 4/3, ev, ['left'], {})['outcome'], 'assessment_limited')

    def integration(self, provider):
        reference = hand_clip(); raw = hand_clip(extended=['pinky'])
        record = {'raw': reference, 'aspect': 4/3, 'row': {'variant': 'default', 'signer': 'test'}}
        from demo.learning import describe
        record['description'] = describe(reference, 4/3)
        catalog = object.__new__(LearningCatalog)
        catalog.reference_records = lambda _: [record]
        catalog.hand_policy = lambda *args: {'active_hands': ['left']}
        catalog.component_calibration = lambda *args: self.settings()
        catalog.vlm = provider
        accepted = {'status': 'ok', 'decision': {'state': 'accepted', 'label': 'apple'},
                    'active_interval': {'trim_start': 0, 'trim_end': len(raw)-1}}
        ev = self.evidence(reference)
        with patch.object(catalog, 'numerical_evidence', return_value=ev):
            return catalog.assess('apple', accepted, raw, 4/3, {'timestamps': np.arange(len(raw))/30})

    def test_api_failure_reports_unavailable_without_local_corrections(self):
        def fail(*args):
            raise VLMUnavailable('output_truncated', attempts=1, diagnostics={
                'response_received': True, 'usage': {'total_tokens': 21000}, 'finish_reason': 'length'})
        result = self.integration(SimpleNamespace(enabled=True, mode='text', model='test', assess=fail))
        self.assertEqual(result['feedback_source'], 'unavailable')
        self.assertEqual(result['outcome'], 'unavailable')
        self.assertIsNone(result['focus'])
        self.assertEqual(result['findings'], [])
        self.assertEqual(result['adjustment_count'], 0)
        self.assertIsNone(result['selected_finding_id'])
        self.assertEqual(result['vlm_assessment']['status'], 'unavailable')
        self.assertEqual(result['vlm_assessment']['usage']['total_tokens'], 21000)
        self.assertEqual(result['vlm_assessment']['finish_reason'], 'length')
        self.assertIsNone(result['review']['guide'])



if __name__ == '__main__':
    unittest.main()
