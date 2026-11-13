"""Reject-option decisions, live rearming and HTTP contract checks."""
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from demo.recognition import AcceptancePolicy, RecognitionGate
from demo.server import app
from demo.v3 import V3_API_VERSION


def result(score=.8, second=.1, label='apple'):
    return {'status': 'ok', 'language': 'sgsl', 'quality': {'frames': 32},
            'top3': [{'label': label, 'score': score}, {'label': 'bird', 'score': second}]}


class RecognitionTests(unittest.TestCase):
    def test_manual_thresholds_boundaries_and_missing_tracking(self):
        policy = AcceptancePolicy()
        for raw, expected in ((result(.49, .1), 'low_score'), (result(.5, .3), 'accepted'),
                              (result(.55, .4), 'ambiguous'), (result(.55, .25), 'accepted'),
                              (result(.95, .01), 'accepted')):
            with self.subTest(raw=raw):
                output = policy.apply(raw)
                self.assertEqual(output['decision']['reason'], expected)
                self.assertEqual(output['top3'], raw['top3'])
                self.assertEqual(output['decision']['label'], 'apple' if expected == 'accepted' else None)
        for raw in ({'status': 'insufficient_tracking', 'top3': []}, result(float('nan')), {'status': 'ok', 'top3': []}):
            self.assertIsNone(policy.apply(raw)['decision']['label'])
        self.assertEqual(policy.apply(result(.6, .4))['decision']['state'], 'accepted')
        self.assertEqual(policy.apply(result(.72, .65))['decision']['reason'], 'invalid_scores')

    def test_live_requires_consecutive_passing_updates_and_resets(self):
        gate = RecognitionGate(AcceptancePolicy())
        self.assertEqual(gate.apply(result(), 0)['decision']['state'], 'stabilizing')
        self.assertEqual(gate.apply(result(), 500)['decision']['state'], 'stabilizing')
        self.assertEqual(gate.apply(result(), 1000)['decision']['label'], 'apple')
        rejected = gate.apply(result(.4), 1500)['decision']
        self.assertEqual(rejected['state'], 'unknown'); self.assertIsNone(rejected['label'])
        self.assertEqual(gate.apply(result(), 2000)['decision']['stable_count'], 1)
        self.assertEqual(gate.apply(result(label='dog'), 2500)['decision']['stable_count'], 1)
        self.assertEqual(gate.apply(result(label='dog'), 6000)['decision']['stable_count'], 1)
        gate.reset()
        self.assertEqual(gate.apply(result(label='dog'), 6500)['decision']['stable_count'], 1)
        self.assertEqual(RecognitionGate(AcceptancePolicy()).apply(result(), 0)['decision']['stable_count'], 1)

    def test_settings_are_explicit_and_validated(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(AcceptancePolicy.from_env('sgsl'), AcceptancePolicy(.5, .2, 3))
            self.assertEqual(AcceptancePolicy.from_env('asl'), AcceptancePolicy(.5, .2, 3))
        with patch.dict(os.environ, {'SGSL_ACCEPT_SCORE': '.8', 'SGSL_ACCEPT_MARGIN': '.1', 'SGSL_STABLE_UPDATES': '2'}):
            policy = AcceptancePolicy.from_env('sgsl')
        self.assertEqual(policy, AcceptancePolicy(.8, .1, 2))
        self.assertFalse(policy.metadata()['calibrated'])
        for args in ((float('nan'), .2, 3), (.7, -.1, 3), (.7, .2, 0), (.7, .2, 1.5)):
            with self.assertRaises(ValueError): AcceptancePolicy(*args)

    def test_all_http_predictions_carry_manual_decisions(self):
        sgsl, asl, extractor = MagicMock(), MagicMock(), MagicMock()
        sgsl.predict.return_value = result(.4)
        asl.predict.return_value = {**result(.4), 'language': 'asl'}
        sgsl.metadata.return_value = {'language': 'sgsl'}
        asl.metadata.return_value = {'language': 'asl'}
        extractor.extract.return_value = ({'frames': [], 'reference_frames': []}, {})
        with patch('demo.server.V3Predictor', return_value=sgsl), patch('demo.server.BaselinePredictor', return_value=asl), \
             patch('demo.extraction.V3Extractor', return_value=extractor):
            with TestClient(app) as client:
                self.assertEqual(client.get('/api/models').json()['sgsl']['acceptance_policy']['stable_updates'], 3)
                requests = [('/api/predict', {'json': {'feature_version': V3_API_VERSION, 'landmark_stage': 'raw', 'frames': [], 'reference_frames': []}}),
                            ('/api/predict/asl', {'json': {'feature_version': 'holistic_browser_v1', 'landmark_stage': 'raw', 'frames': []}}),
                            ('/api/capture', {'content': b'fixture', 'headers': {'Content-Type': 'video/webm'}})]
                for endpoint, kwargs in requests:
                    response = client.post(endpoint, **kwargs)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()['decision']['state'], 'unknown')
                sgsl.predict.return_value = result()
                accepted = client.post(requests[0][0], **requests[0][1]).json()['decision']
                self.assertEqual(accepted['label'], 'apple')
                self.assertEqual(accepted['required_updates'], 1)


if __name__ == '__main__': unittest.main()
