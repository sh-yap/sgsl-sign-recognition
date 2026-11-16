import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

from demo.learning import BUNDLED_MEDIA, LearningCatalog, compare, describe
from demo.recognition import AcceptancePolicy
from demo.server import app


def clip():
    raw = np.zeros((40, 75, 4), dtype=np.float32)
    raw[:, 11] = (.35, .4, 0, 1)
    raw[:, 12] = (.65, .4, 0, 1)
    t = np.linspace(0, 1, len(raw))
    raw[:, 33:54, 0] = (.45 + .08 * t)[:, None] + np.linspace(0, .03, 21)
    raw[:, 33:54, 1] = (.48 - .09 * np.sin(np.pi * t))[:, None] + np.linspace(0, .08, 21)
    raw[:, 33:54, 3] = 1
    return raw


class PracticeTests(unittest.TestCase):
    def test_all_practice_signs_have_bundled_videos_and_posters(self):
        catalog = LearningCatalog()
        with patch.object(catalog, 'media', None):
            self.assertEqual(len(catalog.classes), 35)
            for item in catalog.options():
                label = item['label']
                with self.subTest(label=label):
                    self.assertEqual(item['video_url'], f'/static/assets/learning/{label}.mp4')
                    self.assertTrue((BUNDLED_MEDIA / f'{label}-poster.webp').is_file())

    def test_placement_and_handshape_are_separate_from_path_similarity(self):
        raw = clip()
        reference = describe(raw, 4 / 3)
        moved = raw.copy()
        moved[:, 33:54, 0] += .15
        movement, location, shape = compare(describe(moved, 4 / 3), reference)
        self.assertGreater(movement, .99)
        self.assertLess(location, .45)
        self.assertGreater(shape, .99)

        fingers = raw.copy()
        fingers[:, 41, 1] += .095
        movement, location, shape = compare(describe(fingers, 4 / 3), reference)
        self.assertGreater(movement, .99)
        self.assertGreater(location, .99)
        self.assertLess(shape, .70)

    def test_cannot_score_from_only_one_hand_when_both_are_needed(self):
        raw = clip()
        both = raw.copy()
        both[:, 54:75] = raw[:, 33:54]
        both[:, 54:75, 0] -= .2
        self.assertIsNone(compare(describe(raw, 4 / 3), describe(both, 4 / 3)))

    def test_practice_keeps_tracking_idle_and_confirmation_separate(self):
        raw = clip()
        catalog = object.__new__(LearningCatalog)
        catalog.examples = lambda label: [describe(raw, 4 / 3)]
        accepted = {'status': 'ok', 'decision': {'state': 'accepted', 'label': 'apple'},
                    'active_interval': {'trim_start': 0, 'trim_end': len(raw) - 1}}
        samples = [
            ('tracking', {'status': 'insufficient_tracking'}, raw),
            ('no_movement', accepted, np.repeat(raw[:1], len(raw), axis=0)),
            ('uncertain', {**accepted, 'decision': {'state': 'unknown'}}, raw),
            ('different_sign', {**accepted, 'decision': {'state': 'accepted', 'label': 'bird'}}, raw),
        ]
        for expected, response, frames in samples:
            with self.subTest(expected=expected):
                scored = catalog.assess('apple', response, frames, 4 / 3)
                self.assertEqual(scored['state'], expected)
                self.assertNotIn('similarity', scored)
        scored = catalog.assess('apple', accepted, raw, 4 / 3)
        self.assertEqual(scored['state'], 'assessed')
        self.assertEqual(scored['similarity'], dict.fromkeys(('overall', 'movement', 'location', 'handshape'), 1.0))

    def test_http_uses_one_extraction_and_does_not_pass_target_to_classifier(self):
        raw = clip()
        predicted = {'status': 'ok', 'top3': [{'label': 'apple', 'score': .8}, {'label': 'bird', 'score': .1}],
                     'active_interval': {'trim_start': 0, 'trim_end': len(raw) - 1}}
        catalog = object.__new__(LearningCatalog)
        catalog.classes = ['apple', 'bird']; catalog.rows = {}
        catalog.examples = lambda label: [describe(raw, 4 / 3)]
        body = {'content': b'fixture capture', 'headers': {'Content-Type': 'video/webm;codecs=vp8'}}
        with tempfile.TemporaryDirectory() as folder:
            catalog.media = Path(folder).resolve()
            (catalog.media / 'private.mp4').write_bytes(b'must not be served')
            with patch('demo.server.LearningCatalog', return_value=catalog), \
                    patch('demo.server.BaselinePredictor'), patch('demo.server.V3Predictor') as predictor, \
                    patch('demo.extraction.V3Extractor') as extractor, \
                    patch.dict(os.environ, {'SGSL_PIPELINE': 'v3'}):
                predictor.return_value.classes = catalog.classes
                predictor.return_value.predict.return_value = predicted
                extractor.return_value.extract.return_value = ({'frames': raw, 'reference_frames': raw}, {'aspect': 4 / 3})
                with TestClient(app) as client:
                    app.state.acceptance['sgsl'] = AcceptancePolicy()
                    options = client.get('/api/learning/catalog').json()
                    self.assertTrue(options['ready'])
                    self.assertEqual({item['label']: item['video_url'] for item in options['signs']},
                                     {'apple': '/static/assets/learning/apple.mp4',
                                      'bird': '/static/assets/learning/bird.mp4'})
                    reference = client.get(options['signs'][0]['video_url'])
                    self.assertEqual(reference.headers['content-type'], 'video/mp4')
                    self.assertEqual(reference.content, (BUNDLED_MEDIA / 'apple.mp4').read_bytes())
                    (catalog.media / 'apple.mp4').write_bytes(b'reference')
                    self.assertEqual(client.get('/api/learning/catalog').json()['signs'][0]['video_url'],
                                     '/api/learning/reference/apple')
                    self.assertEqual(client.get('/api/learning/reference/apple', headers={'Range': 'bytes=0-2'}).content, b'ref')
                    self.assertEqual(client.get('/api/learning/reference/private').status_code, 404)
                    self.assertEqual(client.post('/api/learning/assess/invalid', **body).status_code, 404)
                    self.assertEqual(client.post('/api/learning/assess/apple', content=b'invalid').status_code, 415)
                    assessed = client.post('/api/learning/assess/apple', **body)
                    self.assertEqual(assessed.status_code, 200, assessed.text)
                    self.assertEqual(assessed.json()['state'], 'assessed')
                    extractor.return_value.extract.assert_called_once_with(body['content'])
                    self.assertEqual(set(predictor.return_value.predict.call_args.kwargs), {'frames', 'reference_frames'})
                    app.state.acceptance['sgsl'] = AcceptancePolicy(min_score=.9)
                    rejected = client.post('/api/learning/assess/apple', **body)
                    self.assertEqual(rejected.json(), {'state': 'uncertain', 'target': 'apple'})
