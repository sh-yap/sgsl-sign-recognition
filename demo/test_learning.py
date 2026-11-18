import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

from demo.learning import BUNDLED_MEDIA, LearningCatalog, _compare_detail, _finger_features, _make_corrections, compare, describe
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


def body_clip():
    raw = clip()
    t = np.linspace(0, 1, len(raw))
    raw[:, 13] = (.35, .55, 0, 1)
    raw[:, 14] = (.70, .55, 0, 1)
    raw[:, 15, :3] = np.column_stack((.45 + .08 * t, .48 - .09 * np.sin(np.pi * t), np.zeros(len(raw))))
    raw[:, 15, 3] = 1
    raw[:, 16] = (.72, .70, 0, 1)
    return raw


class PracticeTests(unittest.TestCase):
    def test_learning_profiles_cover_initial_three_signs(self):
        catalog = object.__new__(LearningCatalog)
        for label in ('apple', 'dog', 'family'):
            with self.subTest(label=label):
                profile = catalog.teaching_profile(label, {'row': {'variant': 'default'}})
                self.assertEqual(profile['version'], 'teaching_profiles_v1')
                self.assertGreaterEqual(len(profile['requirements']), 1)
                self.assertTrue(all(requirement['hand'] in ('left', 'right')
                                    for requirement in profile['requirements']))

    def test_finger_profile_flags_an_extended_index_with_specific_instruction(self):
        reference = body_clip()
        reference[:, 54:75] = reference[:, 33:54]
        reference[:, 54:75, 0] += .20
        attempt = reference.copy()
        # Deliberately straighten the right index relative to the reference.
        attempt[:, 59:63, 1] -= .25
        description = describe(reference, 4 / 3)
        records = [{'raw': reference.copy(), 'aspect': 4 / 3, 'description': description,
                    'row': {'signer': f'signer_{index:02d}'}} for index in range(1, 9)]
        detail = _compare_detail(describe(attempt, 4 / 3), description)
        correction = _make_corrections(
            attempt, records, records[0], detail, 4 / 3,
            teaching_profile={'range_expansion': 1.25, 'requirements': [{
                'id': 'right.index.curled', 'hand': 'right', 'finger': 'index',
                'state': 'curled', 'message': 'Curl your right index finger.'
            }]})
        self.assertEqual(correction['focus']['code'], 'FINGER_TOO_EXTENDED')
        self.assertEqual(correction['focus']['finger'], 'index')
        self.assertIn('Curl your right index finger', correction['focus']['message'])

    def test_consistency_gate_disables_rules_that_flag_held_out_references(self):
        reference = body_clip()
        description = describe(reference, 4 / 3)
        records = [{'raw': reference.copy(), 'aspect': 4 / 3, 'description': description,
                    'row': {'signer': f'signer_{index:02d}'}} for index in range(1, 9)]
        catalog = object.__new__(LearningCatalog)
        with patch('demo.learning._make_corrections', return_value={
                'range_assessment': {'flagged_components': ['location']}}) as check:
            states = catalog.validated_components(records, {})
            self.assertFalse(states['location']['enabled'])
            self.assertEqual(states['location']['evaluated_signers'], 8)
            self.assertEqual(states['location']['reference_acceptance'], 0.)
            for call in check.call_args_list:
                held, pool = call.args[:2]
                self.assertTrue(all(record['raw'] is not held for record in pool))
            catalog.validated_components(records, {})
            self.assertEqual(check.call_count, 8)

    def test_support_hand_feedback_is_localized_instead_of_flagging_whole_capture(self):
        reference = body_clip()
        attempt = reference.copy()
        attempt[12:19, 16, 0] += np.array([.03, .08, .15, .20, .15, .08, .03])
        # Real support-hand evidence is required; pose-only wrist extrapolation
        # must not create a stillness correction.
        attempt[:, 54:75, :2] = attempt[:, 16:17, :2]
        attempt[:, 54:75, 3] = 1.
        description = describe(reference, 4 / 3)
        records = [{'raw': reference, 'aspect': 4 / 3, 'description': description,
                    'row': {'signer': f'signer_{index:02d}'}} for index in range(1, 9)]
        detail = _compare_detail(describe(attempt, 4 / 3), description)
        correction = _make_corrections(attempt, records, records[0], detail, 4 / 3,
                                       timestamps=np.arange(len(attempt)) / 30.,
                                       hand_policy={'active_hands': ['left'], 'require_inactive_hand_still': True})
        self.assertEqual(correction['focus']['code'], 'KEEP_OTHER_HAND_STILL')
        start, end = correction['focus']['learner_window']
        self.assertLess(end - start, .75)
        self.assertGreater(start, 0.)
        self.assertLess(end, 1.)

        for policy in ({}, {'active_hands': ['left']},
                       {'active_hands': ['left', 'right'], 'require_inactive_hand_still': True}):
            other = _make_corrections(attempt, records, records[0], detail, 4 / 3, hand_policy=policy)
            self.assertNotEqual((other['focus'] or {}).get('code'), 'KEEP_OTHER_HAND_STILL')
        attempt[:, 54:75] = 0
        unseen = _make_corrections(attempt, records, records[0], detail, 4 / 3,
                                  hand_policy={'active_hands': ['left'], 'require_inactive_hand_still': True})
        self.assertNotEqual((unseen['focus'] or {}).get('code'), 'KEEP_OTHER_HAND_STILL')

    def test_apple_and_two_handed_teaching_policies_do_not_assume_stillness(self):
        catalog = object.__new__(LearningCatalog)
        record = {'row': {'variant': ''}}
        self.assertEqual(catalog.hand_policy('apple', record)['active_hands'], ['right'])
        self.assertEqual(catalog.hand_policy('appointment', record)['active_hands'], ['left', 'right'])
        self.assertFalse(catalog.hand_policy('apple', record).get('require_inactive_hand_still', False))

    def test_body_motion_correction_identifies_hand_location(self):
        reference = body_clip()
        attempt = reference.copy()
        attempt[:, 15, 1] -= .30
        attempt[:, 33:54, 1] -= .30
        reference_description = describe(reference, 4 / 3)
        attempt_description = describe(attempt, 4 / 3)
        detail = _compare_detail(attempt_description, reference_description)
        records = [{'raw': reference, 'aspect': 4 / 3, 'description': reference_description,
                    'row': {'signer': f'signer_{index:02d}', 'variant': 'default'}}
                   for index in range(1, 9)]
        correction = _make_corrections(attempt, records, records[0], detail, 4 / 3)
        self.assertEqual(correction['outcome'], 'try_adjustment')
        self.assertEqual(correction['focus']['code'], 'HAND_TOO_HIGH')
        self.assertEqual(correction['focus']['component'], 'location')
        overlay = correction['focus']['overlay']
        self.assertEqual(overlay['version'], 'landmark_overlay_v2')
        self.assertGreaterEqual(len(overlay['samples']), 2)
        self.assertLess(overlay['samples'][0]['actual']['wrist'][1],
                        overlay['samples'][0]['expected']['wrist'][1])
        self.assertGreaterEqual(overlay['samples'][0]['learner_frame'], 0)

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
