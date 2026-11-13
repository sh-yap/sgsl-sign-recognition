"""Saved-tensor parity, V2 extraction parity and HTTP capture checks."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from fastapi.testclient import TestClient

from demo.inference import BASELINE, BaselinePredictor
from demo.sgsl import DEFAULT_CHECKPOINT, FEATURE_CONFIG, SgSLPredictor
from demo.server import app
from scripts.experiments.sgsl_adaptation_common import DEFAULT_WORK, decode_video, landmark_cache_path, read_csv


class BaselineRegressionTests(unittest.TestCase):
    def test_wlasl_35_predictions_unchanged(self):
        predictor = BaselinePredictor()
        rows = read_csv(BASELINE / 'results/wlasl_test_predictions.csv')
        self.assertEqual(len(rows), 35)
        for row in rows:
            path = BASELINE / 'landmarks/bbox20/ase/test' / f"{row['sample_id']}.npz"
            with np.load(path) as archive:
                result = predictor.predict(archive['landmarks'])
            self.assertEqual(result['top3'][0]['label'], row['predicted_class'])
            self.assertAlmostEqual(result['top3'][0]['score'], float(row['confidence']), delta=2e-6)

    def test_original_35_predictions_unchanged(self):
        predictor = BaselinePredictor()
        for row in read_csv(BASELINE / 'results/sgsl_zero_shot_predictions.csv'):
            with np.load(BASELINE / 'landmarks/full/sls/zero_shot_test' / f"{row['sample_id']}.npz") as archive:
                result = predictor.predict(archive['landmarks'])
            self.assertEqual(result['top3'][0]['label'], row['predicted_class'])
            self.assertAlmostEqual(result['top3'][0]['score'], float(row['confidence']), delta=2e-6)


@unittest.skipUnless(DEFAULT_CHECKPOINT.is_file() and (DEFAULT_WORK / 'derived_manifest.csv').is_file(), 'Requires private V2 bundle and local FT2 checkpoint')
class SgSLDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = patch.dict(os.environ, {"SGSL_PIPELINE": "v2", "SGSL_CHECKPOINT": str(DEFAULT_CHECKPOINT)})
        cls.environment.start()
        cls.context = TestClient(app)
        cls.client = cls.context.__enter__()
        if app.state.startup_error:
            raise RuntimeError(app.state.startup_error)
        cls.predictor = app.state.predictor
        cls.rows = {r['sample_id']: r for r in read_csv(DEFAULT_WORK / 'derived_manifest.csv')}
        cls.saved = read_csv(DEFAULT_CHECKPOINT.with_name('test_predictions.csv'))
        cls.row = cls.rows['signer_01__apple__default__front']
        with np.load(landmark_cache_path(cls.row, DEFAULT_WORK)) as archive:
            cls.raw = archive['landmarks']
        cls.video = Path(cls.row['output_path'])

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)
        cls.environment.stop()

    def payload(self, frames):
        return {'frames': frames, 'feature_version': FEATURE_CONFIG['feature_version'], 'landmark_stage': 'raw'}

    def test_all_108_saved_predictions_and_motion_intervals(self):
        self.assertEqual(len(self.saved), 108)
        for row in self.saved:
            source = self.rows[row['sample_id']]
            with np.load(landmark_cache_path(source, DEFAULT_WORK)) as archive:
                result = self.predictor.predict(archive['landmarks'], check_tracking=False)
            with self.subTest(sample=row['sample_id']):
                self.assertEqual(result['active_interval']['start'], int(source['active_start_frame']))
                self.assertEqual(result['active_interval']['end'], int(source['active_end_frame']))
                self.assertEqual([x['label'] for x in result['top3']], [x.split(':')[0] for x in row['top3'].split(';')])
                self.assertAlmostEqual(result['top3'][0]['score'], float(row['confidence']), delta=2e-6)

    def test_static_metadata_and_private_routes(self):
        meta = self.client.get('/api/model').json()
        self.assertEqual(meta['language'], 'sgsl')
        self.assertEqual(meta['model_name'], 'ft2_immediate')
        self.assertEqual(meta['test_clips'], 108)
        self.assertEqual(len(meta['classes']), 35)
        for path in ('/', '/static/app.js', '/static/style.css'):
            self.assertEqual(self.client.get(path).status_code, 200)
        for path in ('/dataset/processed/manifest.csv', '/outputs/xavier_cv_pilot/REPORT.md', '/static/../../requirements.txt'):
            self.assertEqual(self.client.get(path).status_code, 404)

    def test_http_landmarks_and_empty_tracking(self):
        good = self.client.post('/api/predict', json=self.payload(self.raw.tolist()))
        self.assertEqual(good.status_code, 200)
        self.assertEqual(good.json()['language'], 'sgsl')
        empty = self.client.post('/api/predict', json=self.payload(np.zeros((64,75,4)).tolist()))
        self.assertEqual(empty.json()['status'], 'insufficient_tracking')
        self.assertEqual(empty.json()['top3'], [])

    def test_asl_routes_contract_and_independent_availability(self):
        models = self.client.get('/api/models').json()
        self.assertTrue(models['sgsl']['ready'])
        self.assertTrue(models['asl']['ready'])
        self.assertEqual(models['asl']['classes'], models['sgsl']['classes'])
        self.assertEqual(models['asl']['wlasl_top1'], .8)
        payload = {'feature_version': 'holistic_browser_v1', 'landmark_stage': 'raw', 'frames': self.raw.tolist()}
        result = self.client.post('/api/predict/asl', json=payload)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['language'], 'asl')
        self.assertEqual(len(result.json()['top3']), 3)
        self.assertEqual(self.client.post('/api/predict/asl', json=self.payload(self.raw.tolist())).status_code, 422)
        self.assertEqual(self.client.post('/api/predict', json=payload).status_code, 422)
        self.assertEqual(self.client.post('/api/predict/asl', content=b' '*2_000_001).status_code, 413)
        for invalid in ([], np.zeros((181,75,4)).tolist(), np.full((16,75,4),float('nan')).tolist()):
            payload['frames'] = invalid
            self.assertEqual(self.client.post('/api/predict/asl', content=json.dumps(payload)).status_code, 422)
        with patch.object(app.state, 'startup_error', 'SgSL missing'):
            status = self.client.get('/api/models').json()
            self.assertFalse(status['sgsl']['ready'])
            self.assertTrue(status['asl']['ready'])
        with patch.object(app.state, 'asl_predictor', None):
            status = self.client.get('/api/models').json()
            self.assertTrue(status['sgsl']['ready'])
            self.assertFalse(status['asl']['ready'])
            self.assertEqual(self.client.post('/api/predict/asl', json={}).status_code, 503)

    def test_rejects_legacy_and_invalid_landmarks(self):
        self.assertEqual(self.client.post('/api/predict', json={'frames': self.raw.tolist()}).status_code, 422)
        for invalid in ([], np.zeros((181,75,4)).tolist(), np.full((16,75,4),float('nan')).tolist()):
            self.assertEqual(self.client.post('/api/predict', content=json.dumps(self.payload(invalid))).status_code, 422)
        for value in ('{}', '[]', '{bad'):
            self.assertEqual(self.client.post('/api/predict', content=value).status_code, 422)
        self.assertEqual(self.client.post('/api/predict', content=b' '*2_000_001).status_code, 413)

    def test_extractor_matches_training_and_video_endpoint(self):
        if not self.video.is_file(): self.skipTest('Processed video unavailable')
        expected, info = decode_video(self.video, app.state.extractor.model_dir, 1, 'full')
        actual, metadata = app.state.extractor.extract(self.video.read_bytes())
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)
        self.assertEqual(metadata['decoded_frames'], info['source_frame_count'])
        response = self.client.post('/api/capture', content=self.video.read_bytes(), headers={'Content-Type':'video/mp4'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['status'], 'ok')
        self.assertEqual(response.json()['language'], 'sgsl')
        self.assertEqual(response.json()['decoded_frames'], len(actual))

    def test_capture_limits_errors_and_busy(self):
        self.assertEqual(self.client.post('/api/capture', content=b'bad', headers={'Content-Type':'text/plain'}).status_code, 415)
        for value in (b'', b'bad'):
            self.assertEqual(self.client.post('/api/capture', content=value, headers={'Content-Type':'video/webm'}).status_code, 422)
        self.assertEqual(self.client.post('/api/capture', content=b' '*12_000_001, headers={'Content-Type':'video/webm'}).status_code, 413)
        app.state.capture_busy = True
        try:
            self.assertEqual(self.client.post('/api/capture', content=b'bad', headers={'Content-Type':'video/webm'}).status_code, 429)
        finally:
            app.state.capture_busy = False

    def test_rejects_wrong_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)/'best.pt'
            archive = torch.load(DEFAULT_CHECKPOINT, map_location='cpu', weights_only=True)
            archive['class_names'] = list(reversed(archive['class_names']))
            torch.save(archive, destination)
            destination.with_name('complete.json').write_bytes(DEFAULT_CHECKPOINT.with_name('complete.json').read_bytes())
            with self.assertRaisesRegex(ValueError, 'contract'):
                SgSLPredictor(destination)
        with self.assertRaisesRegex(ValueError, 'missing'):
            SgSLPredictor(Path('/nonexistent/checkpoint.pt'))


if __name__ == '__main__':
    unittest.main()
