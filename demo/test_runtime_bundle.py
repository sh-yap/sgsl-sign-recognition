"""Submission integrity and real packaged-model smoke checks; no hosted calls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np

from demo import runtime_bundle
from demo.learning import LearningCatalog
from demo.server import app
from demo.v3 import V3Predictor
from demo.vlm import VLMUnavailable
from scripts.experiments.sgsl_adaptation_common import sha256_file


class RuntimeBundleTests(unittest.TestCase):
    def test_packaged_six_models_and_learning_coverage(self):
        model = V3Predictor()
        self.assertEqual(model.metadata()['model_count'], 6)
        self.assertEqual(model.metadata()['fold'], 1)
        catalog = LearningCatalog()
        self.assertEqual(sum(len(rows) for rows in catalog.rows.values()), 288)
        for option in catalog.options():
            self.assertTrue(option['comparison_available'], option['label'])
            self.assertTrue(option['range_available'], option['label'])
            self.assertTrue(option['video_url'], option['label'])
            self.assertTrue(catalog.reference_records(option['label']), option['label'])
        manifest = runtime_bundle.runtime_manifest()
        for rel in manifest['files']:
            if rel.endswith('.npz'):
                with np.load(runtime_bundle.RUNTIME / rel, allow_pickle=False) as archive:
                    self.assertEqual(archive.files, ['landmarks'])
                    self.assertEqual(archive['landmarks'].shape[1:], (75, 4))

    def test_missing_and_corrupt_bundle_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            files = {}
            for i in range(6):
                folder = root / str(i)
                folder.mkdir()
                for name in ('best.pt', 'complete.json'):
                    path = folder / name
                    path.write_bytes(b'fixture')
                    files[path.relative_to(root).as_posix()] = sha256_file(path)
                paths.append(f'{i}/best.pt')
            (root / 'bundle.json').write_text(json.dumps({
                'format': 'sgsl_website_runtime_v1', 'checkpoints': paths, 'files': files}))
            try:
                with patch.object(runtime_bundle, 'RUNTIME', root):
                    runtime_bundle.runtime_manifest.cache_clear()
                    runtime_bundle.runtime_manifest()
                    (root / paths[0]).write_bytes(b'corrupt')
                    runtime_bundle.runtime_manifest.cache_clear()
                    with self.assertRaisesRegex(ValueError, 'corrupt'):
                        runtime_bundle.runtime_manifest()
                    (root / paths[0]).unlink()
                    runtime_bundle.runtime_manifest.cache_clear()
                    with self.assertRaisesRegex(ValueError, 'Missing'):
                        runtime_bundle.runtime_manifest()
            finally:
                runtime_bundle.runtime_manifest.cache_clear()

    def test_real_server_starts_with_submission_assets(self):
        with TestClient(app) as client:
            self.assertEqual(client.get('/health/ready').status_code, 200)
            metadata = client.get('/api/models').json()
            self.assertTrue(metadata['sgsl']['ready'])
            self.assertEqual(metadata['sgsl']['model_count'], 6)
            self.assertEqual(len(client.get('/api/learning/catalog').json()['signs']), 35)

    def test_packaged_learning_reaches_qwen_and_replay(self):
        catalog = LearningCatalog()
        record = catalog.reference_records('apple')[0]
        raw = record['raw']
        assess = Mock(return_value={'outcome': 'within_range', 'findings': []})
        catalog.vlm = SimpleNamespace(enabled=True, mode='text', model='mock',
                                     provider='qwen_text', display_name='Qwen', assess=assess)
        result = {'status': 'ok', 'decision': {'state': 'accepted', 'label': 'apple'},
                  'active_interval': {'trim_start': 0, 'trim_end': len(raw)-1}}
        output = catalog.assess('apple', result, raw, record['aspect'])
        assess.assert_called_once()
        self.assertEqual(output['state'], 'assessed')
        self.assertEqual(output['feedback_source'], 'qwen_text')
        self.assertIn('review', output)
        assess.reset_mock()
        result['decision']['label'] = 'bird'
        self.assertEqual(catalog.assess('apple', result, raw, record['aspect'])['state'], 'different_sign')
        assess.assert_not_called()

    def test_no_local_corrections_without_qwen(self):
        for label in ('apple', 'bird'):
            catalog = LearningCatalog()
            record = catalog.reference_records(label)[0]
            raw = record['raw']
            result = {'status': 'ok', 'decision': {'state': 'accepted', 'label': label},
                      'active_interval': {'trim_start': 0, 'trim_end': len(raw)-1}}
            for failure in ('missing_credentials', 'quota', 'invalid_response'):
                with self.subTest(label=label, failure=failure):
                    assess = Mock(side_effect=VLMUnavailable('Quota exhausted') if failure == 'quota'
                                  else ValueError('Invalid response'))
                    catalog.vlm = SimpleNamespace(enabled=failure != 'missing_credentials',
                        mode='text', model='mock', provider='qwen_text', display_name='Qwen', assess=assess)
                    output = catalog.assess(label, result, raw, record['aspect'])
                    self.assertEqual(output['state'], 'assessed')
                    self.assertEqual(output['feedback_source'], 'unavailable')
                    self.assertEqual(output['outcome'], 'unavailable')
                    self.assertEqual(output['findings'], [])
                    self.assertIsNone(output['focus'])
                    self.assertEqual(output['adjustment_count'], 0)
                    self.assertEqual(output['vlm_assessment']['status'], 'unavailable')
                    if failure == 'missing_credentials':
                        assess.assert_not_called()
