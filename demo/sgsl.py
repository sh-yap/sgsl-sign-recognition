"""V2 SgSL checkpoint contract and inference on full, untrimmed landmark clips."""
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from demo.inference import BASELINE, ROOT, BaselinePredictor
from scripts.experiments.sgsl_adaptation_common import feature_configuration, motion_interval, sha256_file
from scripts.feasibility_baseline.train_module_v3_gru import PoseGRU, make_features, preprocess, read_csv

DEFAULT_CHECKPOINT = ROOT / 'outputs/xavier_cv_pilot/baselines/ft2_immediate/all_views/fold_01/seed_42/best.pt'
FEATURE_CONFIG = feature_configuration(1, 'full')


class SgSLPredictor:
    def __init__(self, checkpoint=None):
        self.path = Path(checkpoint or os.environ.get('SGSL_CHECKPOINT', DEFAULT_CHECKPOINT)).resolve()
        if not self.path.is_file():
            raise ValueError('SgSL checkpoint missing. Set SGSL_CHECKPOINT to a trained V2 best.pt with its adjacent complete.json.')
        complete = self.path.with_name('complete.json')
        if not complete.is_file():
            raise ValueError('The SgSL checkpoint needs its matching complete.json run metadata.')
        run = json.loads(complete.read_text())
        archive = torch.load(self.path, map_location='cpu', weights_only=True)
        self.classes = [r['normalized_gloss'] for r in sorted(read_csv(BASELINE / 'metadata/selected_classes.csv'), key=lambda r: int(r['class_index']))]
        registered = json.loads((ROOT / 'reports/sgsl_v2/dataset_fingerprint.json').read_text())
        if (archive.get('class_names') != self.classes or archive.get('classes') != 35
                or archive.get('input_size') != 651
                or archive.get('feature_version') != FEATURE_CONFIG['feature_version']
                or archive.get('dataset_fingerprint') != registered['dataset_fingerprint']):
            raise ValueError('Checkpoint vocabulary, architecture or V2 dataset contract does not match.')
        for key in ('dataset_fingerprint', 'run_fingerprint', 'best_epoch', 'fold', 'seed', 'view_regime', 'finetune_variant'):
            if not archive.get(key) or archive[key] != run.get(key):
                raise ValueError(f'Checkpoint and run metadata disagree: {key}')
        config = run.get('run_configuration', {})
        if config.get('feature_configuration', config.get('dataset_identity', {}).get('feature_configuration')) != FEATURE_CONFIG:
            raise ValueError('Run metadata does not describe the required V2 extractor.')
        digest = sha256_file(self.path)
        if run.get('checkpoint_sha256') and run['checkpoint_sha256'] != digest:
            raise ValueError('Checkpoint file hash does not match its run metadata.')
        if not run.get('complete'):
            raise ValueError('Checkpoint run is not complete.')
        torch.set_num_threads(1)
        self.model = PoseGRU(651, 35)
        self.model.load_state_dict(archive['state'], strict=True)
        self.model.eval()
        self.lock = Lock()
        self.run = run
        self.digest = digest

    def metadata(self):
        return {
            'ready': True, 'language': 'sgsl', 'classes': self.classes,
            'model_name': self.run['finetune_variant'], 'view_regime': self.run['view_regime'],
            'fold': self.run['fold'], 'seed': self.run['seed'], 'checkpoint_sha256': self.digest,
            'test_top1': self.run['metrics']['top1'], 'test_clips': self.run['metrics']['total'],
            'evaluation_scope': 'One held-out signer; webcam accuracy is unmeasured.',
            'feature_version': FEATURE_CONFIG['feature_version'], 'capture_seconds': 3,
            'countdown_seconds': 2, 'min_frames': 16, 'max_frames': 180,
            'max_video_bytes': 12_000_000,
        }

    def predict(self, frames, check_tracking=True):
        started = perf_counter()
        raw = BaselinePredictor.validate(frames)
        hand = np.any(raw[:, 33:, 3] > 0, axis=1)
        shoulders = (raw[:, 11, 3] >= .5) & (raw[:, 12, 3] >= .5)
        quality = {'frames': len(raw), 'hand_frames': int(hand.sum()), 'shoulder_frames': int(shoulders.sum())}
        if check_tracking and (hand.mean() < .2 or shoulders.mean() < .5):
            return {'status': 'insufficient_tracking', 'language': 'sgsl', 'top3': [], 'quality': quality,
                    'message': 'Keep both shoulders and at least one hand in view, then capture again.'}
        # Training first crops by this inclusive interval, then calls preprocess
        # (including its own motion_trim). Preserve both stages in that order.
        start, end, reason = motion_interval(raw)
        active = raw[start:end + 1]
        features = make_features(*preprocess(active, 64), 'coords_velocity_handlocal_bbox20')
        with self.lock, torch.inference_mode():
            scores = torch.softmax(self.model(torch.from_numpy(features).unsqueeze(0)), dim=1)[0].numpy()
        order = np.argsort(scores)[::-1][:3]
        return {'status': 'ok', 'language': 'sgsl', 'quality': quality,
                'top3': [{'label': self.classes[i], 'score': float(scores[i])} for i in order],
                'active_interval': {'start': start, 'end': end, 'frames': len(active), 'reason': reason},
                'inference_ms': round((perf_counter() - started) * 1000, 1)}
