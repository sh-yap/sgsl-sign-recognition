"""Configuration-D inference. Never load a V2 checkpoint as a V3 model."""
import json
import os
from pathlib import Path
import re
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from demo.inference import BASELINE, ROOT, BaselinePredictor
from demo.runtime_bundle import RUNTIME, runtime_manifest
from scripts.experiments.sgsl_adaptation_common import feature_configuration, motion_interval, sha256_file, sha256_value
from scripts.extraction.hand_extraction_v3 import config_descriptor
from scripts.feasibility_baseline.train_module_v3_gru import PoseGRU, make_features, preprocess, read_csv

# Registered selected bundle in docs/HAND_EXTRACTION_V3_HANDOFF.md.
V3_DATASET_FINGERPRINT = '45ac65ee3cae77cb8628698fbd1e40afe5fed321f9a511281befadca65816854'
V3_FEATURE_CONFIG = feature_configuration(1, 'full', config_descriptor('D'))
# Training retained the historical V2 feature_version string. HTTP clients need
# an unambiguous contract including V3 hands AND the aligned V2 trim reference.
V3_API_VERSION = 'sgsl_hand_extraction_v3_D_capture_v1'
DEFAULT_V3_CHECKPOINT = ROOT / 'outputs/team_experiments/hand_extraction_v3_selected/ft2_hand_dropout/all_views/fold_01/seed_42/best.pt'


def v3_bundle_paths():
    """Support both the research layout and a bundle unpacked at the repository root."""
    name = 'sgsl_hand_extraction_v3_selected'
    return (RUNTIME / 'features', ROOT / 'dataset/features' / name, ROOT / name)


def configured_checkpoints():
    if os.environ.get('SGSL_CHECKPOINTS'):
        values = json.loads(os.environ['SGSL_CHECKPOINTS'])
        if not isinstance(values, list) or not values or not all(isinstance(p, str) and p for p in values):
            raise ValueError('SGSL_CHECKPOINTS must be a JSON list of checkpoint paths.')
        return values
    if os.environ.get('SGSL_CHECKPOINT'):
        return [os.environ['SGSL_CHECKPOINT']]
    return [str(RUNTIME / p) for p in runtime_manifest()['checkpoints']]


def reference_intervals(reference):
    """Same two inclusive trim intervals as V3 preparation, from V2 hands only."""
    start, end, reason = motion_interval(reference)
    active = reference[start:end + 1]
    visible = np.any(active[:, 33:, 3] > 0, axis=1)
    if not visible.any():
        visible = np.any(active[:, :, 3] > 0, axis=1)
    indices = np.flatnonzero(visible)
    if len(indices):
        padding = max(1, round(.08 * len(active)))
        trim_start = start + max(0, int(indices[0]) - padding)
        trim_end = start + min(len(active) - 1, int(indices[-1]) + padding)
    else:
        trim_start, trim_end = start, end
    return (start, end, reason), (trim_start, trim_end)


def v3_features(frames, reference_frames):
    selected = BaselinePredictor.validate(frames)
    reference = BaselinePredictor.validate(reference_frames)
    if selected.shape != reference.shape or not np.array_equal(selected[:, :33], reference[:, :33]):
        raise ValueError('V3 and V2 reference frames must align and contain identical body landmarks.')
    (start, end, reason), (trim_start, trim_end) = reference_intervals(reference)
    active = selected[start:end + 1]
    features = make_features(*preprocess(active, 64, (trim_start - start, trim_end - start)), 'coords_velocity_handlocal_bbox20')
    interval = {'start': start, 'end': end, 'frames': len(active), 'reason': reason,
                'trim_start': trim_start, 'trim_end': trim_end, 'trim_source': 'V2 reference hands'}
    return features, selected, interval


def validate_contract(archive, run, classes):
    if not isinstance(archive, dict) or not isinstance(run, dict):
        raise ValueError('V3 checkpoint and run metadata must be dictionaries.')
    if (archive.get('class_names') != classes or archive.get('classes') != 35 or archive.get('input_size') != 651
            or archive.get('dataset_fingerprint') != V3_DATASET_FINGERPRINT
            or archive.get('feature_version') != V3_FEATURE_CONFIG['feature_version']):
        raise ValueError('Checkpoint does not match the registered V3 dataset, vocabulary or architecture. V2 weights cannot be used.')
    for key in ('dataset_fingerprint', 'run_fingerprint', 'best_epoch', 'fold', 'seed', 'view_regime', 'experiment', 'finetune_variant', 'feature_version'):
        if key not in archive or key not in run or archive[key] != run[key]:
            raise ValueError(f'Checkpoint and V3 run metadata disagree: {key}')
    config = run.get('run_configuration', {})
    if run.get('complete') is not True or int(archive.get('best_epoch', 0)) < 1:
        raise ValueError('The V3 checkpoint must come from a completed training run.')
    if archive.get('experiment') not in ('scratch', 'finetune'):
        raise ValueError('V3 requires a trained scratch or fine-tuned checkpoint.')
    if archive.get('experiment') == 'finetune' and archive.get('finetune_variant') != 'ft2_hand_dropout':
        raise ValueError('Only the registered V3 ft2_hand_dropout fine-tuning recipe is supported.')
    expected = dict(V3_FEATURE_CONFIG)
    supplied = config.get('feature_configuration', {})
    supplied_hand = supplied.get('hand_extraction', {})
    # Hash bytes may differ with Windows CRLF checkout. Require the complete
    # semantic descriptor and a recorded source hash, rather than a local hash.
    if not re.fullmatch(r'[0-9a-f]{64}', str(supplied_hand.get('code_sha256', ''))):
        raise ValueError('V3 extraction source hash is missing from the run metadata.')
    expected['hand_extraction'] = {**expected['hand_extraction'], 'code_sha256': supplied_hand['code_sha256']}
    if supplied != expected:
        raise ValueError('V3 requires configuration D: 640-pixel VIDEO hands, original thresholds and fixed V2 references.')
    if (config.get('target_frames') != 64 or config.get('feature_set') != 'coords_velocity_handlocal_bbox20'
            or config.get('model_architecture') != 'PoseGRU_v3_192xBiGRU160x2_attention'
            or config.get('dataset_fingerprint') != V3_DATASET_FINGERPRINT):
        raise ValueError('V3 preprocessing or architecture contract differs from this runtime.')
    for key in ('experiment', 'finetune_variant', 'view_regime', 'fold', 'seed'):
        if config.get(key) != archive[key]:
            raise ValueError(f'V3 run configuration disagrees with checkpoint: {key}')
    if sha256_value(config) != archive['run_fingerprint']:
        raise ValueError('V3 run configuration fingerprint does not match the checkpoint.')
    if not run.get('test_signer') or not run.get('validation_signer'):
        raise ValueError('V3 held-out signer metadata is missing.')
    metrics = run.get('metrics', {})
    if not 0 <= float(metrics.get('top1', -1)) <= 1 or int(metrics.get('total', 0)) < 1:
        raise ValueError('V3 evaluation metadata is missing or invalid.')


class V3Predictor:
    def __init__(self, checkpoints=None):
        paths = [Path(p).expanduser().resolve() for p in (checkpoints if checkpoints is not None else configured_checkpoints())]
        if not 1 <= len(paths) <= 6 or len(set(paths)) != len(paths):
            raise ValueError('Choose one to six distinct V3 checkpoints from the same fold.')
        self.classes = [r['normalized_gloss'] for r in sorted(read_csv(BASELINE / 'metadata/selected_classes.csv'), key=lambda r: int(r['class_index']))]
        self.models, self.runs, self.digests = [], [], []
        self.lock = Lock()
        torch.set_num_threads(1)
        for path in paths:
            if not path.is_file() or not path.with_name('complete.json').is_file():
                raise ValueError('V3 trained files are missing. Set SGSL_CHECKPOINT to a trained V3 best.pt with its adjacent complete.json, or SGSL_CHECKPOINTS for an ensemble. No V2 fallback is used.')
            run = json.loads(path.with_name('complete.json').read_text(encoding='utf-8-sig'))
            archive = torch.load(path, map_location='cpu', weights_only=True)
            validate_contract(archive, run, self.classes)
            digest = sha256_file(path)
            if run.get('checkpoint_sha256') and run['checkpoint_sha256'] != digest:
                raise ValueError('V3 checkpoint hash differs from its run metadata.')
            if self.runs and any(run.get(k) != self.runs[0].get(k) for k in ('dataset_fingerprint', 'fold', 'view_regime', 'test_signer', 'validation_signer')):
                raise ValueError('Do not mix V3 checkpoints from different folds, held-out signers or view regimes.')
            if any((r['experiment'], r['finetune_variant'], r['seed']) == (run['experiment'], run['finetune_variant'], run['seed']) for r in self.runs):
                raise ValueError('Duplicate V3 ensemble member recipe/seed.')
            model = PoseGRU(651, 35)
            model.load_state_dict(archive['state'], strict=True)
            self.models.append(model.eval()); self.runs.append(run); self.digests.append(digest)
        self.evaluation = None
        if os.environ.get('SGSL_EVALUATION_REPORT'):
            report = json.loads(Path(os.environ['SGSL_EVALUATION_REPORT']).expanduser().read_text(encoding='utf-8-sig'))
            self.evaluation = self.validate_evaluation(report)

    def validate_evaluation(self, report):
        """Attach measured ensemble metrics only to the exact evaluated weights."""
        first = self.runs[0]
        if (report.get('valid') is not True or report.get('pipeline') != 'v3'
                or any(report.get(k) != first.get(k) for k in ('dataset_fingerprint', 'fold', 'test_signer', 'validation_signer'))
                or sorted(m.get('checkpoint_sha256', '') for m in report.get('members', [])) != sorted(self.digests)
                or report.get('ensemble_method') != 'mean_probabilities'):
            raise ValueError('V3 evaluation report does not match the loaded ensemble weights, fold or dataset.')
        metrics = report.get('ensemble_metrics', {})
        total, correct = metrics.get('total'), metrics.get('correct')
        top1 = metrics.get('top1')
        if (not isinstance(total, int) or total < 1 or total != first['metrics']['total']
                or total != report.get('held_out_clips') or not isinstance(correct, int) or not 0 <= correct <= total
                or not isinstance(top1, (int, float)) or not np.isfinite(top1)
                or abs(top1 - correct / total) > 1e-10):
            raise ValueError('V3 evaluation report has invalid held-out metrics.')
        confusion = np.asarray(metrics.get('confusion_matrix', []))
        if (confusion.shape != (35, 35) or confusion.dtype.kind not in 'iu'
                or (confusion < 0).any() or int(confusion.sum()) != total or int(np.trace(confusion)) != correct):
            raise ValueError('V3 evaluation confusion matrix disagrees with its metrics.')
        return metrics

    def metadata(self):
        first = self.runs[0]
        members = [{'recipe': r['finetune_variant'] or r['experiment'], 'seed': r['seed'],
                    'test_top1': r['metrics']['top1'], 'test_clips': r['metrics']['total'], 'checkpoint_sha256': digest}
                   for r, digest in zip(self.runs, self.digests)]
        return {'ready': True, 'language': 'sgsl', 'pipeline': 'v3', 'extraction_configuration': 'D',
                'classes': self.classes, 'model_name': '+'.join(dict.fromkeys(m['recipe'] for m in members)),
                'model_count': len(members), 'members': members, 'view_regime': first['view_regime'],
                'fold': first['fold'], 'seed': first['seed'] if len(members) == 1 else None,
                'seeds': [m['seed'] for m in members], 'dataset_fingerprint': V3_DATASET_FINGERPRINT,
                'test_top1': self.evaluation['top1'] if self.evaluation else first['metrics']['top1'] if len(members) == 1 else None,
                'evaluation_source': 'local_held_out_landmarks' if self.evaluation else 'individual_run_metadata' if len(members) == 1 else None,
                'test_clips': first['metrics']['total'],
                'evaluation_scope': 'One held-out signer; ensemble accuracy is not inferred from member scores. Webcam accuracy is unmeasured.',
                'feature_version': V3_API_VERSION, 'training_feature_version': V3_FEATURE_CONFIG['feature_version'],
                'capture_seconds': 3, 'countdown_seconds': 2, 'min_frames': 16, 'max_frames': 180,
                'max_video_bytes': 12_000_000, 'ood_enabled': False}

    def predict(self, frames, reference_frames, check_tracking=True):
        started = perf_counter()
        features, raw, interval = v3_features(frames, reference_frames)
        hand = np.any(raw[:, 33:, 3] > 0, axis=1)
        shoulders = (raw[:, 11, 3] >= .5) & (raw[:, 12, 3] >= .5)
        quality = {'frames': len(raw), 'hand_frames': int(hand.sum()), 'shoulder_frames': int(shoulders.sum())}
        if check_tracking and (hand.mean() < .2 or shoulders.mean() < .5):
            return {'status': 'insufficient_tracking', 'language': 'sgsl', 'pipeline': 'v3', 'top3': [], 'quality': quality,
                    'message': 'Keep both shoulders and at least one hand visible, then try again.'}
        with self.lock, torch.inference_mode():
            values = torch.from_numpy(features).unsqueeze(0)
            scores = torch.stack([torch.softmax(model(values), dim=1)[0] for model in self.models]).mean(dim=0).numpy()
        order = np.argsort(scores)[::-1][:3]
        return {'status': 'ok', 'language': 'sgsl', 'pipeline': 'v3', 'quality': quality,
                'top3': [{'label': self.classes[i], 'score': float(scores[i])} for i in order],
                'active_interval': interval, 'inference_ms': round((perf_counter() - started) * 1000, 1)}
