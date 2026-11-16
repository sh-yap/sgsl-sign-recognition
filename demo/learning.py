"""Compare one SgSL practice attempt with local, front-view V3 examples."""

from collections import defaultdict
from itertools import combinations
import json
import logging
import os
from pathlib import Path

import numpy as np

from demo.inference import BASELINE, ROOT
from demo.v3 import V3_DATASET_FINGERPRINT, v3_bundle_paths
from scripts.experiments.sgsl_adaptation_common import read_csv, sha256_file


COUNTDOWN_SECONDS = 2
CAPTURE_SECONDS = 5
BUNDLED_MEDIA = ROOT / 'demo/static/assets/learning'
STEPS = 40
MIN_COVERAGE = .60
METRICS = ('movement', 'location', 'handshape')
# Heuristic distance scales, in shoulder widths (movement/location) or palm lengths (shape).
SCALES = np.array([.35, .45, .65])
TIPS = (4, 8, 12, 16, 20)
SHAPE_PAIRS = (tuple((0, tip) for tip in TIPS) + tuple(combinations(TIPS, 2))
               + tuple((tip - 3, tip) for tip in TIPS))
SIGNERS = {f'signer_{i:02d}' for i in range(1, 9)}


def describe(raw, aspect):
    """Sample positions, paths and finger geometry without filling missing hands with zeros."""
    indices = np.rint(np.linspace(0, len(raw) - 1, STEPS)).astype(int)
    frames = raw[indices]
    left, right = frames[:, 11], frames[:, 12]
    xy = np.array([aspect, 1.])
    xyz = np.array([aspect, 1., aspect])
    centre = (left[:, :2] + right[:, :2]) / 2
    width = np.linalg.norm((left[:, :2] - right[:, :2]) * xy, axis=1)
    body = (left[:, 3] >= .5) & (right[:, 3] >= .5) & (width >= .03)
    a, b = zip(*SHAPE_PAIRS)
    locations, shapes, visible = [], [], []
    for offset in (33, 54):
        hand = frames[:, offset:offset + 21]
        points = hand[:, :, :3] * xyz
        palm = np.linalg.norm(points[:, 9] - points[:, 0], axis=1)
        valid = body & (hand[:, :, 3] > 0).all(axis=1) & (palm >= .01)
        location = (hand[:, 0, :2] - centre) * xy / np.where(body, width, 1)[:, None]
        shape = np.linalg.norm(points[:, a] - points[:, b], axis=2) / np.where(valid, palm, 1)[:, None]
        locations.append(location)
        shapes.append(shape)
        visible.append(valid)
    return np.stack(locations, axis=1), np.stack(shapes, axis=1), np.stack(visible, axis=1)


def has_sign_activity(description):
    """Conservative idle check that also allows signs driven mainly by fingers."""
    locations, shapes, visible = description
    for hand in range(2):
        valid = visible[:, hand]
        if valid.sum() < 6:
            continue
        location_range = np.diff(np.percentile(locations[valid, hand], [10, 90], axis=0), axis=0)
        shape_range = np.diff(np.percentile(shapes[valid, hand], [10, 90], axis=0), axis=0)
        if np.linalg.norm(location_range) >= .10 or np.sqrt(np.mean(shape_range ** 2)) >= .12:
            return True
    return False


def centred_paths(locations, visible):
    result = locations.copy()
    for hand in range(2):
        valid = visible[:, hand]
        if valid.any():
            result[:, hand] -= np.median(locations[valid, hand], axis=0)
    return result


def alignment(cost):
    """Banded dynamic time warping: permit local tempo changes with fixed endpoints."""
    size = len(cost)
    accumulated = np.full((size + 1, size + 1), np.inf)
    accumulated[0, 0] = 0.
    steps = np.zeros((size, size), dtype=np.uint8)
    band = size // 5
    for i in range(1, size + 1):
        for j in range(max(1, i - band), min(size, i + band) + 1):
            options = (accumulated[i - 1, j - 1], accumulated[i - 1, j] + .05,
                       accumulated[i, j - 1] + .05)
            move = min(range(3), key=options.__getitem__)
            accumulated[i, j] = cost[i - 1, j - 1] + options[move]
            steps[i - 1, j - 1] = move
    pairs = []
    i = j = size - 1
    while i >= 0 and j >= 0:
        pairs.append((i, j))
        step = steps[i, j]
        i -= step != 2
        j -= step != 1
    return np.asarray(pairs[::-1]).T


def compare(attempt, example):
    loc_a, shape_a, visible_a = attempt
    loc_b, shape_b, visible_b = example
    expected = visible_b.mean(axis=0) >= MIN_COVERAGE
    if not expected.any() or np.any(visible_a.mean(axis=0)[expected] < MIN_COVERAGE):
        return None
    path_a, path_b = centred_paths(loc_a, visible_a), centred_paths(loc_b, visible_b)

    def distance(a, b, rms=False):
        squared = (a[:, None, expected] - b[None, :, expected]) ** 2
        return np.sqrt(squared.mean(axis=-1) if rms else squared.sum(axis=-1))

    differences = np.stack((distance(path_a, path_b), distance(loc_a, loc_b),
                            distance(shape_a, shape_b, rms=True)), axis=-1)
    valid = visible_a[:, None, expected] & visible_b[None, :, expected]
    # Missing data influences alignment but never becomes a measured pose or a score.
    cost = np.where(valid, np.minimum((differences / SCALES).mean(axis=-1), 3.), 3.).mean(axis=-1)
    i, j = alignment(cost)
    matched = valid[i, j]
    for hand in range(int(expected.sum())):
        seen = matched[:, hand]
        if min(len(np.unique(i[seen])), len(np.unique(j[seen]))) / STEPS < MIN_COVERAGE:
            return None
    distances = differences[i, j]
    return np.exp(-(distances * matched[:, :, None]).sum(axis=(0, 1)) / matched.sum() / SCALES)


def score_band(score):
    return 'close' if score >= .75 else 'partial' if score >= .50 else 'different'


class LearningCatalog:
    """No learner clips or source footage are persisted or exposed by the catalog."""

    def __init__(self):
        labels = read_csv(BASELINE / 'metadata/selected_classes.csv')
        self.classes = sorted(row['normalized_gloss'] for row in labels)
        self.rows = defaultdict(list)
        self.loaded_examples = {}
        features = os.environ.get('SGSL_LEARNING_FEATURE_DIR')
        self.directory = (Path(features).expanduser().resolve() if features else
                          next((path for path in v3_bundle_paths() if (path / 'derived_manifest.csv').is_file()), None))
        media = os.environ.get('SGSL_LEARNING_MEDIA_DIR')
        self.media = Path(media).expanduser().resolve() if media else None
        if self.directory is not None:
            try:
                self.load_manifest()
            except (OSError, ValueError, KeyError, TypeError):
                logging.warning('Learning reference bundle is incomplete or incompatible. Comparison is unavailable.')
                self.rows.clear()

    def load_manifest(self):
        identity = json.loads((self.directory / 'dataset_fingerprint.json').read_text(encoding='utf-8-sig'))
        manifest = self.directory / 'derived_manifest.csv'
        if (identity['dataset_fingerprint'] != V3_DATASET_FINGERPRINT
                or identity['derived_manifest_sha256'] != sha256_file(manifest)):
            raise ValueError('Expected the selected V3 feature bundle and its original manifest.')
        for row in read_csv(manifest):
            label, signer, variant = row['label'], row['signer'], row['variant'] or 'default'
            if (label not in self.classes or row['view'] != 'front' or row['hand_extraction_configuration'] != 'D'
                    or signer not in SIGNERS or variant not in ('default', 'v1', 'v2')):
                continue
            path = (self.directory / 'landmarks' / signer / label / variant / 'front.npz').resolve()
            if path.is_relative_to(self.directory) and path.is_file():
                self.rows[label].append((path, row))

    def video(self, label):
        if label not in self.classes:
            return None
        for directory in (self.media, BUNDLED_MEDIA):
            if directory is None:
                continue
            path = (directory / f'{label}.mp4').resolve()
            if path.parent == directory and path.is_file():
                return path
        return None

    def options(self):
        signs = []
        for label in self.classes:
            path = self.video(label)
            url = None
            if path:
                url = (f'/static/assets/learning/{path.name}' if path.parent == BUNDLED_MEDIA
                       else f'/api/learning/reference/{label}')
            signs.append({'label': label, 'comparison_available': bool(self.rows.get(label)), 'video_url': url})
        return signs

    def examples(self, label):
        if label in self.loaded_examples:
            return self.loaded_examples[label]
        examples = []
        for path, row in self.rows.get(label, ()):
            try:
                if sha256_file(path) != row['landmark_sha256']:
                    continue
                with np.load(path, allow_pickle=False) as archive:
                    raw = archive['landmarks']
                start, end = int(row['reference_trim_start_frame']), int(row['reference_trim_end_frame'])
                width, height = float(row['output_width']), float(row['output_height'])
                if (raw.ndim != 3 or raw.shape[1:] != (75, 4) or not np.isfinite(raw).all()
                        or not 0 <= start <= end < len(raw) or end - start < 5 or width <= 0 or height <= 0):
                    continue
                example = describe(raw[start:end + 1], width / height)
                if (example[2].mean(axis=0) >= MIN_COVERAGE).any():
                    examples.append(example)
            except (OSError, ValueError, KeyError):
                logging.warning('Skipping an unreadable learning example.')
        self.loaded_examples[label] = examples
        return examples

    def assess(self, target, result, raw, aspect):
        if result['status'] != 'ok':
            return {'state': 'tracking', 'target': target}
        # Idle detection needs usable tracking somewhere in the capture. The stricter
        # comparison check below applies to the trimmed sign so pauses do not lower it.
        whole = describe(raw, aspect)
        if whole[2].any(axis=1).sum() < 6:
            return {'state': 'tracking', 'target': target}
        if not has_sign_activity(whole):
            return {'state': 'no_movement', 'target': target}
        decision = result['decision']
        if decision['state'] != 'accepted':
            return {'state': 'uncertain', 'target': target}
        if decision['label'] != target:
            return {'state': 'different_sign', 'target': target, 'recognised': decision['label']}
        examples = self.examples(target)
        if not examples:
            return {'state': 'no_reference', 'target': target}
        interval = result['active_interval']
        active = raw[interval['trim_start']:interval['trim_end'] + 1]
        if len(active) < 6:
            return {'state': 'tracking', 'target': target}
        attempt = describe(active, aspect)
        scores = [score for example in examples if (score := compare(attempt, example)) is not None]
        if not scores:
            return {'state': 'tracking', 'target': target}
        best = max(scores, key=np.mean)
        similarity = dict(zip(METRICS, best))
        similarity['overall'] = float(best.mean())
        return {'state': 'assessed', 'target': target, 'examples_compared': len(scores),
                'similarity': {key: round(float(value), 4) for key, value in similarity.items()},
                'bands': {key: score_band(value) for key, value in similarity.items()}}
