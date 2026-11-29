"""Export the submission website bundle without modifying research artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from demo.v3 import V3_DATASET_FINGERPRINT, V3Predictor
from scripts.experiments.sgsl_adaptation_common import HAND_MODEL, POSE_MODELS, sha256_file, sha256_value

FIELDS = ('signer', 'label', 'variant', 'view', 'output_width', 'output_height',
          'reference_trim_start_frame', 'reference_trim_end_frame',
          'hand_extraction_configuration', 'landmark_sha256')


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def portable(value):
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    if isinstance(value, str) and (':\\' in value or ':/' in value or value.startswith(('/Users/', '/home/'))):
        return 'baseline/checkpoints/' + value.replace('\\', '/').rsplit('/', 1)[-1]
    return value


def export(output, features, runs):
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite existing bundle: {output}')
    paths = [runs / recipe / 'all_views/fold_01' / f'seed_{seed}/best.pt'
             for recipe in ('scratch', 'ft2_hand_dropout') for seed in (7, 42, 1337)]
    original = V3Predictor(paths)
    source_identity = json.loads((features / 'dataset_fingerprint.json').read_text())
    if source_identity['dataset_fingerprint'] != V3_DATASET_FINGERPRINT:
        raise ValueError('Expected the registered V3 feature bundle')
    if sha256_file(features / 'derived_manifest.csv') != source_identity['derived_manifest_sha256']:
        raise ValueError('Source reference manifest checksum mismatch')
    output.mkdir(parents=True)
    members = []
    provenance = []
    for path in paths:
        rel = Path('checkpoints') / path.relative_to(runs)
        dest = output / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        archive = torch.load(path, map_location='cpu', weights_only=True)
        run = portable(json.loads(path.with_name('complete.json').read_text()))
        run['checkpoint'] = rel.as_posix()
        run['run_fingerprint'] = sha256_value(run['run_configuration'])
        archive['run_fingerprint'] = run['run_fingerprint']
        torch.save(archive, dest)
        run['checkpoint_sha256'] = sha256_file(dest)
        save_json(dest.with_name('complete.json'), run)
        members.append(rel.as_posix())
        provenance.append({'path': rel.as_posix(), 'original_sha256': sha256_file(path)})
    exported = V3Predictor([output / p for p in members])
    for before, after in zip(original.models, exported.models):
        assert all(torch.equal(v, after.state_dict()[k]) for k, v in before.state_dict().items())

    target = output / 'features'
    target.mkdir()
    with (features / 'derived_manifest.csv').open(encoding='utf-8-sig', newline='') as handle:
        source_rows = list(csv.DictReader(handle))
    rows = []
    for row in source_rows:
        if row['view'] != 'front':
            continue
        rel = Path('landmarks') / row['signer'] / row['label'] / (row['variant'] or 'default') / 'front.npz'
        source = features / rel
        if sha256_file(source) != row['landmark_sha256']:
            raise ValueError('Reference checksum mismatch')
        with np.load(source, allow_pickle=False) as archive:
            raw = archive['landmarks']
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dest, landmarks=raw)
        with np.load(dest, allow_pickle=False) as archive:
            assert np.array_equal(raw, archive['landmarks'])
        cleaned = {k: row[k] for k in FIELDS}
        cleaned['landmark_sha256'] = sha256_file(dest)
        rows.append(cleaned)
        provenance.append({'path': ('features' / rel).as_posix(), 'original_sha256': row['landmark_sha256']})
    if len(rows) != 288 or len({r['label'] for r in rows}) != 35:
        raise ValueError('Expected 288 front references covering all 35 signs')
    for label in {r['label'] for r in rows}:
        if len({r['signer'] for r in rows if r['label'] == label}) != 8:
            raise ValueError('Incomplete multi-signer reference coverage')
    manifest = target / 'derived_manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    save_json(target / 'dataset_fingerprint.json', {
        'format': 'sgsl_runtime_references_v1', 'source_dataset_fingerprint': V3_DATASET_FINGERPRINT,
        'reference_fingerprint': sha256_value(rows), 'derived_manifest_sha256': sha256_file(manifest),
        'reference_count': len(rows)})
    (target / 'models').mkdir()
    for asset in (POSE_MODELS['full'], HAND_MODEL):
        source = features / 'models' / asset['filename']
        if sha256_file(source) != asset['sha256']:
            raise ValueError('MediaPipe model checksum mismatch')
        shutil.copy2(source, target / 'models' / asset['filename'])
    files = {p.relative_to(output).as_posix(): sha256_file(p)
             for p in sorted(output.rglob('*')) if p.is_file()}
    save_json(output / 'bundle.json', {'format': 'sgsl_website_runtime_v1',
        'source_dataset_fingerprint': V3_DATASET_FINGERPRINT, 'checkpoints': members,
        'files': files, 'original_artifacts': provenance})
    print(f'Exported six models and {len(rows)} references to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/runtime/sgsl_v3')
    parser.add_argument('--features', type=Path, default=ROOT / 'dataset/features/sgsl_hand_extraction_v3_selected')
    parser.add_argument('--runs', type=Path, default=ROOT / 'outputs/team_experiments/hand_extraction_v3_selected')
    args = parser.parse_args()
    export(args.output, args.features, args.runs)
