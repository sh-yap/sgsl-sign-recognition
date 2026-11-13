"""Verify supplied V3 weights against their saved held-out predictions.

Usage: python -m demo.verify_v3 --checkpoint /private/run/best.pt
Requires the selected V3 raw landmarks and their frozen V2 reference bundle.
This command performs inference only and writes no model or dataset files.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from demo.inference import ROOT
from demo.v3 import V3Predictor, V3_DATASET_FINGERPRINT, configured_checkpoints
from scripts.experiments.sgsl_adaptation_common import landmark_cache_path, read_csv, sha256_file


def verify(checkpoint, work_dir, reference_work_dir):
    checkpoint = Path(checkpoint).expanduser().resolve()
    predictor = V3Predictor([checkpoint])
    identity = json.loads((work_dir / 'dataset_fingerprint.json').read_text(encoding='utf-8-sig'))
    if identity.get('dataset_fingerprint') != V3_DATASET_FINGERPRINT:
        raise ValueError('Selected feature bundle is not the registered V3 dataset.')
    rows = {r['sample_id']: r for r in read_csv(work_dir / 'derived_manifest.csv')}
    references = {r['sample_id']: r for r in read_csv(reference_work_dir / 'derived_manifest.csv')}
    predictions = read_csv(Path(checkpoint).with_name('test_predictions.csv'))
    if len(predictions) != predictor.runs[0]['metrics']['total'] or len({r['sample_id'] for r in predictions}) != len(predictions):
        raise ValueError('Saved test prediction coverage differs from the run metadata.')
    correct = 0
    for row in predictions:
        source = rows[row['sample_id']]; reference_source = references[row['sample_id']]
        if source['signer'] != predictor.runs[0]['test_signer']:
            raise ValueError(f"Wrong held-out signer: {row['sample_id']}")
        selected_path = landmark_cache_path(source, work_dir)
        reference_path = landmark_cache_path(reference_source, reference_work_dir)
        for path, metadata in ((selected_path, source), (reference_path, reference_source)):
            if sha256_file(path) != metadata['landmark_sha256']:
                raise ValueError(f'Landmark hash mismatch: {path}')
        with np.load(selected_path, allow_pickle=False) as archive: selected = archive['landmarks']
        with np.load(reference_path, allow_pickle=False) as archive: reference = archive['landmarks']
        result = predictor.predict(selected, reference, check_tracking=False)
        expected = [item.split(':')[0] for item in row['top3'].split(';')]
        if [item['label'] for item in result['top3']] != expected:
            raise ValueError(f"Top-three mismatch: {row['sample_id']}")
        if abs(result['top3'][0]['score'] - float(row['confidence'])) > 2e-5:
            raise ValueError(f"Score mismatch: {row['sample_id']}")
        interval = result['active_interval']
        for actual, recorded in (('start','active_start_frame'),('end','active_end_frame'),
                                 ('trim_start','reference_trim_start_frame'),('trim_end','reference_trim_end_frame')):
            if interval[actual] != int(source[recorded]):
                raise ValueError(f"Trim mismatch: {row['sample_id']}: {actual}")
        correct += int(result['top3'][0]['label'] == row['true_class'])
    if abs(correct / len(predictions) - predictor.runs[0]['metrics']['top1']) > 1e-8:
        raise ValueError('Saved checkpoint test accuracy does not match its metadata.')
    return {'checkpoint': str(checkpoint), 'verified_predictions':len(predictions), 'top1':correct/len(predictions),
            'checkpoint_sha256':predictor.digests[0], 'webcam_accuracy_verified':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',action='append',type=Path,help='Repeat for each same-fold ensemble member.')
    parser.add_argument('--work-dir',type=Path,default=ROOT/'dataset/features/sgsl_hand_extraction_v3_selected')
    parser.add_argument('--reference-work-dir',type=Path,default=ROOT/'dataset/features/sgsl_adaptation_v2_stride1_posefull')
    args = parser.parse_args()
    paths = args.checkpoint or [Path(p) for p in configured_checkpoints()]
    V3Predictor(paths)  # Validate the ensemble contract as well as each member.
    print(json.dumps({'members':[verify(p,args.work_dir,args.reference_work_dir) for p in paths],
                      'ensemble_accuracy_verified':False},indent=2))


if __name__ == '__main__': main()
