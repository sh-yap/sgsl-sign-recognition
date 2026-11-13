#!/usr/bin/env python3
"""Compare a completed controlled pilot without training or selecting on test data."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/xavier_cv_pilot'))
    parser.add_argument('--fold', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    methods = [
        ('scratch', 'baselines', 'scratch'),
        ('FT2', 'baselines', 'ft2_immediate'),
        ('FT2 + grouped views', 'crossview', 'ft2_paired_ce'),
        ('FT2 + grouped views + contrastive loss', 'crossview', 'ft2_crossview_supcon_v1'),
    ]
    results, identities, cases, all_errors = [], set(), [], []
    for name, directory, method in methods:
        run = args.output_dir / directory / method / 'all_views' / f'fold_{args.fold:02d}' / f'seed_{args.seed}'
        completed = json.loads((run / 'complete.json').read_text())
        if not completed.get('complete'):
            raise ValueError(f'Incomplete run: {run}')
        if completed['fold'] != args.fold or completed['seed'] != args.seed:
            raise ValueError('Mismatched folds or seeds')
        identities.add(completed['dataset_fingerprint'])
        predictions = read_csv(run / 'test_predictions.csv')
        cases.append({r['sample_id']: (r['true_class'], r['signer'], r['source_recording_id'], r['view']) for r in predictions})
        if len(cases[-1]) != len(predictions):
            raise ValueError('Duplicate test samples')
        groups = defaultdict(list)
        errors = Counter()
        for row in predictions:
            groups[row['source_recording_id']].append(row)
            if row['true_class'] != row['predicted_class']:
                errors[(row['true_class'], row['predicted_class'], row['view'])] += 1
        if any(len(rows) != 3 or {r['view'] for r in rows} != {'front','left','right'} for rows in groups.values()):
            raise ValueError('Test recordings do not contain all three views')
        metrics = completed['metrics']
        history = read_csv(run / 'history.csv')
        results.append({
            'method': name, 'test_signer': completed['test_signer'],
            'validation_signer': completed['validation_signer'],
            'best_epoch': completed['best_epoch'], 'epochs_run': len(history),
            'validation_macro_f1': completed['best_validation_macro_f1'],
            'test_correct': metrics['correct'], 'test_total': metrics['total'],
            'test_top1': metrics['top1'], 'test_top3': metrics['top3'],
            'test_macro_f1': metrics['macro_f1'],
            **{f'{v}_top1': metrics['by_view'][v]['top1'] for v in ('front','left','right')},
            'three_view_label_agreement': sum(len({r['predicted_class'] for r in rows}) == 1 for rows in groups.values()) / len(groups),
            'checkpoint': str(run / 'best.pt'),
        })
        all_errors.extend({'method': name, 'true_class': key[0], 'predicted_class': key[1],
                           'view': key[2], 'count': count} for key, count in errors.most_common())
    if len(identities) != 1 or any(case != cases[0] for case in cases[1:]):
        raise ValueError('Cannot compare runs on different datasets or test samples')
    for filename, rows in [('comparison.csv', results), ('confusions.csv', all_errors)]:
        if rows:
            with (args.output_dir / filename).open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
    # Model selection uses validation only; test scores are descriptive.
    selected = max(results, key=lambda row: row['validation_macro_f1'])
    (args.output_dir / 'comparison.json').write_text(json.dumps({
        'scope': 'Exploratory single-fold, single-seed comparison; not a full LOSO result',
        'dataset_fingerprint': next(iter(identities)), 'results': results,
        'validation_selected_candidate': selected['method'],
    }, indent=2) + '\n')
    lines = ['# SgSL camera-view training pilot', '',
             f'Fold {args.fold}, seed {args.seed}; test signer {results[0]["test_signer"]}, validation signer {results[0]["validation_signer"]}.', '',
             'All runs use 648 training clips, 108 validation clips and 108 test clips. Each partition contains different signers. All three views of a recording stay together. The test set contains 36 underlying recordings, not 108 independent gestures.', '',
             '| Method | Best epoch | Validation macro-F1 | Test Top-1 | Front | Left | Right | Test macro-F1 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    pct = lambda value: f'{100*value:.2f}%'
    for row in results:
        lines.append(f'| {row["method"]} | {row["best_epoch"]} | {pct(row["validation_macro_f1"])} | {pct(row["test_top1"])} ({row["test_correct"]}/{row["test_total"]}) | {pct(row["front_top1"])} | {pct(row["left_top1"])} | {pct(row["right_top1"])} | {pct(row["test_macro_f1"])} |')
    lines.extend(['', f'Candidate selected by validation macro-F1: **{selected["method"]}**.', '',
                  f'Contrastive extension versus unchanged FT2: {100 * (results[3]["test_top1"] - results[1]["test_top1"]):+.2f} percentage points in held-out Top-1; versus the grouped-view CE control: {100 * (results[3]["test_top1"] - results[2]["test_top1"]):+.2f} points. These are observations for this fold, not an estimate of an overall improvement.', '',
                  'These results do not establish generalisation across all eight signers or that transfer learning beats scratch. Do not compare this single fold directly with the published eight-fold/three-seed averages. Run the unchanged recipe across the remaining folds and seeds before making an overall improvement claim.', '',
                  'The grouped-view CE control isolates batching from the added contrastive objective. Three-view label agreement in comparison.csv measures consistency, not correctness: a consistently wrong prediction also counts as agreement.', '',
                  'The model still accepts one clip at inference. These are held-out evaluation checkpoints, not a final model trained on all signers. The browser demo has not been connected to these checkpoints or upgraded to V2 extraction.', '',
                  'Checkpoints, per-clip predictions, histories and confusion details remain in ignored outputs/. No participant video is included in this report.', ''])
    (args.output_dir / 'REPORT.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
