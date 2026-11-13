#!/usr/bin/env python3
"""Controlled FT2 extension: grouped views, with optional supervised contrastive loss.

The frozen FT0–FT3 recipes and their training implementation are unchanged.
Each training batch contains complete front/left/right recording groups. Inference
uses the original single-clip PoseGRU and requires no other camera views.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_sgsl_adaptation as baseline
from check_sgsl_v2_readiness import CHECKPOINT_HASHES
from sgsl_adaptation_common import (
    DEFAULT_CHECKPOINT, DEFAULT_WORK, SEEDS, classification_metrics,
    label_vocabulary, load_rows_for_fold, read_csv, seed_all, sha256_file,
    sha256_value, validate_feature_cache, write_csv, write_json,
)


class CrossViewGRU(baseline.BASELINE.PoseGRU):
    """Expose the existing 640-dimensional pooled representation; no new weights."""

    def encode(self, values):
        sequence, _ = self.gru(self.embedding(values))
        weights = torch.softmax(self.attention(sequence).squeeze(-1), dim=1)
        attended = torch.sum(sequence * weights[:, :, None], dim=1)
        return torch.cat((attended, sequence.max(dim=1).values), dim=1)

    def forward_with_embedding(self, values):
        embedding = self.encode(values)
        return self.head(embedding), embedding

    def forward(self, values):
        return self.head(self.encode(values))


def recording_groups(rows):
    """Only pair actual recordings, never different repetitions sharing a label."""
    groups = defaultdict(list)
    seen = set()
    for index, row in enumerate(rows):
        if row['sample_id'] in seen:
            raise ValueError('Duplicate sample in training partition')
        seen.add(row['sample_id'])
        groups[row['source_recording_id']].append(index)
    for indices in groups.values():
        selected = [rows[i] for i in indices]
        if (len(selected) != 3 or {r['view'] for r in selected} != {'front', 'left', 'right'}
                or len({r['signer'] for r in selected}) != 1
                or len({r['class_index'] for r in selected}) != 1
                or len({r.get('variant', '') for r in selected}) != 1):
            raise ValueError('Each recording must contain exactly three views with one signer, class and variant')
    return list(groups.values())


def validate_partitions(partitions):
    for field in ('sample_id', 'source_recording_id', 'signer'):
        sets = [{r[field] for r in rows} for rows in partitions]
        if any(sets[i] & sets[j] for i in range(len(sets)) for j in range(i)):
            raise ValueError(f'Train/validation/test leakage: {field}')
    for rows in partitions:
        if not rows:
            raise ValueError('Empty partition')
        recording_groups(rows)


class RecordingBatchSampler:
    def __init__(self, rows, groups_per_batch=8, seed=42):
        if groups_per_batch < 2:
            raise ValueError('At least two recordings per batch are required')
        self.groups = recording_groups(rows)
        self.groups_per_batch = groups_per_batch
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        order = torch.randperm(len(self.groups), generator=self.generator).tolist()
        for offset in range(0, len(order), self.groups_per_batch):
            yield [index for group in order[offset:offset + self.groups_per_batch]
                   for index in self.groups[group]]

    def __len__(self):
        return (len(self.groups) + self.groups_per_batch - 1) // self.groups_per_batch


def supervised_contrastive_loss(embeddings, labels, temperature=.1):
    """All same-class samples are positives, including matching camera views.

    Excluding same-class clips from negatives avoids false negatives when two
    recordings in a batch share a sign (including the two 'full' variants).
    """
    if temperature <= 0:
        raise ValueError('Temperature must be positive')
    if embeddings.ndim != 2 or labels.ndim != 1 or len(labels) != len(embeddings):
        raise ValueError('Expected N embeddings and N labels')
    normalized = F.normalize(embeddings, dim=1)
    similarities = normalized @ normalized.T / temperature
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = labels[:, None].eq(labels[None, :]) & ~diagonal
    counts = positives.sum(dim=1)
    if not torch.all(counts > 0):
        raise ValueError('Every anchor must have another view or same-class positive')
    denominator = torch.logsumexp(similarities.masked_fill(diagonal, -torch.inf), dim=1)
    log_probabilities = similarities - denominator[:, None]
    return -(torch.where(positives, log_probabilities, 0).sum(dim=1) / counts).mean()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('ft2_paired_ce', 'ft2_crossview_supcon_v1'), required=True)
    parser.add_argument('--work-dir', type=Path, default=DEFAULT_WORK)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/xavier_cv_pilot/crossview')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--fold', type=int, choices=range(1, 9), required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=42)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--patience', type=int, default=18)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=1)
    return parser.parse_args()


def run(args):
    if min(args.epochs, args.patience, args.threads) < 1:
        raise ValueError('Epochs, patience and threads must be positive')
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    device = baseline.device_for(args.device)
    validation, identity = validate_feature_cache(args.work_dir, verify_source_hashes=False)
    checkpoint = baseline.source_checkpoint(args.checkpoint, args.seed)
    if sha256_file(checkpoint) != CHECKPOINT_HASHES[args.seed]:
        raise ValueError('Starting ASL checkpoint hash mismatch')
    partitions = load_rows_for_fold(read_csv(args.work_dir / 'loso_splits.csv'), args.fold, 'all_views')
    validate_partitions(partitions)
    train_rows, val_rows, test_rows = partitions
    names = label_vocabulary()
    weight = .1 if args.method == 'ft2_crossview_supcon_v1' else 0.
    config = {
        'method': args.method, 'fold': args.fold, 'seed': args.seed,
        'epochs': args.epochs, 'patience': args.patience, 'device': str(device),
        'threads': args.threads, 'python': platform.python_version(),
        'torch': torch.__version__, 'numpy': np.__version__,
        'view_regime': 'all_views', 'groups_per_batch': 8, 'clips_per_batch': 24,
        'learning_rate': 2e-4, 'weight_decay': 5e-4, 'label_smoothing': .05,
        'gradient_clip': 2., 'contrastive_weight': weight, 'temperature': .1,
        'checkpoint_selection': 'validation_macro_f1',
        'source_checkpoint_sha256': sha256_file(checkpoint),
        'dataset_identity': identity,
        'code_sha256': {**baseline.code_hashes(), Path(__file__).name: sha256_file(Path(__file__))},
        'split_sample_ids': {name: [r['sample_id'] for r in rows]
                             for name, rows in zip(('train', 'validation', 'test'), partitions)},
    }
    fingerprint = sha256_value(config)
    run_dir = args.output_dir / args.method / 'all_views' / f'fold_{args.fold:02d}' / f'seed_{args.seed}'
    if (run_dir / 'complete.json').exists():
        completed = json.loads((run_dir / 'complete.json').read_text())
        if completed.get('run_fingerprint') != fingerprint:
            raise ValueError('Existing result uses a different configuration; choose a new output directory')
        if sha256_file(run_dir / 'best.pt') != completed['checkpoint_sha256']:
            raise ValueError('Saved checkpoint hash mismatch')
        print('Verified completed run:', run_dir, flush=True)
        return completed
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError('Incomplete run exists; use a new output directory to preserve it')
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / 'configuration.json', config)
    train, val, test, size = baseline.make_datasets(*partitions, args.work_dir)
    seed_all(args.seed)
    model = CrossViewGRU(size, len(names)).to(device)
    archive = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(archive['state'], strict=True)
    # Match the random state at the start of the frozen FT2 train_model routine.
    seed_all(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=5e-4)
    counts = np.bincount(train.labels, minlength=len(names)).astype(np.float32)
    class_weights = counts.sum() / (len(names) * counts)
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, device=device), label_smoothing=.05)
    loader = torch.utils.data.DataLoader(train, batch_sampler=RecordingBatchSampler(train_rows, 8, args.seed), num_workers=0)
    best_metric, best_epoch, stale = -1., 0, 0
    history = []
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = perf_counter()
        model.train()
        losses, ce_losses, contrastive_losses = [], [], []
        for values, labels in loader:
            values, labels = values.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, embedding = model.forward_with_embedding(values)
            ce = criterion(logits, labels)
            contrastive = supervised_contrastive_loss(embedding, labels) if weight else ce.new_zeros(())
            loss = ce + weight * contrastive
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            losses.append(loss.detach().item())
            ce_losses.append(ce.detach().item())
            contrastive_losses.append(contrastive.detach().item())
        scores = baseline.predict(model, val, device)
        val_metrics = classification_metrics(scores, np.asarray(val.labels), len(names))
        metric = val_metrics['macro_f1']
        row = {'epoch': epoch, 'train_loss': float(np.mean(losses)),
               'classification_loss': float(np.mean(ce_losses)),
               'contrastive_loss': float(np.mean(contrastive_losses)),
               'validation_top1': val_metrics['top1'], 'validation_macro_f1': metric,
               'epoch_seconds': round(perf_counter() - epoch_started, 3)}
        history.append(row)
        write_csv(run_dir / 'history.csv', history)
        if metric > best_metric + 1e-7:
            best_metric, best_epoch, stale = metric, epoch, 0
            torch.save({'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        'experiment': 'finetune', 'finetune_variant': args.method,
                        'view_regime': 'all_views', 'fold': args.fold, 'seed': args.seed,
                        'classes': len(names), 'class_names': names, 'input_size': size,
                        'feature_version': identity['feature_configuration']['feature_version'],
                        'dataset_fingerprint': identity['dataset_fingerprint'],
                        'run_fingerprint': fingerprint, 'best_epoch': best_epoch,
                        'single_camera_inference': True}, run_dir / 'best.pt')
        else:
            stale += 1
        print(json.dumps({'method': args.method, **row, 'best_epoch': best_epoch}), flush=True)
        if stale >= args.patience:
            break
    best = torch.load(run_dir / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(best['state'], strict=True)
    # Test labels are used only after selecting the epoch on validation data.
    scores = baseline.predict(model, test, device)
    labels = np.asarray(test.labels)
    metrics = classification_metrics(scores, labels, len(names))
    metrics['by_view'] = {}
    for view in ('front', 'left', 'right'):
        selected = np.asarray([r['view'] == view for r in test_rows])
        metrics['by_view'][view] = classification_metrics(scores[selected], labels[selected], len(names))
    baseline.save_predictions(run_dir / 'test_predictions.csv', test_rows, labels, scores, names)
    write_json(run_dir / 'metrics.json', metrics)
    completed = {
        'complete': True, 'method': args.method, 'experiment': 'finetune',
        'finetune_variant': args.method, 'view_regime': 'all_views',
        'fold': args.fold, 'seed': args.seed,
        'test_signer': test_rows[0]['signer'], 'validation_signer': val_rows[0]['signer'],
        'train_samples': len(train_rows), 'validation_samples': len(val_rows), 'test_samples': len(test_rows),
        'best_epoch': best_epoch, 'epochs_run': len(history),
        'best_validation_macro_f1': best_metric, 'metrics': metrics,
        'elapsed_seconds': round(perf_counter() - started, 3),
        'run_fingerprint': fingerprint, 'dataset_fingerprint': identity['dataset_fingerprint'],
        'checkpoint': str(run_dir / 'best.pt'), 'checkpoint_sha256': sha256_file(run_dir / 'best.pt'),
        'run_configuration': config,
    }
    write_json(run_dir / 'complete.json', completed)
    return completed


if __name__ == '__main__':
    result = run(parse_args())
    print(json.dumps({k: result[k] for k in ('method', 'best_epoch', 'best_validation_macro_f1', 'elapsed_seconds')}))
