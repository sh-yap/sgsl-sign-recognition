"""Checks for grouping, leakage, representation loss and checkpoint compatibility."""
import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/experiments'))
from train_sgsl_crossview import (
    CrossViewGRU, RecordingBatchSampler, baseline, recording_groups,
    supervised_contrastive_loss, validate_partitions,
)


def rows_for(signer, count=10):
    return [{'sample_id': f'{signer}_{i}_{view}', 'source_recording_id': f'{signer}_{i}',
             'signer': signer, 'class_index': str(i % 4), 'variant': '', 'view': view}
            for i in range(count) for view in ('front', 'left', 'right')]


class CrossViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_grouped_batches_cover_each_clip_once_and_keep_views_together(self):
        rows = rows_for('train')
        sampler = RecordingBatchSampler(rows, groups_per_batch=4)
        batches = list(sampler)
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(len(rows))))
        for batch in batches:
            groups = recording_groups([rows[i] for i in batch])
            self.assertTrue(all(len(g) == 3 for g in groups))
        self.assertEqual(batches, list(RecordingBatchSampler(rows, groups_per_batch=4)))
        self.assertNotEqual(batches, list(sampler))

    def test_bad_groups_are_rejected(self):
        rows = rows_for('train', 1)
        for bad in (rows[:-1], rows + [rows[0]],
                    [*rows[:2], {**rows[2], 'class_index': '999'}],
                    [*rows[:2], {**rows[2], 'signer': 'another'}]):
            with self.assertRaises(ValueError):
                recording_groups(bad)

    def test_partition_leakage_is_rejected(self):
        partitions = [rows_for(s, 1) for s in ('train', 'validation', 'test')]
        validate_partitions(partitions)
        for field in ('sample_id', 'source_recording_id', 'signer'):
            changed = [[dict(r) for r in group] for group in partitions]
            changed[1][0][field] = changed[0][0][field]
            with self.assertRaisesRegex(ValueError, 'leakage'):
                validate_partitions(changed)

    def test_loss_rewards_matching_views_and_has_finite_gradients(self):
        labels = torch.tensor([0, 0, 0, 1, 1, 1])
        aligned = torch.tensor([[1., 0.]] * 3 + [[0., 1.]] * 3, requires_grad=True)
        mixed = aligned.detach()[torch.tensor([0, 3, 1, 4, 2, 5])].requires_grad_()
        good = supervised_contrastive_loss(aligned, labels)
        bad = supervised_contrastive_loss(mixed, labels)
        self.assertLess(good.item(), bad.item())
        bad.backward()
        self.assertTrue(torch.isfinite(mixed.grad).all())
        self.assertGreater(mixed.grad.abs().sum().item(), 0)

    def test_same_class_clips_are_not_negatives_and_self_is_excluded(self):
        labels = torch.zeros(3, dtype=torch.long)
        loss = supervised_contrastive_loss(torch.ones(3, 8), labels)
        self.assertAlmostEqual(loss.item(), torch.log(torch.tensor(2.)).item(), places=5)
        with self.assertRaises(ValueError):
            supervised_contrastive_loss(torch.eye(3), torch.arange(3))

    def test_crossview_model_preserves_original_inference_and_checkpoint(self):
        torch.manual_seed(42)
        original = baseline.BASELINE.PoseGRU(651, 35).eval()
        extended = CrossViewGRU(651, 35).eval()
        extended.load_state_dict(original.state_dict(), strict=True)
        batch = torch.randn(2, 64, 651)
        with torch.no_grad():
            expected = original(batch)
            actual, embedding = extended.forward_with_embedding(batch)
            self.assertTrue(torch.equal(expected, actual))
            self.assertTrue(torch.equal(actual, extended(batch)))
        self.assertEqual(tuple(embedding.shape), (2, 640))
        original.load_state_dict(extended.state_dict(), strict=True)


if __name__ == '__main__':
    unittest.main()
