#!/usr/bin/env python3
"""Tests for compare_runs.py: it must refuse unfair comparisons."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from compare_runs import check_same_protocol, compare, load_runs  # noqa: E402

SIGNERS = [f"signer_{number:02d}" for number in range(1, 9)]


def write_run(folder: Path, method: str, fold: int, seed: int, top1: float, **config_changes) -> None:
    experiment = "scratch" if method == "scratch" else "finetune"
    config = {"dataset_fingerprint": "d", "epochs": 120, "patience": 18, "torch": "2.14.0+cu130", "device": "cuda"}
    config.update(config_changes)
    result = {
        "complete": True, "experiment": experiment, "finetune_variant": None if experiment == "scratch" else method,
        "view_regime": "all_views", "fold": fold, "seed": seed, "test_signer": SIGNERS[fold - 1],
        "metrics": {"top1": top1, "macro_f1": top1, "by_view": {"front": {"top1": top1}}},
        "run_configuration": config, "run_fingerprint": json.dumps([method, fold, seed, config], sort_keys=True),
    }
    path = folder / method / "all_views" / f"fold_{fold:02d}" / f"seed_{seed}" / "complete.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(result), encoding="utf-8")


class CompareRunsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.old, self.new = Path(self.temporary.name) / "old", Path(self.temporary.name) / "new"
        for fold in range(1, 9):
            write_run(self.old, "ft2_immediate", fold, 42, 0.60)
            write_run(self.new, "ft2_hand_dropout", fold, 42, 0.65)

    def tearDown(self):
        self.temporary.cleanup()

    def test_runs_from_two_folders_are_paired_by_signer(self):
        runs = load_runs([self.old, self.new])
        check_same_protocol(runs)
        report = compare(runs, ["ft2_hand_dropout"], ["ft2_immediate"], ["all_views"])
        top1 = next(item for item in report["comparisons"] if item["metric"] == "top1")
        self.assertEqual(top1["pairs"], 8)
        self.assertAlmostEqual(top1["mean_delta"], 0.05)

    def test_different_training_protocol_is_refused(self):
        write_run(self.new, "scratch", 1, 42, 0.6, epochs=3)
        with self.assertRaises(ValueError):
            check_same_protocol(load_runs([self.old, self.new]))

    def test_different_software_is_refused(self):
        write_run(self.new, "scratch", 1, 42, 0.6, torch="2.14.0+cu126")
        with self.assertRaises(ValueError):
            check_same_protocol(load_runs([self.old, self.new]))

    def test_mismatched_folds_are_refused(self):
        write_run(self.new, "ft2_hand_dropout", 1, 7, 0.65)  # an extra seed the baseline does not have
        with self.assertRaises(ValueError):
            compare(load_runs([self.old, self.new]), ["ft2_hand_dropout"], ["ft2_immediate"], ["all_views"])

    def test_same_run_with_different_settings_is_refused(self):
        other = Path(self.temporary.name) / "other"
        write_run(other, "ft2_immediate", 1, 42, 0.70, patience=5)
        with self.assertRaises(ValueError):
            load_runs([self.old, other])

    def test_missing_folder_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            load_runs([Path(self.temporary.name) / "does_not_exist"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
