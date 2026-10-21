#!/usr/bin/env python3
"""Run and aggregate the complete SgSL adaptation experiment matrix."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgsl_adaptation_common import DEFAULT_WORK, SEEDS, read_csv, validate_feature_cache, write_csv, write_json

EXPERIMENTS = ("zero_shot", "scratch", "finetune")
VIEW_REGIMES = ("front", "all_views")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "sgsl_adaptation_v2_stride1_posefull")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "baseline" / "asl_to_signbank_module_v3" / "checkpoints" / "coords_velocity_handlocal_bbox20_seed_42.pt")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--view-regimes", nargs="+", choices=VIEW_REGIMES, default=list(VIEW_REGIMES))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(1, 9)))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--feature-only",
        action="store_true",
        help="Use a validated feature bundle without requiring the private processed videos",
    )
    parser.add_argument("--dry-run", action="store_true", help="List the experiment matrix without launching evaluation or training")
    return parser.parse_args()


def run_one(args, experiment, view, fold, seed):
    run_dir = args.output_dir / experiment / view / f"fold_{fold:02d}" / f"seed_{seed}"
    complete = run_dir / "complete.json"
    command = [sys.executable, str(Path(__file__).with_name("train_sgsl_adaptation.py")), "--experiment", experiment, "--view-regime", view, "--fold", str(fold), "--seed", str(seed), "--work-dir", str(args.work_dir), "--output-dir", str(args.output_dir), "--checkpoint", str(args.checkpoint), "--epochs", str(args.epochs), "--patience", str(args.patience), "--device", args.device]
    if args.force: command.append("--force")
    subprocess.run(command, cwd=ROOT, check=True)
    return json.loads(complete.read_text(encoding="utf-8"))


def matrix_jobs(args):
    jobs = []
    for experiment in args.experiments:
        for view in args.view_regimes:
            for fold in args.folds:
                if fold not in range(1, 9):
                    raise ValueError(f"Invalid fold {fold}")
                for seed in args.seeds:
                    jobs.append({"experiment": experiment, "view_regime": view, "fold": fold, "seed": seed})
    return jobs


def validate_full_matrix(results, output_dir, epochs, patience):
    expected = {(experiment, view, fold, seed) for experiment in EXPERIMENTS for view in VIEW_REGIMES for fold in range(1, 9) for seed in SEEDS}
    actual = {(result["experiment"], result["view_regime"], int(result["fold"]), int(result["seed"])) for result in results}
    if len(results) != 144 or actual != expected:
        missing = sorted(expected - actual); extra = sorted(actual - expected)
        raise ValueError(f"Final aggregation requires exactly 144 registered runs; missing={missing[:5]}, extra={extra[:5]}")
    fingerprints = {result.get("dataset_fingerprint") for result in results}
    if len(fingerprints) != 1 or None in fingerprints:
        raise ValueError(f"Runs do not share one validated dataset fingerprint: {fingerprints}")
    for result in results:
        run_dir = output_dir / result["experiment"] / result["view_regime"] / f"fold_{int(result['fold']):02d}" / f"seed_{result['seed']}"
        history = read_csv(run_dir / "history.csv")
        if result["experiment"] == "zero_shot":
            if history:
                raise ValueError(f"Zero-shot run contains training history: {run_dir}")
        elif len(history) < min(epochs, patience + 1):
            raise ValueError(f"Training history is too short ({len(history)} rows): {run_dir}")


def aggregate(results, output_dir):
    rows = []
    for result in results:
        metrics = result["metrics"]
        rows.append({"experiment": result["experiment"], "view_regime": result["view_regime"], "fold": result["fold"], "seed": result["seed"], "test_signer": result["test_signer"], "top1": metrics["top1"], "top3": metrics["top3"], "macro_f1": metrics["macro_f1"], "test_samples": result["test_samples"]})
    write_csv(output_dir / "run_results.csv", rows)
    summary_rows = []
    for experiment in sorted({row["experiment"] for row in rows}):
        for view in sorted({row["view_regime"] for row in rows}):
            selected = [row for row in rows if row["experiment"] == experiment and row["view_regime"] == view]
            if not selected: continue
            top1 = [float(row["top1"]) for row in selected]; macro = [float(row["macro_f1"]) for row in selected]
            summary_rows.append({"experiment": experiment, "view_regime": view, "runs": len(selected), "top1_mean": sum(top1) / len(top1), "top1_std": (sum((x - sum(top1) / len(top1)) ** 2 for x in top1) / len(top1)) ** .5, "macro_f1_mean": sum(macro) / len(macro), "macro_f1_std": (sum((x - sum(macro) / len(macro)) ** 2 for x in macro) / len(macro)) ** .5})
    comparisons = []
    for view in sorted({row["view_regime"] for row in rows}):
        for target_name, baseline_name in (("scratch", "zero_shot"), ("finetune", "zero_shot"), ("finetune", "scratch")):
            baseline = {(row["fold"], row["seed"]): row for row in rows if row["view_regime"] == view and row["experiment"] == baseline_name}
            target = {(row["fold"], row["seed"]): row for row in rows if row["view_regime"] == view and row["experiment"] == target_name}
            keys = sorted(set(baseline) & set(target))
            for metric in ("top1", "macro_f1"):
                deltas = [float(target[key][metric]) - float(baseline[key][metric]) for key in keys]
                if not deltas: continue
                import numpy as np
                rng = np.random.default_rng(42); draws = rng.choice(deltas, size=(10000, len(deltas)), replace=True)
                comparisons.append({"view_regime": view, "target": target_name, "baseline": baseline_name, "metric": metric, "pairs": len(deltas), "mean_delta": sum(deltas) / len(deltas), "std_delta": (sum((value - sum(deltas) / len(deltas)) ** 2 for value in deltas) / len(deltas)) ** .5, "bootstrap_ci95": [float(np.quantile(draws.mean(axis=1), .025)), float(np.quantile(draws.mean(axis=1), .975))]})
    write_csv(output_dir / "comparison_summary.csv", summary_rows)
    write_json(output_dir / "comparison_summary.json", {"runs": len(rows), "summary": summary_rows, "comparisons": comparisons, "primary_question": "Does ASL pretraining followed by SgSL fine-tuning improve held-out-signer performance?"})
    return rows, summary_rows


def main() -> int:
    args = parse_args(); jobs = matrix_jobs(args)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "jobs": len(jobs), "matrix": jobs}, indent=2))
        return 0
    validate_feature_cache(
        args.work_dir,
        864,
        1,
        "full",
        verify_source_hashes=not args.feature_only,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True); results = []
    for job in jobs:
        print(f"running {job['experiment']} / {job['view_regime']} / fold {job['fold']} / seed {job['seed']}", flush=True)
        results.append(run_one(args, job["experiment"], job["view_regime"], job["fold"], job["seed"]))
    validate_full_matrix(results, args.output_dir, args.epochs, args.patience)
    _, summary = aggregate(results, args.output_dir)
    print(json.dumps(summary, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
