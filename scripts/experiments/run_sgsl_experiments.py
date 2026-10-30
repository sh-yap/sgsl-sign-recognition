#!/usr/bin/env python3
"""Run and aggregate the SgSL adaptation experiment matrix."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgsl_adaptation_common import DEFAULT_WORK, SEEDS, read_csv, validate_feature_cache, write_csv, write_json
from train_sgsl_adaptation import FINETUNE_VARIANTS, NEW_FINETUNE_VARIANTS

EXPERIMENTS = ("zero_shot", "scratch", "finetune")
VIEW_REGIMES = ("front", "all_views")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "sgsl_adaptation_v2_finetune_variants")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "baseline" / "asl_to_signbank_module_v3" / "checkpoints" / "coords_velocity_handlocal_bbox20_seed_42.pt")
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=["finetune"])
    parser.add_argument("--finetune-variants", nargs="+", choices=tuple(FINETUNE_VARIANTS), default=list(NEW_FINETUNE_VARIANTS))
    parser.add_argument("--view-regimes", nargs="+", choices=VIEW_REGIMES, default=list(VIEW_REGIMES))
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(1, 9)))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--feature-only", action="store_true", help="Use a validated feature bundle without requiring private processed videos")
    parser.add_argument("--dry-run", action="store_true", help="List the experiment matrix without launching evaluation or training")
    return parser.parse_args()


def run_key(experiment: str, finetune_variant: str | None) -> str:
    return finetune_variant if experiment == "finetune" else experiment


def run_directory(output_dir: Path, experiment: str, variant: str | None, view: str, fold: int, seed: int) -> Path:
    return output_dir / run_key(experiment, variant) / view / f"fold_{fold:02d}" / f"seed_{seed}"


def matrix_jobs(args):
    jobs = []
    variants = list(getattr(args, "finetune_variants", NEW_FINETUNE_VARIANTS))
    for experiment in args.experiments:
        selected = variants if experiment == "finetune" else [None]
        for variant in selected:
            for view in args.view_regimes:
                for fold in args.folds:
                    if fold not in range(1, 9):
                        raise ValueError(f"Invalid fold {fold}")
                    for seed in args.seeds:
                        jobs.append({"experiment": experiment, "finetune_variant": variant, "view_regime": view, "fold": fold, "seed": seed})
    return jobs


def run_one(args, job):
    run_dir = run_directory(args.output_dir, job["experiment"], job["finetune_variant"], job["view_regime"], job["fold"], job["seed"])
    complete = run_dir / "complete.json"
    command = [
        sys.executable,
        str(Path(__file__).with_name("train_sgsl_adaptation.py")),
        "--experiment", job["experiment"],
        "--view-regime", job["view_regime"],
        "--fold", str(job["fold"]),
        "--seed", str(job["seed"]),
        "--work-dir", str(args.work_dir),
        "--output-dir", str(args.output_dir),
        "--checkpoint", str(args.checkpoint),
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--device", args.device,
    ]
    if job["experiment"] == "finetune":
        command.extend(["--finetune-variant", job["finetune_variant"]])
    if args.force:
        command.append("--force")
    subprocess.run(command, cwd=ROOT, check=True)
    return json.loads(complete.read_text(encoding="utf-8"))


def validate_full_matrix(results, output_dir, epochs, patience, expected_jobs):
    expected = {(job["experiment"], job["finetune_variant"], job["view_regime"], job["fold"], job["seed"]) for job in expected_jobs}
    actual = {(result["experiment"], result.get("finetune_variant"), result["view_regime"], int(result["fold"]), int(result["seed"])) for result in results}
    if len(results) != len(expected) or actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"Matrix is incomplete; expected={len(expected)}, actual={len(results)}, missing={missing[:5]}, extra={extra[:5]}")
    fingerprints = {result.get("dataset_fingerprint") for result in results}
    if len(fingerprints) != 1 or None in fingerprints:
        raise ValueError(f"Runs do not share one validated dataset fingerprint: {fingerprints}")
    for result in results:
        run_dir = run_directory(output_dir, result["experiment"], result.get("finetune_variant"), result["view_regime"], int(result["fold"]), int(result["seed"]))
        history = read_csv(run_dir / "history.csv")
        if result["experiment"] == "zero_shot":
            if history:
                raise ValueError(f"Zero-shot run contains training history: {run_dir}")
        elif len(history) < min(epochs, patience + 1):
            raise ValueError(f"Training history is too short ({len(history)} rows): {run_dir}")


def _mean_by_signer(rows, metric):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["test_signer"]].append(float(row[metric]))
    return {signer: sum(values) / len(values) for signer, values in grouped.items()}


def paired_comparison(target_rows, baseline_rows, view, target_name, baseline_name, metric):
    target = _mean_by_signer(target_rows, metric)
    baseline = _mean_by_signer(baseline_rows, metric)
    signers = sorted(set(target) & set(baseline))
    deltas = [target[signer] - baseline[signer] for signer in signers]
    if not deltas:
        return None
    import numpy as np
    rng = np.random.default_rng(42)
    draws = rng.choice(deltas, size=(10000, len(deltas)), replace=True)
    return {
        "view_regime": view,
        "target": target_name,
        "baseline": baseline_name,
        "metric": metric,
        "unit": "held_out_signer",
        "pairs": len(deltas),
        "mean_delta": sum(deltas) / len(deltas),
        "std_delta": (sum((value - sum(deltas) / len(deltas)) ** 2 for value in deltas) / len(deltas)) ** 0.5,
        "bootstrap_ci95": [float(np.quantile(draws.mean(axis=1), .025)), float(np.quantile(draws.mean(axis=1), .975))],
        "signer_deltas": dict(zip(signers, deltas)),
    }


def load_reference_results(path: Path):
    if not path.exists():
        return []
    output = []
    for row in read_csv(path):
        output.append({
            "experiment": row["experiment"],
            "finetune_variant": "ft0_current" if row["experiment"] == "finetune" else None,
            "view_regime": row["view_regime"],
            "fold": int(row["fold"]),
            "seed": int(row["seed"]),
            "test_signer": row["test_signer"],
            "top1": float(row["top1"]),
            "top3": float(row["top3"]),
            "macro_f1": float(row["macro_f1"]),
        })
    return output


def select_baseline_rows(current_rows, reference_rows, experiment, variant, view):
    """Pick baseline runs from ONE source only.

    If this matrix trained the baseline itself (same machine, same code), use
    those runs. Otherwise fall back to the tracked reference results. The two
    are never mixed: mixing would count each signer twice and blend results
    from different GPUs/CUDA builds into one baseline.
    """
    def matching(rows):
        return [row for row in rows if row["experiment"] == experiment and row["finetune_variant"] == variant and row["view_regime"] == view]
    current = matching(current_rows)
    if current:
        return current, "this_matrix"
    return matching(reference_rows), "reference_results"


def aggregate(results, output_dir, reference_path=ROOT / "reports" / "sgsl_v2" / "run_results.csv"):
    rows = []
    for result in results:
        metrics = result["metrics"]
        rows.append({
            "experiment": result["experiment"],
            "finetune_variant": result.get("finetune_variant"),
            "view_regime": result["view_regime"],
            "fold": result["fold"],
            "seed": result["seed"],
            "test_signer": result["test_signer"],
            "top1": metrics["top1"],
            "top3": metrics["top3"],
            "macro_f1": metrics["macro_f1"],
            "test_samples": result["test_samples"],
        })
    write_csv(output_dir / "run_results.csv", rows)
    summary_rows = []
    groups = sorted({(row["experiment"], row["finetune_variant"], row["view_regime"]) for row in rows})
    for experiment, variant, view in groups:
        selected = [row for row in rows if (row["experiment"], row["finetune_variant"], row["view_regime"]) == (experiment, variant, view)]
        top1 = [float(row["top1"]) for row in selected]
        macro = [float(row["macro_f1"]) for row in selected]
        summary_rows.append({
            "experiment": experiment,
            "finetune_variant": variant,
            "view_regime": view,
            "runs": len(selected),
            "top1_mean": sum(top1) / len(top1),
            "top1_std": (sum((x - sum(top1) / len(top1)) ** 2 for x in top1) / len(top1)) ** .5,
            "macro_f1_mean": sum(macro) / len(macro),
            "macro_f1_std": (sum((x - sum(macro) / len(macro)) ** 2 for x in macro) / len(macro)) ** .5,
        })
    reference = load_reference_results(reference_path)
    comparisons = []
    target_variants = sorted({row["finetune_variant"] for row in rows if row["experiment"] == "finetune"})
    baselines = (("scratch", "scratch", None), ("ft0_current", "finetune", "ft0_current"), ("ft2_immediate", "finetune", "ft2_immediate"))
    for view in VIEW_REGIMES:
        for variant in target_variants:
            target = [row for row in rows if row["experiment"] == "finetune" and row["finetune_variant"] == variant and row["view_regime"] == view]
            for baseline_name, experiment, baseline_variant in baselines:
                if baseline_variant == variant:
                    continue  # never compare a variant with itself
                baseline, source = select_baseline_rows(rows, reference, experiment, baseline_variant, view)
                for metric in ("top1", "macro_f1"):
                    comparison = paired_comparison(target, baseline, view, variant, baseline_name, metric)
                    if comparison:
                        comparison["baseline_source"] = source
                        comparisons.append(comparison)
    write_csv(output_dir / "comparison_summary.csv", summary_rows)
    write_json(output_dir / "comparison_summary.json", {
        "runs": len(rows),
        "summary": summary_rows,
        "comparisons": comparisons,
        "reference_results": str(reference_path),
        "primary_endpoint": "all_views/top1",
    })
    return rows, summary_rows


def main() -> int:
    args = parse_args()
    jobs = matrix_jobs(args)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "jobs": len(jobs), "matrix": jobs}, indent=2))
        return 0
    # V2 remains the default.  A selected V3 bundle declares its hand
    # extraction descriptor in feature_config.json; validate that descriptor
    # rather than silently treating the bundle as historical V2.
    config_path = args.work_dir / "feature_config.json"
    hand_extraction = None
    if config_path.exists():
        hand_extraction = json.loads(config_path.read_text(encoding="utf-8")).get("hand_extraction")
    validate_feature_cache(
        args.work_dir,
        864,
        1,
        "full",
        verify_source_hashes=not args.feature_only,
        expected_hand_extraction=hand_extraction,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for job in jobs:
        print(f"running {job}", flush=True)
        results.append(run_one(args, job))
    validate_full_matrix(results, args.output_dir, args.epochs, args.patience, jobs)
    _, summary = aggregate(results, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
