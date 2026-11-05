#!/usr/bin/env python3
"""Compare finished runs from one or more output folders, signer by signer.

Use this to compare a new variant against baselines you already trained,
without retraining them. Example:

  python scripts/experiments/compare_runs.py ^
    --run-dirs outputs/team_experiments/rotation_quick outputs/team_experiments/hand_dropout_quick ^
    --targets ft2_hand_dropout --baselines scratch ft2_immediate --view-regimes all_views

Fairness checks (the script stops with an error if any fails):
  * every run uses the same dataset fingerprint;
  * every run uses the same training protocol, device and software versions
    (epochs, patience, batch size, learning rate, model, torch/CUDA, ...);
  * a target and its baseline cover exactly the same folds and seeds;
  * the same run is not found twice with different settings.

Runs from different folders may come from different code versions (adding a
variant edits the training script). That is reported, not blocked: adding a
variant does not change how existing variants train, which the tests check.

For the hand-extraction experiment, pass ``--allow-feature-difference`` only
when exactly two run folders are the intended matched V2/V3 comparison. The
first folder is the feature baseline and the second is the feature target;
``--targets`` lists the recipes to pair across those folders. This relaxes
feature identity keys only; model recipes, folds, seeds, labels and runtime
must still match.

When one side's runs are spread over several folders, use
``--feature-baseline-dirs DIR [DIR ...] --feature-target-dirs DIR [DIR ...]``
(optionally ``--feature-labels V2 V3``) instead. A fold/seed found in two
folders of the same side is refused rather than counted twice.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sgsl_experiments import paired_comparison  # noqa: E402

# Settings that must be identical for a fair comparison.
PROTOCOL_KEYS = (
    "dataset_fingerprint", "derived_manifest_sha256", "loso_splits_sha256", "feature_configuration",
    "target_frames", "feature_set", "model_architecture", "epochs", "patience", "batch_size",
    "learning_rate", "label_vocabulary_sha256", "device", "torch", "torch_cuda", "cudnn",
    "cudnn_enabled", "deterministic_algorithms", "cublas_workspace_config",
)
FEATURE_DIFFERENCE_KEYS = {
    "dataset_fingerprint", "derived_manifest_sha256", "loso_splits_sha256", "feature_configuration",
}


def method_name(result: dict) -> str:
    """'scratch' / 'zero_shot', or the fine-tuning variant name."""
    return result["finetune_variant"] if result["experiment"] == "finetune" else result["experiment"]


def load_runs(run_dirs: list[Path], allow_feature_difference: bool = False) -> list[dict]:
    """Read every finished run (complete.json) from the given folders."""
    runs, seen = [], {}
    for run_dir in run_dirs:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run folder not found: {run_dir}")
        for path in sorted(run_dir.glob("*/*/fold_*/seed_*/complete.json")):
            result = json.loads(path.read_text(encoding="utf-8"))
            if not result.get("complete"):
                raise ValueError(f"Unfinished run: {path}")
            job = (method_name(result), result["view_regime"], int(result["fold"]), int(result["seed"]))
            key = (str(run_dir), *job) if allow_feature_difference else job
            if key in seen:
                # The same run in two folders is only fine if it is the identical run.
                if seen[key]["run_fingerprint"] != result["run_fingerprint"]:
                    raise ValueError(f"Run {key} appears twice with different settings: {seen[key]['_path']} and {path}")
                continue
            result["_path"] = str(path)
            result["_folder"] = str(run_dir)
            seen[key] = result
            runs.append(result)
    if not runs:
        raise ValueError("No finished runs found in the given folders")
    return runs


def load_run_model(result: dict, class_names: list[str], device):
    """Load a finished run's best.pt into a PoseGRU, after checking it belongs to that run."""
    import torch
    from sgsl_adaptation_common import import_baseline
    run_dir = Path(result["_path"]).parent
    archive = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    if archive.get("run_fingerprint") != result["run_fingerprint"]:
        raise ValueError(f"best.pt does not belong to this run: {run_dir}")
    if archive.get("class_names") != class_names:
        raise ValueError(f"Class order differs from the label vocabulary: {run_dir}")
    model = import_baseline().PoseGRU(int(archive["input_size"]), len(class_names))
    model.load_state_dict(archive["state"])
    return model.to(device).eval()


def check_same_protocol(runs: list[dict], allow_feature_difference: bool = False) -> None:
    """Stop if runs differ in training/runtime settings.

    V2 versus selected V3 comparisons may explicitly allow the four feature
    identity keys above.  All model, fold, seed, label, and runtime settings
    remain mandatory matches; the caller still gets the exact fold/seed pairing
    check in :func:`compare`.
    """
    reference = runs[0]["run_configuration"]
    for result in runs[1:]:
        config = result["run_configuration"]
        keys = [key for key in PROTOCOL_KEYS if not (allow_feature_difference and key in FEATURE_DIFFERENCE_KEYS)]
        different = [key for key in keys if config.get(key) != reference.get(key)]
        if different:
            raise ValueError(f"Not comparable: {result['_path']} differs in {different} from {runs[0]['_path']}")


def code_versions(runs: list[dict]) -> dict[str, list[str]]:
    """Which code versions (by file hash) produced the runs, per folder."""
    versions = defaultdict(set)
    for result in runs:
        hashes = result["run_configuration"].get("code_sha256", {})
        versions[result["_folder"]].add(json.dumps(hashes, sort_keys=True))
    return {folder: sorted(values) for folder, values in versions.items()}


def folder_set(folders) -> set[str] | None:
    """None, one folder, or several folders -> a set of folder strings (None = any)."""
    if folders is None:
        return None
    if isinstance(folders, (str, Path)):
        folders = [folders]
    return {str(folder) for folder in folders}


def as_rows(runs: list[dict], method: str, view: str, folder=None) -> list[dict]:
    """Rows for one method/view, optionally only from the given folder(s)."""
    rows = []
    expected_folders = folder_set(folder)
    for result in runs:
        if method_name(result) == method and result["view_regime"] == view and (expected_folders is None or result["_folder"] in expected_folders):
            metrics = result["metrics"]
            rows.append({
                "fold": int(result["fold"]), "seed": int(result["seed"]), "test_signer": result["test_signer"],
                "top1": float(metrics["top1"]), "macro_f1": float(metrics["macro_f1"]),
                "by_view": {name: float(value["top1"]) for name, value in metrics.get("by_view", {}).items()},
            })
    return rows


def summarise(rows: list[dict]) -> dict:
    def mean(values):
        return sum(values) / len(values)
    views = sorted({name for row in rows for name in row["by_view"]})
    return {
        "runs": len(rows),
        "top1_mean": mean([row["top1"] for row in rows]),
        "macro_f1_mean": mean([row["macro_f1"] for row in rows]),
        "top1_by_camera_view": {name: mean([row["by_view"][name] for row in rows if name in row["by_view"]]) for name in views},
    }


def compare(runs: list[dict], targets: list[str], baselines: list[str], views: list[str]) -> dict:
    report = {"summary": {}, "comparisons": [], "code_versions": code_versions(runs)}
    for view in views:
        for method in dict.fromkeys(targets + baselines):
            rows = as_rows(runs, method, view)
            if not rows:
                raise ValueError(f"No runs found for {method} / {view}")
            report["summary"][f"{method} / {view}"] = summarise(rows)
        for target in targets:
            target_rows = as_rows(runs, target, view)
            for baseline in baselines:
                if baseline == target:
                    continue
                baseline_rows = as_rows(runs, baseline, view)
                target_jobs = {(row["fold"], row["seed"]) for row in target_rows}
                baseline_jobs = {(row["fold"], row["seed"]) for row in baseline_rows}
                if target_jobs != baseline_jobs:
                    raise ValueError(f"{target} and {baseline} ({view}) cover different folds/seeds: "
                                     f"only {target}: {sorted(target_jobs - baseline_jobs)}, only {baseline}: {sorted(baseline_jobs - target_jobs)}")
                for metric in ("top1", "macro_f1"):
                    result = paired_comparison(target_rows, baseline_rows, view, target, baseline, metric)
                    if result:
                        report["comparisons"].append(result)
    return report


def compare_feature_sets(
    runs: list[dict], methods: list[str], views: list[str], baseline_folder, target_folder,
    labels: tuple[str, str] | None = None,
) -> dict:
    """Pair identical recipes across two intentionally different feature sets.

    Each side may be one folder or several (e.g. baseline runs that were
    trained at different times into different folders).
    """
    baseline_folders, target_folders = folder_set(baseline_folder), folder_set(target_folder)
    if baseline_folders & target_folders:
        raise ValueError(f"A folder cannot be on both sides: {sorted(baseline_folders & target_folders)}")
    if labels is None:
        labels = tuple(Path(next(iter(group))).name if len(group) == 1 else name
                       for group, name in ((baseline_folders, "baseline"), (target_folders, "target")))
    report = {
        "summary": {},
        "comparisons": [],
        "code_versions": code_versions(runs),
        "feature_comparison": {
            "baseline_folders": sorted(baseline_folders),
            "target_folders": sorted(target_folders),
            "labels": list(labels),
        },
    }
    for view in views:
        for method in methods:
            baseline_rows = as_rows(runs, method, view, baseline_folders)
            target_rows = as_rows(runs, method, view, target_folders)
            if not baseline_rows or not target_rows:
                raise ValueError(
                    f"Missing matched feature runs for {method} / {view}: "
                    f"baseline={len(baseline_rows)}, target={len(target_rows)}"
                )
            # With several folders per side, the same job could appear twice
            # and be counted double; refuse that instead of averaging it in.
            for side, rows in (("baseline", baseline_rows), ("target", target_rows)):
                jobs = [(row["fold"], row["seed"]) for row in rows]
                if len(jobs) != len(set(jobs)):
                    duplicates = sorted({job for job in jobs if jobs.count(job) > 1})
                    raise ValueError(f"{side} {method} / {view}: the same fold/seed appears in more than one folder: {duplicates}")
            baseline_name = f"{labels[0]}:{method}"
            target_name = f"{labels[1]}:{method}"
            report["summary"][f"{baseline_name} / {view}"] = summarise(baseline_rows)
            report["summary"][f"{target_name} / {view}"] = summarise(target_rows)
            baseline_jobs = {(row["fold"], row["seed"], row["test_signer"]) for row in baseline_rows}
            target_jobs = {(row["fold"], row["seed"], row["test_signer"]) for row in target_rows}
            if target_jobs != baseline_jobs:
                raise ValueError(
                    f"Feature sets for {method} / {view} cover different fold/seed/signer jobs: "
                    f"only target: {sorted(target_jobs - baseline_jobs)}, "
                    f"only baseline: {sorted(baseline_jobs - target_jobs)}"
                )
            for metric in ("top1", "macro_f1"):
                result = paired_comparison(target_rows, baseline_rows, view, target_name, baseline_name, metric)
                if result:
                    report["comparisons"].append(result)
    return report


def print_report(report: dict) -> None:
    print("\nAccuracy (Top-1)")
    print(f"  {'method / view':34s} {'runs':>4s} {'top1':>7s} {'macro-F1':>9s}   by camera view")
    for name, summary in report["summary"].items():
        by_view = "  ".join(f"{view} {100 * value:.1f}%" for view, value in summary["top1_by_camera_view"].items())
        print(f"  {name:34s} {summary['runs']:4d} {100 * summary['top1_mean']:6.1f}% {100 * summary['macro_f1_mean']:8.1f}%   {by_view}")
    print("\nPaired comparison (held-out signer level; CI95 from bootstrap)")
    for item in report["comparisons"]:
        if item["metric"] != "top1":
            continue
        low, high = item["bootstrap_ci95"]
        better = sum(delta > 0 for delta in item["signer_deltas"].values())
        verdict = "better" if low > 0 else "worse" if high < 0 else "no clear difference"
        print(f"  {item['target']} vs {item['baseline']} ({item['view_regime']}): {100 * item['mean_delta']:+.1f} pts "
              f"[{100 * low:+.1f}, {100 * high:+.1f}]  better for {better}/{item['pairs']} signers -> {verdict}")
    versions = report["code_versions"]
    if len({version for values in versions.values() for version in values}) > 1:
        print("\nNote: runs come from different code versions (expected when a new variant was added).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dirs", nargs="+", type=Path, help="Output folders that contain finished runs")
    parser.add_argument("--targets", nargs="+", required=True, help="Methods to evaluate; in feature-comparison mode, recipes to pair across the two folders")
    parser.add_argument("--baselines", nargs="+", default=["scratch", "ft2_immediate"])
    parser.add_argument("--view-regimes", nargs="+", default=["all_views"], choices=("front", "all_views"))
    parser.add_argument("--save", type=Path, help="Optional JSON file to save the full report")
    parser.add_argument("--allow-feature-difference", action="store_true", help="Compare identical recipes from exactly two ordered V2/V3 folders while retaining all non-feature checks")
    parser.add_argument("--feature-baseline-dirs", nargs="+", type=Path, help="Feature comparison with several folders per side: the baseline feature set (e.g. V2)")
    parser.add_argument("--feature-target-dirs", nargs="+", type=Path, help="Feature comparison with several folders per side: the target feature set (e.g. V3)")
    parser.add_argument("--feature-labels", nargs=2, metavar=("BASELINE", "TARGET"), help="Names shown in the report, e.g. V2 V3")
    args = parser.parse_args()

    multi_folder = bool(args.feature_baseline_dirs or args.feature_target_dirs)
    if multi_folder:
        if not (args.feature_baseline_dirs and args.feature_target_dirs):
            parser.error("--feature-baseline-dirs and --feature-target-dirs must be given together")
        if args.run_dirs or args.allow_feature_difference:
            parser.error("use either --feature-baseline-dirs/--feature-target-dirs or --run-dirs, not both")
        baseline_dirs, target_dirs = args.feature_baseline_dirs, args.feature_target_dirs
        args.run_dirs = baseline_dirs + target_dirs
        args.allow_feature_difference = True
    elif not args.run_dirs:
        parser.error("--run-dirs is required")
    elif args.allow_feature_difference:
        if len(args.run_dirs) != 2:
            parser.error("--allow-feature-difference requires exactly two --run-dirs: baseline first, target second")
        baseline_dirs, target_dirs = [args.run_dirs[0]], [args.run_dirs[1]]
    runs = load_runs(args.run_dirs, allow_feature_difference=args.allow_feature_difference)
    check_same_protocol(runs, allow_feature_difference=args.allow_feature_difference)
    if args.allow_feature_difference:
        labels = tuple(args.feature_labels) if args.feature_labels else None
        report = compare_feature_sets(runs, args.targets, args.view_regimes, baseline_dirs, target_dirs, labels)
    else:
        report = compare(runs, args.targets, args.baselines, args.view_regimes)
    print_report(report)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved: {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
