#!/usr/bin/env python3
"""Ensemble and error analysis for finished runs.

Read-only: it never trains and never writes into run folders. It reloads each
saved model (best.pt), re-scores that run's held-out test signer to get all
35 class probabilities, and checks the result matches the saved predictions.

What it reports:
  1. Single models vs ensembles, signer by signer:
     * seed ensemble   - average the 3 seeds of one method (needs >1 seed)
     * method ensemble - average two methods, e.g. scratch + ft2_hand_dropout
  2. Error analysis for one method: worst signs and most confused sign pairs.

Example (CPU, so it can run while the GPU trains):

  python scripts/experiments/analyze_runs.py ^
    --run-dirs outputs/team_experiments/rotation_quick outputs/team_experiments/hand_dropout_quick ^
    --methods scratch ft2_immediate ft2_hand_dropout ^
    --ensembles scratch+ft2_hand_dropout --confusion-method ft2_hand_dropout ^
    --output-dir outputs/analysis/hand_dropout
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_sgsl_adaptation as training  # noqa: E402
from compare_runs import check_same_protocol, load_runs, method_name  # noqa: E402
from run_sgsl_experiments import paired_comparison  # noqa: E402
from sgsl_adaptation_common import classification_metrics, label_vocabulary, load_rows_for_fold, read_csv  # noqa: E402


# --------------------------------------------------------------------------
# Small pure helpers (unit-tested)
# --------------------------------------------------------------------------

def average_probabilities(probability_sets: list[np.ndarray]) -> np.ndarray:
    """Average several (clips, classes) probability arrays of the same shape."""
    if not probability_sets:
        raise ValueError("Nothing to average")
    shapes = {values.shape for values in probability_sets}
    if len(shapes) != 1:
        raise ValueError(f"Cannot average arrays of different shapes: {shapes}")
    return np.mean(np.stack(probability_sets), axis=0)


def top1_accuracy(probabilities: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(probabilities.argmax(axis=1) == labels))


def confused_pairs(labels: np.ndarray, predictions: np.ndarray, names: list[str], limit: int = 15) -> list[dict]:
    """Most frequent (true sign -> wrongly predicted sign) pairs."""
    totals = Counter(int(label) for label in labels)
    mistakes = Counter((int(t), int(p)) for t, p in zip(labels, predictions) if t != p)
    return [{"true": names[t], "predicted": names[p], "count": count, "share_of_true_sign": count / totals[t]}
            for (t, p), count in mistakes.most_common(limit)]


# --------------------------------------------------------------------------
# Re-scoring saved models
# --------------------------------------------------------------------------

class TestSplits:
    """Builds (and caches) the un-augmented test dataset of each fold."""

    def __init__(self, work_dir: Path):
        self.work_dir = work_dir
        self.split_rows = read_csv(work_dir / "loso_splits.csv")
        self.cache: dict[tuple[int, str], tuple[list[dict], object]] = {}

    def get(self, fold: int, view_regime: str):
        key = (fold, view_regime)
        if key not in self.cache:
            _, _, test_rows = load_rows_for_fold(self.split_rows, fold, view_regime)
            test_rows = training.active_cache_rows(test_rows, self.work_dir)
            dataset = training.BASELINE.LandmarkDataset(test_rows, training.CONFIG, frames=training.FRAMES, augment=False)
            self.cache[key] = (test_rows, dataset)
        return self.cache[key]


def rescore(result: dict, splits: TestSplits, names: list[str], device) -> dict:
    """Reload one run's best.pt and return full test probabilities + checks."""
    import torch
    run_dir = Path(result["_path"]).parent
    archive = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    if archive.get("run_fingerprint") != result["run_fingerprint"]:
        raise ValueError(f"best.pt does not belong to this run: {run_dir}")
    if archive.get("class_names") != names:
        raise ValueError(f"Class order differs from the label vocabulary: {run_dir}")

    rows, dataset = splits.get(int(result["fold"]), result["view_regime"])
    model = training.BASELINE.PoseGRU(int(archive["input_size"]), len(names))
    model.load_state_dict(archive["state"])
    model.to(device)
    probabilities = training.predict(model, dataset, device)
    labels = np.asarray(dataset.labels)

    # Safety checks: same clips in the same order, and the same answers as
    # the saved predictions (tiny CPU/GPU rounding may flip a near-tie).
    saved = read_csv(run_dir / "test_predictions.csv")
    if [row["sample_id"] for row in saved] != [row["sample_id"] for row in rows]:
        raise ValueError(f"Test clips differ from the saved predictions: {run_dir}")
    if {row["signer"] for row in rows} != {result["test_signer"]}:
        raise ValueError(f"Test split contains other signers than {result['test_signer']}: {run_dir}")
    predicted = [names[index] for index in probabilities.argmax(axis=1)]
    disagreements = sum(p != row["predicted_class"] for p, row in zip(predicted, saved))
    if disagreements > 1:
        raise ValueError(f"Re-scored predictions differ from saved ones in {disagreements} clips: {run_dir}")

    return {"method": method_name(result), "fold": int(result["fold"]), "seed": int(result["seed"]),
            "test_signer": result["test_signer"], "views": np.asarray([row["view"] for row in rows]),
            "probabilities": probabilities, "labels": labels, "disagreements": disagreements}


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

def score_row(label: str, fold: int, signer: str, probabilities: np.ndarray, labels: np.ndarray, views: np.ndarray, classes: int) -> dict:
    metrics = classification_metrics(probabilities, labels, classes)
    by_view = {view: top1_accuracy(probabilities[views == view], labels[views == view]) for view in sorted(set(views))}
    return {"label": label, "fold": fold, "test_signer": signer, "top1": metrics["top1"], "top3": metrics["top3"],
            "macro_f1": metrics["macro_f1"], "by_view": by_view}


def build_scores(scored: list[dict], methods: list[str], ensembles: list[list[str]], classes: int) -> dict[str, list[dict]]:
    """One score row per fold for every single model and ensemble."""
    by_key = defaultdict(dict)  # (method, fold) -> {seed: scored}
    for item in scored:
        by_key[(item["method"], item["fold"])][item["seed"]] = item
    folds = sorted({item["fold"] for item in scored})
    scores = defaultdict(list)

    for fold in folds:
        for method in methods:
            runs = by_key.get((method, fold), {})
            if not runs:
                raise ValueError(f"No runs for {method} fold {fold}")
            first = next(iter(runs.values()))
            # Single model: average of each seed's own score (not an ensemble).
            singles = [score_row(method, fold, first["test_signer"], r["probabilities"], r["labels"], r["views"], classes) for r in runs.values()]
            scores[method].append({key: (np.mean([s[key] for s in singles]) if key in {"top1", "top3", "macro_f1"} else singles[0][key]) for key in singles[0]}
                                  | {"by_view": {v: float(np.mean([s["by_view"][v] for s in singles])) for v in singles[0]["by_view"]}})
            if len(runs) > 1:
                averaged = average_probabilities([r["probabilities"] for r in runs.values()])
                scores[f"{method} (seed ensemble)"].append(score_row(method, fold, first["test_signer"], averaged, first["labels"], first["views"], classes))

        for members in ensembles:
            name = "+".join(members)
            member_runs = [by_key.get((method, fold), {}) for method in members]
            if any(not runs for runs in member_runs):
                raise ValueError(f"Missing runs for ensemble {name} fold {fold}")
            seeds = sorted(set.intersection(*(set(runs) for runs in member_runs)))
            if not seeds:
                raise ValueError(f"Ensemble {name} fold {fold}: members share no seed")
            first = member_runs[0][seeds[0]]
            for runs in member_runs:
                if not np.array_equal(runs[seeds[0]]["labels"], first["labels"]):
                    raise ValueError(f"Ensemble {name} fold {fold}: members were tested on different clips")
            # Same seeds for every member, all averaged together.
            averaged = average_probabilities([runs[seed]["probabilities"] for runs in member_runs for seed in seeds])
            scores[f"{name} ({len(seeds)} seed{'s' if len(seeds) > 1 else ''})"].append(
                score_row(name, fold, first["test_signer"], averaged, first["labels"], first["views"], classes))
    return dict(scores)


def error_analysis(scored: list[dict], method: str, names: list[str]) -> dict:
    """Pool every run of one method: per-sign accuracy and confused pairs."""
    runs = [item for item in scored if item["method"] == method]
    if not runs:
        raise ValueError(f"No runs for confusion method {method}")
    labels = np.concatenate([r["labels"] for r in runs])
    predictions = np.concatenate([r["probabilities"].argmax(axis=1) for r in runs])
    views = np.concatenate([r["views"] for r in runs])
    per_sign = []
    for index, name in enumerate(names):
        mask = labels == index
        row = {"sign": name, "clips": int(mask.sum()), "top1": float(np.mean(predictions[mask] == index))}
        for view in sorted(set(views)):
            view_mask = mask & (views == view)
            row[f"top1_{view}"] = float(np.mean(predictions[view_mask] == index)) if view_mask.any() else None
        per_sign.append(row)
    per_sign.sort(key=lambda row: row["top1"])
    mistakes = int(np.sum(labels != predictions))
    pairs = confused_pairs(labels, predictions, names, limit=15)
    return {"method": method, "runs": len(runs), "clips": int(len(labels)), "mistakes": mistakes,
            "share_of_mistakes_in_top15_pairs": sum(p["count"] for p in pairs) / mistakes if mistakes else 0.0,
            "per_sign": per_sign, "confused_pairs": pairs}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_report(scores: dict[str, list[dict]], comparisons: list[dict], errors: dict | None) -> None:
    print("\nAccuracy per method (mean over held-out signers)")
    print(f"  {'method':44s} {'top1':>6s} {'top3':>6s} {'F1':>6s}   by camera view")
    for name, rows in scores.items():
        views = rows[0]["by_view"]
        by_view = "  ".join(f"{v} {100 * np.mean([r['by_view'][v] for r in rows]):.1f}%" for v in views)
        print(f"  {name:44s} {100 * np.mean([r['top1'] for r in rows]):5.1f}% {100 * np.mean([r['top3'] for r in rows]):5.1f}% "
              f"{100 * np.mean([r['macro_f1'] for r in rows]):5.1f}%   {by_view}")
    if comparisons:
        print("\nEnsembles vs single models (paired by signer, CI95 from bootstrap)")
        for item in comparisons:
            low, high = item["bootstrap_ci95"]
            verdict = "better" if low > 0 else "worse" if high < 0 else "no clear difference"
            better = sum(delta > 0 for delta in item["signer_deltas"].values())
            print(f"  {item['target']} vs {item['baseline']}: {100 * item['mean_delta']:+.1f} pts [{100 * low:+.1f}, {100 * high:+.1f}] "
                  f"better for {better}/{item['pairs']} signers -> {verdict}")
    if errors:
        print(f"\nError analysis: {errors['method']} ({errors['runs']} runs, {errors['clips']} test clips, {errors['mistakes']} mistakes)")
        print("  Hardest signs:")
        for row in errors["per_sign"][:10]:
            views = "  ".join(f"{k[5:]} {100 * v:.0f}%" for k, v in row.items() if k.startswith("top1_") and v is not None)
            print(f"    {row['sign']:12s} {100 * row['top1']:5.1f}%   ({views})")
        print(f"  Most confused pairs (cover {100 * errors['share_of_mistakes_in_top15_pairs']:.0f}% of all mistakes):")
        for pair in errors["confused_pairs"][:10]:
            print(f"    {pair['true']:12s} -> {pair['predicted']:12s} {pair['count']:3d}x  ({100 * pair['share_of_true_sign']:.0f}% of '{pair['true']}' clips)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True, help="Single methods to score, e.g. scratch ft2_immediate")
    parser.add_argument("--ensembles", nargs="*", default=[], help="Method ensembles, e.g. scratch+ft2_hand_dropout")
    parser.add_argument("--confusion-method", help="Method for the error analysis")
    parser.add_argument("--view-regime", default="all_views", choices=("front", "all_views"))
    parser.add_argument("--work-dir", type=Path, default=training.DEFAULT_WORK)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"), help="cpu is safe while the GPU trains")
    parser.add_argument("--output-dir", type=Path, help="Optional folder for the CSV/JSON results (not a run folder)")
    args = parser.parse_args()

    import torch
    ensembles = [item.split("+") for item in args.ensembles]
    needed = set(args.methods) | {m for members in ensembles for m in members} | ({args.confusion_method} if args.confusion_method else set())
    runs = [r for r in load_runs(args.run_dirs) if method_name(r) in needed and r["view_regime"] == args.view_regime]
    check_same_protocol(runs)
    missing = needed - {method_name(r) for r in runs}
    if missing:
        raise ValueError(f"No runs found for: {sorted(missing)}")

    names = label_vocabulary()
    splits = TestSplits(args.work_dir)
    device = torch.device(args.device)
    scored = []
    for number, result in enumerate(sorted(runs, key=lambda r: (method_name(r), r["fold"], r["seed"])), start=1):
        print(f"\rre-scoring {number}/{len(runs)}", end="", flush=True)
        scored.append(rescore(result, splits, names, device))
    flips = sum(item["disagreements"] for item in scored)
    print(f"\rre-scored {len(scored)} runs; predictions match the saved ones ({flips} near-tie flips)")

    scores = build_scores(scored, args.methods, ensembles, len(names))
    single = {m: scores[m] for m in args.methods}
    comparisons = []
    for name, rows in scores.items():
        if name in single:
            continue
        base_methods = [name.split(" (")[0]] if "(seed ensemble)" in name else name.split(" (")[0].split("+")
        for base in base_methods:
            if base in single:
                result = paired_comparison(rows, single[base], args.view_regime, name, base, "top1")
                if result:
                    comparisons.append(result)
    errors = error_analysis(scored, args.confusion_method, names) if args.confusion_method else None
    print_report(scores, comparisons, errors)

    if args.output_dir:
        summary = [{"method": name, "folds": len(rows), "top1": float(np.mean([r["top1"] for r in rows])),
                    "top3": float(np.mean([r["top3"] for r in rows])), "macro_f1": float(np.mean([r["macro_f1"] for r in rows])),
                    **{f"top1_{v}": float(np.mean([r["by_view"][v] for r in rows])) for v in rows[0]["by_view"]}}
                   for name, rows in scores.items()]
        write_csv(args.output_dir / "ensemble_summary.csv", summary)
        if errors:
            write_csv(args.output_dir / "per_sign_accuracy.csv", errors["per_sign"])
            write_csv(args.output_dir / "confused_pairs.csv", errors["confused_pairs"])
        (args.output_dir / "analysis.json").write_text(json.dumps(
            {"summary": summary, "comparisons": comparisons, "errors": errors}, indent=2, default=float) + "\n", encoding="utf-8")
        print(f"\nSaved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
