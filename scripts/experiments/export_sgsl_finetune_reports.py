#!/usr/bin/env python3
"""Export compact, tracked FT0-FT3 reports from completed V2 artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sgsl_experiments import paired_comparison, load_reference_results  # noqa: E402

VARIANTS = ("ft1_head_reset", "ft2_immediate", "ft3_discriminative")
EXPECTED = {
    "ft0_current": {"reset_classifier": False, "freeze_epochs": 5, "backbone_learning_rate": 7e-5, "classifier_learning_rate": 7e-5},
    "ft1_head_reset": {"reset_classifier": True, "freeze_epochs": 5, "backbone_learning_rate": 7e-5, "classifier_learning_rate": 7e-5},
    "ft2_immediate": {"reset_classifier": False, "freeze_epochs": 0, "backbone_learning_rate": 2e-4, "classifier_learning_rate": 2e-4},
    "ft3_discriminative": {"reset_classifier": True, "freeze_epochs": 0, "backbone_learning_rate": 1e-4, "classifier_learning_rate": 7e-4},
}


def mean(values):
    return sum(values) / len(values)


def population_std(values):
    average = mean(values)
    return math.sqrt(sum((value - average) ** 2 for value in values) / len(values))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect_variant(output_root: Path, variant: str):
    rows = []
    for complete in sorted((output_root / variant).glob("*/fold_*/seed_*/complete.json")):
        result = read_json(complete)
        if not result.get("complete") or result.get("experiment") != "finetune" or result.get("finetune_variant") != variant:
            raise ValueError(f"Unexpected completion record: {complete}")
        config = result.get("run_configuration", {})
        expected = EXPECTED[variant]
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(f"{complete}: {key}={config.get(key)!r}, expected {value!r}")
        if result.get("device") != "cuda" or config.get("device") != "cuda":
            raise ValueError(f"{complete}: expected CUDA execution")
        metrics = result["metrics"]
        rows.append({
            "experiment": "finetune",
            "finetune_variant": variant,
            "view_regime": result["view_regime"],
            "fold": int(result["fold"]),
            "seed": int(result["seed"]),
            "test_signer": result["test_signer"],
            "top1": float(metrics["top1"]),
            "top3": float(metrics["top3"]),
            "macro_f1": float(metrics["macro_f1"]),
            "dataset_fingerprint": result.get("dataset_fingerprint"),
            "run_fingerprint": result.get("run_fingerprint"),
        })
    keys = {(r["view_regime"], r["fold"], r["seed"]) for r in rows}
    if len(rows) != 48 or len(keys) != 48 or {r["view_regime"] for r in rows} != {"front", "all_views"}:
        raise ValueError(f"{variant}: expected 48 unique jobs, found {len(rows)}")
    if any(sum(r["view_regime"] == view for r in rows) != 24 for view in ("front", "all_views")):
        raise ValueError(f"{variant}: expected 24 jobs per view")
    if len({r["dataset_fingerprint"] for r in rows}) != 1:
        raise ValueError(f"{variant}: dataset fingerprints differ")
    if len({r["run_fingerprint"] for r in rows}) != 48:
        raise ValueError(f"{variant}: run fingerprints are not unique")
    return rows


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(rows):
    output = []
    groups = sorted({(r["experiment"], r.get("finetune_variant"), r["view_regime"]) for r in rows})
    for experiment, variant, view in groups:
        selected = [r for r in rows if (r["experiment"], r.get("finetune_variant"), r["view_regime"]) == (experiment, variant, view)]
        top1 = [r["top1"] for r in selected]
        top3 = [r["top3"] for r in selected]
        macro = [r["macro_f1"] for r in selected]
        output.append({
            "method": "scratch" if experiment == "scratch" else ("ft0" if variant == "ft0_current" else variant.removesuffix("_head_reset").removesuffix("_immediate").removesuffix("_discriminative")),
            "variant": variant or "",
            "view_regime": view,
            "runs": len(selected),
            "top1_mean": mean(top1),
            "top1_std": population_std(top1),
            "top3_mean": mean(top3),
            "top3_std": population_std(top3),
            "macro_f1_mean": mean(macro),
            "macro_f1_std": population_std(macro),
        })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "sgsl_adaptation_v2_finetune_variants")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports" / "sgsl_v2")
    args = parser.parse_args()

    variant_rows = [collect_variant(args.output_dir, variant) for variant in VARIANTS]
    reference = [row for row in load_reference_results(ROOT / "reports" / "sgsl_v2" / "run_results.csv") if row["experiment"] in {"scratch", "finetune"}]
    for row in reference:
        row["dataset_fingerprint"] = None
        row["run_fingerprint"] = None
    all_rows = reference + [row for rows in variant_rows for row in rows]
    public_run_fields = (
        "experiment", "finetune_variant", "view_regime", "fold", "seed",
        "test_signer", "top1", "top3", "macro_f1",
    )
    public_runs = [{field: row.get(field, "") for field in public_run_fields} for row in all_rows]
    write_csv(args.report_dir / "finetune_variant_runs.csv", public_runs)
    (args.report_dir / "finetune_variant_runs.json").write_text(
        json.dumps({"schema_version": 1, "rows": public_runs}, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = summary_rows(all_rows)
    write_csv(args.report_dir / "finetune_variant_summary.csv", summary)
    (args.report_dir / "finetune_variant_summary.json").write_text(json.dumps({"schema_version": 1, "primary_endpoint": "all_views/top1", "rows": summary}, indent=2) + "\n", encoding="utf-8")

    comparisons = []
    for view in ("front", "all_views"):
        for target in ("ft0_current", "ft1_head_reset", "ft2_immediate", "ft3_discriminative"):
            target_rows = [r for r in all_rows if r.get("finetune_variant") == target and r["view_regime"] == view]
            baselines = {"scratch": [r for r in all_rows if r["experiment"] == "scratch" and r["view_regime"] == view], "ft0_current": [r for r in all_rows if r.get("finetune_variant") == "ft0_current" and r["view_regime"] == view], "ft2_immediate": [r for r in all_rows if r.get("finetune_variant") == "ft2_immediate" and r["view_regime"] == view]}
            for baseline_name, baseline_rows in baselines.items():
                if baseline_name == target:
                    continue
                for metric in ("top1", "macro_f1"):
                    comparison = paired_comparison(target_rows, baseline_rows, view, target, baseline_name, metric)
                    if comparison:
                        comparisons.append(comparison)
    write_csv(args.report_dir / "finetune_variant_pairwise.csv", comparisons)
    (args.report_dir / "finetune_variant_pairwise.json").write_text(json.dumps({"schema_version": 1, "unit": "held_out_signer", "comparisons": comparisons}, indent=2) + "\n", encoding="utf-8")

    fingerprint = next(row["dataset_fingerprint"] for rows in variant_rows for row in rows)
    manifest = {
        "schema_version": 1,
        "selected_variant": "ft2_immediate",
        "selection_scope": "fine_tuning_recipe",
        "primary_endpoint": "all_views/top1",
        "recipe": {"classifier_reset": False, "freeze_epochs": 0, "backbone_learning_rate": 2e-4, "classifier_learning_rate": 2e-4, "epochs": 120, "patience": 18, "batch_size": 24},
        "dataset_fingerprint": fingerprint,
        "evaluation_matrix": {"view_regimes": ["front", "all_views"], "folds": 8, "seeds": [7, 42, 1337], "jobs_per_variant": 48},
        "result_files": [
            "finetune_variant_runs.csv",
            "finetune_variant_runs.json",
            "finetune_variant_summary.csv",
            "finetune_variant_summary.json",
            "finetune_variant_pairwise.csv",
            "finetune_variant_pairwise.json",
        ],
        "selection_rationale": "Highest all-view Top-1 among FT0-FT3; scratch remains the comparator.",
        "checkpoint_policy": "The 48 fold/seed checkpoints are evaluation artifacts, not a single deployment checkpoint.",
        "immutability_policy": "Create a new registered variant for future changes; do not alter ft2_immediate.",
    }
    (args.report_dir / "selected_finetune_baseline.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"variants": {variant: len(rows) for variant, rows in zip(VARIANTS, variant_rows)}, "reports": str(args.report_dir)}, indent=2))


if __name__ == "__main__":
    main()

