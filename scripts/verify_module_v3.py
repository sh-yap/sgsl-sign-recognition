#!/usr/bin/env python3
"""Acceptance checks for the corrected module-scale baseline."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import nbformat

from train_module_v3_gru import preprocess


ROOT = Path("baseline/asl_to_signbank_module_v3")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""): value.update(block)
    return value.hexdigest()


def main() -> int:
    source = read_csv(ROOT / "metadata/source_manifest.csv")
    target = read_csv(ROOT / "metadata/target_manifest.csv")
    quality = read_csv(ROOT / "metadata/media_quality_audit.csv")
    summary = json.loads((ROOT / "metadata/selection_summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    classes = sorted({row["normalized_gloss"] for row in source})
    checks: dict[str, bool] = {}
    checks["adaptive_class_count_20_to_45"] = 20 <= len(classes) <= 45
    checks["one_target_per_class"] = len(target) == len(classes) and Counter(row["normalized_gloss"] for row in target) == Counter({name: 1 for name in classes})
    for split in ("train", "val", "test"):
        counts = Counter(row["normalized_gloss"] for row in source if row["split"] == split)
        checks[f"all_classes_in_{split}"] = set(counts) == set(classes)
    train_by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in source:
        if row["split"] == "train": train_by_class[row["normalized_gloss"]].append(row)
    checks["minimum_8_train_clips"] = all(len(train_by_class[name]) >= 8 for name in classes)
    checks["minimum_6_train_signers"] = all(len({row["signer_id"] for row in train_by_class[name]}) >= 6 for name in classes)
    checks["exactly_1_val_and_test_per_class"] = all(
        sum(row["split"] == "val" and row["normalized_gloss"] == name for row in source) == 1
        and sum(row["split"] == "test" and row["normalized_gloss"] == name for row in source) == 1
        for name in classes
    )
    signer_sets = {split: {row["signer_id"] for row in source if row["split"] == split} for split in ("train", "val", "test")}
    checks["global_signer_disjoint"] = not ((signer_sets["train"] & signer_sets["val"]) | (signer_sets["train"] & signer_sets["test"]) | (signer_sets["val"] & signer_sets["test"]))
    train_sources = {row["source"] for row in source if row["split"] == "train"}
    for split in ("val", "test"):
        counts = Counter(row["source"] for row in source if row["split"] == split)
        checks[f"{split}_at_least_3_sources"] = len(counts) >= 3
        checks[f"{split}_no_source_over_half"] = max(counts.values()) * 2 <= sum(counts.values())
        checks[f"{split}_sources_seen_in_train"] = set(counts) <= train_sources
    selected_hashes = [row["sha256"] for row in source]
    checks["no_exact_duplicate_selected"] = len(selected_hashes) == len(set(selected_hashes))
    checks["quality_exclusions_not_selected"] = all(row["quality_status"] == "usable" for row in source)
    checks["no_sgsl_training"] = all(row["split"] == "zero_shot_test" for row in target)
    missing_violation = 0; shapes_valid = True
    for row in source + target:
        columns = ["landmark_file_full"]
        if row["language"] == "ase": columns.append("landmark_file_bbox20")
        for column in columns:
            path = Path(row[column]); shapes_valid &= path.exists()
            if not path.exists(): continue
            with np.load(path) as archive: raw = archive["landmarks"]
            shapes_valid &= raw.ndim == 3 and raw.shape[1:] == (75, 4)
            base, _ = preprocess(raw, 64)
            missing_violation += int(np.count_nonzero(base[:, :, :3][base[:, :, 3] <= 0]))
    checks["all_landmarks_present_and_shaped"] = bool(shapes_valid)
    checks["missing_coordinates_remain_zero"] = missing_violation == 0
    checks["four_validation_ablations"] = len(metrics["development_runs"]) == 4
    checks["three_final_seeds"] = sorted(metrics["final_seeds"]) == [7, 42, 1337]
    checks["metrics_match_manifests"] = metrics["samples"] == {
        "train": sum(row["split"] == "train" for row in source),
        "validation": sum(row["split"] == "val" for row in source),
        "test": sum(row["split"] == "test" for row in source), "sgsl": len(target)}
    video_assets = read_csv(ROOT / "metadata/notebook_video_assets.csv")
    checks["six_browser_compatible_video_assets"] = len(video_assets) == 6 and all(
        row["codec"] == "h264" and row["pixel_format"] == "yuv420p" for row in video_assets
    )
    checks["video_asset_hashes_valid"] = all(
        Path(row["notebook_video"]).exists() and sha256(Path(row["notebook_video"])) == row["sha256"]
        for row in video_assets
    )
    notebook_path = ROOT / "SgSL_Module_Feasibility_Baseline.ipynb"
    if notebook_path.exists():
        notebook = nbformat.read(notebook_path, as_version=4)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        checks["notebook_executed_without_errors"] = bool(code_cells) and all(
            cell.execution_count is not None and not any(output.output_type == "error" for output in cell.outputs)
            for cell in code_cells
        )
        embedded_html = "".join(
            str(output.get("data", {}).get("text/html", ""))
            for cell in code_cells for output in cell.outputs
        )
        checks["notebook_contains_embedded_video_players"] = embedded_html.count("data:video/mp4;base64") >= 8
    else:
        checks["notebook_executed_without_errors"] = False
        checks["notebook_contains_embedded_video_players"] = False
    report = {"passed": all(checks.values()), "checks": checks, "class_count": len(classes),
              "source_samples": len(source), "target_samples": len(target),
              "quality_status_counts": dict(Counter(row["quality_status"] for row in quality)),
              "selection_summary_consistent": summary["selected_classes"] == len(classes)}
    (ROOT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2)); return 0 if report["passed"] and report["selection_summary_consistent"] else 1


if __name__ == "__main__": raise SystemExit(main())
