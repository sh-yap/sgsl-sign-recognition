#!/usr/bin/env python3
"""Build and optionally execute the documentation-only SgSL V2 report notebook."""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "notebooks" / "SgSL_Adaptation_Experiment_Report_V2.ipynb"


def md(source: str):
    return nbformat.v4.new_markdown_cell(textwrap.dedent(source).strip() + "\n")


def code(source: str):
    return nbformat.v4.new_code_cell(textwrap.dedent(source).strip() + "\n")


def build_notebook():
    notebook = nbformat.v4.new_notebook()
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    }
    notebook.cells = [
        md("""
        # SgSL Adaptation Experiment Report — Version 2

        This notebook documents the corrected Version 2 SgSL adaptation study using the already-completed artifacts. It **does not extract features, evaluate models, or run training**.

        **Scope note:** "fine-tuning" in this notebook means the original FT0
        recipe only. The later FT1-FT3 extension is documented in
        `notebooks/SgSL_Fine_Tuning_FT0_FT3_Report.ipynb`, where FT2 is
        selected as the fine-tuning baseline for future research.

        The study asks:

        1. How well does an ASL/WLASL-trained model transfer directly to SgSL?
        2. How much does supervised SgSL training improve held-out-signer recognition?
        3. Does ASL pretraining improve upon training the same model from scratch on SgSL?
        4. How did correcting Version 1 preprocessing change the measured results?

        The saved matrix contains **144 runs**: three experiments, two view regimes, eight leave-one-signer-out folds, and three seeds.
        """),
        code("""
        from pathlib import Path
        import json

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from IPython.display import Markdown, display

        current = Path.cwd().resolve()
        if (current / "scripts").exists():
            ROOT = current
        elif (current.parent / "scripts").exists():
            ROOT = current.parent
        else:
            raise FileNotFoundError("Open this notebook from the project or notebooks directory.")

        V1_FEATURE_DIR = ROOT / "dataset" / "features" / "sgsl_adaptation_v1"
        V2_FEATURE_DIR = ROOT / "dataset" / "features" / "sgsl_adaptation_v2_stride1_posefull"
        V1_OUTPUT_DIR = ROOT / "outputs" / "sgsl_adaptation_v1"
        V2_OUTPUT_DIR = ROOT / "outputs" / "sgsl_adaptation_v2_stride1_posefull"

        required = [
            V2_FEATURE_DIR / "derived_manifest.csv",
            V2_FEATURE_DIR / "loso_splits.csv",
            V2_FEATURE_DIR / "readiness_report.json",
            V2_OUTPUT_DIR / "run_results.csv",
            V2_OUTPUT_DIR / "comparison_summary.csv",
            V2_OUTPUT_DIR / "comparison_summary.json",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing completed V2 artifacts: {missing}")

        print("Project root: repository root")
        print(f"V2 features: {V2_FEATURE_DIR.relative_to(ROOT).as_posix()}")
        print(f"Saved V2 results: {V2_OUTPUT_DIR.relative_to(ROOT).as_posix()}")
        print("Documentation-only mode: no extraction, evaluation, or training calls are present.")
        """),
        md("""
        ## 1. Why Version 2 was necessary

        Version 1 contained a mixed landmark cache:

        - 834 clips had only 18–35 sampled frames, corresponding to approximately 7.5 fps.
        - 30 clips had more than 80 sampled frames, corresponding to approximately 30 fps.
        - All 30 high-rate clips belonged to signer 1 and the first ten classes.
        - The first 30 caches were associated with the full pose model; the remaining 834 were associated with the lite pose model.
        - Every sequence was eventually resampled to 64 model-input frames, but interpolation could not restore motion that was never observed.
        - Two one-epoch Version 1 histories were accidentally accepted into the aggregate results.

        This made sampling density and pose-extractor choice correlate with signer and class identity. That is particularly problematic in leave-one-signer-out evaluation because preprocessing differences can become an unintended domain shift.
        """),
        code("""
        v1_derived = pd.read_csv(V1_FEATURE_DIR / "derived_manifest.csv")
        v2_derived = pd.read_csv(V2_FEATURE_DIR / "derived_manifest.csv")

        v1_frames = pd.to_numeric(v1_derived["decoded_frames"], errors="coerce")
        v2_frames = pd.to_numeric(v2_derived["sampled_frame_count"], errors="raise")

        sampling_table = pd.DataFrame([
            {
                "Version": "V1 provisional",
                "Caches": len(v1_derived),
                "Minimum sampled frames": int(v1_frames.min()),
                "Median sampled frames": float(v1_frames.median()),
                "Maximum sampled frames": int(v1_frames.max()),
                "Caches above 80 frames": int((v1_frames > 80).sum()),
                "Declared stride": "Not encoded",
                "Pose policy": "Mixed full/lite evidence",
            },
            {
                "Version": "V2 corrected",
                "Caches": len(v2_derived),
                "Minimum sampled frames": int(v2_frames.min()),
                "Median sampled frames": float(v2_frames.median()),
                "Maximum sampled frames": int(v2_frames.max()),
                "Caches above 80 frames": int((v2_frames > 80).sum()),
                "Declared stride": str(sorted(v2_derived["frame_stride"].unique().tolist())),
                "Pose policy": ", ".join(sorted(v2_derived["pose_model"].unique())),
            },
        ])
        display(sampling_table)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        axes[0].hist(v1_frames.dropna(), bins=24, color="#9aa0a6", edgecolor="white")
        axes[0].set_title("Version 1 sampled-frame counts")
        axes[1].hist(v2_frames, bins=24, color="#4c78a8", edgecolor="white")
        axes[1].set_title("Version 2 sampled-frame counts")
        for axis in axes:
            axis.set_xlabel("Sampled landmark frames per clip")
            axis.set_ylabel("Clips")
            axis.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        plt.show()
        """),
        md("""
        ## 2. What Version 2 changed

        | Component | Version 1 | Version 2 |
        |---|---|---|
        | Frame sampling | Mixed full-rate and approximately quarter-rate caches | Explicit stride 1 for all 864 clips |
        | Pose model | Evidence of mixed full and lite assets | One pinned full pose model |
        | Hand model | Not fully provenance-checked | SHA-256-pinned hand model |
        | Cache reuse | Could reuse incompatible stale files | Source/configuration hashes must match |
        | Duration | Could be inferred from sampled frames | Taken from source timestamps |
        | Active caches | Weak provenance | Versioned by raw-cache hash, interval, and crop policy |
        | Dataset identity | No canonical fingerprint | Dataset, manifest, and LOSO split fingerprints |
        | Completed-run reuse | `complete.json` could be accepted too broadly | Full data/code/model/run fingerprint required |
        | Training histories | Two one-epoch runs entered V1 aggregation | Final configuration rejects short histories |
        | Runtime | Mixed/default device behavior | Deterministic CUDA required; CPU fallback rejected |

        Version 1 remains preserved as provisional evidence. Version 2 uses a separate feature and output directory.
        """),
        code("""
        readiness = json.loads((V2_FEATURE_DIR / "readiness_report.json").read_text(encoding="utf-8"))
        validation = readiness["dataset_validation"]
        configuration = validation["feature_configuration"]
        active = validation["active_landmark_validation"]

        validation_table = pd.DataFrame({
            "Check": [
                "Raw landmark caches", "Active landmark caches", "Source/sample frame matches",
                "Finite landmark tensors", "Recordings", "Signers", "Views", "Classes",
                "LOSO rows", "LOSO signer-disjoint", "Frame stride", "Pose model",
                "Raw-cache orphans", "Dataset fingerprint",
            ],
            "Value": [
                validation["raw_landmark_files"], active["samples"], validation["source_sample_frame_matches"],
                validation["finite_landmark_tensors"], validation["recordings"], len(validation["signer_counts"]),
                len(validation["view_counts"]), len(validation["class_counts"]), validation["split_rows"],
                validation["loso_signer_disjoint"], validation["frame_stride"], validation["pose_model"],
                validation["orphan_raw_landmark_files"], validation["dataset_fingerprint"],
            ],
        })
        display(validation_table)

        hash_table = pd.DataFrame([
            {"Asset": configuration["pose_model_filename"], "SHA-256": configuration["pose_model_sha256"]},
            {"Asset": configuration["hand_model_filename"], "SHA-256": configuration["hand_model_sha256"]},
            {"Asset": "Derived manifest", "SHA-256": readiness["dataset_identity"]["derived_manifest_sha256"]},
            {"Asset": "LOSO splits", "SHA-256": readiness["dataset_identity"]["loso_splits_sha256"]},
        ])
        display(hash_table)
        """),
        md("""
        ## 3. Dataset and landmark representation

        The dataset contains eight signers and 36 source recordings per signer. Each recording has front, left, and right clips. `Full V1` and `Full V2` remain distinct recordings but map to the same semantic class, producing 35 classification classes.

        MediaPipe produces 75 landmarks per sampled frame:

        - 33 pose landmarks
        - 21 left-hand landmarks
        - 21 right-hand landmarks
        - Four values per landmark: `(x, y, z, visibility)`

        Version 2 retains every decoded source frame before detecting and validating the active signing interval. The interval-cropped sequence is then resampled to 64 frames for the GRU.
        """),
        code("""
        manifest = pd.read_csv(ROOT / "dataset" / "processed" / "manifest.csv")
        dataset_summary = pd.DataFrame({
            "Item": ["Processed clips", "Source recordings", "Signers", "Semantic classes", "Views"],
            "Value": [
                len(manifest), manifest[["signer", "recording"]].drop_duplicates().shape[0], manifest["signer"].nunique(),
                manifest["label"].nunique(), ", ".join(sorted(manifest["view"].unique())),
            ],
        })
        display(dataset_summary)
        display(manifest.groupby("view").size().rename("clips").to_frame())

        row = v2_derived.iloc[0]
        variant = row["variant"] if pd.notna(row.get("variant")) and str(row.get("variant")).strip() else "default"
        raw_path = Path(row["landmark_file_full"])
        active_path = V2_FEATURE_DIR / "active_landmarks" / row["signer"] / row["label"] / variant / f"{row['view']}.npz"
        with np.load(raw_path) as archive:
            raw_shape = archive["landmarks"].shape
        with np.load(active_path) as archive:
            active_shape = archive["landmarks"].shape
        display(pd.DataFrame({
            "Field": ["Example sample", "Raw shape", "Active interval", "Cropped shape", "Model-input frames"],
            "Value": [row["sample_id"], str(raw_shape), f"{int(row['active_start_frame'])} to {int(row['active_end_frame'])}", str(active_shape), 64],
        }))
        """),
        md("""
        ## 4. Signer-independent evaluation

        Eight leave-one-signer-out folds are used. In each fold:

        - one signer is held out for testing;
        - the next signer is used for validation;
        - the remaining six signers are used for training;
        - no signer appears in more than one partition within that fold.

        The held-out test signer is never used for model selection.
        """),
        code("""
        splits = pd.read_csv(V2_FEATURE_DIR / "loso_splits.csv")
        fold_rows = []
        for fold in sorted(splits["fold"].unique()):
            part = splits[splits["fold"] == fold]
            fold_rows.append({
                "Fold": int(fold),
                "Training signers": part.loc[part["partition"] == "train", "signer"].nunique(),
                "Validation signer": ", ".join(sorted(part.loc[part["partition"] == "validation", "signer"].unique())),
                "Test signer": ", ".join(sorted(part.loc[part["partition"] == "test", "signer"].unique())),
            })
        display(pd.DataFrame(fold_rows))
        """),
        md("""
        ## 5. Three experiments

        | Experiment | Initialization | Data used for weight updates | Purpose |
        |---|---|---|---|
        | Zero-shot | Seed-specific ASL/WLASL checkpoint | None | Measure direct ASL-to-SgSL transfer |
        | SgSL scratch | Random weights | SgSL training signers only | Measure what SgSL learns without ASL initialization |
        | ASL → SgSL fine-tuning | Seed-specific ASL/WLASL checkpoint | SgSL training signers only | Test whether ASL initialization helps SgSL learning |

        Fine-tuning does **not** mix ASL and SgSL examples. ASL contributes through the pretrained checkpoint; the fine-tuning batches contain SgSL only.

        Each condition uses two view regimes, eight folds, and seeds `7`, `42`, and `1337`, giving `3 × 2 × 8 × 3 = 144` completed runs.
        """),
        code("""
        scratch_complete = json.loads((V2_OUTPUT_DIR / "scratch" / "front" / "fold_01" / "seed_7" / "complete.json").read_text(encoding="utf-8"))
        finetune_complete = json.loads((V2_OUTPUT_DIR / "finetune" / "front" / "fold_01" / "seed_7" / "complete.json").read_text(encoding="utf-8"))
        config = finetune_complete["run_configuration"]
        protocol = pd.DataFrame({
            "Setting": ["Model input frames", "Maximum epochs", "Early-stopping patience", "Batch size", "Scratch learning rate", "Fine-tuning learning rate", "Frozen fine-tuning epochs", "Device", "PyTorch", "CUDA runtime"],
            "Value": [config["target_frames"], config["epochs"], config["patience"], config["batch_size"], config["learning_rate"], config["finetune_learning_rate"], config["freeze_epochs"], config["device"], config["torch"], config["torch_cuda"]],
        })
        display(protocol)
        """),
        md("""
        ## 6. Version 2 results

        Top-1 accuracy is the percentage of clips whose first predicted class is correct. Macro-F1 calculates F1 independently for all 35 classes and weights every class equally. Each reported mean and standard deviation covers 24 matched runs: eight folds multiplied by three seeds.
        """),
        code("""
        v2_summary = pd.read_csv(V2_OUTPUT_DIR / "comparison_summary.csv")
        name_map = {"zero_shot": "Zero-shot ASL", "scratch": "SgSL scratch", "finetune": "ASL → SgSL fine-tune"}
        view_map = {"front": "Front", "all_views": "All views"}
        order = ["Zero-shot ASL", "SgSL scratch", "ASL → SgSL fine-tune"]

        result_table = v2_summary.assign(
            Experiment=v2_summary["experiment"].map(name_map),
            **{"View regime": v2_summary["view_regime"].map(view_map),
               "Top-1 accuracy (%)": v2_summary["top1_mean"] * 100,
               "Top-1 std (%)": v2_summary["top1_std"] * 100,
               "Macro-F1 (%)": v2_summary["macro_f1_mean"] * 100,
               "Macro-F1 std (%)": v2_summary["macro_f1_std"] * 100},
        )[["View regime", "Experiment", "runs", "Top-1 accuracy (%)", "Top-1 std (%)", "Macro-F1 (%)", "Macro-F1 std (%)"]]
        result_table = result_table.rename(columns={"runs": "Runs"})
        result_table["Experiment"] = pd.Categorical(result_table["Experiment"], categories=order, ordered=True)
        result_table = result_table.sort_values(["View regime", "Experiment"]).reset_index(drop=True)
        result_table.to_csv(V2_OUTPUT_DIR / "report_results_table.csv", index=False)
        display(result_table.round(2))
        """),
        code("""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
        metrics = [("Top-1 accuracy (%)", "Top-1 std (%)", "Top-1 accuracy"), ("Macro-F1 (%)", "Macro-F1 std (%)", "Macro-F1")]
        colors = {"Zero-shot ASL": "#9aa0a6", "SgSL scratch": "#4c78a8", "ASL → SgSL fine-tune": "#2ca02c"}
        views = ["Front", "All views"]
        width = 0.24
        x = np.arange(len(views))
        for axis, (mean_col, std_col, title) in zip(axes, metrics):
            for index, experiment in enumerate(order):
                selected = [result_table[(result_table["View regime"] == view) & (result_table["Experiment"] == experiment)].iloc[0] for view in views]
                axis.bar(x + (index - 1) * width, [row[mean_col] for row in selected], width, yerr=[row[std_col] for row in selected], capsize=4, label=experiment, color=colors[experiment])
            axis.set_title(title)
            axis.set_ylabel("Percent")
            axis.set_xticks(x, views)
            axis.set_ylim(0, 90)
            axis.grid(axis="y", alpha=0.25)
        axes[1].legend(loc="upper right", fontsize=8)
        fig.suptitle("Version 2 held-out-signer performance (mean ± standard deviation across 24 runs)")
        fig.tight_layout()
        plt.show()
        """),
        md("""
        ## 7. Version 1 versus Version 2

        Version 1 is retained only as a provisional comparison because of its mixed cache and two accepted one-epoch histories. The table below compares the stored aggregate means; percentage-point changes are `V2 − V1`.
        """),
        code("""
        v1_summary = pd.read_csv(V1_OUTPUT_DIR / "comparison_summary.csv")
        metrics = ["top1_mean", "macro_f1_mean"]
        merged = v1_summary[["experiment", "view_regime", *metrics]].merge(
            v2_summary[["experiment", "view_regime", *metrics]],
            on=["experiment", "view_regime"], suffixes=("_v1", "_v2"), validate="one_to_one",
        )
        comparison_table = pd.DataFrame({
            "View regime": merged["view_regime"].map(view_map),
            "Experiment": merged["experiment"].map(name_map),
            "V1 Top-1 (%)": merged["top1_mean_v1"] * 100,
            "V2 Top-1 (%)": merged["top1_mean_v2"] * 100,
            "Top-1 change (points)": (merged["top1_mean_v2"] - merged["top1_mean_v1"]) * 100,
            "V1 Macro-F1 (%)": merged["macro_f1_mean_v1"] * 100,
            "V2 Macro-F1 (%)": merged["macro_f1_mean_v2"] * 100,
            "Macro-F1 change (points)": (merged["macro_f1_mean_v2"] - merged["macro_f1_mean_v1"]) * 100,
        })
        comparison_table["Experiment"] = pd.Categorical(comparison_table["Experiment"], categories=order, ordered=True)
        display(comparison_table.sort_values(["View regime", "Experiment"]).round(2))

        plot_rows = comparison_table.sort_values(["View regime", "Experiment"])
        labels = [f"{view}\\n{experiment}" for view, experiment in zip(plot_rows["View regime"], plot_rows["Experiment"])]
        x = np.arange(len(labels))
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for axis, v1_col, v2_col, title in [
            (axes[0], "V1 Top-1 (%)", "V2 Top-1 (%)", "Top-1 accuracy"),
            (axes[1], "V1 Macro-F1 (%)", "V2 Macro-F1 (%)", "Macro-F1"),
        ]:
            axis.bar(x - 0.18, plot_rows[v1_col], 0.36, label="V1 provisional", color="#bdbdbd")
            axis.bar(x + 0.18, plot_rows[v2_col], 0.36, label="V2 corrected", color="#4c78a8")
            axis.set_title(title)
            axis.set_ylabel("Percent")
            axis.set_xticks(x, labels, rotation=30, ha="right")
            axis.grid(axis="y", alpha=0.25)
        axes[1].legend()
        fig.tight_layout()
        plt.show()
        """),
        md("""
        ## 8. Paired comparisons within Version 2

        Comparisons are paired by fold and seed. Each difference therefore uses the same held-out signer and random seed. The 95% intervals come from bootstrap resampling the 24 paired differences.
        """),
        code("""
        payload = json.loads((V2_OUTPUT_DIR / "comparison_summary.json").read_text(encoding="utf-8"))
        paired = pd.DataFrame(payload["comparisons"])
        paired["Comparison"] = paired.apply(lambda row: f"{name_map[row['target']]} − {name_map[row['baseline']]}", axis=1)
        paired["View regime"] = paired["view_regime"].map(view_map)
        paired["Metric"] = paired["metric"].map({"top1": "Top-1", "macro_f1": "Macro-F1"})
        paired["Mean difference (points)"] = paired["mean_delta"] * 100
        paired["95% bootstrap CI (points)"] = paired["bootstrap_ci95"].apply(lambda value: f"[{value[0] * 100:.2f}, {value[1] * 100:.2f}]")
        display(paired[["View regime", "Comparison", "Metric", "pairs", "Mean difference (points)", "95% bootstrap CI (points)"]].rename(columns={"pairs": "Pairs"}).round(2))
        """),
        md("""
        ## 9. View-specific behavior

        `all_views` treats each camera angle as an independent sample; it is not multi-camera fusion. The table decomposes the all-view scratch and fine-tuned models by the view of the held-out test clip.
        """),
        code("""
        view_records = []
        for experiment in ["scratch", "finetune"]:
            for metric_path in sorted((V2_OUTPUT_DIR / experiment / "all_views").glob("fold_*/seed_*/metrics.json")):
                values = json.loads(metric_path.read_text(encoding="utf-8"))
                for view, metrics_by_view in values["by_view"].items():
                    view_records.append({"Experiment": name_map[experiment], "View": view.title(), "Top-1": metrics_by_view["top1"], "Macro-F1": metrics_by_view["macro_f1"]})
        per_view = pd.DataFrame(view_records)
        per_view_table = per_view.groupby(["Experiment", "View"], as_index=False).agg(
            Runs=("Top-1", "size"),
            **{"Top-1 accuracy (%)": ("Top-1", lambda values: values.mean() * 100),
               "Macro-F1 (%)": ("Macro-F1", lambda values: values.mean() * 100)},
        )
        display(per_view_table.round(2))
        """),
        md("""
        ## 10. Learning histories and saved artifacts

        The plots below read two already-saved histories. They do not resume or rerun either model. The artifact audit verifies the completed matrix and checks that no scratch or fine-tuning history contains only one epoch.
        """),
        code("""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for axis, experiment, color in zip(axes, ["scratch", "finetune"], ["#4c78a8", "#2ca02c"]):
            history_path = V2_OUTPUT_DIR / experiment / "front" / "fold_01" / "seed_7" / "history.csv"
            history = pd.read_csv(history_path)
            axis.plot(history["epoch"], history["validation_macro_f1"] * 100, color=color)
            axis.set_title(f"{name_map[experiment]}: front, fold 1, seed 7")
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Validation macro-F1 (%)")
            axis.grid(alpha=0.25)
        fig.tight_layout()
        plt.show()

        run_results = pd.read_csv(V2_OUTPUT_DIR / "run_results.csv")
        history_files = sorted(V2_OUTPUT_DIR.glob("*/**/history.csv"))
        one_epoch = []
        for history_path in history_files:
            relative = history_path.relative_to(V2_OUTPUT_DIR)
            if relative.parts[0] != "zero_shot" and len(pd.read_csv(history_path)) <= 1:
                one_epoch.append(str(relative))

        artifact_counts = pd.DataFrame({
            "Artifact": ["Aggregate run rows", "Completed runs", "Metrics files", "Prediction files", "Best checkpoints", "Invalid one-epoch trained histories"],
            "Count": [
                len(run_results), len(list(V2_OUTPUT_DIR.rglob("complete.json"))), len(list(V2_OUTPUT_DIR.rglob("metrics.json"))),
                len(list(V2_OUTPUT_DIR.rglob("test_predictions.csv"))), len(list(V2_OUTPUT_DIR.rglob("best.pt"))), len(one_epoch),
            ],
        })
        display(artifact_counts)

        fingerprints = set()
        for path in V2_OUTPUT_DIR.rglob("complete.json"):
            fingerprints.add(json.loads(path.read_text(encoding="utf-8"))["dataset_fingerprint"])
        print(f"Dataset fingerprints across completed runs: {fingerprints}")
        assert len(run_results) == 144
        assert len(list(V2_OUTPUT_DIR.rglob("complete.json"))) == 144
        assert not one_epoch
        assert fingerprints == {readiness["dataset_identity"]["dataset_fingerprint"]}
        """),
        md("""
        ## 11. Interpretation and conclusion

        1. **Corrected preprocessing made supervised SgSL learning substantially more effective.** Relative to the provisional V1 aggregate, V2 scratch improved by about 28–32 Top-1 percentage points and V2 fine-tuning improved by about 22–25 points. Zero-shot improved by only about one point.

        2. **The different improvement pattern is informative.** Denser, uniform landmark sampling greatly improves what a model can learn from SgSL, but it does not remove the ASL-to-SgSL language and capture-domain gap.

        3. **SgSL scratch is the best condition in the original V2 baseline matrix.** Scratch reaches 74.31% Top-1 on front clips and 61.54% across all views. The original FT0 fine-tuning recipe reaches 70.14% and 58.29%, respectively.

        4. **The scratch advantage is paired and consistent.** Scratch exceeds fine-tuning by 4.17 Top-1 points for front clips and 3.24 points for all views. The saved paired bootstrap intervals do not cross zero for Top-1 or Macro-F1.

        5. **The original FT0 ASL-pretraining recipe does not improve upon SgSL-only training.** This may reflect ASL/SgSL sign-form differences, feature-distribution mismatch, or a fine-tuning schedule that adapts too conservatively. The original matrix does not isolate which mechanism is responsible.

        6. **Front clips remain easier than side views.** All-view performance is lower because each angle is classified independently and the side views contain less favorable hand and body geometry.

        The supported conclusion for the original matrix is: **consistent stride-1/full-pose preprocessing substantially improves signer-independent SgSL recognition, while FT0 shows negative transfer relative to SgSL-only scratch training.** See the separate FT0-FT3 report for the completed follow-up comparison and FT2 selection.
        """),
        md("""
        ## 12. Documentation and reproducibility boundary

        This notebook intentionally contains no call to the feature extractor, experiment runner, or training script. Re-executing it only:

        - reads the completed V1 and V2 manifests and result artifacts;
        - recomputes documentation tables and plots;
        - writes the derived V2 `report_results_table.csv`;
        - verifies artifact counts, history lengths, and dataset fingerprints.

        The trained checkpoints, predictions, histories, metrics, aggregate results, and readiness report remain the authoritative experiment artifacts. Re-running the 144-job matrix is unnecessary for this documentation notebook.
        """),
    ]
    return notebook


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    notebook = build_notebook()
    forbidden = ("subprocess", "run_sgsl_experiments.py", "train_sgsl_adaptation.py", "prepare_sgsl_dataset.py")
    executable_source = "\n".join("".join(cell.source) for cell in notebook.cells if cell.cell_type == "code")
    found = [term for term in forbidden if term in executable_source]
    if found:
        raise ValueError(f"Documentation notebook contains forbidden execution references: {found}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.execute:
        client = NotebookClient(notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
        client.execute()
    nbformat.write(notebook, args.output)
    print(f"wrote {args.output}")
    print(f"executed={args.execute}; cells={len(notebook.cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
