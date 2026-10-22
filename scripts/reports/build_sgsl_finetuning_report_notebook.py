#!/usr/bin/env python3
"""Build and optionally execute the documentation-only FT0-FT3 report."""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "notebooks" / "SgSL_Fine_Tuning_FT0_FT3_Report.ipynb"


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
        # SgSL Fine-Tuning Study: FT0 to FT3

        This notebook documents the complete ASL-to-SgSL fine-tuning investigation: the original FT0 method, why FT1-FT3 were introduced, what each method changes, the measured results, and why `ft2_immediate` was selected as the fine-tuning baseline for future work.

        This is a **documentation-only report**. It reads compact tracked results and does not run training, evaluate checkpoints, or modify experiment artifacts.
        """),
        code("""
        from pathlib import Path
        import ast
        import json
        import matplotlib.pyplot as plt
        import pandas as pd
        from IPython.display import display

        current = Path.cwd().resolve()
        if (current / "reports" / "sgsl_v2").exists():
            ROOT = current
        elif (current.parent / "reports" / "sgsl_v2").exists():
            ROOT = current.parent
        else:
            raise FileNotFoundError("Open this notebook from the project root or notebooks directory.")

        REPORT_DIR = ROOT / "reports" / "sgsl_v2"
        required = [
            REPORT_DIR / "finetune_variant_summary.csv",
            REPORT_DIR / "finetune_variant_pairwise.csv",
            REPORT_DIR / "selected_finetune_baseline.json",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Missing tracked report artifacts: {missing}")

        summary = pd.read_csv(REPORT_DIR / "finetune_variant_summary.csv", keep_default_na=False)
        pairwise = pd.read_csv(REPORT_DIR / "finetune_variant_pairwise.csv")
        selected = json.loads((REPORT_DIR / "selected_finetune_baseline.json").read_text(encoding="utf-8"))

        assert selected["selected_variant"] == "ft2_immediate"
        assert selected["evaluation_matrix"]["jobs_per_variant"] == 48
        assert set(summary["method"]) == {"scratch", "ft0", "ft1", "ft2", "ft3"}
        assert (summary.groupby("method")["runs"].sum() == 48).all()

        print("Project root: repository root")
        print("Source: tracked reports under reports/sgsl_v2")
        print("Documentation-only mode: no training or checkpoint evaluation is performed.")
        """),
        md("""
        ## 1. Starting point: FT0 and the problem being investigated

        The corrected Version 2 study used 864 SgSL clips, 35 semantic classes, eight signers, front/left/right views, stride-1 full-pose landmarks, 64-frame GRU inputs, eight leave-one-signer-out folds, and seeds `7`, `42`, and `1337`.

        FT0 was the original transfer-learning baseline. It loaded a seed-matched ASL checkpoint, retained the pretrained motion backbone and ASL classifier, froze the backbone for five epochs, and used a conservative `7e-5` learning rate.

        FT0 reached 58.29% all-view Top-1, below the SgSL-only scratch result of 61.54%. This negative-transfer result motivated three predefined questions:

        1. Is the retained ASL classifier harmful? (FT1)
        2. Is FT0 adapting too slowly because of freezing and a small learning rate? (FT2)
        3. Can a new classifier learn quickly while the pretrained backbone changes more carefully? (FT3)
        """),
        md("""
        ## 2. Model components being fine-tuned

        ```text
        Landmark sequence
               |
        Embedding -> Bidirectional GRU -> Attention and pooling
               |
        640-dimensional representation
               |
        Final Linear(640, 35) classifier
               |
        Predicted SgSL class
        ```

        The **backbone** is the embedding, GRU, attention, and pooling stack. It learns spatial and temporal motion representations. The **classifier** is the final `Linear(640, 35)` layer that maps the representation to class scores.

        Every variant begins from the same seed-matched ASL checkpoint. The variants test what to retain, when to unfreeze the backbone, and how strongly to update each part.
        """),
        md("""
        ## 3. Fine-tuning recipes and hypotheses

        | Variant | Classifier start | Frozen epochs | Backbone LR | Classifier LR | Question tested |
        |---|---|---:|---:|---:|---|
        | FT0 `ft0_current` | Retain ASL classifier | 5 | `7e-5` | `7e-5` | Original conservative transfer baseline |
        | FT1 `ft1_head_reset` | Reset final classifier | 5 | `7e-5` | `7e-5` | Is the ASL classifier causing negative transfer? |
        | FT2 `ft2_immediate` | Retain ASL classifier | 0 | `2e-4` | `2e-4` | Does the whole network need faster, immediate adaptation? |
        | FT3 `ft3_discriminative` | Reset final classifier | 0 | `1e-4` | `7e-4` | Can a new head learn quickly while preserving the backbone? |

        FT2 changes both freeze duration and global learning rate relative to FT0. It therefore evaluates an **immediate stronger-adaptation package**, not a single isolated hyperparameter.
        """),
        md("""
        ## 4. What happened in each experiment

        ### FT0: conservative fine-tuning

        FT0 retained the complete ASL model, trained the classifier while the backbone was frozen for five epochs, and then updated the whole model at `7e-5`. It established the transfer-learning starting point but remained below scratch, suggesting insufficient adaptation or mismatch between ASL and SgSL.

        ### FT1: reset the classifier

        FT1 retained the pretrained backbone but deterministically reset only `model.head[2]`. The FT0 freeze schedule and learning rate stayed unchanged. If ASL class boundaries were the main problem, FT1 should have beaten FT0. Instead, FT1 was lower on both views and both main metrics. Resetting only the classifier discarded useful information without allowing the backbone to adapt faster.

        ### FT2: immediate full-model adaptation

        FT2 retained both backbone and classifier, removed the five-epoch freeze, and updated the complete network from epoch 1 at `2e-4`. It achieved the best results among FT0-FT3. This supports faster, immediate adaptation while retaining the pretrained classifier.

        ### FT3: new classifier with discriminative learning rates

        FT3 reset the classifier, unfroze everything from epoch 1, used `1e-4` for pretrained parameters, and `7e-4` only for `model.head[2]`. It did not beat FT2 and did not meaningfully improve over FT0. Under these settings, retaining the ASL classifier was more effective than relearning it from scratch.
        """),
        md("""
        ## 5. Aggregate results

        Each row averages 24 runs (`8 folds x 3 seeds`) for one view regime. The comparison kept the dataset, preprocessing, splits, architecture, augmentation, epoch limit, patience, batch size, and deterministic CUDA policy fixed.
        """),
        code("""
        names = {"scratch": "Scratch", "ft0": "FT0", "ft1": "FT1", "ft2": "FT2", "ft3": "FT3"}
        order = ["scratch", "ft0", "ft1", "ft2", "ft3"]
        results = summary.pivot(index="method", columns="view_regime", values=["top1_mean", "macro_f1_mean"])
        results = results.reindex(order)
        results.columns = [
            ("All-view Top-1" if metric == "top1_mean" and view == "all_views" else
             "Front Top-1" if metric == "top1_mean" else
             "All-view Macro-F1" if view == "all_views" else "Front Macro-F1")
            for metric, view in results.columns
        ]
        results = results[["Front Top-1", "Front Macro-F1", "All-view Top-1", "All-view Macro-F1"]]
        results.index = [names[index] for index in results.index]
        display((results * 100).style.format("{:.2f}%").highlight_max(axis=0, color="#d9ead3"))
        """),
        code("""
        fine_tune = results.loc[["FT0", "FT1", "FT2", "FT3"]]
        colors = ["#9aa0a6", "#e45756", "#4c78a8", "#f2cf5b"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
        for axis, metric, title in [
            (axes[0], "Front Top-1", "Front-view Top-1"),
            (axes[1], "All-view Top-1", "All-view Top-1 (primary endpoint)"),
        ]:
            values = fine_tune[metric] * 100
            bars = axis.bar(values.index, values.values, color=colors)
            axis.set_title(title)
            axis.set_ylabel("Accuracy (%)")
            axis.set_ylim(50, 78)
            axis.grid(axis="y", alpha=0.25)
            for bar, value in zip(bars, values):
                axis.text(bar.get_x() + bar.get_width() / 2, value + 0.6, f"{value:.2f}%", ha="center", fontsize=9)
        fig.suptitle("Fine-tuning variant comparison")
        fig.tight_layout()
        plt.show()
        """),
        md("""
        ## 6. Comparison with FT0

        The first table shows aggregate percentage-point changes relative to FT0. Positive values favor the new variant. The second table uses the registered procedure: average seeds within each held-out signer, then calculate signer-clustered paired bootstrap intervals.
        """),
        code("""
        deltas = (results.loc[["FT1", "FT2", "FT3"]] - results.loc["FT0"]) * 100
        display(deltas.style.format("{:+.2f} pp").background_gradient(cmap="RdYlGn", vmin=-5, vmax=5))

        paired_ft0 = pairwise[
            (pairwise["baseline"] == "ft0_current")
            & pairwise["target"].isin(["ft1_head_reset", "ft2_immediate", "ft3_discriminative"])
        ].copy()
        paired_ft0["ci"] = paired_ft0["bootstrap_ci95"].map(ast.literal_eval)
        paired_ft0["Variant"] = paired_ft0["target"].map({"ft1_head_reset": "FT1", "ft2_immediate": "FT2", "ft3_discriminative": "FT3"})
        paired_ft0["View"] = paired_ft0["view_regime"].map({"front": "Front", "all_views": "All views"})
        paired_ft0["Metric"] = paired_ft0["metric"].map({"top1": "Top-1", "macro_f1": "Macro-F1"})
        paired_ft0["Mean difference (pp)"] = paired_ft0["mean_delta"] * 100
        paired_ft0["95% CI (pp)"] = paired_ft0["ci"].map(lambda value: f"[{value[0] * 100:+.2f}, {value[1] * 100:+.2f}]")
        display(paired_ft0[["Variant", "View", "Metric", "Mean difference (pp)", "95% CI (pp)", "pairs"]]
                .sort_values(["Variant", "View", "Metric"])
                .style.format({"Mean difference (pp)": "{:+.2f}", "pairs": "{:.0f}"}))
        """),
        md("""
        ## 7. Why FT2 was selected

        FT2 was selected using the predefined **all-view Top-1 primary endpoint**:

        - FT2 achieved **59.41% all-view Top-1**, the highest result among FT0-FT3.
        - It improved over FT0 by **+1.12 percentage points** on all-view Top-1. The signer-clustered paired 95% interval was approximately **+0.19 to +2.28 points**.
        - It improved over FT0 by **+4.05 points** on front Top-1, with an interval of approximately **+1.27 to +7.18 points**.
        - FT2 also had the strongest Macro-F1 values among the fine-tuning variants.
        - FT1 and FT3 both reset the classifier and were weaker than FT2, so retaining the pretrained classifier was useful under the tested settings.

        FT2 was **not** selected because it beat every model. Scratch remains higher on raw all-view Top-1 (61.54% versus 59.41%). FT2 versus scratch is about **-2.12 points**, and the paired interval includes zero. The supported conclusion is that FT2 reduces FT0's negative transfer and is the strongest tested transfer-learning recipe, while scratch remains the overall comparator.
        """),
        code("""
        ft2_checks = pairwise[
            (pairwise["target"] == "ft2_immediate")
            & pairwise["baseline"].isin(["ft0_current", "scratch"])
        ].copy()
        ft2_checks["ci"] = ft2_checks["bootstrap_ci95"].map(ast.literal_eval)
        ft2_checks["Comparison"] = "FT2 vs " + ft2_checks["baseline"].map({"ft0_current": "FT0", "scratch": "scratch"})
        ft2_checks["View"] = ft2_checks["view_regime"].map({"front": "Front", "all_views": "All views"})
        ft2_checks["Metric"] = ft2_checks["metric"].map({"top1": "Top-1", "macro_f1": "Macro-F1"})
        ft2_checks["Mean difference (pp)"] = ft2_checks["mean_delta"] * 100
        ft2_checks["95% CI (pp)"] = ft2_checks["ci"].map(lambda value: f"[{value[0] * 100:+.2f}, {value[1] * 100:+.2f}]")
        display(ft2_checks[["Comparison", "View", "Metric", "Mean difference (pp)", "95% CI (pp)"]]
                .sort_values(["Comparison", "View", "Metric"])
                .style.format({"Mean difference (pp)": "{:+.2f}"}))
        """),
        md("""
        ## 8. What selecting FT2 means

        `ft2_immediate` is the selected **training recipe**, not a new architecture and not one arbitrary checkpoint. The evaluation matrix contains:

        ```text
        2 view regimes x 8 held-out-signer folds x 3 seeds = 48 checkpoints
        ```

        Those checkpoints estimate generalization and uncertainty. They are not one deployment model. A separate final-training protocol is needed if the project later requires one deployable checkpoint.

        FT2 is now locked as a baseline. Future improvements should use new variant names, such as `ft2_sideview_augmentation`, and be compared with both FT2 and scratch under the same evaluation protocol.
        """),
        md("""
        ## 9. Reproduce FT2

        Run from the repository root after obtaining the private V2 feature bundle and seed-specific ASL checkpoints described in `artifacts/README.md`:

        ```powershell
        .\\.venv-cuda126\\Scripts\\python.exe scripts/experiments/run_sgsl_experiments.py --experiments finetune --finetune-variants ft2_immediate --work-dir dataset/features/sgsl_adaptation_v2_stride1_posefull --output-dir outputs/sgsl_adaptation_v2_finetune_variants --view-regimes front all_views --folds 1 2 3 4 5 6 7 8 --seeds 7 42 1337 --epochs 120 --patience 18 --device cuda --feature-only
        ```

        This explicitly selects FT2 and does not schedule zero-shot, scratch, FT0, FT1, or FT3.
        """),
        md("""
        ## 10. Conclusion and next step

        The original FT0 method was too conservative for this SgSL adaptation task. Resetting the classifier alone (FT1) did not help, and resetting it with discriminative learning rates (FT3) was also weaker. The strongest tested approach was FT2: retain the complete ASL checkpoint and immediately update the whole model using a moderately larger learning rate.

        Therefore, **FT2 is the selected fine-tuning baseline for future experiments**. The next improvement should be implemented as a separately named controlled variant and compared with both FT2 and scratch. Side-view robustness is a sensible next target because all-view accuracy remains below front-view accuracy.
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
    executable_source = "\n".join("".join(cell.source) for cell in notebook.cells if cell.cell_type == "code")
    forbidden = ("subprocess", "torch", "run_sgsl_experiments")
    found = [term for term in forbidden if term in executable_source]
    if found:
        raise ValueError(f"Documentation notebook contains forbidden executable references: {found}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.execute:
        client = NotebookClient(notebook, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
        client.execute()
    nbformat.write(notebook, args.output)
    print(f"wrote {args.output}")
    print(f"executed={args.execute}; cells={len(notebook.cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
