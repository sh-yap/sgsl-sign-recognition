#!/usr/bin/env python3
"""Evaluate "should the model answer?" scores on finished runs.

Read-only: it never trains and never writes into run folders. It reloads the
saved models (best.pt) of each fold and asks two questions:

  A. Wrong-answer detection - on the unseen TEST signer's real signs, do the
     scores rank wrong answers below right ones?
  B. "No sign" detection - the frames before/after each sign (signer standing
     with hands up, no sign) are inputs the webcam demo must reject. Do the
     scores separate them from real signs?

Leak safety (checked by assertions, not just by convention):
  * Mahalanobis / kNN are fitted on the TRAINING signers' clips only.
  * Reject thresholds are chosen on the VALIDATION signer only.
  * Everything is then measured once on the TEST signer, whose real and
    "no sign" clips were never used for fitting or choosing thresholds.

Only inputs that pass the webcam demo's tracking check (a hand in >=20% of
frames, both shoulders in >=50%) are used, because the demo already refuses
everything else.

Example (CPU, safe while the GPU trains):

  python scripts/ood/evaluate_ood.py ^
    --run-dirs outputs/team_experiments/rotation_quick outputs/team_experiments/hand_dropout_quick outputs/team_experiments/hand_dropout_seeds ^
    --systems ft2_hand_dropout@42 ft2_hand_dropout scratch+ft2_hand_dropout ^
    --output-dir outputs/analysis/ood
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_sgsl_adaptation as training  # noqa: E402
from compare_runs import check_same_protocol, load_runs, method_name  # noqa: E402
from ood_scores import (KnnScorer, MahalanobisScorer, agreement_score, auroc, energy_score, entropy_score,  # noqa: E402
                        fpr_at_tpr, margin_score, msp_score, risk_coverage, softmax, threshold_for_accuracy)
from sgsl_adaptation_common import label_vocabulary, landmark_cache_path, load_rows_for_fold, read_csv, read_feature_archive  # noqa: E402

BASELINE = training.BASELINE
MIN_SEGMENT_FRAMES = 16           # the demo refuses shorter windows
KEEP_SHARE = 0.90                 # operating point 1: keep 90% of real signs
COMBINED_KEEP_EACH = 0.95         # two-check rule: each check keeps 95% (~90% together)
TARGET_ACCURACY = 0.85            # operating point 2: answered signs 85% right
SCORES = ("msp", "margin", "entropy", "energy", "agreement", "mahalanobis", "knn")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def passes_demo_gate(raw: np.ndarray) -> bool:
    """Same tracking check as demo/inference.py: hands and shoulders visible."""
    hand_frames = np.any(raw[:, BASELINE.POSE:, 3] > 0, axis=1)
    shoulder_frames = (raw[:, 11, 3] >= .5) & (raw[:, 12, 3] >= .5)
    return bool(hand_frames.mean() >= .2 and shoulder_frames.mean() >= .5)


class ClipSet:
    """Preprocessed clips ready for the model, with labels and metadata."""

    def __init__(self, items: list[tuple[np.ndarray, np.ndarray]], labels: list[int], meta: list[dict]):
        self.items, self.labels, self.meta = items, np.asarray(labels), meta

    def features(self) -> np.ndarray:
        return np.stack([BASELINE.make_features(base, local, training.CONFIG) for base, local in self.items])

    def __len__(self):
        return len(self.items)


def real_clips(rows: list[dict], work_dir: Path, gate: bool) -> ClipSet:
    """The active (signing) part of each clip, exactly as training/testing uses it."""
    rows = training.active_cache_rows(rows, work_dir)
    items, labels, meta = [], [], []
    for row in rows:
        raw, _ = read_feature_archive(Path(row["landmark_file_full"]))
        if gate and not passes_demo_gate(raw):
            continue
        items.append(BASELINE.preprocess(raw, training.FRAMES))
        labels.append(int(row["class_index"]))
        meta.append({"sample_id": row["sample_id"], "signer": row["signer"], "view": row["view"]})
    return ClipSet(items, labels, meta)


def no_sign_clips(rows: list[dict], work_dir: Path) -> ClipSet:
    """Frames before and after each sign that still pass the demo's tracking check."""
    items, meta = [], []
    for row in rows:
        raw, _ = read_feature_archive(landmark_cache_path(row, work_dir))
        start, end = int(row["active_start_frame"]), int(row["active_end_frame"])
        for part, segment in (("before", raw[:start]), ("after", raw[end + 1:])):
            if len(segment) >= MIN_SEGMENT_FRAMES and passes_demo_gate(segment):
                items.append(BASELINE.preprocess(segment, training.FRAMES))
                meta.append({"sample_id": f"{row['sample_id']}__{part}", "signer": row["signer"], "view": row["view"], "part": part})
    return ClipSet(items, [-1] * len(items), meta)


# --------------------------------------------------------------------------
# Model outputs
# --------------------------------------------------------------------------

def model_outputs(model, clips: ClipSet, device) -> tuple[np.ndarray, np.ndarray]:
    """Logits and the 640-number clip embedding (the input of the final layer)."""
    import torch
    values = torch.from_numpy(clips.features())
    logits, embeddings = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(values), 64):
            batch = values[start:start + 64].to(device)
            sequence, _ = model.gru(model.embedding(batch))
            weights = torch.softmax(model.attention(sequence).squeeze(-1), dim=1)
            pooled = torch.cat((torch.sum(sequence * weights[:, :, None], dim=1), sequence.max(dim=1).values), dim=1)
            embeddings.append(pooled.cpu().numpy())
            logits.append(model.head(pooled).cpu().numpy())
    return np.concatenate(logits), np.concatenate(embeddings)


def load_model(result: dict, names: list[str], device):
    import torch
    run_dir = Path(result["_path"]).parent
    archive = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    if archive.get("run_fingerprint") != result["run_fingerprint"] or archive.get("class_names") != names:
        raise ValueError(f"best.pt does not match its run: {run_dir}")
    model = BASELINE.PoseGRU(int(archive["input_size"]), len(names))
    model.load_state_dict(archive["state"])
    return model.to(device)


# --------------------------------------------------------------------------
# Systems (one model or an ensemble) and their scores
# --------------------------------------------------------------------------

def parse_system(spec: str) -> list[tuple[str, int | None]]:
    """'scratch+ft2_hand_dropout' or 'ft2_hand_dropout@42' -> [(method, seed or None)]."""
    members = []
    for part in spec.split("+"):
        method, _, seed = part.partition("@")
        members.append((method, int(seed) if seed else None))
    return members


def system_scores(members: list[dict], partition: str) -> dict[str, np.ndarray]:
    """All scores of one system on one partition (members = fitted model outputs)."""
    member_probabilities = np.stack([softmax(m[partition]["logits"]) for m in members])
    probabilities = member_probabilities.mean(axis=0)
    scores = {
        "msp": msp_score(probabilities),
        "margin": margin_score(probabilities),
        "entropy": entropy_score(probabilities),
        "energy": np.mean([energy_score(m[partition]["logits"]) for m in members], axis=0),
        "mahalanobis": np.mean([m[partition]["mahalanobis_z"] for m in members], axis=0),
        "knn": np.mean([m[partition]["knn_z"] for m in members], axis=0),
    }
    if len(members) > 1:
        scores["agreement"] = agreement_score(member_probabilities)
    return {"probabilities": probabilities, **scores}


def evaluate_fold(fold_members: list[dict], val: ClipSet, test: ClipSet, idle: ClipSet) -> dict:
    """Scores, thresholds (validation) and measurements (test) for one fold."""
    val_scores, test_scores = system_scores(fold_members, "val"), system_scores(fold_members, "test")
    idle_scores = system_scores(fold_members, "idle")
    val_correct = val_scores["probabilities"].argmax(axis=1) == val.labels
    test_correct = test_scores["probabilities"].argmax(axis=1) == test.labels
    result = {"test_accuracy": float(test_correct.mean()), "test_clips": len(test), "no_sign_clips": len(idle), "scores": {}}
    for name in SCORES:
        if name not in test_scores:
            continue
        t, v, n = test_scores[name], val_scores[name], idle_scores[name]
        keep_threshold = float(np.quantile(v, 1 - KEEP_SHARE))
        accuracy_threshold = threshold_for_accuracy(v, val_correct, TARGET_ACCURACY)
        entry = {
            # A. wrong-answer detection on the test signer
            "auroc_right_vs_wrong": auroc(t[test_correct], t[~test_correct]) if 0 < test_correct.sum() < len(t) else None,
            **risk_coverage(t, test_correct),
            # B. real signs vs "no sign"
            "auroc_sign_vs_no_sign": auroc(t, n) if len(n) else None,
            "fpr95_no_sign": fpr_at_tpr(t, n) if len(n) else None,
        }
        for label, threshold in (("keep90", keep_threshold), ("acc85", accuracy_threshold)):
            accepted, idle_accepted = t >= threshold, n >= threshold
            entry[f"{label}_real_signs_answered"] = float(accepted.mean())
            entry[f"{label}_accuracy_when_answered"] = float(test_correct[accepted].mean()) if accepted.any() else None
            entry[f"{label}_no_sign_rejected"] = float(1 - idle_accepted.mean()) if len(n) else None
        result["scores"][name] = entry

    # Two-check rule for the website: say "no sign" if the clip is far from
    # every training clip (kNN), say "not sure" if the top probability is low
    # (msp). Each threshold keeps 95% of the VALIDATION signer's real signs.
    if "knn" in test_scores:
        accepted, idle_accepted = np.ones(len(test), bool), np.ones(len(idle), bool)
        for name in ("knn", "msp"):
            threshold = float(np.quantile(val_scores[name], 1 - COMBINED_KEEP_EACH))
            accepted &= test_scores[name] >= threshold
            idle_accepted &= idle_scores[name] >= threshold
        result["rules"] = {"knn+msp": {
            "real_signs_answered": float(accepted.mean()),
            "accuracy_when_answered": float(test_correct[accepted].mean()) if accepted.any() else None,
            "no_sign_rejected": float(1 - idle_accepted.mean()) if len(idle) else None,
        }}
    return result


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def average(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def summarise(fold_results: list[dict]) -> dict:
    """Mean over held-out signers (one value per fold)."""
    summary = {"test_accuracy": average([f["test_accuracy"] for f in fold_results]),
               "test_clips": sum(f["test_clips"] for f in fold_results),
               "no_sign_clips": sum(f["no_sign_clips"] for f in fold_results), "scores": {}}
    for name in fold_results[0]["scores"]:
        keys = fold_results[0]["scores"][name].keys()
        summary["scores"][name] = {key: average([f["scores"][name][key] for f in fold_results]) for key in keys}
    if "rules" in fold_results[0]:
        summary["rules"] = {rule: {key: average([f["rules"][rule][key] for f in fold_results]) for key in values}
                            for rule, values in fold_results[0]["rules"].items()}
    return summary


def print_summary(system: str, summary: dict) -> None:
    def pct(value):
        return "  n/a" if value is None else f"{100 * value:5.1f}"
    print(f"\n=== {system}: accuracy {100 * summary['test_accuracy']:.1f}% on {summary['test_clips']} real test signs, "
          f"{summary['no_sign_clips']} 'no sign' clips")
    print("  A = wrong-answer detection (AUROC right vs wrong; accuracy if the 20% least confident are rejected)")
    print("  B = 'no sign' detection (AUROC; share of 'no sign' still accepted when 95% of real signs are kept)")
    print(f"  {'score':12s} {'A:AUROC':>8s} {'A:acc@80%':>9s} {'B:AUROC':>8s} {'B:FPR95':>8s}   "
          f"keep-90% rule: answered / accuracy / no-sign rejected")
    for name, s in summary["scores"].items():
        print(f"  {name:12s} {pct(s['auroc_right_vs_wrong']):>8s} {pct(s['accuracy_at_80pct']):>9s} "
              f"{pct(s['auroc_sign_vs_no_sign']):>8s} {pct(s['fpr95_no_sign']):>8s}   "
              f"{pct(s['keep90_real_signs_answered'])}% / {pct(s['keep90_accuracy_when_answered'])}% / {pct(s['keep90_no_sign_rejected'])}%")
    for rule, s in summary.get("rules", {}).items():
        print(f"  two-check rule ({rule}, each keeps 95% on validation): answered {pct(s['real_signs_answered'])}% / "
              f"accuracy {pct(s['accuracy_when_answered'])}% / no-sign rejected {pct(s['no_sign_rejected'])}%")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--systems", nargs="+", required=True, help="e.g. ft2_hand_dropout@42  ft2_hand_dropout  scratch+ft2_hand_dropout")
    parser.add_argument("--view-regime", default="all_views", choices=("front", "all_views"))
    parser.add_argument("--work-dir", type=Path, default=training.DEFAULT_WORK)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--no-gate", action="store_true", help="Do not apply the demo tracking check to real clips")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    import torch
    device = torch.device(args.device)
    names = label_vocabulary()
    systems = {spec: parse_system(spec) for spec in args.systems}
    needed = {method for members in systems.values() for method, _ in members}
    runs = [r for r in load_runs(args.run_dirs) if method_name(r) in needed and r["view_regime"] == args.view_regime]
    check_same_protocol(runs)
    by_fold = defaultdict(dict)
    for result in runs:
        by_fold[int(result["fold"])][(method_name(result), int(result["seed"]))] = result

    split_rows = read_csv(args.work_dir / "loso_splits.csv")
    fold_results = defaultdict(list)
    for fold in sorted(by_fold):
        train_rows, val_rows, test_rows = load_rows_for_fold(split_rows, fold, args.view_regime)
        signers = {part: {row["signer"] for row in rows} for part, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows))}
        # Leak check: the three partitions never share a signer.
        assert not (signers["train"] & signers["val"]) and not (signers["train"] & signers["test"]) and not (signers["val"] & signers["test"]), signers

        train = real_clips(train_rows, args.work_dir, gate=False)       # fitting only
        val = real_clips(val_rows, args.work_dir, gate=not args.no_gate)
        test = real_clips(test_rows, args.work_dir, gate=not args.no_gate)
        idle = no_sign_clips(test_rows, args.work_dir)                  # test signer only
        assert {m["signer"] for m in idle.meta} <= signers["test"], "no-sign clips must come from the test signer"

        # Fit and score every model needed in this fold once.
        outputs = {}
        for key in sorted({(method, seed) for members in systems.values() for method, seed in members
                           for seed in ([seed] if seed is not None else sorted(s for m, s in by_fold[fold] if m == method))}):
            if key not in by_fold[fold]:
                raise ValueError(f"Missing run {key} in fold {fold}")
            result = by_fold[fold][key]
            model = load_model(result, names, device)
            parts = {name: dict(zip(("logits", "embeddings"), model_outputs(model, clips, device)))
                     for name, clips in (("train", train), ("val", val), ("test", test), ("idle", idle))}
            # Sanity check: ungated test accuracy must match the saved run.
            if args.no_gate:
                recomputed = float(np.mean(parts["test"]["logits"].argmax(axis=1) == test.labels))
                if abs(recomputed - float(result["metrics"]["top1"])) > 1 / len(test) + 1e-9:
                    raise ValueError(f"Re-scored accuracy {recomputed:.3f} != saved {result['metrics']['top1']:.3f} for {key} fold {fold}")
            mahalanobis = MahalanobisScorer(parts["train"]["embeddings"], train.labels)
            knn = KnnScorer(parts["train"]["embeddings"], k=args.knn_k)
            for name in ("mahalanobis", "knn"):
                scorer = mahalanobis if name == "mahalanobis" else knn
                raw = {p: scorer.score(parts[p]["embeddings"]) for p in ("val", "test", "idle")}
                # Put each model on a common scale using VALIDATION statistics only.
                mean, std = raw["val"].mean(), raw["val"].std() + 1e-12
                for p in raw:
                    parts[p][f"{name}_z"] = (raw[p] - mean) / std
            outputs[key] = parts

        for spec, members in systems.items():
            keys = [(method, seed) for method, seed in members
                    for seed in ([seed] if seed is not None else sorted(s for m, s in by_fold[fold] if m == method))]
            fold_results[spec].append(evaluate_fold([outputs[key] for key in keys], val, test, idle))
        print(f"fold {fold} done: test signer {sorted(signers['test'])[0]}, {len(test)} real signs, {len(idle)} 'no sign' clips", flush=True)

    report = {}
    for spec in systems:
        report[spec] = summarise(fold_results[spec])
        print_summary(spec, report[spec])
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "ood_report.json").write_text(json.dumps({"summary": report, "per_fold": fold_results,
                                                                     "keep_share": KEEP_SHARE, "target_accuracy": TARGET_ACCURACY}, indent=2) + "\n", encoding="utf-8")
        rows = [{"system": spec, "score": name, **values} for spec, summary in report.items() for name, values in summary["scores"].items()]
        with (args.output_dir / "ood_summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
