#!/usr/bin/env python3
"""Corrected module-scale WLASL-only GRU baseline with gated SgSL evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


POSE, HAND, NODES = 33, 21, 75
POSE_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12),
             (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
             (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
CONFIGS = (
    "coords_full",
    "coords_velocity_full",
    "coords_velocity_handlocal_full",
    "coords_velocity_handlocal_bbox20",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def interpolate_short_gaps(sequence: np.ndarray, maximum_gap: int = 5) -> np.ndarray:
    """Interpolate only short, internally bounded gaps; leave all other missing values zero."""
    result = sequence.astype(np.float32, copy=True)
    result[:, :, 3] = np.clip(result[:, :, 3], 0, 1)
    for node in range(NODES):
        detected = result[:, node, 3] > 0
        cursor = 0
        while cursor < len(result):
            if detected[cursor]:
                cursor += 1; continue
            start = cursor
            while cursor < len(result) and not detected[cursor]: cursor += 1
            end = cursor - 1
            if start == 0 or cursor == len(result) or end - start + 1 > maximum_gap:
                result[start:cursor, node, :3] = 0
                result[start:cursor, node, 3] = 0
                continue
            left, right = start - 1, cursor
            for frame in range(start, cursor):
                weight = (frame - left) / (right - left)
                result[frame, node, :3] = (
                    (1 - weight) * result[left, node, :3] + weight * result[right, node, :3]
                )
                result[frame, node, 3] = .5 * min(result[left, node, 3], result[right, node, 3])
    result[result[:, :, 3] <= 0, :3] = 0
    return result


def shoulder_normalize(sequence: np.ndarray) -> np.ndarray:
    sequence = interpolate_short_gaps(sequence)
    output = np.zeros_like(sequence); output[:, :, 3] = sequence[:, :, 3]
    valid_shoulders = (sequence[:, 11, 3] > 0) & (sequence[:, 12, 3] > 0)
    origins = np.zeros((len(sequence), 3), dtype=np.float32)
    scales = np.zeros(len(sequence), dtype=np.float32)
    origins[valid_shoulders] = (sequence[valid_shoulders, 11, :3] + sequence[valid_shoulders, 12, :3]) / 2
    scales[valid_shoulders] = np.linalg.norm(
        sequence[valid_shoulders, 11, :2] - sequence[valid_shoulders, 12, :2], axis=1
    )
    valid = valid_shoulders & np.isfinite(scales) & (scales >= .03)
    if valid.any():
        timeline = np.arange(len(sequence)); known = timeline[valid]
        for coordinate in range(3): origins[:, coordinate] = np.interp(timeline, known, origins[valid, coordinate])
        scales = np.interp(timeline, known, scales[valid])
    else:
        origins[:] = (.5, .5, 0); scales[:] = .25
    detected = sequence[:, :, 3] > 0
    normalized = (sequence[:, :, :3] - origins[:, None, :]) / scales[:, None, None]
    output[:, :, :3][detected] = normalized[detected]
    output[:, :, :3] = np.clip(output[:, :, :3], -6, 6)
    output[:, :, :3][~detected] = 0
    return output


def hand_local(sequence: np.ndarray) -> np.ndarray:
    """Supplement global body coordinates with palm-scaled, wrist-relative hand shape."""
    local = np.zeros((len(sequence), 2 * HAND, 3), dtype=np.float32)
    for hand_index, start in enumerate((POSE, POSE + HAND)):
        hand = sequence[:, start:start + HAND]
        valid_scale = (hand[:, 0, 3] > 0) & (hand[:, 9, 3] > 0)
        scale = np.linalg.norm(hand[:, 9, :2] - hand[:, 0, :2], axis=1)
        valid_scale &= np.isfinite(scale) & (scale >= .04)
        scale = np.where(valid_scale, scale, 1.0)
        values = (hand[:, :, :3] - hand[:, 0:1, :3]) / scale[:, None, None]
        detected = (hand[:, :, 3] > 0) & valid_scale[:, None]
        values[~detected] = 0
        local[:, hand_index * HAND:(hand_index + 1) * HAND] = np.clip(values, -6, 6)
    return local


def motion_trim(sequence: np.ndarray) -> np.ndarray:
    hand_activity = np.any(sequence[:, POSE:, 3] > 0, axis=1)
    activity = hand_activity if hand_activity.any() else np.any(sequence[:, :, 3] > 0, axis=1)
    indices = np.flatnonzero(activity)
    if not len(indices): return sequence
    context = max(1, round(.08 * len(sequence)))
    return sequence[max(0, indices[0] - context):min(len(sequence), indices[-1] + context + 1)]


def resample(sequence: np.ndarray, frames: int) -> np.ndarray:
    if len(sequence) == frames: return sequence.astype(np.float32, copy=True)
    old = np.linspace(0, 1, len(sequence)); new = np.linspace(0, 1, frames)
    result = np.empty((frames,) + sequence.shape[1:], dtype=np.float32)
    flat_source = sequence.reshape(len(sequence), -1); flat_result = result.reshape(frames, -1)
    for feature in range(flat_source.shape[1]): flat_result[:, feature] = np.interp(new, old, flat_source[:, feature])
    if sequence.shape[1:] == (NODES, 4):
        nearest = np.rint(np.linspace(0, len(sequence) - 1, frames)).astype(int)
        present = sequence[nearest, :, 3] > 0
        result[:, :, :3][~present] = 0; result[:, :, 3][~present] = 0
    return result


def preprocess(raw: np.ndarray, frames: int, fixed_trim_bounds: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Prepare one sequence, optionally using frozen reference trim bounds.

    The default path is unchanged for historical V2 experiments.  Selected
    hand-extraction bundles pass bounds computed from the V2 reference hands so
    candidate detection quality cannot silently change the presented segment.
    """
    prepared = shoulder_normalize(raw)
    if fixed_trim_bounds is None:
        prepared = motion_trim(prepared)
    else:
        start, end = fixed_trim_bounds
        if start < 0 or end < start or end >= len(prepared):
            raise ValueError(f"Invalid fixed trim bounds [{start}, {end}] for {len(prepared)} frames")
        prepared = prepared[start:end + 1]
    base = resample(prepared, frames)
    base[:, :, :3][base[:, :, 3] <= 0] = 0
    return base, hand_local(base)


def make_features(base: np.ndarray, local: np.ndarray, config: str) -> np.ndarray:
    parts = [base.reshape(len(base), -1)]
    if "velocity" in config:
        velocity = np.diff(base[:, :, :3], axis=0, prepend=base[0:1, :, :3])
        valid = base[:, :, 3] > 0
        velocity[~valid] = 0
        parts.append(velocity.reshape(len(base), -1))
    if "handlocal" in config: parts.append(local.reshape(len(base), -1))
    return np.concatenate(parts, axis=1).astype(np.float32)


class LandmarkDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], config: str, frames: int = 64, augment: bool = False):
        self.rows, self.config, self.frames, self.augment = rows, config, frames, augment
        column = "landmark_file_bbox20" if config.endswith("bbox20") else "landmark_file_full"
        self.values: list[tuple[np.ndarray, np.ndarray]] = []; self.labels: list[int] = []
        for row in rows:
            with np.load(Path(row[column])) as archive: raw = archive["landmarks"]
            fixed_trim = None
            if row.get("reference_trim_start_frame") not in (None, "") and row.get("reference_trim_end_frame") not in (None, ""):
                active_start = int(row.get("active_start_frame") or 0)
                fixed_trim = (int(row["reference_trim_start_frame"]) - active_start, int(row["reference_trim_end_frame"]) - active_start)
            self.values.append(preprocess(raw, frames, fixed_trim)); self.labels.append(int(row["class_index"]))

    def __len__(self): return len(self.values)

    def __getitem__(self, index: int):
        base, local = (part.copy() for part in self.values[index])
        if self.augment:
            scale = float(np.random.uniform(.88, 1.0)); width = max(2, round(self.frames * scale))
            start = int(np.random.randint(0, self.frames - width + 1)); take = np.rint(np.linspace(start, start + width - 1, self.frames)).astype(int)
            base, local = base[take], local[take]
            if np.random.random() < .5:
                base[:, :, 0] *= -1; local[:, :, 0] *= -1
                for left, right in POSE_SWAP: base[:, [left, right]] = base[:, [right, left]]
                base[:, POSE:POSE + HAND], base[:, POSE + HAND:] = base[:, POSE + HAND:].copy(), base[:, POSE:POSE + HAND].copy()
                local[:, :HAND], local[:, HAND:] = local[:, HAND:].copy(), local[:, :HAND].copy()
            detected = base[:, :, 3] > 0
            noise = np.random.normal(0, .01, base[:, :, :3].shape).astype(np.float32)
            base[:, :, :3] += noise * detected[:, :, None]
            dropout = (np.random.random(detected.shape) < .01) & detected
            base[dropout] = 0
            local[:, :HAND][dropout[:, POSE:POSE + HAND]] = 0
            local[:, HAND:][dropout[:, POSE + HAND:]] = 0
        return torch.from_numpy(make_features(base, local, self.config)), self.labels[index]


class PoseGRU(nn.Module):
    def __init__(self, input_size: int, classes: int):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(input_size, 192), nn.LayerNorm(192), nn.ReLU(), nn.Dropout(.2))
        self.gru = nn.GRU(192, 160, num_layers=2, dropout=.25, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(320, 1)
        self.head = nn.Sequential(nn.LayerNorm(640), nn.Dropout(.4), nn.Linear(640, classes))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.gru(self.embedding(value))
        weights = torch.softmax(self.attention(sequence).squeeze(-1), dim=1)
        attended = torch.sum(sequence * weights[:, :, None], dim=1)
        maximum = sequence.max(dim=1).values
        return self.head(torch.cat((attended, maximum), dim=1))


@torch.no_grad()
def probabilities(model: nn.Module, dataset: LandmarkDataset) -> np.ndarray:
    model.eval(); batches = []
    for values, _ in DataLoader(dataset, batch_size=64): batches.append(torch.softmax(model(values), dim=1))
    return torch.cat(batches).cpu().numpy()


def topk(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    return float(np.mean([label in order for label, order in zip(labels, np.argsort(scores, axis=1)[:, -k:])]))


def macro_f1(scores: np.ndarray, labels: np.ndarray, classes: int) -> float:
    predictions = scores.argmax(1); values = []
    for class_index in range(classes):
        tp = np.sum((labels == class_index) & (predictions == class_index))
        fp = np.sum((labels != class_index) & (predictions == class_index))
        fn = np.sum((labels == class_index) & (predictions != class_index))
        denominator = 2 * tp + fp + fn
        values.append(0 if denominator == 0 else float(2 * tp / denominator))
    return float(np.mean(values))


def wilson(correct: int, total: int) -> list[float]:
    z = 1.96; p = correct / total; denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / denominator
    return [max(0., centre - margin), min(1., centre + margin)]


def metrics(scores: np.ndarray, labels: np.ndarray, classes: int) -> dict[str, object]:
    correct = int(np.sum(scores.argmax(1) == labels)); total = len(labels)
    return {"correct": correct, "total": total, "top1": correct / total,
            "top3": topk(scores, labels, 3), "macro_f1": macro_f1(scores, labels, classes),
            "wilson95": wilson(correct, total)}


def train_run(config: str, seed: int, train_rows, val_rows, classes: int, args) -> dict[str, object]:
    seed_all(seed); checkpoint = args.checkpoint_dir / f"{config}_seed_{seed}.pt"
    history_path = args.output_dir / f"history_{config}_seed_{seed}.csv"
    train_data = LandmarkDataset(train_rows, config, augment=True)
    val_data = LandmarkDataset(val_rows, config)
    input_size = make_features(*val_data.values[0], config).shape[1]
    model = PoseGRU(input_size, classes)
    if checkpoint.exists() and history_path.exists() and not args.force_retrain:
        saved = torch.load(checkpoint, weights_only=True); model.load_state_dict(saved["state"])
        score = probabilities(model, val_data); labels = np.asarray(val_data.labels)
        history = read_csv(history_path)
        return {"config": config, "seed": seed, "input_size": input_size,
                "parameters": sum(p.numel() for p in model.parameters()),
                "best_epoch": int(saved["best_epoch"]), "validation_top1": topk(score, labels, 1),
                "validation_top3": topk(score, labels, 3), "validation_macro_f1": macro_f1(score, labels, classes),
                "epochs_run": len(history), "checkpoint_reused": True}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=5e-4)
    counts = np.bincount(np.asarray(train_data.labels), minlength=classes).astype(np.float32)
    weights = counts.sum() / (classes * counts)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights), label_smoothing=.05)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    val_labels = torch.tensor(val_data.labels); best_loss = float("inf"); best_state = None
    best_epoch = 0; stale = 0; history = []
    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        for values, labels in loader:
            optimizer.zero_grad(set_to_none=True); loss = loss_fn(model(values), labels)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); optimizer.step(); losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(values) for values, _ in DataLoader(val_data, batch_size=64)])
            val_loss = float(loss_fn(logits, val_labels)); val_score = torch.softmax(logits, 1).numpy()
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
                        "val_top1": topk(val_score, val_labels.numpy(), 1)})
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss; best_epoch = epoch; stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else: stale += 1
        if stale >= args.patience: break
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "config": config, "seed": seed, "input_size": input_size,
                "classes": classes, "best_epoch": best_epoch}, checkpoint)
    write_csv(history_path, history); model.load_state_dict(best_state)
    score = probabilities(model, val_data); labels = np.asarray(val_data.labels)
    return {"config": config, "seed": seed, "input_size": input_size,
            "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": best_epoch,
            "validation_top1": topk(score, labels, 1), "validation_top3": topk(score, labels, 3),
            "validation_macro_f1": macro_f1(score, labels, classes), "epochs_run": len(history),
            "checkpoint_reused": False}


def ensemble(config: str, seeds: list[int], rows, classes: int, checkpoint_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    dataset = LandmarkDataset(rows, config); runs = []
    input_size = make_features(*dataset.values[0], config).shape[1]
    for seed in seeds:
        model = PoseGRU(input_size, classes)
        archive = torch.load(checkpoint_dir / f"{config}_seed_{seed}.pt", weights_only=True)
        model.load_state_dict(archive["state"]); runs.append(probabilities(model, dataset))
    return np.mean(runs, axis=0), np.asarray(dataset.labels)


def write_predictions(path: Path, rows, labels, scores, names) -> None:
    output = []
    for row, label, score in zip(rows, labels, scores):
        order = np.argsort(score)[::-1]
        output.append({"sample_id": row["sample_id"], "language": row["language"], "split": row["split"],
                       "true_class": names[label], "predicted_class": names[order[0]], "correct": int(order[0] == label),
                       "confidence": f"{score[order[0]]:.6f}",
                       "top3": ";".join(f"{names[i]}:{score[i]:.4f}" for i in order[:3]),
                       "source": row.get("source", ""), "signer_id": row.get("signer_id", ""),
                       "presenter_group": row.get("presenter_group", ""), "local_video": row["local_video"]})
    write_csv(path, output)


def bootstrap_gap(source_score, source_labels, target_score, target_labels, classes: int) -> dict[str, object]:
    source_prediction, target_prediction = source_score.argmax(1), target_score.argmax(1)
    source_class = np.array([np.mean(source_prediction[source_labels == c] == c) for c in range(classes)])
    target_class = np.array([np.mean(target_prediction[target_labels == c] == c) for c in range(classes)])
    rng = np.random.default_rng(42); draws = rng.integers(0, classes, size=(10_000, classes))
    gaps = (source_class[draws] - target_class[draws]).mean(axis=1)
    return {"unit": "semantic_class", "seed": 42, "iterations": 10_000,
            "estimate": float((source_class - target_class).mean()),
            "ci95": [float(np.quantile(gaps, .025)), float(np.quantile(gaps, .975))]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("baseline/asl_to_signbank_module_v3/metadata/experiment_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("baseline/asl_to_signbank_module_v3/results"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("baseline/asl_to_signbank_module_v3/checkpoints"))
    parser.add_argument("--epochs", type=int, default=120); parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=24); parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--force-retrain", action="store_true", help="Ignore saved checkpoints and train every registered run again.")
    return parser.parse_args()


def main() -> int:
    args = parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(args.manifest); source = [row for row in rows if row["language"] == "ase"]
    target = [row for row in rows if row["language"] == "sls"]
    train_rows = [row for row in source if row["split"] == "train"]
    val_rows = [row for row in source if row["split"] == "val"]
    test_rows = [row for row in source if row["split"] == "test"]
    pairs = sorted({(int(row["class_index"]), row["normalized_gloss"]) for row in rows})
    names = [name for _, name in pairs]; classes = len(names)
    development = []
    for config in CONFIGS:
        result = train_run(config, 42, train_rows, val_rows, classes, args)
        development.append(result); print(json.dumps(result), flush=True)
    write_csv(args.output_dir / "validation_ablation.csv", development)
    order = {name: -index for index, name in enumerate(CONFIGS)}
    selected = max(CONFIGS, key=lambda name: (next(row["validation_top1"] for row in development if row["config"] == name), order[name]))
    final_runs = [next(row for row in development if row["config"] == selected)]
    for seed in (7, 1337):
        result = train_run(selected, seed, train_rows, val_rows, classes, args)
        final_runs.append(result); print(json.dumps(result), flush=True)
    write_csv(args.output_dir / "final_seed_runs.csv", sorted(final_runs, key=lambda row: int(row["seed"])))
    seeds = [7, 42, 1337]
    source_score, source_labels = ensemble(selected, seeds, test_rows, classes, args.checkpoint_dir)
    target_score, target_labels = ensemble(selected, seeds, target, classes, args.checkpoint_dir)
    source_metrics, target_metrics = metrics(source_score, source_labels, classes), metrics(target_score, target_labels, classes)
    source_passed = source_metrics["top1"] >= .70; gap = source_metrics["top1"] - target_metrics["top1"]
    if not source_passed: outcome = "inconclusive_source_model_inadequate"
    elif target_metrics["top1"] >= .80: outcome = "direct_compatibility_strong"
    elif gap >= .15: outcome = "sgsl_adaptation_justified"
    else: outcome = "limited_evidence"
    write_predictions(args.output_dir / "wlasl_test_predictions.csv", test_rows, source_labels, source_score, names)
    write_predictions(args.output_dir / "sgsl_zero_shot_predictions.csv", target, target_labels, target_score, names)
    per_class = []
    for index, name in enumerate(names):
        sm, tm = source_labels == index, target_labels == index
        sa = float(np.mean(source_score.argmax(1)[sm] == index)); ta = float(np.mean(target_score.argmax(1)[tm] == index))
        per_class.append({"class_index": index, "class": name, "wlasl_test_total": int(sm.sum()),
                          "wlasl_test_correct": int(np.sum(source_score.argmax(1)[sm] == index)), "wlasl_test_accuracy": sa,
                          "sgsl_total": int(tm.sum()), "sgsl_correct": int(np.sum(target_score.argmax(1)[tm] == index)),
                          "sgsl_accuracy": ta, "gap": sa - ta})
    write_csv(args.output_dir / "per_class_results.csv", per_class)
    np.savetxt(args.output_dir / "wlasl_confusion_matrix.csv",
               np.array([[np.sum((source_labels == i) & (source_score.argmax(1) == j)) for j in range(classes)] for i in range(classes)], dtype=int), fmt="%d", delimiter=",")
    np.savetxt(args.output_dir / "sgsl_confusion_matrix.csv",
               np.array([[np.sum((target_labels == i) & (target_score.argmax(1) == j)) for j in range(classes)] for i in range(classes)], dtype=int), fmt="%d", delimiter=",")
    summary = {"experiment": "module-scale corrected WLASL-to-SgSL feasibility baseline",
               "classes": names, "random_top1": 1 / classes, "random_top3": 3 / classes,
               "samples": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows), "sgsl": len(target)},
               "development_protocol": "four configurations compared once with seed 42 on WLASL validation only",
               "development_runs": development, "selected_configuration": selected,
               "final_seeds": seeds, "final_runs": final_runs, "wlasl_test": source_metrics,
               "source_gate": {"threshold": .70, "passed": source_passed},
               "sgsl_zero_shot": {**target_metrics, "interpretation": "confirmatory" if source_passed else "exploratory_only"},
               "class_bootstrap_gap": bootstrap_gap(source_score, source_labels, target_score, target_labels, classes),
               "decision": {"outcome": outcome, "gap_percentage_points": 100 * gap,
                            "meaningful_gap": gap >= .15, "registered_rule_applied": True}}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["decision"], indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
