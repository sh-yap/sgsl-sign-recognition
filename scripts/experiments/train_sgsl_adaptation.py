#!/usr/bin/env python3
"""Train/evaluate one fold of the SgSL adaptation study.

Examples:
  python scripts/experiments/train_sgsl_adaptation.py --experiment zero_shot --fold 1 --seed 42
  python scripts/experiments/train_sgsl_adaptation.py --experiment scratch --fold 1 --seed 42
  python scripts/experiments/train_sgsl_adaptation.py --experiment finetune --fold 1 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgsl_adaptation_common import DEFAULT_CHECKPOINT, DEFAULT_WORK, DETERMINISTIC_CUDNN_ENABLED, SEEDS, classification_metrics, import_baseline, label_vocabulary, load_rows_for_fold, prepare_active_landmark_caches, read_csv, read_feature_archive, seed_all, sha256_file, sha256_value, write_csv, write_json

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
BASELINE = import_baseline()
import view_augmentation
from view_augmentation import ViewAugmentedDataset, augmentation_enabled, validate_dropout_settings, validate_rotation_settings
CONFIG = "coords_velocity_handlocal_bbox20"
FRAMES = 64
DEFAULT_OUTPUT = ROOT / "outputs" / "sgsl_adaptation_v2_stride1_posefull"


@dataclass(frozen=True)
class FinetuneVariant:
    name: str
    reset_classifier: bool
    freeze_epochs: int
    backbone_learning_rate: float
    classifier_learning_rate: float
    # Camera-angle augmentation (see view_augmentation.py). Defaults are "off",
    # so FT0-FT3 behave exactly as before.
    rotation_max_degrees: float = 0.0
    rotation_probability: float = 0.0
    # Hand-occlusion augmentation: share of training clips whose hands are
    # hidden for short stretches (see view_augmentation.drop_hand_stretches).
    hand_dropout_probability: float = 0.0


FINETUNE_VARIANTS = {
    "ft0_current": FinetuneVariant("ft0_current", False, 5, 7e-5, 7e-5),
    "ft1_head_reset": FinetuneVariant("ft1_head_reset", True, 5, 7e-5, 7e-5),
    "ft2_immediate": FinetuneVariant("ft2_immediate", False, 0, 2e-4, 2e-4),
    "ft3_discriminative": FinetuneVariant("ft3_discriminative", True, 0, 1e-4, 7e-4),
    # FT2's exact recipe + random camera rotation on training clips only.
    # Rotating front clips best matches the real side clips at about -45 deg
    # (left) and +55 deg (right), so angles up to 60 deg are sampled. Only half
    # the clips are rotated, so the model still sees unrotated data too.
    "ft2_rotation_aug": FinetuneVariant("ft2_rotation_aug", False, 0, 2e-4, 2e-4, rotation_max_degrees=60.0, rotation_probability=0.5),
    # FT2's exact recipe + hidden-hand stretches on training clips only.
    # Side views mainly lose hands (both visible in 34% of left-view frames vs
    # 58% front), so half the clips get side-view-like hand occlusion.
    "ft2_hand_dropout": FinetuneVariant("ft2_hand_dropout", False, 0, 2e-4, 2e-4, hand_dropout_probability=0.5),
}
NEW_FINETUNE_VARIANTS = ("ft1_head_reset", "ft2_immediate", "ft3_discriminative")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("zero_shot", "scratch", "finetune"), required=True)
    parser.add_argument("--fold", type=int, choices=range(1, 9), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--view-regime", choices=("front", "all_views"), default="front")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--finetune-variant", choices=tuple(FINETUNE_VARIANTS), default="ft0_current")
    parser.add_argument("--freeze-epochs", type=int, default=None, help="Legacy override; prefer --finetune-variant")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--finetune-learning-rate", type=float, default=None, help="Legacy global fine-tuning LR override")
    parser.add_argument("--backbone-learning-rate", type=float, default=None)
    parser.add_argument("--classifier-learning-rate", type=float, default=None)
    parser.add_argument("--device", default="cuda", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def device_for(requested: str):
    import torch
    if requested == "cuda" and not torch.cuda.is_available(): raise RuntimeError("--device cuda requested but CUDA is unavailable")
    return torch.device("cuda" if requested == "cuda" or requested == "auto" and torch.cuda.is_available() else "cpu")


def load_checkpoint(model, path: Path, device):
    import torch
    if not path.exists(): raise FileNotFoundError(f"Checkpoint not found: {path}")
    archive = torch.load(path, map_location=device, weights_only=False)
    state = archive.get("state", archive)
    model.load_state_dict(state, strict=True)
    return archive


def source_checkpoint(path: Path, seed: int) -> Path:
    candidate = path.with_name(path.name.replace("_seed_42", f"_seed_{seed}"))
    if not candidate.exists():
        raise FileNotFoundError(f"Exact seed-specific ASL checkpoint not found: {candidate}")
    return candidate


def active_cache_rows(rows, work_dir):
    return prepare_active_landmark_caches(rows, Path(work_dir), force=False)


def resolve_finetune_variant(args) -> FinetuneVariant:
    """Resolve the registered variant and optional legacy overrides."""
    base = FINETUNE_VARIANTS[args.finetune_variant]
    freeze_epochs = base.freeze_epochs if args.freeze_epochs is None else args.freeze_epochs
    backbone_lr = base.backbone_learning_rate if args.backbone_learning_rate is None else args.backbone_learning_rate
    classifier_lr = base.classifier_learning_rate if args.classifier_learning_rate is None else args.classifier_learning_rate
    if args.finetune_learning_rate is not None:
        backbone_lr = classifier_lr = args.finetune_learning_rate
    if freeze_epochs < 0:
        raise ValueError("freeze_epochs must be non-negative")
    if backbone_lr <= 0 or classifier_lr <= 0:
        raise ValueError("fine-tuning learning rates must be positive")
    validate_rotation_settings(base.rotation_max_degrees, base.rotation_probability)
    validate_dropout_settings(base.hand_dropout_probability)
    # replace() keeps every other field (including the rotation settings) from
    # the registered variant, so new fields can never be silently dropped.
    return replace(base, freeze_epochs=freeze_epochs, backbone_learning_rate=backbone_lr, classifier_learning_rate=classifier_lr)


def reset_classifier(model, seed: int) -> None:
    """Reset only the final Linear classifier without perturbing global RNG state."""
    import torch
    classifier = model.head[2]
    if not isinstance(classifier, torch.nn.Linear):
        raise TypeError("Expected model.head[2] to be the final Linear classifier")
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        if cuda_devices:
            torch.cuda.manual_seed_all(seed)
        classifier.reset_parameters()


def set_backbone_trainable(model, trainable: bool) -> None:
    """Freeze/unfreeze embedding, GRU, and attention while leaving the head trainable."""
    for name, parameter in model.named_parameters():
        if name.startswith(("embedding", "gru", "attention")):
            parameter.requires_grad = trainable
        else:
            parameter.requires_grad = True


def optimizer_parameter_groups(model, mode: str, variant: FinetuneVariant, scratch_learning_rate: float):
    """Return AdamW parameter groups and validate complete, disjoint coverage."""
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if mode != "finetune":
        groups = [{"params": trainable, "lr": scratch_learning_rate}]
    elif variant.backbone_learning_rate == variant.classifier_learning_rate:
        groups = [{"params": trainable, "lr": variant.backbone_learning_rate}]
    else:
        classifier_parameters = list(model.head[2].parameters())
        classifier_ids = {id(parameter) for parameter in classifier_parameters}
        backbone_parameters = [parameter for parameter in trainable if id(parameter) not in classifier_ids]
        groups = [
            {"params": backbone_parameters, "lr": variant.backbone_learning_rate},
            {"params": classifier_parameters, "lr": variant.classifier_learning_rate},
        ]
    group_ids = [id(parameter) for group in groups for parameter in group["params"]]
    trainable_ids = [id(parameter) for parameter in trainable]
    if len(group_ids) != len(set(group_ids)) or set(group_ids) != set(trainable_ids):
        raise AssertionError("Optimizer groups must be disjoint and cover every trainable parameter")
    if any(not group["params"] for group in groups):
        raise AssertionError("Optimizer parameter groups may not be empty")
    return groups


def make_optimizer(model, mode: str, variant: FinetuneVariant, scratch_learning_rate: float):
    import torch
    return torch.optim.AdamW(optimizer_parameter_groups(model, mode, variant, scratch_learning_rate), weight_decay=5e-4)


def make_datasets(train_rows, validation_rows, test_rows, work_dir, variant: FinetuneVariant | None = None):
    train_rows = active_cache_rows(train_rows, work_dir)
    validation_rows = active_cache_rows(validation_rows, work_dir)
    test_rows = active_cache_rows(test_rows, work_dir)
    if augmentation_enabled(variant):
        # Side-view augmentation is added to the TRAINING split only.
        train = ViewAugmentedDataset(train_rows, CONFIG, frames=FRAMES, rotation_max_degrees=variant.rotation_max_degrees, rotation_probability=variant.rotation_probability, dropout_probability=variant.hand_dropout_probability)
    else:
        train = BASELINE.LandmarkDataset(train_rows, CONFIG, frames=FRAMES, augment=True)
    # Validation and test are always the plain, un-augmented baseline dataset.
    validation = BASELINE.LandmarkDataset(validation_rows, CONFIG, frames=FRAMES, augment=False)
    test = BASELINE.LandmarkDataset(test_rows, CONFIG, frames=FRAMES, augment=False)
    input_size = BASELINE.make_features(*validation.values[0], CONFIG).shape[1]
    return train, validation, test, input_size


def predict(model, dataset, device, batch_size=64):
    import torch
    model.eval(); scores = []
    with torch.no_grad():
        for values, _ in torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
            scores.append(torch.softmax(model(values.to(device)), dim=1).cpu().numpy())
    return np.concatenate(scores, axis=0)


def train_model(mode, model, train_data, validation_data, classes, device, args):
    import torch
    seed_all(args.seed)
    model.to(device)
    variant = resolve_finetune_variant(args) if mode == "finetune" else None
    if mode == "finetune":
        set_backbone_trainable(model, variant.freeze_epochs == 0)
    else:
        for parameter in model.parameters():
            parameter.requires_grad = True
    optimizer = make_optimizer(model, mode, variant, args.learning_rate) if mode == "finetune" else make_optimizer(model, mode, FINETUNE_VARIANTS["ft0_current"], args.learning_rate)
    counts = np.bincount(np.asarray(train_data.labels), minlength=classes).astype(np.float32)
    weights = np.divide(counts.sum(), classes * counts, out=np.zeros_like(counts), where=counts > 0)
    weights[weights == 0] = 1.0
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device), label_smoothing=.05)
    loader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed), num_workers=0)
    validation_loader = torch.utils.data.DataLoader(validation_data, batch_size=64, shuffle=False, num_workers=0)
    best_state = None; best_metric = -1.0; best_epoch = 0; stale = 0; history = []
    for epoch in range(1, args.epochs + 1):
        if mode == "finetune" and epoch == variant.freeze_epochs + 1 and variant.freeze_epochs > 0:
            set_backbone_trainable(model, True)
            optimizer = make_optimizer(model, mode, variant, args.learning_rate)
        model.train(); losses = []
        for values, labels in loader:
            values, labels = values.to(device), labels.to(device); optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(values), labels); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); optimizer.step(); losses.append(float(loss.detach().cpu()))
        model.eval(); val_logits, val_labels = [], []
        with torch.no_grad():
            for values, labels in validation_loader:
                val_logits.append(model(values.to(device)).cpu()); val_labels.append(labels)
        logits = torch.cat(val_logits).numpy(); labels = torch.cat(val_labels).numpy(); scores = np.exp(logits - logits.max(axis=1, keepdims=True)); scores /= scores.sum(axis=1, keepdims=True)
        val_metrics = classification_metrics(scores, labels, classes)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_top1": val_metrics["top1"], "validation_top3": val_metrics["top3"], "validation_macro_f1": val_metrics["macro_f1"]}; history.append(row)
        metric = float(val_metrics["macro_f1"])
        if metric > best_metric + 1e-7:
            best_metric, best_epoch, stale = metric, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else: stale += 1
        if stale >= args.patience: break
    if best_state is None: raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state); return history, best_epoch, best_metric


def save_predictions(path: Path, rows, labels, scores, names):
    predictions = scores.argmax(axis=1); output = []
    for row, label, score, prediction in zip(rows, labels, scores, predictions):
        order = np.argsort(score)[::-1]
        output.append({"sample_id": row["sample_id"], "signer": row["signer"], "source_recording_id": row["source_recording_id"], "view": row["view"], "variant": row.get("variant", ""), "true_class": names[int(label)], "predicted_class": names[int(prediction)], "correct": int(label == prediction), "confidence": f"{float(score[prediction]):.8f}", "top3": ";".join(f"{names[i]}:{score[i]:.6f}" for i in order[:3])})
    write_csv(path, output)


def load_dataset_identity(work_dir: Path) -> dict[str, object]:
    identity_path = work_dir / "dataset_fingerprint.json"
    if not identity_path.exists():
        raise FileNotFoundError(f"Missing validated dataset fingerprint: {identity_path}")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    manifest = work_dir / "derived_manifest.csv"
    splits = work_dir / "loso_splits.csv"
    if sha256_file(manifest) != identity.get("derived_manifest_sha256"):
        raise ValueError("Derived manifest changed after feature validation")
    if sha256_file(splits) != identity.get("loso_splits_sha256"):
        raise ValueError("LOSO splits changed after feature validation")
    return identity


def code_hashes() -> dict[str, str]:
    files = (
        Path(__file__),
        Path(__file__).with_name("sgsl_adaptation_common.py"),
        Path(BASELINE.__file__),
        # The augmentation code and its DROPOUT_* settings change training, so
        # editing that file must also invalidate saved runs.
        Path(view_augmentation.__file__),
    )
    return {path.name: sha256_file(path) for path in files}


def make_run_configuration(args, identity: dict[str, object], device, checkpoint: Path | None, torch) -> dict[str, object]:
    variant = resolve_finetune_variant(args) if args.experiment == "finetune" else None
    names = label_vocabulary()
    return {
        "dataset_fingerprint": identity["dataset_fingerprint"],
        "derived_manifest_sha256": identity["derived_manifest_sha256"],
        "loso_splits_sha256": identity["loso_splits_sha256"],
        "feature_configuration": identity["feature_configuration"],
        "target_frames": FRAMES,
        "feature_set": CONFIG,
        "model_architecture": "PoseGRU_v3_192xBiGRU160x2_attention",
        "experiment": args.experiment,
        "finetune_variant": variant.name if variant else None,
        "reset_classifier": variant.reset_classifier if variant else False,
        "classifier_initialization_seed": args.seed if variant and variant.reset_classifier else None,
        "view_regime": args.view_regime,
        "fold": args.fold,
        "seed": args.seed,
        "epochs": args.epochs,
        "patience": args.patience,
        "freeze_epochs": variant.freeze_epochs if variant else None,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "finetune_learning_rate": args.finetune_learning_rate,
        "backbone_learning_rate": variant.backbone_learning_rate if variant else None,
        "classifier_learning_rate": variant.classifier_learning_rate if variant else None,
        # Part of the fingerprint, so a saved run is never reused for
        # different rotation settings.
        "rotation_max_degrees": variant.rotation_max_degrees if variant else 0.0,
        "rotation_probability": variant.rotation_probability if variant else 0.0,
        "hand_dropout_probability": variant.hand_dropout_probability if variant else 0.0,
        "label_vocabulary_sha256": sha256_value({"labels": names}),
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cudnn_enabled": DETERMINISTIC_CUDNN_ENABLED,
        "deterministic_algorithms": True,
        "cublas_workspace_config": ":4096:8",
        "source_checkpoint": str(checkpoint.resolve()) if checkpoint else None,
        "source_checkpoint_sha256": sha256_file(checkpoint) if checkpoint else None,
        "code_sha256": code_hashes(),
    }


def validate_completed_run(run_dir: Path, result: dict[str, object], expected_fingerprint: str, args) -> None:
    errors: list[str] = []
    if result.get("run_fingerprint") != expected_fingerprint:
        errors.append("run fingerprint differs from the requested configuration")
    for name in ("metrics.json", "test_predictions.csv", "history.csv"):
        if not (run_dir / name).exists():
            errors.append(f"missing {name}")
    if args.experiment != "zero_shot" and not (run_dir / "best.pt").exists():
        errors.append("missing best.pt")
    history_path = run_dir / "history.csv"
    history = read_csv(history_path) if history_path.exists() and history_path.stat().st_size else []
    if args.experiment == "zero_shot" and history:
        errors.append("zero-shot run unexpectedly has a training history")
    if args.experiment != "zero_shot":
        minimum_epochs = min(args.epochs, args.patience + 1)
        if len(history) < minimum_epochs:
            errors.append(f"training history has {len(history)} rows; expected at least {minimum_epochs}")
        best_epoch = int(result.get("best_epoch", 0))
        if best_epoch < 1 or best_epoch > len(history):
            errors.append(f"best_epoch {best_epoch} is outside the training history")
    if errors:
        raise ValueError(f"Invalid completed run at {run_dir}: " + "; ".join(errors))


def run(args) -> dict[str, object]:
    import torch
    manifest = args.work_dir / "derived_manifest.csv"; splits = args.work_dir / "loso_splits.csv"
    if not manifest.exists() or not splits.exists(): raise FileNotFoundError("Run prepare_sgsl_dataset.py first")
    identity = load_dataset_identity(args.work_dir)
    device = device_for(args.device)
    source_path = source_checkpoint(args.checkpoint, args.seed) if args.experiment in {"zero_shot", "finetune"} else None
    run_key = args.finetune_variant if args.experiment == "finetune" else args.experiment
    run_dir = args.output_dir / run_key / args.view_regime / f"fold_{args.fold:02d}" / f"seed_{args.seed}"; run_dir.mkdir(parents=True, exist_ok=True)
    complete = run_dir / "complete.json"
    run_configuration = make_run_configuration(args, identity, device, source_path, torch)
    run_fingerprint = sha256_value(run_configuration)
    if complete.exists() and not args.force:
        result = json.loads(complete.read_text(encoding="utf-8"))
        validate_completed_run(run_dir, result, run_fingerprint, args)
        return result
    split_rows = read_csv(splits); train_rows, validation_rows, test_rows = load_rows_for_fold(split_rows, args.fold, args.view_regime)
    variant = resolve_finetune_variant(args) if args.experiment == "finetune" else None
    names = label_vocabulary(); classes = len(names); train_data, validation_data, test_data, input_size = make_datasets(train_rows, validation_rows, test_rows, args.work_dir, variant)
    # Place every model on the selected device before either loading a
    # checkpoint or entering evaluation/training.  Previously train_model()
    # moved scratch/fine-tune models, but zero-shot bypassed that function and
    # left its parameters on CPU while prediction batches were on CUDA.
    seed_all(args.seed); model = BASELINE.PoseGRU(input_size, classes).to(device)
    if args.experiment == "zero_shot":
        archive = load_checkpoint(model, source_path, device); history, best_epoch = [], int(archive.get("best_epoch", 0)); best_metric = None
    else:
        history = []; best_epoch = 0; best_metric = None
        if args.experiment == "finetune":
            load_checkpoint(model, source_path, device)
            variant = resolve_finetune_variant(args)
            if variant.reset_classifier:
                reset_classifier(model, args.seed)
        history, best_epoch, best_metric = train_model(args.experiment, model, train_data, validation_data, classes, device, args)
        torch.save({"state": model.state_dict(), "experiment": args.experiment, "finetune_variant": args.finetune_variant if args.experiment == "finetune" else None, "view_regime": args.view_regime, "fold": args.fold, "seed": args.seed, "classes": classes, "class_names": names, "input_size": input_size, "feature_version": identity["feature_configuration"]["feature_version"], "dataset_fingerprint": identity["dataset_fingerprint"], "run_fingerprint": run_fingerprint, "best_epoch": best_epoch}, run_dir / "best.pt")
    test_scores = predict(model, test_data, device); test_labels = np.asarray(test_data.labels); metrics = classification_metrics(test_scores, test_labels, classes)
    metrics["by_view"] = {view: classification_metrics(test_scores[np.asarray([row["view"] == view for row in test_rows])], test_labels[np.asarray([row["view"] == view for row in test_rows])], classes) for view in sorted({row["view"] for row in test_rows})}
    metrics["by_signer"] = {signer: classification_metrics(test_scores[np.asarray([row["signer"] == signer for row in test_rows])], test_labels[np.asarray([row["signer"] == signer for row in test_rows])], classes) for signer in sorted({row["signer"] for row in test_rows})}
    save_predictions(run_dir / "test_predictions.csv", test_rows, test_labels, test_scores, names)
    write_csv(run_dir / "history.csv", history)
    write_json(run_dir / "metrics.json", metrics)
    result = {"complete": True, "experiment": args.experiment, "finetune_variant": args.finetune_variant if args.experiment == "finetune" else None, "view_regime": args.view_regime, "fold": args.fold, "seed": args.seed, "test_signer": test_rows[0]["test_signer"], "validation_signer": validation_rows[0]["validation_signer"], "train_samples": len(train_rows), "validation_samples": len(validation_rows), "test_samples": len(test_rows), "device": str(device), "checkpoint": str(source_path) if args.experiment == "zero_shot" else str(run_dir / "best.pt"), "source_checkpoint": str(source_path) if source_path else None, "best_epoch": best_epoch, "best_validation_macro_f1": best_metric, "metrics": metrics, "feature_version": identity["feature_configuration"]["feature_version"], "dataset_fingerprint": identity["dataset_fingerprint"], "run_configuration": run_configuration, "run_fingerprint": run_fingerprint, "python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda}
    validate_completed_run(run_dir, result, run_fingerprint, args)
    write_json(complete, result); return result


def main() -> int:
    args = parse_args(); result = run(args); print(json.dumps({key: result[key] for key in ("experiment", "view_regime", "fold", "seed", "metrics")}, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
