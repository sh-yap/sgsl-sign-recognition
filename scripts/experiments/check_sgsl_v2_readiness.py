#!/usr/bin/env python3
"""Validate the V2 dataset and CUDA runtime without evaluating or training a run."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))

from sgsl_adaptation_common import DEFAULT_CHECKPOINT, DEFAULT_WORK, DETERMINISTIC_CUDNN_ENABLED, SEEDS, seed_all, sha256_file, validate_feature_cache, write_json

OUTPUT = ROOT / "outputs" / "sgsl_adaptation_v2_stride1_posefull"
CHECKPOINT_HASHES = {
    7: "d5a0c87e0537f5d6cac5b2a269bf84f54d3832672c305764c7d2f14598a22d44",
    42: "0e0c4cf7bb98aa41c2229ebe471a69703a45058380012d8159a84ac7d5abe499",
    1337: "418faa48f0b3f4de1e66013e09fc251fb4fda7895bd3f2383ba521c36a59a22f",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--feature-only",
        action="store_true",
        help="Validate a shared feature bundle without requiring private processed videos",
    )
    return parser.parse_args()


def cuda_check() -> dict[str, object]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from scripts.feasibility_baseline.train_module_v3_gru import PoseGRU

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install the pinned CUDA-enabled PyTorch environment")
    device = torch.device("cuda:0")

    def trial():
        seed_all(2026)
        model = PoseGRU(651, 35).to(device)
        values = torch.randn(2, 64, 651, device=device)
        labels = torch.tensor([0, 1], device=device)
        loss = torch.nn.functional.cross_entropy(model(values), labels)
        loss.backward()
        output = torch.cat([loss.detach().reshape(1), next(model.parameters()).grad.detach().flatten()[:32]])
        return output.cpu()

    first = trial(); second = trial()
    if not torch.equal(first, second):
        raise RuntimeError("Repeated deterministic CUDA trials produced different values")
    return {
        "available": True,
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_expected_enabled": DETERMINISTIC_CUDNN_ENABLED,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_repeat_equal": True,
    }


def checkpoint_report(base: Path) -> dict[str, object]:
    report = {}
    for seed in SEEDS:
        path = base.with_name(base.name.replace("_seed_42", f"_seed_{seed}"))
        if not path.exists():
            raise FileNotFoundError(f"Missing seed-specific checkpoint: {path}")
        digest = sha256_file(path)
        if digest != CHECKPOINT_HASHES[seed]:
            raise ValueError(f"Checkpoint hash mismatch for seed {seed}: {digest}")
        report[str(seed)] = {"path": str(path.resolve()), "sha256": digest}
    return report


def main() -> int:
    args = parse_args()
    verify_sources = not args.feature_only
    first_validation, first_identity = validate_feature_cache(
        args.work_dir, 864, 1, "full", verify_source_hashes=verify_sources
    )
    second_validation, second_identity = validate_feature_cache(
        args.work_dir, 864, 1, "full", verify_source_hashes=verify_sources
    )
    if first_identity != second_identity:
        raise RuntimeError("Dataset fingerprint changed across repeated validation")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    existing_runs = list(args.output_dir.rglob("complete.json"))
    if existing_runs:
        raise ValueError(f"V2 output directory already contains {len(existing_runs)} completed runs")
    jobs = 3 * 2 * 8 * 3
    if jobs != 144:
        raise AssertionError(f"Expected 144 jobs, found {jobs}")
    command = "python scripts/experiments/run_sgsl_experiments.py --work-dir dataset/features/sgsl_adaptation_v2_stride1_posefull --output-dir outputs/sgsl_adaptation_v2_stride1_posefull --experiments zero_shot scratch finetune --finetune-variants ft0_current --view-regimes front all_views --folds 1 2 3 4 5 6 7 8 --seeds 7 42 1337 --epochs 120 --patience 18 --device cuda"
    if args.feature_only:
        command += " --feature-only"
    report = {
        "ready": True,
        "experiments_started": False,
        "work_dir": str(args.work_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "output_artifact_counts": {
            "files": len(list(args.output_dir.rglob("*.*"))),
            "complete_json": len(existing_runs),
        },
        "dataset_validation": first_validation,
        "repeated_dataset_fingerprint_stable": True,
        "source_hashes_reverified": verify_sources,
        "dataset_identity": first_identity,
        "cuda": cuda_check(),
        "checkpoints": checkpoint_report(args.checkpoint),
        "matrix_jobs": jobs,
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "environment_activation_command": r".\.venv-cuda126\Scripts\Activate.ps1",
        "experiment_configuration": {
            "experiments": ["zero_shot", "scratch", "finetune"],
            "view_regimes": ["front", "all_views"],
            "folds": list(range(1, 9)),
            "seeds": list(SEEDS),
            "model_input_frames": 64,
            "epochs": 120,
            "patience": 18,
            "device": "cuda",
        },
        "pipeline_sha256": {
            path.name: sha256_file(path)
            for path in (
                ROOT / "scripts" / "experiments" / "sgsl_adaptation_common.py",
                ROOT / "scripts" / "data" / "prepare_sgsl_dataset.py",
                ROOT / "scripts" / "experiments" / "train_sgsl_adaptation.py",
                ROOT / "scripts" / "experiments" / "run_sgsl_experiments.py",
                ROOT / "scripts" / "experiments" / "check_sgsl_v2_readiness.py",
            )
        },
        "requirements_cuda_sha256": sha256_file(ROOT / "requirements-cuda.txt"),
        "manual_rerun_command": command,
    }
    write_json(args.work_dir / "readiness_report.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
