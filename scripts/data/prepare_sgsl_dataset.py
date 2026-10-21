#!/usr/bin/env python3
"""Validate, landmark-extract and split the processed SgSL dataset."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from sgsl_adaptation_common import DEFAULT_MANIFEST, DEFAULT_WORK, POSE_MODELS, build_derived_manifest, make_loso_splits, prepare_active_landmark_caches, validate_feature_cache, validate_processed_manifest, write_dataset_identity, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--expected-clips", type=int, default=864)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--pose-model", choices=tuple(POSE_MODELS), default="full")
    parser.add_argument("--force", action="store_true", help="Re-extract existing landmark caches")
    parser.add_argument("--validate-only", action="store_true", help="Validate videos and manifest without MediaPipe extraction")
    parser.add_argument(
        "--validate-features-only",
        action="store_true",
        help="Validate a portable feature bundle without requiring the private source videos",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.validate_only and args.validate_features_only:
        raise ValueError("Choose only one of --validate-only and --validate-features-only")
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be at least 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.validate_features_only:
        report, identity = validate_feature_cache(
            args.output_dir,
            args.expected_clips,
            args.frame_stride,
            args.pose_model,
            verify_source_hashes=False,
        )
        write_json(args.output_dir / "feature_validation.json", report)
        print(f"validated {report['samples']} portable feature caches")
        print("source videos were not required or re-hashed")
        print(f"dataset fingerprint: {identity['dataset_fingerprint']}")
        return 0
    rows, validation = validate_processed_manifest(args.manifest, args.expected_clips)
    write_json(args.output_dir / "manifest_validation.json", validation)
    print(f"validated {len(rows)} clips / {validation['recordings']} recordings")
    if args.validate_only:
        return 0
    derived, preparation = build_derived_manifest(rows, args.output_dir, args.force, args.frame_stride, args.pose_model)
    if preparation["failures"]:
        print(f"landmark extraction failed for {len(preparation['failures'])} clips", file=sys.stderr)
        return 2
    make_loso_splits(derived, args.output_dir)
    write_dataset_identity(args.output_dir, derived)
    prepare_active_landmark_caches(derived, args.output_dir, force=args.force)
    feature_validation, identity = validate_feature_cache(args.output_dir, args.expected_clips, args.frame_stride, args.pose_model)
    write_json(args.output_dir / "feature_validation.json", feature_validation)
    print(f"prepared {len(derived)} landmark sequences")
    print(f"prepared {feature_validation['active_landmark_validation']['samples']} active-landmark caches")
    print(f"splits: {args.output_dir / 'loso_splits.csv'}")
    print(f"dataset fingerprint: {identity['dataset_fingerprint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
