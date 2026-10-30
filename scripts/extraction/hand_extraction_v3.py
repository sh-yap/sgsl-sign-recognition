#!/usr/bin/env python3
"""Audit, prepare, and validate the selected hand extraction configuration.

Stages are deliberately explicit:

``audit``
    Summarise raw/interpolated/final-input hand availability in the frozen V2
    bundle and join existing out-of-fold predictions when available.
``pilot``
    Select 96 stratified clips and extract A--D with fixed V2 body landmarks
    and active intervals.
``prepare-selected``
    Extract all 864 clips with the explicitly selected configuration D.
``preflight``
    Validate the selected bundle, data loading, GPU inference-only smoke, and
    the exact handoff matrix as dry-runs. It never invokes an optimizer.

The implementation intentionally performs no hand crops, smoothing, gap-filling
or assignment correction during candidate extraction. Existing V2 active
intervals and body landmarks are copied as the reference of record.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from sgsl_adaptation_common import (  # noqa: E402
    DEFAULT_WORK,
    HAND_MODEL,
    ACTIVE_CACHE_VERSION,
    active_cache_path,
    compute_dataset_identity,
    feature_configuration,
    landmark_cache_path,
    make_loso_splits,
    prepare_active_landmark_caches,
    read_csv,
    read_feature_archive,
    sha256_array,
    sha256_file,
    validate_feature_cache,
    write_csv,
    write_dataset_identity,
    write_json,
)

V2_WORK = ROOT / "dataset" / "features" / "sgsl_adaptation_v2_stride1_posefull"
DEFAULT_OUTPUT = ROOT / "outputs" / "hand_extraction_v3"
SELECTED_WORK = ROOT / "dataset" / "features" / "sgsl_hand_extraction_v3_selected"
EXPECTED_CLIPS = 864
PILOT_SIZE = 96
SELECTION_SEED = 42
CONFIGS = {
    "A": {"name": "reproduced_control", "max_width": 320, "mode": "IMAGE"},
    "B": {"name": "resolution", "max_width": 640, "mode": "IMAGE"},
    "C": {"name": "tracking", "max_width": 320, "mode": "VIDEO"},
    "D": {"name": "combined", "max_width": 640, "mode": "VIDEO"},
}
SELECTED_CONFIGURATION = "D"


def config_descriptor(letter: str) -> dict[str, object]:
    if letter not in CONFIGS:
        raise ValueError(f"Unknown extraction configuration {letter!r}")
    item = CONFIGS[letter]
    return {
        "version": "sgsl_hand_extraction_v3",
        "configuration": letter,
        "name": item["name"],
        "max_hand_input_width": item["max_width"],
        "detector_mode": item["mode"],
        "hand_model_filename": HAND_MODEL["filename"],
        "hand_model_sha256": HAND_MODEL["sha256"],
        "min_hand_detection_confidence": 0.30,
        "min_hand_presence_confidence": 0.30,
        "min_tracking_confidence": 0.30,
        "num_hands": 2,
        "coordinate_convention": "MediaPipe normalized x_y_z; visibility 1 for detected hand landmarks",
        "handedness_assignment": "existing display-name then index fallback",
        "video_timestamp_policy": "PTS milliseconds, corrected to strictly increasing integers",
        "active_interval_source": "V2 reference active_start_frame/active_end_frame, inclusive and fixed",
        "body_landmark_source": "V2 raw cache copied unchanged",
        "frame_stride": 1,
        "code_sha256": sha256_file(Path(__file__)),
    }


def _jsonable(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_atomic_npz(path: Path, landmarks: np.ndarray, metadata: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    serialised = {}
    for key, value in metadata.items():
        value = _jsonable(value)
        # NPZ metadata must stay pickle-free.  Structured provenance is stored
        # as canonical JSON and decoded by validators, never as an object array.
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, sort_keys=True, separators=(",", ":"))
        serialised[key] = value
    np.savez_compressed(temporary, landmarks=landmarks, **serialised)
    # np.savez appends .npz when the temporary name lacks it.
    generated = Path(str(temporary) + ".npz")
    generated.replace(path)


def _resolve_video(row: dict[str, str]) -> Path:
    path = Path(row.get("output_path") or row.get("source_path", ""))
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _max_run(mask: np.ndarray) -> int:
    best = current = 0
    for value in mask.tolist():
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def hand_quality(raw: np.ndarray, start: int, end: int, fps: float) -> dict[str, object]:
    """Compute raw/interpolated/final-input diagnostics, never calling raw hits interpolated hits."""
    from sgsl_adaptation_common import import_baseline
    baseline = import_baseline()
    interpolate_short_gaps, preprocess = baseline.interpolate_short_gaps, baseline.preprocess

    clip = np.asarray(raw[max(0, start) : min(len(raw), end + 1)], dtype=np.float32)
    visible = clip[:, 33:, 3] > 0 if len(clip) else np.zeros((0, 42), dtype=bool)
    output: dict[str, object] = {"raw_frames": int(len(clip)), "reference_active_start": int(start), "reference_active_end": int(end)}
    side_masks = {}
    for side, offset in (("left", 0), ("right", 21)):
        mask = visible[:, offset : offset + 21].any(axis=1) if len(clip) else np.zeros(0, dtype=bool)
        side_masks[side] = mask
        missing = ~mask
        wrist = clip[:, 33 + offset, :3] if len(clip) else np.zeros((0, 3), dtype=np.float32)
        jumps = np.linalg.norm(np.diff(wrist, axis=0), axis=1) if len(wrist) > 1 else np.zeros(0)
        discontinuities = int(np.sum((jumps > 0.25) & mask[1:] & mask[:-1]))
        output.update({
            f"{side}_raw_detection_rate": float(mask.mean()) if len(mask) else 0.0,
            f"{side}_raw_missing_rate": float(missing.mean()) if len(mask) else 1.0,
            f"{side}_max_missing_frames": int(_max_run(missing)),
            f"{side}_max_missing_ms": float(_max_run(missing) * 1000.0 / fps) if fps else None,
            f"{side}_suspected_assignment_switches": discontinuities,
            f"{side}_wrist_discontinuities": discontinuities,
        })
    output["both_raw_detection_rate"] = float(np.mean(side_masks["left"] & side_masks["right"])) if len(clip) else 0.0
    interpolated = interpolate_short_gaps(clip.copy(), maximum_gap=5) if len(clip) else clip.copy()
    interpolated_visible = interpolated[:, 33:, 3] > 0 if len(interpolated) else np.zeros((0, 42), dtype=bool)
    output["interpolated_hand_local_availability"] = float(interpolated_visible.any(axis=1).mean()) if len(interpolated) else 0.0
    if len(clip):
        final, _ = preprocess(clip, 64)
        final_visible = final[:, 33:, 3] > 0
        output["final_64_frames"] = int(len(final))
        output["final_64_hand_local_availability"] = float(final_visible.any(axis=1).mean())
        output["final_64_left_availability"] = float(final_visible[:, :21].any(axis=1).mean())
        output["final_64_right_availability"] = float(final_visible[:, 21:].any(axis=1).mean())
    else:
        output.update({"final_64_frames": 0, "final_64_hand_local_availability": 0.0, "final_64_left_availability": 0.0, "final_64_right_availability": 0.0})
    return output


def _load_predictions(root: Path) -> dict[str, dict[str, float]]:
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    for path in root.rglob("*predictions*.csv"):
        try:
            rows = read_csv(path)
        except Exception:
            continue
        for row in rows:
            sample = row.get("sample_id")
            if not sample or row.get("correct") is None:
                continue
            try:
                grouped[sample].append(float(row["correct"]))
            except ValueError:
                continue
    return {sample: {"oof_mean_correct": float(np.mean(values)), "oof_prediction_rows": len(values)} for sample, values in grouped.items()}


def stage_audit(args: argparse.Namespace) -> int:
    rows = read_csv(V2_WORK / "derived_manifest.csv")
    if len(rows) != EXPECTED_CLIPS:
        raise ValueError(f"Expected {EXPECTED_CLIPS} V2 rows, found {len(rows)}")
    predictions = _load_predictions(args.prediction_root)
    audit_rows = []
    for index, row in enumerate(rows, 1):
        raw_path = landmark_cache_path(row, V2_WORK)
        raw, metadata = read_feature_archive(raw_path)
        metrics = hand_quality(raw, int(row["active_start_frame"]), int(row["active_end_frame"]), float(row.get("source_fps") or metadata.get("source_fps") or 30.0))
        metrics.update({"sample_id": row["sample_id"], "signer": row["signer"], "view": row["view"], "label": row["label"], "variant": row.get("variant", ""), "source_recording_id": row.get("source_recording_id", "")})
        metrics.update(predictions.get(row["sample_id"], {}))
        audit_rows.append(metrics)
        if index % 100 == 0:
            print(f"audited {index}/{len(rows)}", flush=True)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "clip_audit.csv", audit_rows)
    summaries = {}
    for key in ("signer", "view", "label", "variant"):
        grouped = defaultdict(list)
        for row in audit_rows:
            grouped[row[key]].append(row)
        summaries[key] = {name: {"clips": len(values), "raw_missing_hand_rate": float(np.mean([(float(v["left_raw_missing_rate"]) + float(v["right_raw_missing_rate"])) / 2 for v in values])), "both_raw_detection_rate": float(np.mean([float(v["both_raw_detection_rate"]) for v in values])), "final_64_hand_local_availability": float(np.mean([float(v["final_64_hand_local_availability"]) for v in values]))} for name, values in sorted(grouped.items())}
    report = {"stage": "audit", "clips": len(audit_rows), "prediction_joined": sum("oof_mean_correct" in row for row in audit_rows), "prediction_unit": "clip mean across available seeds/runs", "interpolation_is_not_detection": True, "summaries": summaries}
    write_json(output / "audit_summary.json", report)
    print(json.dumps(report, indent=2))
    return 0


def _baseline_missing_rate(row: dict[str, str]) -> float:
    raw, _ = read_feature_archive(landmark_cache_path(row, V2_WORK))
    metrics = hand_quality(raw, int(row["active_start_frame"]), int(row["active_end_frame"]), float(row.get("source_fps") or 30.0))
    return (float(metrics["left_raw_missing_rate"]) + float(metrics["right_raw_missing_rate"])) / 2


def reference_trim_bounds(row: dict[str, str]) -> tuple[int, int]:
    """Return absolute V2 motion-trim boundaries for a row.

    This mirrors the baseline's detection-based ``motion_trim`` decision but
    computes it once from the frozen V2 hands.  Selected data loaders reuse the
    resulting absolute bounds, so candidate extraction cannot change them.
    """
    raw, _ = read_feature_archive(landmark_cache_path(row, V2_WORK))
    active_start, active_end = int(row["active_start_frame"]), int(row["active_end_frame"])
    sequence = raw[active_start : active_end + 1]
    hand_activity = np.any(sequence[:, 33:, 3] > 0, axis=1)
    activity = hand_activity if hand_activity.any() else np.any(sequence[:, :, 3] > 0, axis=1)
    indices = np.flatnonzero(activity)
    if not len(indices):
        return active_start, active_end
    context = max(1, round(.08 * len(sequence)))
    return active_start + max(0, int(indices[0]) - context), active_start + min(len(sequence) - 1, int(indices[-1]) + context)


def select_pilot(output_dir: Path) -> list[dict[str, object]]:
    rows = read_csv(V2_WORK / "derived_manifest.csv")
    groups: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        row = dict(row)
        row["baseline_raw_missing_rate"] = _baseline_missing_rate(row)
        groups[(row["signer"], row["view"])].append(row)
    rng = np.random.default_rng(SELECTION_SEED)
    selected = []
    for group_key in sorted(groups):
        ordered = sorted(groups[group_key], key=lambda item: (float(item["baseline_raw_missing_rate"]), item["sample_id"]))
        for quartile, candidates in enumerate(np.array_split(np.asarray(ordered, dtype=object), 4)):
            if len(candidates) == 0:
                raise ValueError(f"Empty missingness quartile in {group_key}")
            chosen = dict(candidates[int(rng.integers(0, len(candidates)))])
            chosen["missingness_quartile"] = quartile + 1
            selected.append(chosen)
    if len(selected) != PILOT_SIZE:
        raise AssertionError(f"Pilot selection has {len(selected)} clips")
    write_csv(output_dir / "pilot_selection.csv", selected)
    write_json(output_dir / "pilot_selection.json", {"seed": SELECTION_SEED, "groups": 24, "per_group": 4, "clips": len(selected), "selection": selected})
    return selected


def _landmarker(model_dir: Path, mode: str):
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    _, hand_path = __import__("sgsl_adaptation_common").ensure_task_models(model_dir, "full")
    running = vision.RunningMode.IMAGE if mode == "IMAGE" else vision.RunningMode.VIDEO
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(hand_path)), running_mode=running,
        num_hands=2, min_hand_detection_confidence=.30, min_hand_presence_confidence=.30, min_tracking_confidence=.30,
    )
    return mp, vision.HandLandmarker.create_from_options(options)


def extract_one(row: dict[str, str], letter: str, model_dir: Path, output_path: Path) -> dict[str, object]:
    """Extract hands for one clip, preserving the V2 body and frame count."""
    import av
    import cv2
    spec = CONFIGS[letter]
    reference, reference_meta = read_feature_archive(landmark_cache_path(row, V2_WORK))
    video = _resolve_video(row)
    started = time.perf_counter()
    process_peak = 0
    try:
        import psutil
        process = psutil.Process(os.getpid())
    except Exception:
        process = None
    container = av.open(str(video)); stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else float(row.get("source_fps") or 30.0)
    frames = []
    source_count = 0
    timestamp_corrections = 0
    last_timestamp = -1
    duplicate_assignments = 0
    unknown_assignments = 0
    mp, hands = _landmarker(model_dir, spec["mode"])
    try:
        for frame in container.decode(stream):
            frame_index = source_count
            source_count += 1
            pixels = frame.to_ndarray(format="rgb24")
            if pixels.shape[1] > spec["max_width"]:
                scale = spec["max_width"] / pixels.shape[1]
                pixels = cv2.resize(pixels, (spec["max_width"], max(1, round(pixels.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
            if spec["mode"] == "VIDEO":
                candidate = round(float(frame.pts * frame.time_base) * 1000) if frame.pts is not None and frame.time_base else round(frame_index * 1000.0 / fps)
                timestamp = max(candidate, last_timestamp + 1)
                timestamp_corrections += int(timestamp != candidate)
                result = hands.detect_for_video(image, timestamp)
                last_timestamp = timestamp
            else:
                result = hands.detect(image)
            values = np.array(reference[frame_index], dtype=np.float32, copy=True) if frame_index < len(reference) else None
            if values is None:
                raise ValueError(f"decoded frame count exceeds reference: {video}")
            values[33:] = 0.0
            assigned = set()
            for hand_index, landmarks in enumerate(result.hand_landmarks[:2]):
                side = ""
                if hand_index < len(result.handedness) and result.handedness[hand_index]:
                    category = result.handedness[hand_index][0]
                    side = str(category.display_name or category.category_name).lower()
                if side.startswith("left"):
                    offset, side_name = 33, "left"
                elif side.startswith("right"):
                    offset, side_name = 54, "right"
                else:
                    unknown_assignments += 1
                    offset, side_name = 33 + 21 * hand_index, ("left", "right")[hand_index]
                if side_name in assigned:
                    duplicate_assignments += 1
                assigned.add(side_name)
                for landmark_index, landmark in enumerate(landmarks[:21]):
                    values[offset + landmark_index] = (landmark.x, landmark.y, landmark.z, 1.0)
            frames.append(values)
            if process is not None:
                process_peak = max(process_peak, int(process.memory_info().rss))
    finally:
        hands.close()
        container.close()
    if len(frames) != len(reference):
        raise ValueError(f"frame alignment mismatch for {video}: reference={len(reference)} decoded={len(frames)}")
    values = np.stack(frames).astype(np.float32)
    source_sha = row["source_file_sha256"]
    metadata = {
        "feature_version": reference_meta.get("feature_version", "sgsl_adaptation_v2_stride1_posefull_tasks_v1"),
        "extractor_version": reference_meta.get("extractor_version", "mediapipe_tasks_image_v1"),
        "frame_stride": 1,
        "pose_model": "full",
        "pose_model_sha256": reference_meta.get("pose_model_sha256"),
        "hand_model_sha256": HAND_MODEL["sha256"],
        "source_sha256": source_sha,
        "source_frame_count": source_count,
        "sampled_frame_count": len(values),
        "source_fps": fps,
        "sampled_fps": fps,
        "source_width": int(stream.width),
        "source_height": int(stream.height),
        "active_start": int(row["active_start_frame"]),
        "active_end": int(row["active_end_frame"]),
        "reference_landmark_file": str(landmark_cache_path(row, V2_WORK).resolve()),
        "reference_landmark_sha256": row["landmark_sha256"],
        "hand_extraction": config_descriptor(letter),
        "timestamp_corrections": timestamp_corrections,
        "duplicate_assignments": duplicate_assignments,
        "unknown_assignments": unknown_assignments,
        "extraction_seconds": time.perf_counter() - started,
        "peak_process_memory_bytes": process_peak,
        "landmark_sha256": sha256_array(values),
    }
    _write_atomic_npz(output_path, values, metadata)
    quality = hand_quality(values, int(row["active_start_frame"]), int(row["active_end_frame"]), fps)
    return {"sample_id": row["sample_id"], "configuration": letter, "status": "ok", **metadata, **quality}


def _reusable_selected_cache(path: Path, row: dict[str, str], letter: str) -> bool:
    """Return true only for an exact source/configuration match."""
    if not path.exists():
        return False
    try:
        raw, metadata = read_feature_archive(path)
        descriptor = config_descriptor(letter)
        return (
            raw.ndim == 3 and raw.shape[1:] == (75, 4)
            and int(metadata.get("source_frame_count", -1)) == len(raw)
            and str(metadata.get("source_sha256")) == str(row["source_file_sha256"])
            and json.loads(str(metadata.get("hand_extraction", "{}"))) == descriptor
            and int(metadata.get("active_start", -1)) == int(row["active_start_frame"])
            and int(metadata.get("active_end", -1)) == int(row["active_end_frame"])
            and np.isfinite(raw).all()
        )
    except Exception:
        return False


def stage_pilot(args: argparse.Namespace) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection = select_pilot(args.output_dir)
    model_dir = args.output_dir / "models"
    all_results = []
    for letter in CONFIGS:
        out_root = args.output_dir / "pilot" / letter / "landmarks"
        for index, row in enumerate(selection, 1):
            target = out_root / row["signer"] / row["label"] / (row.get("variant") or "default") / f"{row['view']}.npz"
            try:
                result = extract_one(row, letter, model_dir, target)
            except Exception as exc:
                result = {"sample_id": row["sample_id"], "configuration": letter, "status": "failed", "error": repr(exc)}
            all_results.append(result)
            if index % 8 == 0:
                print(f"{letter}: extracted {index}/{len(selection)}", flush=True)
    write_csv(args.output_dir / "pilot_extraction_results.csv", all_results)
    # A must be compared against the stored V2 hands before candidate gains are interpreted.
    controls = []
    for row in selection:
        ref, _ = read_feature_archive(landmark_cache_path(row, V2_WORK))
        candidate_path = args.output_dir / "pilot" / "A" / "landmarks" / row["signer"] / row["label"] / (row.get("variant") or "default") / f"{row['view']}.npz"
        if not candidate_path.exists():
            continue
        candidate, _ = read_feature_archive(candidate_path)
        ref_mask, candidate_mask = ref[:, 33:, 3] > 0, candidate[:, 33:, 3] > 0
        common = ref_mask & candidate_mask
        controls.append({"sample_id": row["sample_id"], "mask_agreement": float(np.mean(ref_mask == candidate_mask)), "common_landmark_mean_abs_delta": float(np.mean(np.abs(ref[:, 33:, :3][common] - candidate[:, 33:, :3][common]))) if common.any() else None, "exact_array_match": bool(np.array_equal(ref[:, 33:], candidate[:, 33:]))})
    write_csv(args.output_dir / "control_comparison.csv", controls)
    write_json(args.output_dir / "pilot_summary.json", {"clips": len(selection), "configurations": list(CONFIGS), "results": all_results, "control_comparison": controls, "training_started": False})
    print(f"pilot complete: {len(selection)} clips x {len(CONFIGS)} configurations")
    return 0


def stage_prepare_selected(args: argparse.Namespace) -> int:
    letter = SELECTED_CONFIGURATION
    rows = read_csv(V2_WORK / "derived_manifest.csv")
    selected = SELECTED_WORK
    selected.mkdir(parents=True, exist_ok=True)
    descriptor = config_descriptor(letter)
    config = feature_configuration(1, "full", descriptor)
    write_json(selected / "feature_config.json", config)
    model_dir = selected / "models"
    results = []
    extraction_results = []
    for index, row in enumerate(rows, 1):
        target = selected / "landmarks" / row["signer"] / row["label"] / (row.get("variant") or "default") / f"{row['view']}.npz"
        if target.exists() and not _reusable_selected_cache(target, row, letter):
            raise ValueError(f"Existing selected cache is stale or incompatible; remove only this exact cache before retrying: {target}")
        result = extract_one(row, letter, model_dir, target) if not target.exists() else {"sample_id": row["sample_id"], "status": "reused"}
        extraction_results.append(result)
        item = dict(row)
        trim_start, trim_end = reference_trim_bounds(row)
        item.update({"feature_version": config["feature_version"], "extractor_version": config["extractor_version"], "landmark_file_full": str(target.relative_to(selected)), "landmark_file_bbox20": str(target.relative_to(selected)), "feature_cache": str(target.relative_to(selected)), "landmark_sha256": sha256_file(target), "feature_cache_status": "extracted", "hand_extraction_configuration": letter, "reference_trim_start_frame": str(trim_start), "reference_trim_end_frame": str(trim_end), "reference_trim_source": "V2 motion_trim on V2 hands"})
        results.append(item)
        if index % 25 == 0:
            print(f"prepared {index}/{len(rows)}", flush=True)
    write_csv(selected / "derived_manifest.csv", results)
    split_rows = make_loso_splits(results, selected)
    write_dataset_identity(selected, results)
    prepare_active_landmark_caches(split_rows[:EXPECTED_CLIPS], selected, force=True)
    report, identity = validate_feature_cache(selected, EXPECTED_CLIPS, 1, "full", verify_source_hashes=True, expected_hand_extraction=descriptor)
    write_json(selected / "feature_validation.json", report)
    write_json(selected / "hand_extraction_provenance.json", {
        "configuration": letter,
        "descriptor": descriptor,
        "selection": {
            "basis": "exploratory automatic pilot metrics, qualitative visual inspection, and explicit user choice",
            "formal_annotation_screen_performed": False,
            "selected_candidate_alias": "candidate_03",
        },
        "reference_work": str(V2_WORK),
        "reference_feature_fingerprint": json.loads((V2_WORK / "dataset_fingerprint.json").read_text(encoding="utf-8")),
        "dataset_fingerprint": identity["dataset_fingerprint"],
    })
    timed = [float(item["extraction_seconds"]) for item in extraction_results if item.get("extraction_seconds") is not None]
    write_json(selected / "extraction_report.json", {"configuration": letter, "clips": len(results), "failures": [item for item in extraction_results if item.get("status") == "failed"], "reused": sum(item.get("status") == "reused" for item in extraction_results), "total_extraction_seconds": float(sum(timed)), "mean_extraction_seconds": float(np.mean(timed)) if timed else None, "estimated_full_wall_seconds": float(sum(timed)), "peak_process_memory_bytes": max([int(item.get("peak_process_memory_bytes", 0)) for item in extraction_results] or [0])})
    print(f"selected cache prepared: {selected} ({letter})")
    return 0


def stage_preflight(args: argparse.Namespace) -> int:
    config_path = SELECTED_WORK / "feature_config.json"
    if not config_path.exists():
        raise FileNotFoundError("Selected cache is not prepared")
    config = json.loads(config_path.read_text(encoding="utf-8")); descriptor = config.get("hand_extraction")
    if not isinstance(descriptor, dict) or descriptor.get("version") != "sgsl_hand_extraction_v3":
        raise ValueError("Selected feature_config.json does not declare a supported V3 hand-extraction descriptor")
    letter = str(descriptor.get("configuration"))
    if letter not in CONFIGS or descriptor != config_descriptor(letter):
        raise ValueError("Selected cache descriptor is stale or unsupported; re-run prepare-selected after extraction-code/settings changes")
    report, identity = validate_feature_cache(SELECTED_WORK, EXPECTED_CLIPS, 1, "full", verify_source_hashes=not args.feature_only, expected_hand_extraction=descriptor)
    # Data-loader smoke: both plain scratch and hand-dropout recipes must read
    # the same 651-wide tensor contract; no optimizer or subprocess is called.
    sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
    from train_sgsl_adaptation import FINETUNE_VARIANTS, make_datasets
    split_rows = read_csv(SELECTED_WORK / "loso_splits.csv")
    smoke = {}
    for recipe in ("scratch", "ft2_hand_dropout"):
        fold_rows = [row for row in split_rows if row["fold"] == "1"]
        train = [row for row in fold_rows if row["partition"] == "train"][:4]
        validation = [row for row in fold_rows if row["partition"] == "validation"][:2]
        test = [row for row in fold_rows if row["partition"] == "test"][:2]
        variant = FINETUNE_VARIANTS["ft2_hand_dropout"] if recipe != "scratch" else None
        datasets = make_datasets(train, validation, test, SELECTED_WORK, variant)
        smoke[recipe] = {"input_size": int(datasets[3]), "train_samples": len(datasets[0]), "validation_samples": len(datasets[1]), "test_samples": len(datasets[2])}
    gpu = {"cuda_available": False, "inference_only": True}
    try:
        import torch
        gpu["cuda_available"] = bool(torch.cuda.is_available())
        if gpu["cuda_available"]:
            from sgsl_adaptation_common import import_baseline, label_vocabulary
            baseline = import_baseline()
            model = baseline.PoseGRU(int(smoke["scratch"]["input_size"]), len(label_vocabulary())).cuda(); model.eval()
            with torch.no_grad():
                sample = torch.from_numpy(np.asarray(datasets[0][0][0], dtype=np.float32)).unsqueeze(0).cuda()
                _ = model(sample)
            del model
    except Exception as exc:
        gpu["error"] = repr(exc)
    from types import SimpleNamespace
    from run_sgsl_experiments import matrix_jobs
    matrix_args = SimpleNamespace(experiments=["scratch", "finetune"], finetune_variants=["ft2_hand_dropout"], view_regimes=["all_views"], folds=list(range(1, 9)), seeds=[7, 42, 1337])
    jobs = {"control": len(matrix_jobs(matrix_args)), "selected": len(matrix_jobs(matrix_args)), "total": 2 * len(matrix_jobs(matrix_args)), "training_invoked": False, "commands_require_manual_cmd_prompt": True}
    result = {"valid": True, "feature_validation": report, "identity": identity, "data_loader_smoke": smoke, "gpu_inference_smoke": gpu, "dry_run_jobs": jobs, "optimizer_steps": 0, "training_subprocesses": 0}
    write_json(args.output_dir / "preflight_report.json", result)
    print(json.dumps(result, indent=2))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "pilot", "prepare-selected", "preflight"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prediction-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--feature-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.stage == "audit":
        return stage_audit(args)
    if args.stage == "pilot":
        return stage_pilot(args)
    if args.stage == "prepare-selected":
        return stage_prepare_selected(args)
    return stage_preflight(args)


if __name__ == "__main__":
    raise SystemExit(main())
