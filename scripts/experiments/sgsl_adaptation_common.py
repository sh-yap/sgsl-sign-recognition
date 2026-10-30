#!/usr/bin/env python3
"""Shared utilities for the reproducible SgSL adaptation study."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "baseline" / "asl_to_signbank_module_v3"
DEFAULT_MANIFEST = ROOT / "dataset" / "processed" / "manifest.csv"
DEFAULT_WORK = ROOT / "dataset" / "features" / "sgsl_adaptation_v2_stride1_posefull"
DEFAULT_LABELS = BASELINE / "metadata" / "selected_classes.csv"
DEFAULT_CHECKPOINT = BASELINE / "checkpoints" / "coords_velocity_handlocal_bbox20_seed_42.pt"
FEATURE_VERSION = "sgsl_adaptation_v2_stride1_posefull_tasks_v1"
EXTRACTOR_VERSION = "mediapipe_tasks_image_v1"
MOTION_INTERVAL_VERSION = "motion_mad_v1"
ACTIVE_CACHE_VERSION = "active_landmarks_v2"
ACTIVE_CROP_CONFIGURATION = "inclusive_motion_interval_v1"
DETERMINISTIC_CUDNN_ENABLED = False
SEEDS = (7, 42, 1337)
VIEWS = ("front", "left", "right")
EXPECTED_SIGNERS = tuple(f"signer_{i:02d}" for i in range(1, 9))
POSE_MODELS = {
    "full": {
        "filename": "pose_landmarker_full.task",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
        "sha256": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    },
    "lite": {
        "filename": "pose_landmarker_lite.task",
        "url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "sha256": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbfb6753c459690d574a",
    },
}
HAND_MODEL = {
    "filename": "hand_landmarker.task",
    "url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "sha256": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_value(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_array(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("ascii"))
    digest.update(canonical_json(list(contiguous.shape)).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def feature_configuration(
    frame_stride: int = 1,
    pose_model: str = "full",
    hand_extraction: dict[str, object] | None = None,
) -> dict[str, object]:
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")
    if pose_model not in POSE_MODELS:
        raise ValueError(f"Unknown pose model {pose_model!r}; choose from {sorted(POSE_MODELS)}")
    pose = POSE_MODELS[pose_model]
    config = {
        "feature_version": f"sgsl_adaptation_v2_stride{frame_stride}_pose{pose_model}_tasks_v1",
        "extractor_version": EXTRACTOR_VERSION,
        "frame_stride": frame_stride,
        "pose_model": pose_model,
        "pose_model_filename": pose["filename"],
        "pose_model_sha256": pose["sha256"],
        "hand_model_filename": HAND_MODEL["filename"],
        "hand_model_sha256": HAND_MODEL["sha256"],
        "motion_interval_version": MOTION_INTERVAL_VERSION,
        "landmark_shape": [75, 4],
    }
    # Keep the historical V2 configuration byte-for-byte compatible when no
    # hand-extraction descriptor is requested.  Selected V3 bundles add this
    # explicit descriptor so loaders can validate the intended experiment.
    if hand_extraction is not None:
        config["hand_extraction"] = hand_extraction
    return config


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            # The official torch 2.14.0+cu126 Windows build aborts during
            # interpreter teardown after a cuDNN GRU backward pass on the
            # target RTX 3060 Ti.  The ATen CUDA GRU path is deterministic,
            # remains entirely on GPU, and exits cleanly.
            torch.backends.cudnn.enabled = DETERMINISTIC_CUDNN_ENABLED
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    except ImportError:
        pass


def import_baseline():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.feasibility_baseline import train_module_v3_gru as baseline
    return baseline


def label_vocabulary(path: Path = DEFAULT_LABELS) -> list[str]:
    rows = read_csv(path)
    pairs = sorted((int(row["class_index"]), row["normalized_gloss"]) for row in rows)
    if [index for index, _ in pairs] != list(range(len(pairs))):
        raise ValueError(f"Class indices must be contiguous in {path}")
    return [name for _, name in pairs]


def normalize_variant(recording: str, variant: str) -> str:
    if variant:
        return variant.lower()
    lower = recording.lower()
    return "v1" if "v1" in lower else "v2" if "v2" in lower else ""


def source_recording_id(row: dict[str, str]) -> str:
    return f"{row.get('signer', row.get('signer_id', 'unknown'))}::{row.get('recording', row.get('source_path', row.get('sample_id', 'unknown')))}"


def validate_processed_manifest(manifest_path: Path = DEFAULT_MANIFEST, expected_clips: int = 864) -> tuple[list[dict[str, str]], dict[str, object]]:
    rows = read_csv(manifest_path)
    required = {"signer", "recording", "label", "view", "output_path", "status"}
    missing = required - set(rows[0] if rows else ())
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    errors: list[str] = []
    grouped: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    vocabulary = label_vocabulary()
    for row in rows:
        row["variant"] = normalize_variant(row.get("recording", ""), row.get("variant", ""))
        row["source_recording_id"] = source_recording_id(row)
        grouped[row["source_recording_id"]].append(row)
        path = Path(row["output_path"])
        if not path.exists(): errors.append(f"missing output: {path}")
        if row.get("status") not in {"created", "ok", "valid"}: errors.append(f"bad status {row.get('status')}: {path}")
        if row.get("view") not in VIEWS: errors.append(f"invalid view {row.get('view')}: {path}")
        if row.get("label") not in vocabulary: errors.append(f"unknown label {row.get('label')}: {path}")
    for key, group in grouped.items():
        views = sorted(row["view"] for row in group)
        if views != sorted(VIEWS): errors.append(f"{key} has views {views}")
    signers = sorted({row["signer"] for row in rows})
    if signers != list(EXPECTED_SIGNERS): errors.append(f"expected signers {EXPECTED_SIGNERS}, found {signers}")
    if expected_clips and len(rows) != expected_clips: errors.append(f"expected {expected_clips} clips, found {len(rows)}")
    report = {"manifest": str(manifest_path), "rows": len(rows), "recordings": len(grouped), "signers": signers, "labels": sorted({row["label"] for row in rows}), "label_counts": dict(sorted(Counter(row["label"] for row in rows).items())), "views": dict(sorted(Counter(row["view"] for row in rows).items())), "errors": errors, "valid": not errors}
    if errors: raise ValueError("Processed manifest validation failed:\n" + "\n".join(errors[:30]))
    return rows, report


def motion_interval(raw: np.ndarray, padding_fraction: float = .08) -> tuple[int, int, str]:
    if raw.ndim != 3 or raw.shape[1:] != (75, 4) or len(raw) < 2: return 0, max(0, len(raw) - 1), "invalid_shape_fallback"
    coords, visible = raw[:, :, :3].astype(np.float32), raw[:, :, 3] > 0
    valid = visible[:, 33:].any(axis=1)
    if valid.sum() < 2: valid = visible.any(axis=1)
    if valid.sum() < 2: return 0, len(raw) - 1, "insufficient_detection_fallback"
    velocity = np.linalg.norm(np.diff(coords, axis=0, prepend=coords[:1]), axis=2)
    activity = np.where(visible, velocity, 0).sum(axis=1) / np.maximum(visible.sum(axis=1), 1)
    smooth = np.convolve(activity, np.ones(5, dtype=np.float32) / 5, mode="same")
    finite = smooth[np.isfinite(smooth)]
    median = float(np.median(finite)) if len(finite) else 0.0
    mad = float(np.median(np.abs(finite - median))) if len(finite) else 0.0
    threshold = max(median + 1.5 * mad, float(np.percentile(finite, 40)) if len(finite) else 0.0)
    active = np.flatnonzero((smooth >= threshold) & valid)
    if not len(active): return 0, len(raw) - 1, "no_motion_fallback"
    pad = max(1, round(padding_fraction * len(raw)))
    return max(0, int(active[0]) - pad), min(len(raw) - 1, int(active[-1]) + pad), "motion"


def ensure_task_models(model_dir: Path, pose_model: str = "full") -> tuple[Path, Path]:
    """Materialize and hash-check the exact MediaPipe Tasks model assets."""
    import urllib.request

    model_dir.mkdir(parents=True, exist_ok=True)
    pose = POSE_MODELS[pose_model]
    assets = (pose, HAND_MODEL)
    paths: list[Path] = []
    legacy_model_dir = ROOT / "dataset" / "features" / "sgsl_adaptation_v1" / "models"
    for asset in assets:
        target = model_dir / str(asset["filename"])
        expected_hash = str(asset["sha256"])
        if not target.exists():
            legacy = legacy_model_dir / target.name
            if legacy.exists() and sha256_file(legacy) == expected_hash:
                shutil.copy2(legacy, target)
            else:
                print(f"downloading {target.name}", flush=True)
                temporary = target.with_suffix(target.suffix + ".partial")
                urllib.request.urlretrieve(str(asset["url"]), temporary)
                temporary.replace(target)
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Model hash mismatch for {target}: expected {expected_hash}, found {actual_hash}"
            )
        paths.append(target)
    return paths[0], paths[1]


_TASK_CACHE = {}


def _task_landmarkers(model_dir: Path, pose_model: str = "full"):
    key = (str(model_dir.resolve()), pose_model)
    if key in _TASK_CACHE:
        return _TASK_CACHE[key]
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    pose_path, hand_path = ensure_task_models(model_dir, pose_model)
    pose_options = vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(pose_path)), running_mode=vision.RunningMode.IMAGE, num_poses=1, min_pose_detection_confidence=.35, min_pose_presence_confidence=.35, min_tracking_confidence=.35)
    hand_options = vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(hand_path)), running_mode=vision.RunningMode.IMAGE, num_hands=2, min_hand_detection_confidence=.30, min_hand_presence_confidence=.30, min_tracking_confidence=.30)
    _TASK_CACHE[key] = (mp, vision.PoseLandmarker.create_from_options(pose_options), vision.HandLandmarker.create_from_options(hand_options))
    return _TASK_CACHE[key]


def decode_video(path: Path, model_dir: Path, frame_stride: int = 1, pose_model: str = "full") -> tuple[np.ndarray, dict[str, object]]:
    """Decode one video into 33 pose + 21 left/right hand landmarks."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least 1")
    try:
        import av
        import cv2
    except ImportError as exc:
        raise RuntimeError("Landmark extraction requires av and mediapipe; install requirements.txt") from exc
    mp, pose, hands = _task_landmarkers(model_dir, pose_model)
    container = av.open(str(path)); stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 30.0
    container_duration = float(container.duration * av.time_base) if container.duration else None
    stream_duration = float(stream.duration * stream.time_base) if stream.duration is not None and stream.time_base else None
    frames: list[np.ndarray] = []; source_frame_count = 0
    first_timestamp = None; last_timestamp = None
    try:
        for frame in container.decode(stream):
            timestamp = float(frame.pts * frame.time_base) if frame.pts is not None else None
            if timestamp is not None:
                first_timestamp = timestamp if first_timestamp is None else first_timestamp
                last_timestamp = timestamp
            current_index = source_frame_count
            source_frame_count += 1
            if current_index % frame_stride:
                continue
            pixels = frame.to_ndarray(format="rgb24")
            if pixels.shape[1] > 320:
                scale = 320 / pixels.shape[1]
                pixels = cv2.resize(pixels, (320, max(1, round(pixels.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
            pose_result = pose.detect(image); hand_result = hands.detect(image)
            values = np.zeros((75, 4), dtype=np.float32)
            if pose_result.pose_landmarks:
                for index, landmark in enumerate(pose_result.pose_landmarks[0][:33]): values[index] = (landmark.x, landmark.y, landmark.z, getattr(landmark, "visibility", 1.0))
            if hand_result.hand_landmarks:
                for hand_index, landmarks in enumerate(hand_result.hand_landmarks[:2]):
                    side = ""
                    if hand_index < len(hand_result.handedness) and hand_result.handedness[hand_index]: side = str(hand_result.handedness[hand_index][0].display_name or hand_result.handedness[hand_index][0].category_name)
                    offset = 33 if side.lower().startswith("left") else 54 if side.lower().startswith("right") else 33 + 21 * hand_index
                    for index, landmark in enumerate(landmarks[:21]): values[offset + index] = (landmark.x, landmark.y, landmark.z, 1.0)
            frames.append(values)
    finally:
        container.close()
    if not frames: raise ValueError(f"No decodable frames: {path}")
    timestamp_duration = None
    if first_timestamp is not None and last_timestamp is not None:
        timestamp_duration = max(0.0, last_timestamp - first_timestamp + (1.0 / fps if fps else 0.0))
    duration = stream_duration or container_duration or timestamp_duration or (source_frame_count / fps if fps else None)
    info = {
        "source_width": int(stream.width),
        "source_height": int(stream.height),
        "source_fps": fps,
        "source_duration_seconds": duration,
        "source_frame_count": source_frame_count,
        "frame_stride": frame_stride,
        "sampled_frame_count": len(frames),
        "sampled_fps": fps / frame_stride if fps else None,
    }
    return np.stack(frames), info


def _npz_scalar(archive, key: str):
    if key not in archive.files:
        return None
    value = archive[key]
    return value.item() if value.ndim == 0 else value.tolist()


def read_feature_archive(path: Path) -> tuple[np.ndarray, dict[str, object]]:
    with np.load(path, allow_pickle=False) as archive:
        raw = archive["landmarks"]
        metadata = {key: _npz_scalar(archive, key) for key in archive.files if key != "landmarks"}
    return raw, metadata


def _cache_identity_matches(metadata: dict[str, object], expected: dict[str, object]) -> bool:
    return all(str(metadata.get(key)) == str(value) for key, value in expected.items())

def build_derived_manifest(rows: list[dict[str, str]], output_dir: Path = DEFAULT_WORK, force: bool = False, frame_stride: int = 1, pose_model: str = "full") -> tuple[list[dict[str, str]], dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True); landmark_dir = output_dir / "landmarks"
    config = feature_configuration(frame_stride, pose_model)
    ensure_task_models(output_dir / "models", pose_model)
    write_json(output_dir / "feature_config.json", config)
    vocabulary, failures, derived = label_vocabulary(), [], []
    class_index = {name: index for index, name in enumerate(vocabulary)}
    for number, source in enumerate(rows, start=1):
        sample_id = f"{source['signer']}__{source['label']}__{source['variant'] or 'default'}__{source['view']}"
        variant_dir = source.get("variant") or "default"
        npz_path = landmark_dir / source["signer"] / source["label"] / variant_dir / f"{source['view']}.npz"
        try:
            source_path = Path(source["output_path"])
            source_sha256 = sha256_file(source_path)
            expected_identity = {
                "feature_version": config["feature_version"],
                "extractor_version": config["extractor_version"],
                "frame_stride": frame_stride,
                "pose_model": pose_model,
                "pose_model_sha256": config["pose_model_sha256"],
                "hand_model_sha256": config["hand_model_sha256"],
                "source_sha256": source_sha256,
            }
            if npz_path.exists() and not force:
                raw, metadata = read_feature_archive(npz_path)
                if not _cache_identity_matches(metadata, expected_identity):
                    raise ValueError(f"Stale or incompatible feature cache (rerun with --force): {npz_path}")
                info = metadata
                cache_status = "reused"
            else:
                raw, info = decode_video(source_path, output_dir / "models", frame_stride, pose_model)
                npz_path.parent.mkdir(parents=True, exist_ok=True)
                start, end, interval_status = motion_interval(raw)
                metadata = {
                    **expected_identity,
                    **info,
                    "motion_interval_version": MOTION_INTERVAL_VERSION,
                    "active_start": start,
                    "active_end": end,
                    "interval_status": interval_status,
                }
                temporary = npz_path.with_suffix(".partial.npz")
                np.savez_compressed(temporary, landmarks=raw, **metadata)
                temporary.replace(npz_path)
                cache_status = "extracted"
            start, end, interval_status = motion_interval(raw)
            landmark_sha256 = sha256_file(npz_path)
            item = dict(source); item.update({
                "sample_id": sample_id,
                "source_recording_id": source_recording_id(source),
                "class_index": str(class_index[source["label"]]),
                "feature_version": config["feature_version"],
                "extractor_version": config["extractor_version"],
                "frame_stride": str(frame_stride),
                "pose_model": pose_model,
                "pose_model_sha256": config["pose_model_sha256"],
                "hand_model_sha256": config["hand_model_sha256"],
                "motion_interval_version": MOTION_INTERVAL_VERSION,
                "landmark_file_full": str(npz_path),
                "landmark_file_bbox20": str(npz_path),
                "landmark_status": "ok",
                "feature_cache_status": cache_status,
                "quality_flag": interval_status,
                "active_start_frame": str(start),
                "active_end_frame": str(end),
                "feature_cache": str(npz_path),
                "source_file_sha256": source_sha256,
                "landmark_sha256": landmark_sha256,
                "source_frame_count": str(info["source_frame_count"]),
                "sampled_frame_count": str(info["sampled_frame_count"]),
                "source_fps": str(info["source_fps"]),
                "sampled_fps": str(info["sampled_fps"]),
                "source_duration_seconds": str(info["source_duration_seconds"]),
                "source_width": str(info["source_width"]),
                "source_height": str(info["source_height"]),
            })
            derived.append(item)
        except Exception as exc:
            failures.append({"sample_id": sample_id, "video_path": source.get("output_path", ""), "error": repr(exc)})
            item = dict(source); item.update({"sample_id": sample_id, "source_recording_id": source_recording_id(source), "landmark_status": "failed", "landmark_error": repr(exc)}); derived.append(item)
        if number % 25 == 0: print(f"prepared {number}/{len(rows)}", flush=True)
    write_csv(output_dir / "derived_manifest.csv", derived)
    report = {"feature_configuration": config, "rows": len(derived), "successes": len(derived) - len(failures), "failures": failures, "valid": not failures}
    write_json(output_dir / "preparation_report.json", report)
    return derived, report


def make_loso_splits(rows: list[dict[str, str]], output_dir: Path = DEFAULT_WORK) -> list[dict[str, str]]:
    signers = sorted({row["signer"] for row in rows})
    if signers != list(EXPECTED_SIGNERS): raise ValueError(f"Expected signers {EXPECTED_SIGNERS}, found {signers}")
    output: list[dict[str, str]] = []
    for fold, test_signer in enumerate(signers, start=1):
        validation_signer = signers[fold % len(signers)]
        for row in rows:
            item = dict(row); item.update({"fold": str(fold), "test_signer": test_signer, "validation_signer": validation_signer, "partition": "test" if row["signer"] == test_signer else "validation" if row["signer"] == validation_signer else "train"}); output.append(item)
        fold_rows = [r for r in output if r["fold"] == str(fold)]
        groups = {part: {r["signer"] for r in fold_rows if r["partition"] == part} for part in ("train", "validation", "test")}
        if len(groups["train"]) != 6 or len(groups["validation"]) != 1 or len(groups["test"]) != 1 or groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]: raise AssertionError(f"Invalid split for fold {fold}")
    write_csv(output_dir / "loso_splits.csv", output); return output


def compute_dataset_identity(output_dir: Path, rows: list[dict[str, str]] | None = None) -> dict[str, object]:
    manifest_path = output_dir / "derived_manifest.csv"
    splits_path = output_dir / "loso_splits.csv"
    config_path = output_dir / "feature_config.json"
    if rows is None:
        rows = read_csv(manifest_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    records = [
        {
            "sample_id": row["sample_id"],
            "class_index": int(row["class_index"]),
            "source_file_sha256": row["source_file_sha256"],
            "landmark_sha256": row["landmark_sha256"],
            "active_start_frame": int(row["active_start_frame"]),
            "active_end_frame": int(row["active_end_frame"]),
        }
        for row in sorted(rows, key=lambda item: item["sample_id"])
    ]
    payload = {"feature_configuration": config, "records": records}
    return {
        "feature_configuration": config,
        "dataset_fingerprint": sha256_value(payload),
        "derived_manifest_sha256": sha256_file(manifest_path),
        "loso_splits_sha256": sha256_file(splits_path),
        "samples": len(records),
    }


def write_dataset_identity(output_dir: Path, rows: list[dict[str, str]] | None = None) -> dict[str, object]:
    identity = compute_dataset_identity(output_dir, rows)
    write_json(output_dir / "dataset_fingerprint.json", identity)
    return identity


def active_cache_path(row: dict[str, str], work_dir: Path) -> Path:
    variant = row.get("variant") or "default"
    return Path(work_dir) / "active_landmarks" / row["signer"] / row["label"] / variant / f"{row['view']}.npz"


def landmark_cache_path(row: dict[str, str], work_dir: Path) -> Path:
    """Resolve legacy repository-relative and portable bundle-relative caches."""
    path = Path(row["landmark_file_full"])
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "landmarks":
        return Path(work_dir) / path
    return path


def prepare_active_landmark_caches(rows: list[dict[str, str]], work_dir: Path, force: bool = False) -> list[dict[str, str]]:
    """Create/reuse interval-cropped caches with verifiable provenance."""
    prepared: list[dict[str, str]] = []
    for row in rows:
        raw_path = landmark_cache_path(row, work_dir)
        active_path = active_cache_path(row, work_dir)
        active_path.parent.mkdir(parents=True, exist_ok=True)
        start = int(row.get("active_start_frame") or 0)
        end = int(row.get("active_end_frame") or -1)
        expected = {
            "active_cache_version": ACTIVE_CACHE_VERSION,
            "active_crop_configuration": ACTIVE_CROP_CONFIGURATION,
            "source_landmark_sha256": row["landmark_sha256"],
            "source_active_start": start,
            "source_active_end": end,
            "crop_end_inclusive": 1,
            "expected_active_frames": end - start + 1,
        }
        reuse = False
        if active_path.exists() and not force:
            active, metadata = read_feature_archive(active_path)
            reuse = (
                all(str(metadata.get(key)) == str(value) for key, value in expected.items())
                and active.ndim == 3
                and active.shape[1:] == (75, 4)
                and len(active) == expected["expected_active_frames"]
                and np.isfinite(active).all()
                and metadata.get("active_landmark_sha256") == sha256_array(active)
            )
        if not reuse:
            raw, _ = read_feature_archive(raw_path)
            if start < 0 or end >= len(raw) or end < start:
                raise ValueError(f"Invalid active interval [{start}, {end}] for {raw_path}")
            active = np.ascontiguousarray(raw[start:end + 1])
            temporary = active_path.with_suffix(".partial.npz")
            np.savez_compressed(
                temporary,
                landmarks=active,
                source_landmark_file=str(raw_path.resolve()),
                active_landmark_sha256=sha256_array(active),
                **expected,
            )
            temporary.replace(active_path)
        item = dict(row)
        item["landmark_file_full"] = str(active_path)
        item["landmark_file_bbox20"] = str(active_path)
        item["feature_cache"] = str(active_path)
        prepared.append(item)
    return prepared


def validate_active_landmark_caches(rows: list[dict[str, str]], work_dir: Path) -> dict[str, object]:
    expected_paths = {active_cache_path(row, work_dir).resolve() for row in rows}
    cache_root = Path(work_dir) / "active_landmarks"
    actual_paths = {path.resolve() for path in cache_root.rglob("*.npz")} if cache_root.exists() else set()
    errors: list[str] = []
    missing = expected_paths - actual_paths
    orphan = actual_paths - expected_paths
    if missing:
        errors.append(f"missing {len(missing)} active-landmark caches")
    if orphan:
        errors.append(f"found {len(orphan)} orphan active-landmark caches")
    frame_counts: list[int] = []
    for row in rows:
        active_path = active_cache_path(row, work_dir)
        if not active_path.exists():
            continue
        try:
            raw, _ = read_feature_archive(landmark_cache_path(row, work_dir))
            active, metadata = read_feature_archive(active_path)
            start = int(row["active_start_frame"])
            end = int(row["active_end_frame"])
            expected = {
                "active_cache_version": ACTIVE_CACHE_VERSION,
                "active_crop_configuration": ACTIVE_CROP_CONFIGURATION,
                "source_landmark_sha256": row["landmark_sha256"],
                "source_active_start": start,
                "source_active_end": end,
                "crop_end_inclusive": 1,
                "expected_active_frames": end - start + 1,
            }
            if not all(str(metadata.get(key)) == str(value) for key, value in expected.items()):
                errors.append(f"active-cache provenance mismatch: {active_path}")
            expected_active = raw[start:end + 1]
            if active.shape != expected_active.shape or not np.array_equal(active, expected_active):
                errors.append(f"active-cache content differs from its source interval: {active_path}")
            if active.ndim != 3 or active.shape[1:] != (75, 4) or not np.isfinite(active).all():
                errors.append(f"invalid active-landmark tensor: {active_path}")
            digest = sha256_array(active)
            if metadata.get("active_landmark_sha256") != digest:
                errors.append(f"active-landmark content hash mismatch: {active_path}")
            frame_counts.append(len(active))
        except Exception as exc:
            errors.append(f"unable to validate active cache {active_path}: {exc!r}")
        if len(errors) >= 100:
            break
    report = {
        "valid": not errors,
        "errors": errors,
        "samples": len(actual_paths),
        "active_cache_version": ACTIVE_CACHE_VERSION,
        "active_crop_configuration": ACTIVE_CROP_CONFIGURATION,
        "active_frames_min": min(frame_counts) if frame_counts else None,
        "active_frames_max": max(frame_counts) if frame_counts else None,
    }
    if errors:
        raise ValueError("Active-cache validation failed:\n" + "\n".join(errors[:30]))
    return report


def validate_feature_cache(
    output_dir: Path = DEFAULT_WORK,
    expected_clips: int = 864,
    expected_frame_stride: int = 1,
    expected_pose_model: str = "full",
    verify_source_hashes: bool = True,
    expected_hand_extraction: dict[str, object] | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Validate every feature tensor and its LOSO dataset identity.

    ``expected_hand_extraction`` is intentionally opt-in.  Omitting it keeps
    legacy V2 validation unchanged; selected V3 bundles pass their pinned
    descriptor explicitly.
    """
    manifest_path = output_dir / "derived_manifest.csv"
    splits_path = output_dir / "loso_splits.csv"
    config_path = output_dir / "feature_config.json"
    missing_files = [path for path in (manifest_path, splits_path, config_path) if not path.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing prepared-dataset files: {missing_files}")

    rows = read_csv(manifest_path)
    split_rows = read_csv(splits_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_config = feature_configuration(expected_frame_stride, expected_pose_model, expected_hand_extraction)
    errors: list[str] = []
    if config != expected_config:
        errors.append(f"feature configuration mismatch: expected {expected_config}, found {config}")
    if len(rows) != expected_clips:
        errors.append(f"expected {expected_clips} manifest rows, found {len(rows)}")
    sample_ids = [row.get("sample_id", "") for row in rows]
    if len(set(sample_ids)) != len(sample_ids):
        errors.append("sample_id values are not unique")

    expected_paths = {landmark_cache_path(row, output_dir).resolve() for row in rows}
    actual_paths = {path.resolve() for path in (output_dir / "landmarks").rglob("*.npz")}
    missing_caches = sorted(str(path) for path in expected_paths - actual_paths)
    orphan_caches = sorted(str(path) for path in actual_paths - expected_paths)
    if missing_caches:
        errors.append(f"missing {len(missing_caches)} landmark caches")
    if orphan_caches:
        errors.append(f"found {len(orphan_caches)} orphan landmark caches")

    frame_counts: list[int] = []
    for row in rows:
        path = landmark_cache_path(row, output_dir)
        if not path.exists():
            continue
        try:
            raw, metadata = read_feature_archive(path)
            if raw.ndim != 3 or raw.shape[1:] != (75, 4):
                errors.append(f"invalid landmark shape {raw.shape}: {path}")
                continue
            if not np.isfinite(raw).all():
                errors.append(f"NaN or infinite landmark value: {path}")
            source_frames = int(metadata.get("source_frame_count", -1))
            sampled_frames = int(metadata.get("sampled_frame_count", -1))
            stride = int(metadata.get("frame_stride", -1))
            frame_counts.append(sampled_frames)
            if sampled_frames != len(raw):
                errors.append(f"sampled-frame metadata mismatch: {path}")
            expected_sampled = (source_frames + stride - 1) // stride if source_frames >= 0 and stride > 0 else -1
            if sampled_frames != expected_sampled:
                errors.append(f"stride/frame-count mismatch: {path}")
            if expected_frame_stride == 1 and sampled_frames != source_frames:
                errors.append(f"stride-1 cache did not retain every decoded frame: {path}")
            source_fps = float(metadata.get("source_fps", 0.0))
            sampled_fps = float(metadata.get("sampled_fps", 0.0))
            if not np.isclose(sampled_fps, source_fps / expected_frame_stride, rtol=1e-6, atol=1e-6):
                errors.append(f"sampled-fps metadata mismatch: {path}")
            identity = {
                "feature_version": expected_config["feature_version"],
                "extractor_version": expected_config["extractor_version"],
                "frame_stride": expected_frame_stride,
                "pose_model": expected_pose_model,
                "pose_model_sha256": expected_config["pose_model_sha256"],
                "hand_model_sha256": expected_config["hand_model_sha256"],
                "source_sha256": row["source_file_sha256"],
            }
            if not _cache_identity_matches(metadata, identity):
                errors.append(f"embedded provenance mismatch: {path}")
            start = int(metadata.get("active_start", -1)); end = int(metadata.get("active_end", -1))
            if start < 0 or end < start or end >= len(raw):
                errors.append(f"invalid active interval [{start}, {end}]: {path}")
            if start != int(row["active_start_frame"]) or end != int(row["active_end_frame"]):
                errors.append(f"manifest active interval mismatch: {path}")
            actual_cache_hash = sha256_file(path)
            if actual_cache_hash != row["landmark_sha256"]:
                errors.append(f"landmark cache hash mismatch: {path}")
            source_path = Path(row["output_path"])
            if verify_source_hashes and sha256_file(source_path) != row["source_file_sha256"]:
                errors.append(f"source video hash mismatch: {source_path}")
        except Exception as exc:
            errors.append(f"unable to validate {path}: {exc!r}")
        if len(errors) >= 100:
            break

    signer_counts = Counter(row.get("signer") for row in rows)
    view_counts = Counter(row.get("view") for row in rows)
    label_counts = Counter(row.get("label") for row in rows)
    if signer_counts != Counter({signer: 108 for signer in EXPECTED_SIGNERS}):
        errors.append(f"unexpected signer counts: {dict(signer_counts)}")
    if view_counts != Counter({view: 288 for view in VIEWS}):
        errors.append(f"unexpected view counts: {dict(view_counts)}")
    expected_label_counts = Counter({label: (48 if label == "full" else 24) for label in label_vocabulary()})
    if label_counts != expected_label_counts:
        errors.append(f"unexpected label counts: {dict(label_counts)}")
    if len({row.get("source_recording_id") for row in rows}) != 288:
        errors.append("expected 288 unique source recordings")

    try:
        active_report = validate_active_landmark_caches(rows, output_dir)
    except ValueError as exc:
        errors.append(str(exc))
        active_report = {"valid": False, "samples": 0, "active_cache_version": ACTIVE_CACHE_VERSION, "active_crop_configuration": ACTIVE_CROP_CONFIGURATION}

    if len(split_rows) != expected_clips * 8:
        errors.append(f"expected {expected_clips * 8} split rows, found {len(split_rows)}")
    for fold in range(1, 9):
        selected = [row for row in split_rows if row.get("fold") == str(fold)]
        groups = {part: {row["signer"] for row in selected if row.get("partition") == part} for part in ("train", "validation", "test")}
        if len(groups["train"]) != 6 or len(groups["validation"]) != 1 or len(groups["test"]) != 1:
            errors.append(f"invalid signer partition sizes in fold {fold}: {groups}")
        if groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]:
            errors.append(f"signer leakage in fold {fold}: {groups}")

    identity = compute_dataset_identity(output_dir, rows)
    stored_identity_path = output_dir / "dataset_fingerprint.json"
    if stored_identity_path.exists():
        stored_identity = json.loads(stored_identity_path.read_text(encoding="utf-8"))
        if stored_identity != identity:
            errors.append("stored dataset fingerprint does not match current artifacts")
    report = {
        "valid": not errors,
        "errors": errors,
        "samples": len(rows),
        "recordings": len({row.get("source_recording_id") for row in rows}),
        "split_rows": len(split_rows),
        "loso_signer_disjoint": not any(
            ({row["signer"] for row in split_rows if row.get("fold") == str(fold) and row.get("partition") == "train"}
             & {row["signer"] for row in split_rows if row.get("fold") == str(fold) and row.get("partition") in {"validation", "test"}})
            for fold in range(1, 9)
        ),
        "frame_stride": expected_frame_stride,
        "pose_model": expected_pose_model,
        "source_hashes_reverified": verify_source_hashes,
        "raw_landmark_files": len(actual_paths),
        "missing_raw_landmark_files": len(missing_caches),
        "orphan_raw_landmark_files": len(orphan_caches),
        "source_sample_frame_matches": sum(int(row["source_frame_count"]) == int(row["sampled_frame_count"]) for row in rows),
        "finite_landmark_tensors": len(rows) if not any("NaN or infinite" in error for error in errors) else None,
        "sampled_frames_min": min(frame_counts) if frame_counts else None,
        "sampled_frames_max": max(frame_counts) if frame_counts else None,
        "signer_counts": dict(sorted(signer_counts.items())),
        "view_counts": dict(sorted(view_counts.items())),
        "class_counts": dict(sorted(label_counts.items())),
        "dataset_fingerprint": identity["dataset_fingerprint"],
        "feature_configuration": config,
        "active_landmark_validation": active_report,
    }
    if errors:
        raise ValueError("Feature-cache validation failed:\n" + "\n".join(errors[:30]))
    return report, identity


def load_rows_for_fold(split_rows: list[dict[str, str]], fold: int, view_regime: str) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    rows = [row for row in split_rows if row["fold"] == str(fold) and row.get("landmark_status", "ok") == "ok"]
    if view_regime == "front": rows = [row for row in rows if row["view"] == "front"]
    elif view_regime != "all_views": raise ValueError(f"Unknown view regime: {view_regime}")
    groups = {part: [row for row in rows if row["partition"] == part] for part in ("train", "validation", "test")}
    if not all(groups.values()): raise ValueError(f"Empty partition in fold {fold}/{view_regime}")
    return groups["train"], groups["validation"], groups["test"]


def classification_metrics(scores: np.ndarray, labels: np.ndarray, classes: int) -> dict[str, object]:
    predictions = scores.argmax(axis=1); correct = int(np.sum(predictions == labels)); per_class, f1_values = [], []
    for index in range(classes):
        tp = int(np.sum((labels == index) & (predictions == index))); fp = int(np.sum((labels != index) & (predictions == index))); fn = int(np.sum((labels == index) & (predictions != index))); support = int(np.sum(labels == index))
        precision = tp / (tp + fp) if tp + fp else 0.0; recall = tp / (tp + fn) if tp + fn else 0.0; f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"class_index": index, "support": support, "precision": precision, "recall": recall, "f1": f1, "accuracy": recall}); f1_values.append(f1)
    top3 = float(np.mean([label in order for label, order in zip(labels, np.argsort(scores, axis=1)[:, -3:])]))
    matrix = [[int(np.sum((labels == i) & (predictions == j))) for j in range(classes)] for i in range(classes)]
    return {"correct": correct, "total": int(len(labels)), "top1": correct / len(labels), "top3": top3, "macro_f1": float(np.mean(f1_values)), "per_class": per_class, "confusion_matrix": matrix}
