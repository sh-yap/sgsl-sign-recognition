#!/usr/bin/env python3
"""Camera-angle (yaw) augmentation for SgSL landmark sequences.

Why this exists
---------------
Accuracy drops by about 13 points when the left/right camera views are
included. The existing training augmentation (time crop, left/right mirror,
noise, point dropout) never shows the model a body seen from another angle.
This module rotates the 3D landmarks around the body's vertical axis during
training, as if the camera had moved around the signer.

Checked on the V2 dataset: for every one of the 288 recordings, rotating the
front clip moves its average posture about 20% closer to the real side clip
of the same recording. The best-matching angle is about -45 degrees for left
clips and +55 degrees for right clips (most between 30 and 75 degrees).

Leak safety
-----------
Rotation is applied ONLY to the training split, on the fly, inside
``RotationAugmentedDataset``. Validation and test data are never rotated, and
nothing is written to disk.
"""
from __future__ import annotations

import math

import numpy as np

from sgsl_adaptation_common import import_baseline

BASELINE = import_baseline()

# Landmark layout used everywhere in this project (75 points per frame):
# 0-32 pose, 33-53 left hand, 54-74 right hand.
POSE, HAND = BASELINE.POSE, BASELINE.HAND
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
# (first index of the hand block, matching pose wrist index).
# Checked on the data: hand block 33 sits on pose wrist 15, block 54 on wrist 16.
HANDS = ((POSE, 15), (POSE + HAND, 16))

# After rotation the 2D shoulder width shrinks (cos of the angle). Dividing by
# a tiny width would blow coordinates up, so the rescale factor is limited.
MIN_WIDTH_RATIO = 0.3
MAX_WIDTH_RATIO = 1.5
# Same coordinate limit as the baseline preprocessing.
COORDINATE_LIMIT = 6.0


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean over the last axis using only masked-in values (0 where none)."""
    count = mask.sum(axis=-1)
    total = np.where(mask, values, 0.0).sum(axis=-1)
    return np.divide(total, count, out=np.zeros_like(total, dtype=np.float32), where=count > 0)


def _shoulder_width(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """2D shoulder width per frame (same measure the baseline normalises by)."""
    width = np.linalg.norm(xyz[:, LEFT_SHOULDER, :2] - xyz[:, RIGHT_SHOULDER, :2], axis=1)
    return np.where(valid, width, np.nan)


def yaw_rotate(base: np.ndarray, degrees: float) -> np.ndarray:
    """Rotate one preprocessed sequence around the body's vertical axis.

    Args:
        base: (frames, 75, 4) array from the baseline ``preprocess()``:
            shoulder-centred, shoulder-width-scaled [x, y, z, confidence].
            Missing points are all zeros.
        degrees: rotation angle. Positive and negative turn opposite ways.

    Returns:
        A new array of the same shape. The input is never modified.
        Confidence values and missing points are left unchanged.
    """
    if base.ndim != 3 or base.shape[1:] != (BASELINE.NODES, 4):
        raise ValueError(f"Expected (frames, {BASELINE.NODES}, 4), got {base.shape}")
    if not math.isfinite(degrees):
        raise ValueError("Rotation angle must be finite")

    out = base.astype(np.float32, copy=True)
    if degrees == 0:
        return out

    detected = out[:, :, 3] > 0
    xyz = out[:, :, :3]  # a view: edits below change `out`
    radians = math.radians(degrees)
    cos, sin = math.cos(radians), math.sin(radians)

    def rotate(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Standard rotation in the x-z (horizontal) plane. y (height) is unchanged.
        return x * cos + z * sin, -x * sin + z * cos

    shoulders_valid = detected[:, LEFT_SHOULDER] & detected[:, RIGHT_SHOULDER]
    width_before = _shoulder_width(xyz, shoulders_valid)

    # --- Step 1: hands -------------------------------------------------------
    # (Done before the body on purpose: it reads the pose wrist depth, which
    # must still be the un-rotated value.)
    # MediaPipe stores hand depth relative to the hand's OWN wrist (wrist z is
    # always 0), not in the body's depth frame. Rotating that directly would
    # mix the wrong depth into x. So, for each hand:
    #   a) place the hand at the body's wrist depth (from the pose landmarks),
    #   b) rotate it together with the body,
    #   c) convert its depth back to the wrist-relative convention the model
    #      expects, so rotated training data looks like real side-view data.
    for start, pose_wrist in HANDS:
        hand = xyz[:, start:start + HAND]           # (frames, 21, 3) view
        hand_detected = detected[:, start:start + HAND]
        frames_with_hand = hand_detected.any(axis=1)
        if not frames_with_hand.any():
            continue
        wrist_ok = hand_detected[:, 0]

        # Reference point of each hand: its wrist, or the mean of its visible
        # points when the wrist itself is missing in that frame.
        reference_x = np.where(wrist_ok, hand[:, 0, 0], _masked_mean(hand[:, :, 0], hand_detected))
        reference_z = np.where(wrist_ok, hand[:, 0, 2], _masked_mean(hand[:, :, 2], hand_detected))

        # Body depth of this wrist. If the pose wrist is missing, assume the
        # hand is level with the shoulders (depth 0 after normalisation).
        body_depth = np.where(detected[:, pose_wrist], xyz[:, pose_wrist, 2], 0.0)

        # a) absolute depth of every hand point
        absolute_z = hand[:, :, 2] - reference_z[:, None] + body_depth[:, None]
        # b) rotate the hand points and the reference point the same way
        new_x, new_z = rotate(hand[:, :, 0], absolute_z)
        _, reference_new_z = rotate(reference_x, body_depth)
        # c) back to wrist-relative depth (plus the original per-frame offset)
        new_z = new_z - reference_new_z[:, None] + reference_z[:, None]

        keep = hand_detected & frames_with_hand[:, None]
        hand[:, :, 0] = np.where(keep, new_x, hand[:, :, 0])
        hand[:, :, 2] = np.where(keep, new_z, hand[:, :, 2])

    # --- Step 2: body (pose) -------------------------------------------------
    # Pose depth is already in the body frame, centred on the shoulder
    # midpoint, so it rotates directly around the origin.
    pose = xyz[:, :POSE]
    pose_x, pose_z = rotate(pose[:, :, 0], pose[:, :, 2])
    pose[:, :, 0], pose[:, :, 2] = pose_x, pose_z

    # --- Step 3: re-scale like the real pipeline would ------------------------
    # The baseline divides every frame by its 2D shoulder width. A rotated body
    # has narrower 2D shoulders, so a real side-view clip ends up scaled up.
    # Reproduce that, so rotated data matches what side-view clips look like.
    width_after = _shoulder_width(xyz, shoulders_valid)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = width_after / width_before
    ratio_ok = np.isfinite(ratio) & (ratio > 0)
    if ratio_ok.any():
        # Frames without both shoulders use the typical ratio of the clip.
        ratio = np.where(ratio_ok, ratio, np.median(ratio[ratio_ok]))
    else:
        # No usable shoulders at all: fall back to the ideal projection.
        ratio = np.full(len(out), abs(cos), dtype=np.float32)
    ratio = np.clip(ratio, MIN_WIDTH_RATIO, MAX_WIDTH_RATIO).astype(np.float32)
    xyz /= ratio[:, None, None]

    # --- Step 4: same clean-up as the baseline --------------------------------
    np.clip(xyz, -COORDINATE_LIMIT, COORDINATE_LIMIT, out=xyz)
    xyz[~detected] = 0
    return out


class RotationAugmentedDataset(BASELINE.LandmarkDataset):
    """Training-only dataset: baseline augmentation + random camera rotation.

    For each sample, with probability ``probability``, the sequence is rotated
    by a random angle in [-max_degrees, +max_degrees] and its hand-local
    features are recomputed. Then the unchanged baseline augmentation (time
    crop, mirror, noise, dropout) runs exactly as for FT2, so the rotation is
    the ONLY difference from FT2.

    There is deliberately no ``augment=False`` option: this class must never
    be used for validation or test data.
    """

    def __init__(self, rows, config: str, frames: int, max_degrees: float, probability: float):
        validate_rotation_settings(max_degrees, probability)
        super().__init__(rows, config, frames=frames, augment=True)
        self.max_degrees = float(max_degrees)
        self.probability = float(probability)

    def __getitem__(self, index: int):
        # Uses NumPy's global random generator, like the baseline augmentation,
        # so runs stay reproducible from the training seed.
        if self.probability <= 0 or np.random.random() >= self.probability:
            return super().__getitem__(index)
        angle = float(np.random.uniform(-self.max_degrees, self.max_degrees))
        base, _ = self.values[index]
        rotated = yaw_rotate(base, angle)
        rotated_sample = (rotated, BASELINE.hand_local(rotated))

        # The baseline __getitem__ reads self.values[index]. Swap in the rotated
        # sample just for this call, then always restore the original, so the
        # stored data is never changed between epochs.
        original = self.values[index]
        self.values[index] = rotated_sample
        try:
            return super().__getitem__(index)
        finally:
            self.values[index] = original


def validate_rotation_settings(max_degrees: float, probability: float) -> None:
    """Reject settings that make no physical sense."""
    if not (math.isfinite(max_degrees) and 0 <= max_degrees <= 90):
        raise ValueError(f"rotation max_degrees must be between 0 and 90, got {max_degrees}")
    if not (math.isfinite(probability) and 0 <= probability <= 1):
        raise ValueError(f"rotation probability must be between 0 and 1, got {probability}")


def rotation_enabled(max_degrees: float, probability: float) -> bool:
    """True only when the settings would actually rotate something."""
    return max_degrees > 0 and probability > 0
