#!/usr/bin/env python3
"""Side-view augmentations for SgSL landmark sequences.

Why this exists
---------------
Accuracy drops by about 13 points when the left/right camera views are
included. The existing training augmentation (time crop, left/right mirror,
noise, 1% point dropout) never shows the model what side views look like.
This module adds two training-only augmentations:

1. Camera rotation (``yaw_rotate``): rotates the 3D landmarks around the
   body's vertical axis, as if the camera had moved.
   Checked on the V2 dataset: for every one of the 288 recordings, rotating
   the front clip moves its average posture about 20% closer to the real side
   clip. The best-matching angle is about -45 degrees for left clips and +55
   degrees for right clips. Result (ft2_rotation_aug, quick screen): no
   detectable gain, because the side-view gap is mostly hidden hands.

2. Hand occlusion (``drop_hand_stretches``): hides a hand for short stretches
   of frames, the way MediaPipe loses a hand that is turned away or behind the
   body. Measured on the 64-frame model input: both hands are visible in 58%
   of front-view frames but only 34% of left-view frames, and missing
   stretches are short (usually 5-12 frames), almost never a whole clip.
   Front clips + this dropout match the real side views closely (both hands
   visible 42% vs 41%).

Leak safety
-----------
Both augmentations are applied ONLY to the training split, on the fly, inside
``ViewAugmentedDataset``. Validation and test data are never changed, and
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

# Hand-occlusion settings, tuned so that front clips + dropout match the real
# side views (both hands visible 42% vs 41% real, more-hidden hand missing 51%
# vs 50%, other hand 20% vs 18%). Hiding only ONE hand matched best.
DROPOUT_STRETCH_FRAMES = (5, 12)       # length of each hidden stretch, in frames
DROPOUT_EXTRA_SHARE = (0.05, 0.25)     # extra share of frames hidden for that hand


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



def drop_hand_stretches(base: np.ndarray, rng=np.random) -> np.ndarray:
    """Hide one hand for short stretches of frames, like side-view occlusion.

    One hand (chosen at random) loses an extra 5-25% of its frames, in
    stretches of 5-12 frames (see the DROPOUT_* settings). The other hand and
    the body are untouched. Hidden points are set to all zeros, exactly how a
    hand that MediaPipe did not find looks after the baseline preprocessing.

    Args:
        base: (frames, 75, 4) array from the baseline ``preprocess()``.
        rng: random source with ``random()`` and ``uniform()``. Defaults to
            NumPy's global generator so training stays seed-reproducible.

    Returns:
        A new array. The input is never modified.
    """
    if base.ndim != 3 or base.shape[1:] != (BASELINE.NODES, 4):
        raise ValueError(f"Expected (frames, {BASELINE.NODES}, 4), got {base.shape}")
    out = base.astype(np.float32, copy=True)
    frames = len(out)
    shortest, longest = DROPOUT_STRETCH_FRAMES

    start, _ = HANDS[0] if rng.random() < 0.5 else HANDS[1]  # which hand to hide
    low, high = DROPOUT_EXTRA_SHARE
    target = int(round(float(rng.uniform(low, high)) * frames))
    visible = (out[:, start:start + HAND, 3] > 0).any(axis=1)
    if target <= 0 or not visible.any():
        return out

    hidden = np.zeros(frames, dtype=bool)
    # Add random stretches until enough VISIBLE frames are newly hidden.
    # The attempt limit guarantees the loop always ends, even for clips where
    # the hand is visible in only a few frames.
    for _ in range(50):
        if (hidden & visible).sum() >= target:
            break
        length = min(frames, int(rng.uniform(shortest, longest + 1)))
        first = int(rng.uniform(0, frames - length + 1))
        hidden[first:first + length] = True
    out[hidden, start:start + HAND, :] = 0
    return out


class ViewAugmentedDataset(BASELINE.LandmarkDataset):
    """Training-only dataset: baseline augmentation + side-view augmentations.

    For each sample:
      1. with probability ``rotation_probability``, rotate by a random angle in
         [-rotation_max_degrees, +rotation_max_degrees];
      2. with probability ``dropout_probability``, hide one hand for short
         stretches (``drop_hand_stretches``);
      3. recompute the hand-local features, then run the unchanged baseline
         augmentation (time crop, mirror, noise, point dropout) exactly as for
         FT2. So these steps are the ONLY difference from FT2.

    A step whose probability is 0 is skipped and draws no random numbers, so
    turning one augmentation on never changes how the other behaves.

    There is deliberately no ``augment=False`` option: this class must never
    be used for validation or test data.
    """

    def __init__(self, rows, config: str, frames: int, rotation_max_degrees: float = 0.0,
                 rotation_probability: float = 0.0, dropout_probability: float = 0.0):
        validate_rotation_settings(rotation_max_degrees, rotation_probability)
        validate_dropout_settings(dropout_probability)
        super().__init__(rows, config, frames=frames, augment=True)
        self.rotation_max_degrees = float(rotation_max_degrees)
        self.rotation_probability = float(rotation_probability)
        self.dropout_probability = float(dropout_probability)

    def __getitem__(self, index: int):
        # Uses NumPy's global random generator, like the baseline augmentation,
        # so runs stay reproducible from the training seed.
        base, _ = self.values[index]
        sample, changed = base, False
        if rotation_enabled(self.rotation_max_degrees, self.rotation_probability) and np.random.random() < self.rotation_probability:
            angle = float(np.random.uniform(-self.rotation_max_degrees, self.rotation_max_degrees))
            sample, changed = yaw_rotate(sample, angle), True
        if self.dropout_probability > 0 and np.random.random() < self.dropout_probability:
            sample, changed = drop_hand_stretches(sample), True
        if not changed:
            return super().__getitem__(index)

        # The baseline __getitem__ reads self.values[index]. Swap in the changed
        # sample just for this call, then always restore the original, so the
        # stored data is never changed between epochs.
        original = self.values[index]
        self.values[index] = (sample, BASELINE.hand_local(sample))
        try:
            return super().__getitem__(index)
        finally:
            self.values[index] = original


def validate_rotation_settings(max_degrees: float, probability: float) -> None:
    """Reject rotation settings that make no physical sense."""
    if not (math.isfinite(max_degrees) and 0 <= max_degrees <= 90):
        raise ValueError(f"rotation max_degrees must be between 0 and 90, got {max_degrees}")
    if not (math.isfinite(probability) and 0 <= probability <= 1):
        raise ValueError(f"rotation probability must be between 0 and 1, got {probability}")


def validate_dropout_settings(probability: float) -> None:
    """Reject hand-dropout settings outside [0, 1]."""
    if not (math.isfinite(probability) and 0 <= probability <= 1):
        raise ValueError(f"hand dropout probability must be between 0 and 1, got {probability}")


def rotation_enabled(max_degrees: float, probability: float) -> bool:
    """True only when the settings would actually rotate something."""
    return max_degrees > 0 and probability > 0


def augmentation_enabled(variant) -> bool:
    """True when a fine-tuning variant uses any side-view augmentation."""
    return variant is not None and (
        rotation_enabled(variant.rotation_max_degrees, variant.rotation_probability)
        or variant.hand_dropout_probability > 0
    )
