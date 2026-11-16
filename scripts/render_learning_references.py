"""Render faceless reference clips from SgSL landmark caches.

Run from the repository root with NumPy, Pillow, and PyAV installed:
    python -m scripts.render_learning_references --bundle BUNDLE --plan PLAN --output DIRECTORY
The plan maps each gloss to sample_id, start_frame, end_frame, and active_hands.
Frame bounds are inclusive and hands are anatomical left/right landmark slots.
An optional mirror_handshape_from is for a confirmed symmetric handshape only.
fingertip_contact defines Bed's held pose for a stable handshape and fingertip alignment.
support_hand_pose specifies visible same-take frames for Soon's occluded open hand.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import tempfile

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONT = ROOT / 'demo/static/assets/manrope-variable.ttf'
SIGNBANK = ROOT / 'baseline/asl_to_signbank_module_v3'
V3_FINGERPRINT = '45ac65ee3cae77cb8628698fbd1e40afe5fed321f9a511281befadca65816854'
WIDTH, HEIGHT, SUPERSAMPLE = 1120, 630, 2
SIZE = (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE)
CHAINS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20), (1, 2, 3, 4))
PALM = (0, 1, 5, 9, 13, 17)
THUMB = '#f9bc7c'
LIMB_EDGE = '#264b52'
SMOOTH_WEIGHTS = np.array([1, 4, 6, 4, 1]) / 16
PATH_WEIGHTS = np.array([1, 2, 1]) / 4
REST_HAND = np.array([
    [0, 0], [-.072, .064], [-.105, .133], [-.119, .189], [-.113, .224],
    [-.064, .153], [-.072, .247], [-.064, .293], [-.051, .323],
    [-.015, .168], [-.008, .275], [.006, .331], [.024, .356],
    [.037, .163], [.053, .257], [.068, .307], [.083, .329],
    [.081, .144], [.112, .223], [.123, .260], [.133, .277],
])


def file_sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def rotations(angles):
    cos, sin = np.cos(angles), np.sin(angles)
    return np.stack((cos, -sin, sin, cos), axis=1).reshape(-1, 2, 2)


def restore_support_hand(raw, hands, start, end, aspect, support_pose):
    """Attach the same take's open-hand shape to the measured wrist and palm direction."""
    first, last = support_pose
    if not 0 <= first < last < start:
        raise ValueError('Choose visible support-hand frames before the signed interval.')
    scale = np.array([aspect, 1.])
    source = raw[first:last + 1, 33:54]
    # The pose tracker retains a wrist and three coarse landmarks even when the
    # detailed hand tracker loses the open hand behind the moving fist.
    pose = raw[:, [15, 17, 19, 21]]
    source_pose, target_pose = pose[first:last + 1], pose[start:end + 1]
    if (not (source[..., 3] > 0).all() or not (target_pose[..., 3] >= .85).all()
            or not np.isfinite(source).all() or not np.isfinite(target_pose).all()):
        raise ValueError('Support hand template or pose landmarks are unreliable.')
    template = np.median((source[..., :2] - source_pose[:, :1, :2]) * scale, axis=0)
    source_axis = np.median((source_pose[:, 1:, :2].mean(axis=1) - source_pose[:, 0, :2]) * scale, axis=0)
    target_axis = (target_pose[:, 1:, :2].mean(axis=1) - target_pose[:, 0, :2]) * scale
    if np.linalg.norm(source_axis) < .02 or np.any(np.linalg.norm(target_axis, axis=1) < .02):
        raise ValueError('Support hand direction cannot be resolved.')
    angle = np.arctan2(target_axis[:, 1], target_axis[:, 0]) - np.arctan2(source_axis[1], source_axis[0])
    estimates = np.einsum('tij,kj->tki', rotations(angle), template) / scale + target_pose[:, :1, :2]
    support = hands[:, 0]
    missing = ~(support[:, :, 3] > 0).all(axis=1)
    support[missing, :, :2] = estimates[missing]
    support[missing, :, 3] = 1


def lock_yes_handshape(hands, start, hold, aspect):
    """Keep the observed Y shape and drive the nod with the tracked palm."""
    first, last = (frame - start for frame in hold)
    if not 0 <= first < last < len(hands):
        raise ValueError('Choose a Y-hand hold within the Yes interval.')
    hand = hands[:, 0]
    scale = np.array([aspect, 1., aspect])
    if not np.isfinite(hand).all() or np.any(hand[:, :, 3] <= 0):
        raise ValueError('The Yes signing hand must be tracked throughout.')
    local = (hand[:, :, :3] - hand[:, :1, :3]) * scale
    knuckles = [5, 9, 13, 17]

    def rotate_shape(shape, observed):
        u, _, vt = np.linalg.svd(shape[knuckles].T @ observed[knuckles])
        u[:, -1] *= np.linalg.det(u @ vt)
        return shape @ u @ vt

    upright = local[(first + last) // 2]
    template = np.median([rotate_shape(points, upright) for points in local[first:last + 1]], axis=0)
    adjusted = np.array([rotate_shape(template, points) for points in local])
    hand[:, :, :3] = hand[:, :1, :3] + adjusted / scale


def restore_brother_lead_in(body, hands, aspect, tracked_start):
    """Keep Brother's unraised right hand visible until both index fingers sign."""
    scale = np.array([aspect, 1.])
    span = np.median(np.linalg.norm((body[:, 0, :2] - body[:, 1, :2]) * scale, axis=1))
    wrists = body[:tracked_start, 5, :2]
    right = hands[:, 1]
    if (not 0 < tracked_start < len(right) or np.any(body[:tracked_start, 5, 3] < .4)
            or np.any(right[tracked_start, :, 3] <= 0)):
        raise ValueError('Brother requires a tracked wrist followed by a visible right hand.')
    rest_shape = REST_HAND * [-span / aspect, span]
    shape = right[tracked_start, :, :2] - right[tracked_start, 0, :2]
    weight = np.clip((np.arange(tracked_start) - tracked_start + 6) / 6, 0, 1)[:, None, None]
    estimate = wrists[:, None] + rest_shape * (1 - weight) + shape * weight
    missing = ~(right[:tracked_start, :, 3] > 0).all(axis=1)
    right[:tracked_start, :, :2][missing] = estimate[missing]
    right[:tracked_start, :, 3][missing] = 1


def load_landmarks(bundle, label, row, sample):
    signbank = row.get('language') == 'sls'
    if signbank:
        if row['normalized_gloss'] != label or row['review_status'] != 'official_page_label_and_decode_verified':
            raise ValueError('Expected a reviewed SgSL SignBank example for this sign.')
        directory = SIGNBANK / 'landmarks/full/sls/zero_shot_test'
        path = (ROOT / row['landmark_file_full']).resolve()
        if not path.is_relative_to(directory) or file_sha256(path) != sample['landmark_sha256']:
            raise ValueError('SignBank landmark cache does not match the render plan.')
        width, height, frame_rate = row['width'], row['height'], row['fps']
    else:
        if row['label'] != label or row['view'] != 'front' or row['hand_extraction_configuration'] != 'D':
            raise ValueError('Expected a front-view V3 configuration D sample for this sign.')
        path = (bundle / row['feature_cache']).resolve()
        if not path.is_relative_to(bundle) or file_sha256(path) != row['landmark_sha256']:
            raise ValueError('Landmark cache does not match the selected V3 manifest.')
        width, height, frame_rate = row['output_width'], row['output_height'], row['sampled_fps']
    start, end = sample['start_frame'], sample['end_frame']
    active_hands = sample['active_hands']
    if not active_hands or len(set(active_hands)) != len(active_hands) or set(active_hands) - {'left', 'right'}:
        raise ValueError('Choose one or both anatomical hand slots.')
    active = [name in active_hands for name in ('left', 'right')]
    aspect = int(width) / int(height)
    fps = Fraction(frame_rate).limit_denominator(1001)
    if fps <= 0 or aspect <= 0:
        raise ValueError('Expected positive source dimensions and frame rate.')
    with np.load(path, allow_pickle=False) as cache:
        if signbank and (cache['language'].item(), cache['gloss'].item(), cache['sample_id'].item()) != (
                'sls', label, row['sample_id']):
            raise ValueError('Unexpected SgSL metadata in the SignBank landmark cache.')
        raw = cache['landmarks']
        if raw.ndim != 3 or raw.shape[1:] != (75, 4) or not 0 <= start < end < len(raw):
            raise ValueError('Invalid landmark sequence or frame interval.')
        # Only shoulder, elbow, wrist, and hand geometry may enter the rendering.
        body = raw[start:end + 1, 11:17].copy()
        hands = raw[start:end + 1, 33:75].reshape(-1, 2, 21, 4).copy()
        support_pose = sample.get('support_hand_pose')
        if support_pose is not None:
            if label != 'soon' or not all(active):
                raise ValueError('Support hand reconstruction is reserved for Soon.')
            restore_support_hand(raw, hands, start, end, aspect, support_pose)
        y_hand_hold = sample.get('y_hand_hold')
        if y_hand_hold is not None:
            if label != 'yes' or active != [True, False]:
                raise ValueError('The fixed Y hand applies to the left-hand Yes take only.')
            lock_yes_handshape(hands, start, y_hand_hold, aspect)
        right_joins_at = sample.get('right_joins_at')
        if right_joins_at is not None:
            if label != 'brother' or not all(active):
                raise ValueError('The relaxed right-hand lead-in applies to Brother only.')
            restore_brother_lead_in(body, hands, aspect, right_joins_at - start)
    return body, hands, active, aspect, fps


def visible_hand_geometry(hands, body, aspect, shoulder_span):
    xy = hands[..., :2].astype(float) * [aspect, 1.]
    valid = (hands[..., 3] > 0).all(axis=2) & np.isfinite(xy).all(axis=(2, 3))
    wrists = body[:, 4:6, :2] * [aspect, 1.]
    reliable = (body[:, 4:6, 3] >= .4) & np.isfinite(wrists).all(axis=2)
    own_dist = np.linalg.norm(xy[:, :, 0] - wrists, axis=-1) / shoulder_span
    other_dist = np.linalg.norm(xy[:, :, 0] - wrists[:, ::-1], axis=-1) / shoulder_span
    # Correct confidently swapped detections and discard duplicates of the other hand.
    likely_swapped = (valid & reliable & reliable[:, ::-1] & (own_dist > .55)
                      & (other_dist < .35) & (own_dist - other_dist > .40))
    for frame in np.flatnonzero(likely_swapped.any(axis=1)):
        if likely_swapped[frame].all():
            xy[frame] = xy[frame, ::-1]
            continue
        wrong = int(np.argmax(likely_swapped[frame]))
        other = 1 - wrong
        if not valid[frame, other]:
            xy[frame, other] = xy[frame, wrong]
            valid[frame, other] = True
        valid[frame, wrong] = False
    xy[~valid] = np.nan
    for slot, tracked in enumerate(valid.T):
        indices = np.flatnonzero(tracked)
        for before, after in zip(indices[:-1], indices[1:]):
            gap = after - before
            if gap == 1 or gap > 7:
                continue
            first, last = xy[before, slot], xy[after, slot]
            shape_difference = np.median(np.linalg.norm((first - first[:1]) - (last - last[:1]), axis=1))
            short_occlusion = (shape_difference <= .14 * shoulder_span
                               and np.linalg.norm(last[0] - first[0]) <= .55 * shoulder_span)
            if gap <= 4 or short_occlusion:
                weight = (np.arange(1, gap) / gap)[:, None, None]
                xy[before + 1:after, slot] = (1 - weight) * first + weight * last
    return xy


def smooth_track(track, scale, excursion, agreement, weights=SMOOTH_WEIGHTS):
    """Remove isolated jumps and smooth each visible run without shifting its timing."""
    smoothed = track.copy()
    valid = np.isfinite(track).all(axis=tuple(range(1, track.ndim)))
    frames = np.flatnonzero(valid)
    if not len(frames):
        return smoothed
    runs = np.split(frames, np.flatnonzero(np.diff(frames) > 1) + 1)
    offsets = np.arange(len(weights)) - len(weights) // 2
    for run in runs:
        points = track[run].copy()
        before, current, after = points[:-2], points[1:-1], points[2:]
        middle = (before + after) / 2
        residual = np.linalg.norm(current - middle, axis=-1)
        neighbour_change = np.linalg.norm(before - after, axis=-1)
        spikes = ((residual > excursion * scale) & (neighbour_change < agreement * scale)
                  & (residual > 1.5 * neighbour_change))
        current[spikes] = middle[spikes]
        windows = np.clip(np.arange(len(run))[:, None] + offsets, 0, len(run) - 1)
        smoothed[run] = np.einsum('w,tw...->t...', weights, points[windows])
    return smoothed


def stabilize_framing(body, hands, credible_shoulders, span):
    """Remove projected shoulder drift and roll with one shared transform per frame."""
    left, right = body[:, 0], body[:, 1]
    axes = left - right
    width = np.linalg.norm(axes, axis=1)
    roll = np.arctan2(axes[:, 1], axes[:, 0])
    stable = (credible_shoulders & (width >= .78 * span) & (width <= 1.25 * span)
              & (abs(roll) <= np.deg2rad(15)))
    if not stable.any():
        stable = credible_shoulders
    frames = np.arange(len(body))
    midpoint = (left + right) / 2
    centres = np.column_stack([np.interp(frames, frames[stable], axis[stable]) for axis in midpoint.T])
    angles = np.interp(frames, frames[stable], np.clip(roll[stable], -np.pi / 12, np.pi / 12))
    centres = smooth_track(centres, span, .055, .09)
    angles = smooth_track(angles[:, None], 1, .07, .10).ravel()
    rotation = rotations(-angles)
    body = np.einsum('tij,tkj->tki', rotation, body - centres[:, None]) / span
    hands = np.einsum('tij,thkj->thki', rotation, hands - centres[:, None, None]) / span
    return body, hands


def show_depth(body, body_xy, hands, aspect, span, view_angle):
    # Body depth is measured relative to the shoulders. Use a mild oblique
    # projection and cap depth excursions, which are noisy in a monocular take.
    depth = (body[:, 2:, 2] - body[:, :2, 2].mean(axis=1, keepdims=True)) * aspect / span
    for column in depth.T:
        valid = np.isfinite(column)
        if not valid.any():
            column[:] = 0
        else:
            middle = np.median(column[valid])
            column[:] = np.clip(np.where(valid, column, middle) - middle, -.55, .55)
    depth = smooth_track(depth[:, :, None], 1, .08, .12).squeeze(-1)
    angle = np.deg2rad(view_angle)
    body_xy[:, 2:, 0] = np.cos(angle) * body_xy[:, 2:, 0] + np.sin(angle) * depth
    hands[..., 0] = np.cos(angle) * hands[..., 0] + np.sin(angle) * depth[:, 2:, None]


def project_landmarks(body, raw_hands, active, aspect, mirror_from=None, contact=None,
                      view_angle=0, detail_motion=0, detail_zoom=1, detail_anchor=None):
    body_xy = body[..., :2] * [aspect, 1.]
    credible_body = (body[..., 3] >= .4) & np.isfinite(body_xy).all(axis=2)
    level_shoulders = credible_body[:, :2].all(axis=1)
    shoulders = body_xy[level_shoulders, :2]
    if not len(shoulders):
        raise ValueError('No reliable shoulder positions in the chosen interval.')
    span = np.median(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1))
    if span <= .03:
        raise ValueError('Shoulders are too close for a readable front view.')
    body_xy[~credible_body] = np.nan
    hands = visible_hand_geometry(raw_hands, body, aspect, span)
    body_xy, hands = stabilize_framing(body_xy, hands, level_shoulders, span)
    if view_angle:
        show_depth(body, body_xy, hands, aspect, span, view_angle)
    for joint in range(2, body_xy.shape[1]):
        body_xy[:, joint] = smooth_track(body_xy[:, joint], 1, .065, .10)
    for slot in range(hands.shape[1]):
        wrist = hands[:, slot, 0]
        observed = np.flatnonzero(np.isfinite(wrist).all(axis=1))
        if len(observed):
            # Lead-in or release frames can lose the fingers before losing the
            # wrist. Carry the nearest recorded handshape only at short edges.
            for anchor, edge in ((observed[0], np.arange(observed[0])),
                                 (observed[-1], np.arange(observed[-1] + 1, len(hands)))):
                if 0 < len(edge) <= 7:
                    pose_wrist = body_xy[:, 4 + slot]
                    hands[edge, slot] = hands[anchor, slot] + (pose_wrist[edge] - pose_wrist[anchor])[:, None]
        if not active[slot]:
            # Keep an idle arm visible when the detector drops its relaxed hand.
            # Reliable visible fingers and all signing hands still come from the take.
            missing = ~np.isfinite(wrist).all(axis=1)
            pose_wrist = body_xy[missing, 4 + slot]
            hands[missing, slot] = pose_wrist[:, None] + REST_HAND * [1 - 2 * slot, 1]
        fingers = hands[:, slot] - wrist[:, None]
        if np.isfinite(wrist).any():
            extent = np.nanmedian(np.linalg.norm(fingers[:, 1:], axis=-1))
            wrist = smooth_track(wrist, 1, .065, .10, PATH_WEIGHTS)
            fingers = smooth_track(fingers, max(extent, .08), .25, .25)
            hands[:, slot] = wrist[:, None] + fingers
    if mirror_from is not None:
        other = 1 - mirror_from
        indices = np.flatnonzero(np.isfinite(hands).all(axis=(1, 2, 3)))
        source = hands[indices, mirror_from]
        shape = source - source[:, :1]
        if contact is not None:
            # Bed keeps the same finger configuration while the hands move in.
            # Use the observed hold as a rigid template and retain palm rotation.
            held = (contact[0] <= indices) & (indices <= contact[1])
            if not held.any():
                raise ValueError('No paired hand tracking during Bed contact.')
            angles = np.arctan2(shape[:, 9, 1], shape[:, 9, 0])
            local = np.einsum('tij,tkj->tki', rotations(-angles[held]), shape[held])
            template = np.median(local, axis=0)
            shape = np.einsum('tij,kj->tki', rotations(angles), template)
            hands[indices, mirror_from] = source[:, :1] + shape
        hands[indices, other] = hands[indices, other, :1] + shape * [-1, 1]
        if contact is not None:
            ramp = np.interp(indices, [contact[0] - 5, contact[0], contact[1], contact[1] + 5], [0, 1, 1, 0])
            tips = hands[indices][:, :, [12, 16]].mean(axis=2)
            delta = tips[:, 0] - tips[:, 1]
            distance = np.linalg.norm(delta, axis=1)
            weight = .5 * ramp * np.maximum(0, 1 - .018 / np.maximum(distance, .018))
            # Translate each full hand a little at contact to avoid bending or
            # extending a finger to compensate for projection error.
            adjustment = delta[:, None] * weight[:, None, None]
            hands[indices, 0] -= adjustment
            hands[indices, 1] += adjustment
    visible = np.isfinite(hands[..., 0]).all(axis=2)
    if not visible[:, active].any(axis=0).all():
        raise ValueError('An emphasized hand has no reliable frames.')

    # Frame the original hand paths with a stationary, front-facing torso.
    extents = np.concatenate((body_xy[:, 2:].reshape(-1, 2), hands.reshape(-1, 2)))
    max_x = max(.7, np.nanmax(abs(extents[:, 0]))) + .15
    top = min(-1.26, np.nanmin(extents[:, 1])) - .15
    bottom = max(2.0, np.nanmax(extents[:, 1])) + .14
    scale = min(118., 287 / max_x, 535 / (bottom - top))
    centre = np.array([321., 315. - (top + bottom) * scale / 2])

    inset = hands[:, active].copy()
    if sum(active) == 1:
        wrist = inset[:, :, :1].copy()
        inset -= wrist
        inset += detail_motion * (wrist - np.nanmedian(wrist, axis=0))
    else:
        # Follow the midpoint of the hands in the close-up. Fill gaps only in the
        # camera centre, leaving absent finger geometry hidden.
        wrists = inset[:, :, 0].copy()
        frames = np.arange(len(wrists))
        for slot, tracked in enumerate(visible[:, active].T):
            for axis in (0, 1):
                wrists[~tracked, slot, axis] = np.interp(frames[~tracked], frames[tracked],
                                                         wrists[tracked, slot, axis])
        # A steady support hand can anchor the close-up so the whole sweep is visible.
        anchor = wrists.mean(axis=1) if detail_anchor is None else wrists[:, detail_anchor]
        inset -= anchor[:, None, None]
    low, high = np.nanmin(inset, axis=(0, 1, 2)), np.nanmax(inset, axis=(0, 1, 2))
    size = np.maximum(high - low, .15)
    fit = (365, 350) if sum(active) == 1 else (347, 322)
    inset = (inset - (low + high) / 2) * min(fit[0] / size[0], fit[1] / size[1])
    if detail_zoom > 1:
        # Bounded zoom keeps near-contact fingertips readable in the inset.
        extent = np.max(np.where(np.isfinite(inset), abs(inset), 0), axis=(1, 2))
        maximum = np.min([194, 172] / np.maximum(extent, 1), axis=1)
        zoom = smooth_track(np.minimum(maximum, detail_zoom)[:, None], 1, .08, .12).ravel()
        inset *= np.minimum(zoom, maximum)[:, None, None, None]
    inset += [855., 341.]
    return centre, scale, body_xy[:, 2:] * scale + centre, hands * scale + centre, inset


def pixels(values):
    return tuple(round(value * SUPERSAMPLE) for value in values)


def disk(draw, centre, radius, colour):
    x, y = centre
    draw.ellipse(pixels((x - radius, y - radius, x + radius, y + radius)), fill=colour)


def polygon(draw, points, colour):
    draw.polygon([pixels(point) for point in points], fill=colour)


def stroke(draw, points, colour, width):
    draw.line([pixels(point) for point in points], fill=colour, width=round(width * SUPERSAMPLE), joint='curve')


def rounded_box(draw, bounds, radius, colour, outline=None):
    draw.rounded_rectangle(pixels(bounds), radius=radius * SUPERSAMPLE, fill=colour,
                           outline=outline, width=SUPERSAMPLE)


def smooth_outline(knots):
    points = np.asarray(knots)
    time = np.linspace(0, 1, 11, endpoint=False)[:, None]
    outline = []
    for i in range(len(points)):
        a, b, c, d = points[(np.arange(i - 1, i + 3)) % len(points)]
        outline.extend((2 * b + (c - a) * time + (2 * a - 5 * b + 4 * c - d) * time ** 2
                        + (-a + 3 * b - 3 * c + d) * time ** 3) / 2)
    return outline


def gradient(size, dark, light, centre, spread):
    y, x = np.indices((size[1], size[0]), dtype=np.float32)
    intensity = np.exp(-((x / size[0] - centre[0]) / spread[0]) ** 2
                       - ((y / size[1] - centre[1]) / spread[1]) ** 2)
    return Image.fromarray(np.uint8(np.array(dark) + intensity[..., None] * (np.array(light) - dark)))


def shaded_shape(image, outline, dark, light, centre, spread):
    raster = np.asarray([pixels(point) for point in outline])
    lo, hi = raster.min(axis=0), raster.max(axis=0)
    size = tuple(hi - lo + 1)
    mask = Image.new('L', size)
    ImageDraw.Draw(mask).polygon(list(map(tuple, raster - lo)), fill=255)
    image.paste(gradient(size, dark, light, centre, spread), tuple(lo), mask)


def mannequin(image, centre, scale):
    draw = ImageDraw.Draw(image)
    x, y = centre
    neck_width = .125 * scale
    rounded_box(draw, (x - neck_width, y - .34 * scale, x + neck_width, y + .14 * scale),
                min(13, round(neck_width)), '#a0b2ad')
    head = [
        (0, -1.23), (-.25, -1.14), (-.39, -.91), (-.39, -.65), (-.27, -.43),
        (-.14, -.30), (0, -.25), (.14, -.30), (.27, -.43), (.39, -.65), (.39, -.91), (.25, -1.14),
    ]
    shaded_shape(image, smooth_outline(np.asarray(head) * scale + centre),
                 [129, 155, 151], [230, 234, 214], [.5, .27], [.68, .69])
    shirt = [
        (0, -.15), (-.19, -.14), (-.43, -.10), (-.59, .12), (-.52, .63), (-.49, 1.13),
        (-.49, 1.69), (-.39, 1.86), (0, 1.95), (.39, 1.86), (.49, 1.69), (.49, 1.13),
        (.52, .63), (.59, .12), (.43, -.10), (.19, -.14),
    ]
    outline = smooth_outline(np.asarray(shirt) * scale + centre)
    shaded_shape(image, outline, [35, 74, 80], [87, 157, 149], [.5, .31], [.52, .62])
    stroke(draw, outline + outline[:1], '#508c88', 1)
    collar = np.asarray([(-.18, -.13), (-.13, -.05), (-.06, -.01), (0, .01),
                         (.06, -.01), (.13, -.05), (.18, -.13)]) * scale + centre
    polygon(draw, collar, '#a7b6ae')
    stroke(draw, collar, '#37676c', 3)


def tapered_segment(draw, start, end, start_radius, end_radius, colour):
    offset = end - start
    length = np.linalg.norm(offset)
    if length > .01:
        normal = np.array([-offset[1], offset[0]]) / length
        corners = (start + start_radius * normal, end + end_radius * normal,
                   end - end_radius * normal, start - start_radius * normal)
        polygon(draw, corners, colour)
    disk(draw, start, start_radius, colour)
    disk(draw, end, end_radius, colour)


def sleeve(draw, shoulder, elbow, wrist, scale, active):
    if not np.isfinite(elbow).all():
        return
    shoulder_width, elbow_width, wrist_width = scale * np.array([.156, .119, .07])
    segments = [(shoulder, elbow, shoulder_width, elbow_width, '#407d81' if active else '#3c767b')]
    if np.isfinite(wrist).all():
        segments.append((elbow, wrist, elbow_width, wrist_width, '#4a9291' if active else '#477d83'))
    for start, end, first, last, _ in segments:
        tapered_segment(draw, start, end, first + .9, last + .9, LIMB_EDGE)
    for start, end, first, last, colour in segments:
        tapered_segment(draw, start, end, first, last, colour)


def draw_hand(draw, points, thickness, role, inset=False, highlight_index=False):
    palm = points[list(PALM)]
    palm_colour = {'primary': '#79bfb0', 'partner': '#7ea7c4', 'rest': '#9cb0a8'}[role]
    finger_colours = {'primary': ('#c0efda', '#a8e3d1', '#9cd7c9', '#90c9bf'),
                      'partner': ('#d0e4f6', '#bbd8f1', '#a7cbe6', '#94bbd8'),
                      'rest': ('#aebbb0',) * 4}[role]
    polygon(draw, palm, palm_colour)
    for start, end in zip(palm, np.roll(palm, -1, axis=0)):
        tapered_segment(draw, start, end, thickness * .27, thickness * .27, palm_colour)
    for finger, chain in enumerate(CHAINS):
        thumb = finger == 4
        colour = (THUMB if role != 'rest' else finger_colours[0]) if thumb else finger_colours[finger]
        if highlight_index and finger == 0:
            colour = '#e6eeae'
        for joint, (start, end) in enumerate(zip(chain, chain[1:])):
            radius = thickness * (1 - joint * .17) / 2
            tapered_segment(draw, points[start], points[end], radius + 1.1, radius + .8, LIMB_EDGE)
            tapered_segment(draw, points[start], points[end], radius, radius * .92, colour)
        if inset:
            for joint in chain[1:-1]:
                disk(draw, points[joint], 1.8, '#8c643d' if thumb else '#3b6161')


class ReferenceRenderer:
    def __init__(self, body, hands, active, aspect, mirror_from=None, contact=None,
                 front_hand=None, view_angle=0, detail_motion=0, detail_zoom=1, highlight_index=False,
                 detail_anchor=None):
        centre, self.scale, self.body, self.hands, self.detail = project_landmarks(
            body, hands, active, aspect, mirror_from, contact, view_angle, detail_motion, detail_zoom, detail_anchor)
        self.shoulders = centre + self.scale * np.array([[.5, 0.], [-.5, 0.]])
        self.active_slots = np.flatnonzero(active)
        self.front_hand = front_hand
        self.highlight_index = highlight_index
        self.roles = ['rest', 'rest']
        for slot, role in zip(self.active_slots, ('primary', 'partner')):
            self.roles[slot] = role

        self.rest_arms = centre + self.scale * np.array([[.61, .81], [-.61, .81], [.69, 1.59], [-.69, 1.59]])
        rest_shape = REST_HAND * np.array([[[1, 1]], [[-1, 1]]])
        self.rest_hands = self.rest_arms[2:, None] + self.scale * rest_shape
        anchors = [855.] if len(self.active_slots) == 1 else [952., 758.]
        self.rest_detail = 250 * rest_shape[self.active_slots] + np.array([[x, 300.] for x in anchors])[:, None]

        self.base = gradient(SIZE, [15, 24, 28], [35, 64, 64], [.30, .47], [.50, .67])
        draw = ImageDraw.Draw(self.base)
        rounded_box(draw, (635, 75, 1076, 556), 30, '#15292e', '#385254')
        rounded_box(draw, (751, 118, 971, 159), 22, '#1d363a')
        font = ImageFont.truetype(FONT, size=19 * SUPERSAMPLE)
        font.set_variation_by_name('Bold')
        title = 'SIGNING HANDS' if len(self.active_slots) == 2 else 'SIGNING HAND'
        draw.text(pixels((861, 138)), title, anchor='mm', font=font, fill='#c0d9d4')
        mannequin(self.base, centre, self.scale)

    def frame(self, index, rest=0.):
        image = self.base.copy()
        draw = ImageDraw.Draw(image)
        arms, hands, detail = self.body[index], self.hands[index], self.detail[index]
        if rest > 0:
            arms = self.rest_arms * rest + np.where(np.isfinite(arms), arms, self.rest_arms) * (1 - rest)
            hands = self.hands_to_rest(hands, self.rest_hands, rest)
            detail = self.hands_to_rest(detail, self.rest_detail, rest)
        order = sorted(range(2), key=lambda slot: self.roles[slot] != 'rest')
        for slot in order:
            points = hands[slot]
            wrist = points[0] if np.isfinite(points).all() else arms[2 + slot]
            active = self.roles[slot] != 'rest'
            sleeve(draw, self.shoulders[slot], arms[slot], wrist, self.scale, active)
            if self.front_hand is None and np.isfinite(points).all():
                draw_hand(draw, points, 6.7 if active else 5.2, self.roles[slot])
        if self.front_hand is not None:
            for slot in (1 - self.front_hand, self.front_hand):
                if np.isfinite(hands[slot]).all():
                    draw_hand(draw, hands[slot], 6.7, self.roles[slot])
        detail_order = sorted(range(len(self.active_slots)), key=lambda i: self.active_slots[i] == self.front_hand)
        for i in detail_order:
            slot = self.active_slots[i]
            hand = detail[i]
            if np.isfinite(hand).all():
                draw_hand(draw, hand, 13 if len(self.active_slots) == 2 else 15, self.roles[slot], inset=True,
                          highlight_index=self.highlight_index)
        return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

    @staticmethod
    def hands_to_rest(points, resting, amount):
        if amount == 1:
            return resting
        source = np.where(np.isfinite(points).all(axis=(1, 2))[:, None, None], points, resting)
        shape = source - source[:, :1]
        rest_shape = resting - resting[:, :1]
        start = np.arctan2(shape[:, 9, 1], shape[:, 9, 0])
        end = np.arctan2(rest_shape[:, 9, 1], rest_shape[:, 9, 0])
        delta = np.arctan2(np.sin(end - start), np.cos(end - start))
        aligned = np.einsum('hij,hkj->hki', rotations(-delta), rest_shape)
        blended = (1 - amount) * shape + amount * aligned
        wrists = (1 - amount) * source[:, :1] + amount * resting[:, :1]
        return np.einsum('hij,hkj->hki', rotations(amount * delta), blended) + wrists


def choose_poster(renderer):
    hands = renderer.hands[:, renderer.active_slots]
    tracked = np.isfinite(hands).all(axis=(1, 2, 3))
    if not tracked.any():
        tracked = np.isfinite(hands).all(axis=(2, 3)).any(axis=1)
    # Pick a clear frame around the middle of the gesture with hands elevated.
    elevation = np.nanmean(hands[tracked, :, 0, 1], axis=1)
    indices = np.flatnonzero(tracked)
    position = abs(indices / (len(hands) - 1) - .5)
    return int(indices[np.argmin(elevation + 1.05 * renderer.scale * position)])


def render_reference(job):
    bundle, out, label, row, sample = job
    try:
        body, hands, active, aspect, fps = load_landmarks(bundle, label, row, sample)
        mirror_hand = sample.get('mirror_handshape_from')
        mirror_from = None
        if mirror_hand is not None:
            if not all(active) or mirror_hand not in ('left', 'right'):
                raise ValueError('Mirrored handshape requires one source and two active hands.')
            mirror_from = ('left', 'right').index(mirror_hand)
        contact = sample.get('fingertip_contact')
        if contact is not None:
            first, last = contact
            start = sample['start_frame']
            if label != 'bed' or mirror_from is None or not start <= first < last <= sample['end_frame']:
                raise ValueError('Fingertip contact must be inside the symmetric Bed reference.')
            contact = first - start, last - start
        front_hand = sample.get('front_hand')
        front_hand = None if front_hand is None else ('left', 'right').index(front_hand)
        view_angle = sample.get('view_angle', 0)
        if not -25 <= view_angle <= 25:
            raise ValueError('The reference view may be angled by up to 25 degrees.')
        detail_motion = sample.get('detail_motion', 0)
        if not 0 <= detail_motion <= 1:
            raise ValueError('Close-up motion must be between 0 and 1.')
        detail_zoom = sample.get('detail_zoom', 1)
        if not 1 <= detail_zoom <= 2.7:
            raise ValueError('Close-up zoom must be between 1 and 2.7.')
        anchor = sample.get('detail_anchor')
        if anchor is not None and (not all(active) or anchor not in ('left', 'right')):
            raise ValueError('A close-up anchor requires two signing hands.')
        detail_anchor = None if anchor is None else ('left', 'right').index(anchor)
        renderer = ReferenceRenderer(body, hands, active, aspect, mirror_from, contact,
                                     front_hand, view_angle, detail_motion, detail_zoom,
                                     sample.get('highlight_index', False), detail_anchor)
        poster_frame = sample.get('poster_frame')
        poster = choose_poster(renderer) if poster_frame is None else poster_frame - sample['start_frame']
        if not 0 <= poster < len(hands):
            raise ValueError('Poster frame must be inside the signing interval.')
        transition = np.linspace(0., 1., max(2, round(fps * .35)) + 1)[1:]
        easing = transition**2 * (3 - 2 * transition)
        last_index = len(hands) - 1
        sequence = [(0, 1.)] * round(fps * .24)
        sequence += [(0, amount) for amount in easing[::-1]]
        sequence += [(index, 0.) for index in range(len(hands))]
        sequence += [(last_index, amount) for amount in easing]
        sequence += [(last_index, 1.)] * round(fps / 4)
        with tempfile.TemporaryDirectory(dir=out) as temporary:
            video_path = Path(temporary) / f'{label}.mp4'
            poster_path = Path(temporary) / f'{label}-poster.webp'
            renderer.frame(poster).save(poster_path, quality=91, method=6)
            with av.open(video_path, 'w', options={'movflags': '+faststart'}) as output:
                stream = output.add_stream('libx264', rate=fps)
                stream.width, stream.height = WIDTH, HEIGHT
                stream.pix_fmt = 'yuv420p'
                stream.thread_count = 2
                stream.options = {'crf': '19', 'preset': 'fast'}
                rest = renderer.frame(0, 1.)
                for index, amount in sequence:
                    frame = rest if amount == 1 else renderer.frame(index, amount)
                    output.mux(stream.encode(av.VideoFrame.from_image(frame)))
                output.mux(stream.encode())
            video_path.replace(out / video_path.name)
            poster_path.replace(out / poster_path.name)
    except (KeyError, ValueError, OSError, av.FFmpegError) as exc:
        raise RuntimeError(f'{label}: {exc}') from exc
    return label, len(sequence) / float(fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--labels', nargs='+', help='Render only these labels from the plan.')
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive.')
    bundle = args.bundle.resolve()
    manifest = bundle / 'derived_manifest.csv'
    fingerprint = json.loads((bundle / 'dataset_fingerprint.json').read_text(encoding='utf-8-sig'))
    if (fingerprint['dataset_fingerprint'] != V3_FINGERPRINT
            or fingerprint['derived_manifest_sha256'] != file_sha256(manifest)):
        parser.error('Expected the selected SgSL V3 bundle and its original manifest.')
    with manifest.open(encoding='utf-8-sig', newline='') as source:
        rows = {row['sample_id']: row for row in csv.DictReader(source)}
    with (SIGNBANK / 'metadata/target_manifest.csv').open(encoding='utf-8-sig', newline='') as source:
        rows.update((row['sample_id'], row) for row in csv.DictReader(source) if row['language'] == 'sls')
    plan = json.loads(args.plan.read_text(encoding='utf-8-sig'))
    labels = args.labels or sorted(plan)
    jobs = []
    out = args.output.resolve()
    for label in labels:
        if label not in plan or not re.fullmatch(r'[a-z0-9]+(?:[ _-][a-z0-9]+)*', label):
            parser.error(f'Invalid or unknown label: {label}')
        sample = plan[label]
        jobs.append((bundle, out, label, rows[sample['sample_id']], sample))
    out.mkdir(parents=True, exist_ok=True)
    if args.workers == 1:
        for label, duration in map(render_reference, jobs):
            print(f'{label}: {duration:.2f} s', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for label, duration in pool.map(render_reference, jobs):
                print(f'{label}: {duration:.2f} s', flush=True)


if __name__ == '__main__':
    main()
