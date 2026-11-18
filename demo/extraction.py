"""Bounded in-memory capture extraction matching the V2 IMAGE-mode pipeline."""
from io import BytesIO
import os
from pathlib import Path
from threading import Lock
from time import perf_counter

import av
import cv2
import numpy as np

from demo.inference import ROOT
from demo.v3 import v3_bundle_paths
from scripts.experiments.sgsl_adaptation_common import HAND_MODEL, POSE_MODELS, _task_landmarkers, _TASK_CACHE, sha256_file

MAX_VIDEO_BYTES = 12_000_000
MAX_FRAMES = 180
MAX_SECONDS = 6


def extraction_model_dir(bundle_paths=()):
    if configured := os.environ.get('SGSL_MODEL_DIR'):
        return Path(configured).expanduser().resolve()
    default = ROOT / 'dataset/features/sgsl_adaptation_v2_stride1_posefull/models'
    names = (POSE_MODELS['full']['filename'], HAND_MODEL['filename'])
    return next((path for path in (default, *(root / 'models' for root in bundle_paths))
                 if all((path / name).is_file() for name in names)), default)


class V2Extractor:
    def __init__(self, model_dir=None):
        self.model_dir = model_dir or extraction_model_dir()
        for asset in (POSE_MODELS['full'], HAND_MODEL):
            path = self.model_dir / asset['filename']
            if not path.is_file() or sha256_file(path) != asset['sha256']:
                raise ValueError('Pose and hand extraction assets are missing or invalid. Set SGSL_MODEL_DIR to the verified models folder.')
        self.lock = Lock()
        # Same factory as training: hashes, thresholds, IMAGE mode and no smoothing.
        self.mp, self.pose, self.hands = _task_landmarkers(self.model_dir, 'full')

    def close(self):
        with self.lock:
            self.pose.close()
            self.hands.close()
            _TASK_CACHE.pop((str(self.model_dir), 'full'), None)

    def extract(self, content, allow_timestamp_correction=False):
        if not content or len(content) > MAX_VIDEO_BYTES:
            raise ValueError('Provide a nonempty capture smaller than 12 MB.')
        started = perf_counter()
        frames = []
        timestamps = []
        first_time = last_time = None
        aspect = 1.
        video_width = video_height = 0
        fallback_fps = 30.0
        with self.lock:
            try:
                with av.open(BytesIO(content), mode='r') as container:
                    if len(container.streams.video) != 1:
                        raise ValueError('Capture must contain exactly one video stream.')
                    stream = container.streams.video[0]
                    if stream.average_rate:
                        fallback_fps = float(stream.average_rate)
                    if container.duration and container.duration / av.time_base > MAX_SECONDS:
                        raise ValueError('Capture must be at most six seconds long.')
                    for frame in container.decode(stream):
                        if len(frames) >= MAX_FRAMES:
                            raise ValueError('Capture contains too many frames; use a three-second capture.')
                        if (max(frame.width, frame.height) > 1920 or frame.width * frame.height > 1920 * 1080
                                or min(frame.width, frame.height) < 32):
                            raise ValueError('Capture resolution must be between 32 pixels per side and 1080p.')
                        aspect = frame.width / frame.height
                        video_width, video_height = frame.width, frame.height
                        timestamp = float(frame.pts * frame.time_base) if frame.pts is not None else None
                        if timestamp is None:
                            timestamp = len(frames) / max(fallback_fps, 1.0)
                        if timestamp is not None:
                            first_time = timestamp if first_time is None else first_time
                            if last_time is not None and timestamp < last_time and not allow_timestamp_correction:
                                raise ValueError('Capture timestamps are not ordered.')
                            last_time = timestamp
                            if timestamp - first_time > MAX_SECONDS:
                                raise ValueError('Capture must be at most six seconds long.')
                        pixels = frame.to_ndarray(format='rgb24')
                        if pixels.shape[1] > 320:
                            scale = 320 / pixels.shape[1]
                            pixels = cv2.resize(pixels, (320, max(1, round(pixels.shape[0] * scale))), interpolation=cv2.INTER_AREA)
                        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=pixels)
                        pose = self.pose.detect(image)
                        hands = self.hands.detect(image)
                        values = np.zeros((75, 4), dtype=np.float32)
                        if pose.pose_landmarks:
                            for i, point in enumerate(pose.pose_landmarks[0][:33]):
                                values[i] = (point.x, point.y, point.z, getattr(point, 'visibility', 1.))
                        for hand_index, points in enumerate(hands.hand_landmarks[:2]):
                            side = ''
                            if hand_index < len(hands.handedness) and hands.handedness[hand_index]:
                                category = hands.handedness[hand_index][0]
                                side = str(category.display_name or category.category_name)
                            offset = 33 if side.lower().startswith('left') else 54 if side.lower().startswith('right') else 33 + 21 * hand_index
                            for i, point in enumerate(points[:21]):
                                values[offset + i] = (point.x, point.y, point.z, 1.)
                        frames.append(values)
                        timestamps.append(float(timestamp - (first_time or 0.0)))
            except av.error.FFmpegError as exc:
                raise ValueError('The capture could not be decoded. Try capturing again in Chrome or Edge.') from exc
        if len(frames) < 16:
            raise ValueError('Too few captured frames. Keep the camera active for the complete gesture.')
        return np.stack(frames), {'extraction_ms': round((perf_counter() - started) * 1000, 1),
                                  'decoded_frames': len(frames), 'frame_stride': 1, 'aspect': aspect,
                                  'timestamps': timestamps, 'video_width': video_width,
                                  'video_height': video_height, 'fps': fallback_fps}


class V3Extractor(V2Extractor):
    """V2 reference body/intervals plus configuration-D VIDEO hands per clip.

    Keep the full V2 reference, including its IMAGE hands: both frozen trim
    stages in the V3 training data were calculated from that reference.
    A fresh VIDEO tracker is created for each clip, matching extract_one.
    """
    def __init__(self):
        super().__init__(extraction_model_dir(v3_bundle_paths()))

    def extract(self, content):
        from scripts.extraction.hand_extraction_v3 import _landmarker

        started = perf_counter()
        reference, metadata = super().extract(content, allow_timestamp_correction=True)
        selected = reference.copy()
        selected[:, 33:] = 0
        last_timestamp, corrections, count = -1, 0, 0
        mp, hands = _landmarker(self.model_dir, 'VIDEO')
        try:
            with av.open(BytesIO(content), mode='r') as container:
                stream = container.streams.video[0]
                fps = float(stream.average_rate) if stream.average_rate else 30.0
                for index, frame in enumerate(container.decode(stream)):
                    if index >= len(reference):
                        raise ValueError('V3 frame alignment differs from its V2 reference.')
                    pixels = frame.to_ndarray(format='rgb24')
                    if pixels.shape[1] > 640:
                        scale = 640 / pixels.shape[1]
                        pixels = cv2.resize(pixels, (640, max(1, round(pixels.shape[0] * scale))), interpolation=cv2.INTER_AREA)
                    candidate = (round(float(frame.pts * frame.time_base) * 1000)
                                 if frame.pts is not None and frame.time_base else round(index * 1000.0 / fps))
                    timestamp = max(candidate, last_timestamp + 1)
                    corrections += int(timestamp != candidate)
                    result = hands.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels), timestamp)
                    last_timestamp = timestamp
                    for hand_index, points in enumerate(result.hand_landmarks[:2]):
                        side = ''
                        if hand_index < len(result.handedness) and result.handedness[hand_index]:
                            category = result.handedness[hand_index][0]
                            side = str(category.display_name or category.category_name).lower()
                        offset = 33 if side.startswith('left') else 54 if side.startswith('right') else 33 + 21 * hand_index
                        for i, point in enumerate(points[:21]):
                            selected[index, offset + i] = (point.x, point.y, point.z, 1.)
                    count += 1
            if count != len(reference):
                raise ValueError('V3 frame alignment differs from its V2 reference.')
        except av.error.FFmpegError as exc:
            raise ValueError('The V3 capture could not be decoded.') from exc
        finally:
            hands.close()
        return {'frames': selected, 'reference_frames': reference}, {
            **metadata, 'extraction_ms': round((perf_counter() - started) * 1000, 1),
            'pipeline': 'v3', 'hand_input_width': 640, 'hand_mode': 'VIDEO',
            'timestamp_corrections': corrections,
        }
