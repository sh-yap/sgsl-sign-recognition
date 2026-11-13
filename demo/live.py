"""Continuous camera inference with bounded rolling landmark history.

Manual capture retains the frozen per-clip extractor. Live V3 uses the same
assets, sizes, thresholds, packing and preprocessing, with VIDEO hand tracking
kept alive for the connection. Its continuous tracking state is a runtime
adaptation; the offline clip evaluation does not measure streaming accuracy.
"""
from collections import deque
import json
import struct
from time import perf_counter

import cv2
import numpy as np

from demo.inference import MIN_FRAMES, MAX_FRAMES
from demo.recognition import AcceptancePolicy, RecognitionGate

WINDOW_MS = 3000
PREDICT_INTERVAL_MS = 500
MAX_IMAGE_BYTES = 2_000_000
MAX_LANDMARK_BYTES = 32_000


def pack_results(pose, hands):
    values = np.zeros((75, 4), dtype=np.float32)
    if pose.pose_landmarks:
        for i, point in enumerate(pose.pose_landmarks[0][:33]):
            values[i] = (point.x, point.y, point.z, getattr(point, 'visibility', 1.))
    for index, points in enumerate(hands.hand_landmarks[:2]):
        side = ''
        if index < len(hands.handedness) and hands.handedness[index]:
            category = hands.handedness[index][0]
            side = str(category.display_name or category.category_name).lower()
        offset = 33 if side.startswith('left') else 54 if side.startswith('right') else 33 + 21 * index
        for i, point in enumerate(points[:21]):
            values[offset + i] = (point.x, point.y, point.z, 1.)
    return values


class LiveSession:
    def __init__(self, language, predictor, extractor=None, pipeline='v3', policy=None):
        self.language, self.predictor, self.extractor, self.pipeline = language, predictor, extractor, pipeline
        self.frames = deque(maxlen=MAX_FRAMES)
        self.references = deque(maxlen=MAX_FRAMES)
        self.timestamps = deque(maxlen=MAX_FRAMES)
        self.last_timestamp = -1
        self.last_prediction = -float('inf')
        self.absent_frames = 0
        self.gate = RecognitionGate(policy or AcceptancePolicy.from_env(language))
        self.video_hands = None
        if language == 'sgsl' and pipeline == 'v3':
            from scripts.extraction.hand_extraction_v3 import _landmarker
            self.mp, self.video_hands = _landmarker(extractor.model_dir, 'VIDEO')

    def close(self):
        if self.video_hands:
            self.video_hands.close(); self.video_hands = None
        self.frames.clear(); self.references.clear(); self.timestamps.clear()
        self.gate.reset()

    def timestamp(self, value):
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError('Provide a finite, nonnegative frame timestamp.')
        value = max(round(value), self.last_timestamp + 1)
        self.last_timestamp = value
        return value

    def image_frame(self, packet):
        if not isinstance(packet, bytes) or not 8 < len(packet) <= MAX_IMAGE_BYTES:
            raise ValueError('Provide one bounded timestamped camera image.')
        timestamp = self.timestamp(struct.unpack('<d', packet[:8])[0])
        pixels = cv2.imdecode(np.frombuffer(packet[8:], dtype=np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or min(pixels.shape[:2]) < 32 or max(pixels.shape[:2]) > 1280:
            raise ValueError('Live camera frames must be decodable images between 32 and 1280 pixels per side.')
        pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        def image(max_width):
            resized = pixels
            if pixels.shape[1] > max_width:
                scale = max_width / pixels.shape[1]
                resized = cv2.resize(pixels, (max_width, max(1, round(pixels.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            return self.extractor.mp.Image(image_format=self.extractor.mp.ImageFormat.SRGB, data=resized)
        reference_image = image(320)
        with self.extractor.lock:
            pose = self.extractor.pose.detect(reference_image)
            hands = self.extractor.hands.detect(reference_image)
        reference = pack_results(pose, hands)
        if self.video_hands:
            selected = pack_results(pose, self.video_hands.detect_for_video(image(640), timestamp))
        else:
            selected = reference.copy()
        return timestamp, selected, reference

    def landmark_frame(self, message):
        if not isinstance(message, str) or len(message.encode('utf-8')) > MAX_LANDMARK_BYTES:
            raise ValueError('Provide one bounded landmark frame.')
        payload = json.loads(message)
        if not isinstance(payload, dict): raise ValueError('Provide a landmark frame object.')
        raw = np.asarray(payload.get('frame'))
        if (raw.shape != (75, 4) or raw.dtype.kind not in 'fiu' or not np.isfinite(raw).all()
                or (np.abs(raw[:, :3]) > 10).any() or ((raw[:, 3] < 0) | (raw[:, 3] > 1)).any()):
            raise ValueError('Expected 75 finite normalized landmarks with confidence between zero and one.')
        return self.timestamp(payload.get('timestamp_ms')), raw.astype(np.float32), None

    def process(self, message):
        started = perf_counter()
        timestamp, raw, reference = self.image_frame(message) if self.language == 'sgsl' else self.landmark_frame(message)
        result = self.push(timestamp, raw, reference)
        return {**result, 'language': self.language, 'frame_processing_ms': round((perf_counter() - started) * 1000, 1),
                'streaming_profile': 'v3_continuous' if self.language == 'sgsl' and self.pipeline == 'v3' else 'holistic_continuous' if self.language == 'asl' else 'v2_continuous'}

    def push(self, timestamp, raw, reference=None):
        hand = bool(np.any(raw[33:, 3] > 0))
        shoulders = bool(raw[11, 3] >= .5 and raw[12, 3] >= .5)
        self.absent_frames = 0 if hand and shoulders else self.absent_frames + 1
        if not hand or not shoulders:
            self.gate.reset()
        if self.absent_frames >= 3:
            self.frames.clear(); self.references.clear(); self.timestamps.clear()
            self.last_prediction = -float('inf')
            return {'type': 'idle', 'message': 'Keep your shoulders and at least one hand in view.'}
        self.frames.append(raw); self.timestamps.append(timestamp)
        if reference is not None: self.references.append(reference)
        # Always keep enough samples to classify, even on a slow computer, and
        # otherwise forget old samples by time. Long sessions never accumulate.
        while len(self.frames) > MIN_FRAMES and timestamp - self.timestamps[0] > WINDOW_MS:
            self.frames.popleft(); self.timestamps.popleft()
            if self.references: self.references.popleft()
        if len(self.frames) < MIN_FRAMES:
            return {'type': 'warming_up'}
        if not hand or not shoulders or timestamp - self.last_prediction < PREDICT_INTERVAL_MS:
            return {'type': 'tracking'}
        frames = np.stack(self.frames)
        result = (self.predictor.predict(frames, np.stack(self.references))
                  if self.language == 'sgsl' and self.pipeline == 'v3' else self.predictor.predict(frames))
        self.last_prediction = timestamp
        return {**self.gate.apply(result, timestamp), 'type': 'prediction'}
