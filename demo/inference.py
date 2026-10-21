"""Read-only inference using the submission's preprocessing and ensemble."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
import torch

from scripts.feasibility_baseline.train_module_v3_gru import PoseGRU, make_features, preprocess, read_csv

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "baseline" / "asl_to_signbank_module_v3"
MIN_FRAMES, MAX_FRAMES = 16, 180


class BaselinePredictor:
    def __init__(self, baseline: Path = BASELINE):
        self.metrics = json.loads((baseline / "results/metrics.json").read_text())
        rows = sorted(read_csv(baseline / "metadata/selected_classes.csv"),
                      key=lambda row: int(row["class_index"]))
        self.classes = [row["normalized_gloss"] for row in rows]
        if self.classes != self.metrics["classes"]:
            raise ValueError("Selected class order does not match the saved evaluation.")
        self.config = self.metrics["selected_configuration"]
        self.seeds = self.metrics["final_seeds"]
        self.lock = Lock()
        self.models = []
        # Small, single-clip inference is faster without large CPU thread pools.
        torch.set_num_threads(1)
        for seed in self.seeds:
            path = baseline / "checkpoints" / f"{self.config}_seed_{seed}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if (checkpoint["config"] != self.config or checkpoint["seed"] != seed
                    or checkpoint["classes"] != len(self.classes)
                    or checkpoint["input_size"] != 651):
                raise ValueError(f"Checkpoint metadata mismatch: {path.name}")
            model = PoseGRU(checkpoint["input_size"], len(self.classes))
            model.load_state_dict(checkpoint["state"])
            self.models.append(model.eval())

    def metadata(self) -> dict:
        return {
            "classes": self.classes, "config": self.config, "seeds": self.seeds,
            "sequence_frames": 64, "min_frames": MIN_FRAMES, "max_frames": MAX_FRAMES,
            "wlasl_top1": self.metrics["wlasl_test"]["top1"],
            "sgsl_top1": self.metrics["sgsl_zero_shot"]["top1"],
        }

    @staticmethod
    def validate(frames: object) -> np.ndarray:
        try:
            raw = np.asarray(frames)
        except (ValueError, TypeError) as exc:
            raise ValueError("Landmarks must be a rectangular array of numbers.") from exc
        if (raw.ndim != 3 or raw.shape[1:] != (75, 4)
                or not MIN_FRAMES <= len(raw) <= MAX_FRAMES):
            raise ValueError(f"Expected {MIN_FRAMES}–{MAX_FRAMES} frames of 75 landmarks × 4 values.")
        if raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
            raise ValueError("Landmarks must contain finite numbers only.")
        if (np.abs(raw[:, :, :3]) > 10).any():
            raise ValueError("Coordinates must be normalized image landmarks.")
        if ((raw[:, :, 3] < 0) | (raw[:, :, 3] > 1)).any():
            raise ValueError("Landmark confidence must be between zero and one.")
        return raw.astype(np.float32)

    def predict(self, frames: object) -> dict:
        started = perf_counter()
        raw = self.validate(frames)
        hand_frames = np.any(raw[:, 33:, 3] > 0, axis=1)
        shoulder_frames = (raw[:, 11, 3] >= .5) & (raw[:, 12, 3] >= .5)
        quality = {"hand_frames": int(hand_frames.sum()),
                   "shoulder_frames": int(shoulder_frames.sum()), "frames": len(raw)}
        # The classifier has no background class. Never classify an empty camera.
        if hand_frames.mean() < .2 or shoulder_frames.mean() < .5:
            return {"status": "insufficient_tracking", "top3": [], "quality": quality,
                    "message": "Keep your shoulders and at least one hand in view throughout the sign."}
        with self.lock, torch.inference_mode():
            features = make_features(*preprocess(raw, 64), self.config)
            values = torch.from_numpy(features).unsqueeze(0)
            scores = torch.stack([torch.softmax(model(values), dim=1)[0]
                                  for model in self.models]).mean(dim=0).numpy()
        order = np.argsort(scores)[::-1][:3]
        return {
            "status": "ok", "quality": quality,
            "top3": [{"label": self.classes[index], "score": float(scores[index])}
                     for index in order],
            "inference_ms": round((perf_counter() - started) * 1000, 1),
        }
