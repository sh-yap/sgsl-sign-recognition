from __future__ import annotations

import unittest
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "extraction"))
from hand_extraction_v3 import CONFIGS, SELECTED_CONFIGURATION, _max_run, config_descriptor, hand_quality  # noqa: E402


class HandExtractionV3Tests(unittest.TestCase):
    def test_fixed_configurations(self):
        self.assertEqual([(CONFIGS[k]["max_width"], CONFIGS[k]["mode"]) for k in "ABCD"], [(320, "IMAGE"), (640, "IMAGE"), (320, "VIDEO"), (640, "VIDEO")])
        self.assertEqual(SELECTED_CONFIGURATION, "D")

    def test_descriptor_is_pinned_and_explicit(self):
        descriptor = config_descriptor("D")
        self.assertEqual(descriptor["version"], "sgsl_hand_extraction_v3")
        self.assertEqual(descriptor["detector_mode"], "VIDEO")
        self.assertEqual(descriptor["max_hand_input_width"], 640)
        self.assertEqual(descriptor["active_interval_source"].startswith("V2 reference"), True)
        self.assertEqual(len(descriptor["code_sha256"]), 64)

    def test_missing_stretch(self):
        self.assertEqual(_max_run(np.asarray([False, True, True, False])), 2)
        self.assertEqual(_max_run(np.asarray([], dtype=bool)), 0)

    def test_quality_keeps_raw_detection_separate_from_interpolation(self):
        raw = np.zeros((10, 75, 4), dtype=np.float32)
        raw[:, 33:54, 3] = 1.0
        raw[4:6, 33:54, 3] = 0.0
        result = hand_quality(raw, 0, 9, 30.0)
        self.assertAlmostEqual(result["left_raw_detection_rate"], 0.8)
        self.assertEqual(result["left_max_missing_frames"], 2)
        self.assertGreater(result["interpolated_hand_local_availability"], 0.0)
        self.assertEqual(result["final_64_frames"], 64)


if __name__ == "__main__":
    unittest.main()
