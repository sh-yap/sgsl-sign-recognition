"""Regression checks against the saved experiment; no training or artifact writes."""

import json
import unittest

import numpy as np
from fastapi.testclient import TestClient

from demo.inference import BASELINE, BaselinePredictor
from demo.server import app
from scripts.feasibility_baseline.train_module_v3_gru import read_csv


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()
        cls.predictor = app.state.predictor
        cls.raw = np.load(BASELINE / "landmarks/full/sls/zero_shot_test/signbank_00_apple.npz")["landmarks"]

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)

    def test_all_35_saved_sgsl_predictions_match(self):
        """Detect label reordering, preprocessing drift, or wrong checkpoint selection."""
        saved = read_csv(BASELINE / "results/sgsl_zero_shot_predictions.csv")
        self.assertEqual(len(saved), 35)
        for row in saved:
            with self.subTest(sample=row["sample_id"]):
                path = BASELINE / "landmarks/full/sls/zero_shot_test" / f"{row['sample_id']}.npz"
                with np.load(path) as archive:
                    result = self.predictor.predict(archive["landmarks"])
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["top3"][0]["label"], row["predicted_class"])
                self.assertAlmostEqual(result["top3"][0]["score"], float(row["confidence"]), delta=2e-6)
                self.assertEqual([item["label"] for item in result["top3"]],
                                 [item.split(":")[0] for item in row["top3"].split(";")])

    def test_model_metadata_and_static_assets(self):
        meta = self.client.get("/api/model").json()
        self.assertEqual(len(meta["classes"]), 35)
        self.assertEqual(meta["seeds"], [7, 42, 1337])
        for path in ("/", "/static/app.js", "/static/landmarks.js", "/static/style.css"):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(self.client.get("/static/../../requirements.txt").status_code, 404)

    def test_http_inference(self):
        response = self.client.post("/api/predict", json={"frames": self.raw.tolist()})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["top3"][0]["label"], "bird")
        self.assertGreater(response.json()["inference_ms"], 0)

    def test_blank_and_missing_shoulders_are_not_classified(self):
        for raw in (np.zeros((64, 75, 4)), self.raw.copy()):
            raw[:, [11, 12], :] = 0
            result = self.predictor.predict(raw)
            self.assertEqual(result["status"], "insufficient_tracking")
            self.assertEqual(result["top3"], [])

    def test_invalid_payloads(self):
        invalid = [[], [[[0, 0, 0, 0]]], np.zeros((181, 75, 4)).tolist(),
                   np.zeros((15, 75, 4)).tolist(), np.full((16, 75, 4), "text").tolist()]
        for channel, value in ((0, float("nan")), (0, float("inf")), (0, 100), (3, -1), (3, 1.1)):
            raw = self.raw.copy()
            raw[0, 0, channel] = value
            invalid.append(raw.tolist())
        for frames in invalid:
            with self.subTest(shape=str(np.shape(frames))):
                response = self.client.post("/api/predict", content=json.dumps({"frames": frames}))
                self.assertEqual(response.status_code, 422)
        for body in ('{broken', '[]', '{}', '{"frames":null}'):
            self.assertEqual(self.client.post("/api/predict", content=body).status_code, 422)

    def test_oversized_body(self):
        self.assertEqual(self.client.post("/api/predict", content=b" " * 2_000_001).status_code, 413)


if __name__ == "__main__":
    unittest.main()
