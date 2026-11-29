"""Tests for live observability: Prometheus metrics (monitoring/metrics.py) and drift (monitoring/drift.py)."""

import io
import random
import unittest
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from prometheus_client import REGISTRY

import app.main as service
from app.inference import Detector
from models.detector import build_detector
from monitoring import drift, metrics


def png_bytes(color="white", size=(96, 96)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


class MetricsEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = build_detector(pretrained=False, image_size=128, arch="mobilenet_320")
        cls.detector = Detector.from_model(model, {"arch": "mobilenet_320", "image_size": 128,
                                                   "score_threshold": 0.5, "source": {"version": "test"}})
        cls.patch = mock.patch.object(service, "detector", cls.detector)
        cls.patch.start()
        cls.client = TestClient(service.app)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()

    def test_requests_are_counted_by_route_template_and_status(self):
        ok_before = sample("micro_http_requests_total", method="GET", route="/api/designs/{design_id}/circuit",
                           status="200")
        missing_before = sample("micro_http_requests_total", method="GET",
                                route="/api/designs/{design_id}/circuit", status="404")
        self.client.get("/api/designs/default/circuit")
        self.client.get("/api/designs/0123456789abcdef/circuit")
        self.assertEqual(sample("micro_http_requests_total", method="GET", route="/api/designs/{design_id}/circuit",
                                status="200"), ok_before + 1)
        self.assertEqual(sample("micro_http_requests_total", method="GET", route="/api/designs/{design_id}/circuit",
                                status="404"), missing_before + 1)
        text = self.client.get("/metrics").text
        self.assertIn("micro_http_request_duration_seconds_bucket", text)
        self.assertNotIn("0123456789abcdef", text)  # raw ids never become labels

    def test_detection_updates_model_and_input_metrics(self):
        before = sample("micro_model_predictions_total", endpoint="detect")
        inputs_before = sample("micro_input_feature_count", feature="brightness")
        response = self.client.post("/api/detect", files={"image": ("b.png", png_bytes(), "image/png")},
                                    data={"score_threshold": "0.0"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(sample("micro_model_predictions_total", endpoint="detect"), before + 1)
        self.assertEqual(sample("micro_input_feature_count", feature="brightness"), inputs_before + 1)
        self.assertGreater(sample("micro_model_inference_seconds_count"), 0)
        text = self.client.get("/metrics").text
        self.assertIn("micro_model_loaded 1.0", text)
        self.assertIn('version="test"', text)

    def test_bad_input_is_a_4xx_not_a_prediction(self):
        before = sample("micro_model_predictions_total", endpoint="detect")
        errors = sample("micro_http_requests_total", method="POST", route="/api/detect", status="422")
        self.client.post("/api/detect", files={"image": ("a.txt", b"hello", "text/plain")})
        self.assertEqual(sample("micro_http_requests_total", method="POST", route="/api/detect", status="422"),
                         errors + 1)
        self.assertEqual(sample("micro_model_predictions_total", endpoint="detect"), before)

    def test_drift_endpoint(self):
        body = self.client.get("/api/monitoring/drift").json()
        self.assertEqual(body["min_window"], drift.MIN_WINDOW)
        self.assertIn("DeepPCB", body["reference"])


class DriftTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.values = rng.normal(0.6, 0.05, 2000)
        edges = drift.quantile_edges(self.values)
        feature = {"edges": edges, "shares": drift.histogram(self.values, edges).tolist()}
        self.reference = {
            "input": {name: feature for name in drift.INPUT_FEATURES},
            "prediction": {"defects_per_image": {"edges": [0.5, 2.5, 5.5],
                                                 "shares": [0.1, 0.3, 0.4, 0.2]},
                           "class_mix": {"Open": 0.5, "Short": 0.5}},
        }

    def feed(self, monitor, center, classes=("Open", "Short"), n=200):
        # Fills the window (200 requests; a default monitor keeps the latest drift.WINDOW of them).
        rng = random.Random(1)
        for _ in range(n):
            value = rng.gauss(center, 0.05)
            monitor.observe({name: value for name in drift.INPUT_FEATURES},
                            [{"class_name": rng.choice(classes)} for _ in range(rng.choice([1, 3, 4, 6]))])

    def test_psi_is_zero_for_identical_and_large_for_shifted(self):
        self.assertAlmostEqual(drift.psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]), 0.0)
        self.assertGreater(drift.psi([0.7, 0.2, 0.1], [0.1, 0.2, 0.7]), 1.0)

    def test_no_scores_until_the_window_is_big_enough(self):
        monitor = drift.DriftMonitor(self.reference)
        self.feed(monitor, 0.6, n=drift.MIN_WINDOW - 1)
        self.assertEqual(monitor.scores(), {})

    def test_same_distribution_is_stable_and_shift_is_drift(self):
        # PSI statistics on a large window (production uses DRIFT_WINDOW=20 with thresholds calibrated for it).
        stable = drift.DriftMonitor(self.reference, window=200)
        self.feed(stable, 0.6)
        self.assertLess(stable.scores()[("input", "brightness")], 0.1)
        self.assertLess(stable.scores()[("prediction", "class_mix")], 0.1)

        shifted = drift.DriftMonitor(self.reference, window=200)
        self.feed(shifted, 0.3, classes=("Open",))
        scores = shifted.scores()
        self.assertGreater(scores[("input", "brightness")], drift.PSI_DRIFT)
        self.assertGreater(scores[("prediction", "class_mix")], drift.PSI_DRIFT)
        statuses = {(r["kind"], r["feature"]): r["status"] for r in drift.describe(scores)}
        self.assertEqual(statuses[("input", "brightness")], "drift")

    def test_image_features(self):
        white = drift.image_features(png_bytes("white"))
        black = drift.image_features(png_bytes("black"))
        self.assertAlmostEqual(white["brightness"], 1.0, places=3)
        self.assertAlmostEqual(black["copper_ratio"], 1.0, places=3)
        self.assertAlmostEqual(white["edge_density"], 0.0, places=3)

    def test_committed_reference_covers_every_feature(self):
        reference = drift.DriftMonitor().reference
        self.assertEqual(set(reference["input"]), set(drift.INPUT_FEATURES))
        for feature in reference["input"].values():
            self.assertEqual(len(feature["shares"]), len(feature["edges"]) + 1)
            self.assertAlmostEqual(sum(feature["shares"]), 1.0, places=4)
        # Every scored feature has a calibrated threshold, never below the PSI_DRIFT floor.
        expected = {f"input.{name}" for name in drift.INPUT_FEATURES} | \
            {"prediction.defects_per_image", "prediction.class_mix"}
        self.assertEqual(set(reference["thresholds"]), expected)
        self.assertTrue(all(value >= drift.PSI_DRIFT for value in reference["thresholds"].values()))
        self.assertEqual(reference["calibration"]["window"], drift.MIN_WINDOW)

    def test_small_clean_window_stays_under_the_calibrated_threshold(self):
        # 50 clean samples score above the textbook 0.2 often; the calibrated threshold absorbs that noise.
        build_reference = __import__("monitoring.build_reference", fromlist=["calibrate"])
        reference = dict(self.reference)
        boards = [({name: float(v) for name in drift.INPUT_FEATURES}, ["Open", "Short"][: 1 + int(v * 10) % 2])
                  for v in self.values]
        reference["thresholds"] = build_reference.calibrate({"all": boards}, reference, repeats=400)
        monitor = drift.DriftMonitor(reference)
        alarms = 0
        for seed in range(50):
            monitor.inputs.clear()
            for value in random.Random(seed).sample(list(self.values), drift.MIN_WINDOW):
                monitor.observe({name: float(value) for name in drift.INPUT_FEATURES}, [])
            psi_value = monitor.scores()[("input", "brightness")]
            alarms += psi_value > monitor.threshold("input", "brightness")
        self.assertLessEqual(alarms, 3)

    def test_feature_threshold_decides_the_status(self):
        reference = dict(self.reference, thresholds={"input.brightness": 0.5})
        monitor = drift.DriftMonitor(reference)
        self.assertEqual(monitor.threshold("input", "brightness"), 0.5)
        self.assertEqual(monitor.threshold("input", "contrast"), drift.PSI_DRIFT)  # missing → default
        statuses = {r["feature"]: r["status"] for r in monitor.describe({("input", "brightness"): 0.4,
                                                                          ("input", "contrast"): 0.4})}
        self.assertEqual(statuses, {"brightness": "moderate", "contrast": "drift"})

    def test_drift_gauges_follow_the_monitor(self):
        monitor = drift.DriftMonitor(self.reference)
        self.feed(monitor, 0.3)
        with mock.patch.object(metrics, "drift_monitor", monitor):
            metrics.update_drift()
        self.assertEqual(sample("micro_drift_detected", kind="input", feature="brightness"), 1.0)
        self.assertEqual(sample("micro_drift_threshold", kind="input", feature="brightness"), drift.PSI_DRIFT)
        self.assertEqual(sample("micro_drift_window_size"), drift.WINDOW)


if __name__ == "__main__":
    unittest.main()
