"""Tests for PyTorch-free serving: ONNX detector, Eigen-CAM saliency and the Postgres metrics store."""

import importlib.util
import io
import os
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app import saliency
from app.onnx_inference import DEFAULT_ONNX_PATH, OnnxDetector, DetectorUnavailable
from monitoring.drift import DriftMonitor
from monitoring.store import MetricsStore

ONNX_MODEL = Path(os.environ.get("DETECTOR_ONNX", DEFAULT_ONNX_PATH))
HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None


class SaliencyTests(unittest.TestCase):
    def test_eigen_cam_returns_heat_at_photo_size(self):
        feature = np.random.default_rng(0).random((8, 20, 20)).astype(np.float32)
        heat = saliency.eigen_cam(feature, content_size=(60, 80), padded_size=(80, 80), original_size=(120, 160))
        self.assertEqual(heat.shape, (120, 160))
        self.assertGreaterEqual(float(heat.min()), 0.0)

    def test_per_box_normalisation_peaks_at_one_inside_each_box(self):
        raw = np.zeros((100, 100), np.float32)
        raw[20:30, 20:30] = 5.0
        raw[70:80, 70:80] = 0.5
        heat = saliency.normalise_per_box(raw, [[20, 20, 30, 30], [70, 70, 80, 80]], floor_percentile=60, focus=True)
        self.assertAlmostEqual(float(heat[20:30, 20:30].max()), 1.0, places=5)
        self.assertAlmostEqual(float(heat[70:80, 70:80].max()), 1.0, places=5)  # the weak box is not washed out
        self.assertEqual(float(heat[0:5, 90:100].max()), 0.0)  # far from any box

    def test_describe_adds_overlay_and_per_detection_evidence(self):
        heat = np.zeros((50, 50), np.float32)
        heat[10:20, 10:20] = 1.0
        detections = [{"box": [10, 10, 20, 20]}]
        result = saliency.describe(heat, detections, "test")
        self.assertTrue(result["overlay_png"].startswith("data:image/png;base64,"))
        self.assertEqual(detections[0]["saliency"]["evidence_area"], 100)


class MetricsStoreTests(unittest.TestCase):
    def test_store_without_url_is_a_silent_no_op(self):
        store = MetricsStore(url="")
        self.assertFalse(store.enabled)
        store.record_request("/api/detect", "POST", 200, 12.5)
        store.record_prediction("detect", [{"score": 0.9, "class_name": "Open"}], 100, {"brightness": 0.5})
        self.assertEqual(store.recent_predictions(10), [])

    def test_unreachable_database_never_raises(self):
        store = MetricsStore(url="postgresql://nobody:x@127.0.0.1:1/none?connect_timeout=1")
        store.record_request("/api/health", "GET", 200, 1.0)  # logged and dropped
        self.assertEqual(store.recent_predictions(5), [])

    def test_drift_window_can_be_rebuilt_from_stored_rows(self):
        monitor = DriftMonitor(reference={"input": {}, "prediction": {}}, window=10)
        rows = [({"brightness": 0.5, "contrast": 0.4, "copper_ratio": 0.3, "edge_density": 0.05}, 2, ["Open", "Short"])
                for _ in range(15)]
        monitor.replace_window(rows)
        self.assertEqual(monitor.window_size(), 10)
        self.assertEqual(list(monitor.defect_counts), [2] * 10)


@unittest.skipUnless(ONNX_MODEL.is_file() and HAS_ONNXRUNTIME,
                     "needs onnxruntime and an exported ONNX model (python -m app.export_onnx)")
class OnnxDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = OnnxDetector(ONNX_MODEL)

    def test_info_reads_metadata_from_the_onnx_file(self):
        info = self.detector.info()
        self.assertEqual(info["image_size"], 640)
        self.assertEqual(info["classes"][1], "Open")

    def test_predict_on_a_blank_board_with_explanation(self):
        buffer = io.BytesIO()
        Image.new("RGB", (320, 240), "white").save(buffer, format="JPEG")
        result = self.detector.predict(buffer.getvalue(), 0.5, explain=True)
        self.assertEqual(result["image"], {"width": 320, "height": 240})
        self.assertIn("explanation", result)
        for item in result["detections"]:
            x1, y1, x2, y2 = item["box"]
            self.assertTrue(0 <= x1 <= x2 <= 320 and 0 <= y1 <= y2 <= 240)

    def test_rejects_non_images(self):
        with self.assertRaises(ValueError):
            self.detector.predict(b"not an image", 0.5)


class OnnxDetectorWithoutModelTests(unittest.TestCase):
    def test_missing_model_without_url_is_unavailable(self):
        detector = OnnxDetector(Path("does/not/exist.onnx"), url="")
        self.assertFalse(detector.available)
        with self.assertRaises(DetectorUnavailable):
            detector.load()


if __name__ == "__main__":
    unittest.main()
