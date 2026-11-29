"""Tests for drift-triggered retraining (retraining/): decision rule, corruptions, hot reload."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from fastapi.testclient import TestClient
from PIL import Image

import app.main as service
from app.inference import Detector
from models.detector import build_detector
from retraining import pipeline
from retraining.corruptions import corrupt


def gate_row(metric, production, candidate, allowed=0.01):
    return {"metric": metric, "production": production, "candidate": candidate, "allowed_drop": allowed,
            "passed": production - candidate <= allowed}


class DecisionTests(unittest.TestCase):
    def test_promotes_when_clean_gate_passes_and_drift_improves(self):
        decision = pipeline.decide([gate_row("map50", 0.985, 0.981)], {"map50": 0.82}, {"map50": 0.90}, 0.02)
        self.assertEqual(decision["action"], "promote")
        self.assertEqual(decision["reasons"], [])
        self.assertAlmostEqual(decision["drift_map50_gain"], 0.08)

    def test_rejects_a_clean_regression_even_if_drift_improves(self):
        decision = pipeline.decide([gate_row("map50", 0.985, 0.95)], {"map50": 0.82}, {"map50": 0.95}, 0.02)
        self.assertEqual(decision["action"], "reject")
        self.assertIn("clean map50", decision["reasons"][0])

    def test_rejects_too_small_a_gain(self):
        decision = pipeline.decide([gate_row("map50", 0.985, 0.985)], {"map50": 0.82}, {"map50": 0.83}, 0.02)
        self.assertEqual(decision["action"], "reject")
        self.assertIn("below the required", decision["reasons"][0])

    def test_report_renders_every_outcome(self):
        for action in ("promote", "reject", "skip"):
            text = pipeline.markdown({"run": "x", "trigger": {"reason": "test"},
                                      "decision": {"action": action, "reasons": []}})
            self.assertIn("Decision", text)


class CorruptionTests(unittest.TestCase):
    def test_camera_keeps_geometry_and_is_deterministic(self):
        image = Image.new("RGB", (64, 48), "white")
        image.paste((0, 0, 0), (10, 10, 30, 30))
        first, second = corrupt(image, "camera", 7), corrupt(image, "camera", 7)
        self.assertEqual(first.size, image.size)
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertNotEqual(first.tobytes(), image.tobytes())


class ReloadEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.weights = Path(cls.tmp.name) / "detector.pt"

        def save(version):
            model = build_detector(pretrained=False, image_size=128, arch="mobilenet_320")
            torch.save({"model": model.state_dict(), "arch": "mobilenet_320", "image_size": 128,
                        "score_threshold": 0.5, "source": {"registered_model": "m", "version": version}},
                       cls.weights)
        cls.save = staticmethod(save)
        save("1")
        cls.detector = Detector(cls.weights, device="cpu")
        cls.patch = mock.patch.object(service, "detector", cls.detector)
        cls.patch.start()
        cls.client = TestClient(service.app)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.tmp.cleanup()

    def test_disabled_without_a_token(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MODEL_ADMIN_TOKEN", None)
            self.assertEqual(self.client.post("/api/admin/reload-model").status_code, 403)

    def test_wrong_token_is_refused(self):
        with mock.patch.dict(os.environ, {"MODEL_ADMIN_TOKEN": "secret"}):
            response = self.client.post("/api/admin/reload-model", headers={"X-Admin-Token": "nope"})
        self.assertEqual(response.status_code, 401)

    def test_reload_swaps_in_the_new_weights(self):
        self.assertEqual(self.detector.info()["source"]["version"], "1")
        self.save("2")
        with mock.patch.dict(os.environ, {"MODEL_ADMIN_TOKEN": "secret"}):
            response = self.client.post("/api/admin/reload-model", headers={"X-Admin-Token": "secret"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["model"]["version"], "2")
        self.assertEqual(self.detector.info()["source"]["version"], "2")


if __name__ == "__main__":
    unittest.main()
