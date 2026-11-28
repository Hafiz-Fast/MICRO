"""Tests for the Module 1 saliency explanations (app/explain.py)."""

import base64
import io
import unittest

import numpy as np
import torch
from PIL import Image

from app.explain import detect_and_explain
from app.inference import Detector
from models.detector import build_detector


def confident_detector():
    """Untrained detector whose box head always answers class 1 with high confidence."""
    torch.manual_seed(0)
    model = build_detector(pretrained=False, image_size=128, arch="mobilenet_320").eval()
    with torch.no_grad():
        model.roi_heads.box_predictor.cls_score.bias[1] = 8.0
    return model


def board_png(size=(96, 128)):
    rng = np.random.default_rng(0)
    pixels = (rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


class ExplainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = confident_detector()
        cls.detector = Detector.from_model(cls.model, {"arch": "mobilenet_320", "image_size": 128})

    def test_same_detections_with_and_without_explanation(self):
        plain = self.detector.predict(board_png(), 0.5)
        explained = self.detector.predict(board_png(), 0.5, explain=True)
        self.assertGreater(plain["detection_count"], 0)
        strip = lambda r: [(d["box"], d["class_id"], d["score"]) for d in r["detections"]]  # noqa: E731
        self.assertEqual(strip(plain), strip(explained))
        self.assertNotIn("explanation", plain)

    def test_explanation_overlay_matches_photo_and_scores_every_detection(self):
        result = self.detector.predict(board_png((96, 128)), 0.5, explain=True)
        explanation = result["explanation"]
        self.assertEqual((explanation["width"], explanation["height"]), (96, 128))
        overlay = Image.open(io.BytesIO(base64.b64decode(explanation["overlay_png"].split(",", 1)[1])))
        self.assertEqual((overlay.mode, overlay.size), ("RGBA", (96, 128)))
        for item in result["detections"]:
            x1, y1, x2, y2 = item["box"]
            self.assertTrue(0 <= item["saliency"]["evidence_area"] <= 100)
            px, py = item["saliency"]["peak"]
            self.assertTrue(x1 - 1 <= px <= x2 and y1 - 1 <= py <= y2)

    def test_heat_stays_near_the_explained_boxes_and_model_is_unchanged(self):
        tensor = torch.rand(3, 128, 96)
        flags = [p.requires_grad for p in self.model.parameters()]
        output, heat = detect_and_explain(self.model, tensor, lambda s: torch.arange(min(1, len(s))))
        self.assertEqual(heat.shape, (128, 96))
        self.assertAlmostEqual(float(heat.max()), 1.0, places=5)
        x1, y1, x2, y2 = output["boxes"][0].tolist()
        pad_x, pad_y = (x2 - x1) * 0.3 + 5, (y2 - y1) * 0.3 + 5
        outside = heat.copy()
        outside[max(0, int(y1 - pad_y)):int(y2 + pad_y) + 1, max(0, int(x1 - pad_x)):int(x2 + pad_x) + 1] = 0
        self.assertEqual(float(outside.max()), 0.0)
        self.assertEqual(flags, [p.requires_grad for p in self.model.parameters()])
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_no_explanation_when_nothing_is_kept(self):
        result = self.detector.predict(board_png(), 1.0, explain=True)
        if result["detection_count"] == 0:
            self.assertIsNone(result["explanation"])


if __name__ == "__main__":
    unittest.main()
