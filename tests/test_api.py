"""Tests for the FastAPI service (app/main.py) covering all four modules."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

import app.main as service
from app.inference import Detector
from components.circuit_map import DEFAULT_BOM_PATH, DEFAULT_NETLIST_PATH
from models.detector import build_detector


def png_bytes(size=(96, 96)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="PNG")
    return buffer.getvalue()


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = build_detector(pretrained=False, image_size=128, arch="mobilenet_320")
        cls.detector = Detector.from_model(model, {"arch": "mobilenet_320", "image_size": 128,
                                                   "score_threshold": 0.5, "source": {"version": "test"}})
        cls.storage = tempfile.TemporaryDirectory()
        cls.patches = [mock.patch.object(service, "detector", cls.detector),
                       mock.patch.object(service, "DESIGN_DIR", Path(cls.storage.name))]
        for patch in cls.patches:
            patch.start()
        cls.client = TestClient(service.app)

    @classmethod
    def tearDownClass(cls):
        for patch in cls.patches:
            patch.stop()
        cls.storage.cleanup()

    def test_health_and_ui(self):
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("/static/app.js", page.text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)

    def test_model_info(self):
        info = self.client.get("/api/model").json()
        self.assertEqual(info["arch"], "mobilenet_320")
        self.assertEqual(len(info["classes"]), 6)

    def test_detect_returns_detection_schema(self):
        response = self.client.post("/api/detect", files={"image": ("board.png", png_bytes(), "image/png")},
                                    data={"score_threshold": "0.0"})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["image"], {"width": 96, "height": 96})
        self.assertEqual(result["detection_count"], len(result["detections"]))
        for item in result["detections"]:
            self.assertEqual(len(item["box"]), 4)
            self.assertGreaterEqual(item["score"], 0.0)

    def test_detect_can_explain(self):
        response = self.client.post("/api/detect", files={"image": ("board.png", png_bytes(), "image/png")},
                                    data={"score_threshold": "0.0", "explain": "true"})
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn("explanation", result)
        if result["detections"]:
            self.assertTrue(result["explanation"]["overlay_png"].startswith("data:image/png;base64,"))
            self.assertTrue(all("saliency" in d for d in result["detections"]))

    def test_detect_rejects_bad_input(self):
        not_image = self.client.post("/api/detect", files={"image": ("a.txt", b"hello", "text/plain")})
        self.assertEqual(not_image.status_code, 422)
        bad_threshold = self.client.post("/api/detect", files={"image": ("b.png", png_bytes(), "image/png")},
                                         data={"score_threshold": "2"})
        self.assertEqual(bad_threshold.status_code, 422)

    def test_detect_without_weights_is_503(self):
        missing = Detector(weights_path=Path(self.storage.name) / "missing.pt", device="cpu")
        with mock.patch.object(service, "detector", missing):
            response = self.client.post("/api/detect", files={"image": ("b.png", png_bytes(), "image/png")})
        self.assertEqual(response.status_code, 503)

    def test_default_circuit_hides_server_paths(self):
        circuit = self.client.get("/api/designs/default/circuit").json()
        self.assertTrue(circuit["validation"]["is_valid"])
        self.assertIn("Q1", circuit["mosfet_references"])
        self.assertNotIn("bom_path", str(circuit))

    def test_upload_design_then_rank(self):
        files = {"bom": ("bom.csv", DEFAULT_BOM_PATH.read_bytes(), "text/csv"),
                 "netlist": ("board.net", DEFAULT_NETLIST_PATH.read_bytes(), "text/plain")}
        upload = self.client.post("/api/designs", files=files)
        self.assertEqual(upload.status_code, 200, upload.text)
        design_id = upload.json()["design_id"]
        self.assertRegex(design_id, r"^[0-9a-f]{16}$")

        recs = self.client.post(f"/api/designs/{design_id}/recommendations", json={"reference": "Q1"}).json()
        self.assertGreater(recs["summary"]["eligible_count"], 0)
        ranking = self.client.post(f"/api/designs/{design_id}/ranking",
                                   json={"reference": "Q1", "quantity": 100, "currency": "EUR"}).json()
        ranks = [item["rank"] for item in ranking["ranked_candidates"]]
        self.assertEqual(ranks, list(range(1, len(ranks) + 1)))
        self.assertEqual(ranking["purchasing_conditions"]["currency"], "EUR")

    def test_invalid_design_upload_and_ids(self):
        files = {"bom": ("bom.csv", DEFAULT_BOM_PATH.read_bytes(), "text/csv"),
                 "netlist": ("board.net", b"not a netlist", "text/plain")}
        self.assertEqual(self.client.post("/api/designs", files=files).status_code, 422)
        self.assertEqual(self.client.get("/api/designs/..%2F..%2Fetc/circuit").status_code, 404)
        self.assertEqual(self.client.get("/api/designs/0123456789abcdef/circuit").status_code, 404)

    def test_unknown_reference_is_422(self):
        response = self.client.post("/api/designs/default/ranking", json={"reference": "Q99"})
        self.assertEqual(response.status_code, 422)
        self.assertIn("Q99", response.json()["detail"])

    def test_analyze_runs_all_four_steps_from_one_photo(self):
        response = self.client.post("/api/analyze",
                                    files={"image": ("board.png", png_bytes((160, 160)), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertEqual(set(report) >= {"inspection", "circuit", "replacements", "purchasing", "summary"}, True)
        self.assertIn(report["inspection"]["verdict"]["level"], {"ok", "warn", "bad"})
        self.assertTrue(report["circuit"]["groups"])
        items = report["replacements"]["items"]
        self.assertEqual([i["reference"] for i in items], ["Q1", "Q2", "Q3"])
        self.assertTrue(all(i["best"] for i in items))
        # Step 3 recommends the part step 4 buys, and explains every rejection in words.
        bought_parts = {p["reference"]: p["part_number"] for p in report["purchasing"]["items"] if p["available"]}
        for item in items:
            if item["reference"] in bought_parts:
                self.assertEqual(item["best"]["part_number"], bought_parts[item["reference"]])
            self.assertTrue(all(r["reasons"] and r["source"]["url"] for r in item["rejected"]))
        self.assertIn("not fetched live", report["purchasing"]["sources"]["text"])
        q1 = next(p for p in report["circuit"]["parts"] if p["reference"] == "Q1")
        self.assertTrue(q1["neighbours"] and q1["sentence"].startswith("Q1"))
        bought = [p for p in report["purchasing"]["items"] if p["available"]]
        self.assertTrue(bought)
        self.assertAlmostEqual(report["summary"]["total_price"], sum(p["total_price"] for p in bought), places=2)
        self.assertNotIn("_path", response.text)
        # Every defect carries a confidence score; the saliency map exists whenever there are defects.
        inspection = report["inspection"]
        self.assertTrue(all(0 <= d["confidence"] <= 100 for d in inspection["defects"]))
        if inspection["defects"]:
            self.assertTrue(inspection["explanation"]["overlay_png"].startswith("data:image/png"))

    def test_analyze_needs_a_photo(self):
        self.assertEqual(self.client.post("/api/analyze").status_code, 422)
        bad = self.client.post("/api/analyze", files={"image": ("x.png", b"not an image", "image/png")})
        self.assertEqual(bad.status_code, 422)


if __name__ == "__main__":
    unittest.main()
