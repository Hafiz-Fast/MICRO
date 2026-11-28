"""Tests for the CI gates: data validation (evaluation/validate_data.py) and the model
evaluation gate's comparison logic (evaluation/eval_gate.py)."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from evaluation import eval_gate, validate_data
from preprocessing.dataset import CLASS_NAMES, PROJECT_ROOT

PRODUCTION = {"map50": 0.97, "map50_95": 0.70, "f1": 0.95, "recall": 0.96, "precision": 0.94,
              "per_class_ap50": {name: 0.95 for name in CLASS_NAMES.values()}}


def candidate(**changes):
    metrics = {key: PRODUCTION[key] for key in eval_gate.GATED}
    metrics["per_class"] = {name: {"ap50": 0.95} for name in CLASS_NAMES.values()}
    for key, value in changes.items():
        if key in CLASS_NAMES.values():
            metrics["per_class"][key]["ap50"] = value
        else:
            metrics[key] = value
    return metrics


class EvalGateTests(unittest.TestCase):
    benchmark = {"metrics": PRODUCTION, "tolerance": {}}

    def failed(self, metrics):
        return [row["metric"] for row in eval_gate.compare(metrics, self.benchmark) if not row["passed"]]

    def test_equal_or_better_model_passes(self):
        self.assertEqual(self.failed(candidate()), [])
        self.assertEqual(self.failed(candidate(map50=0.99, f1=0.97)), [])

    def test_small_noise_within_tolerance_passes(self):
        self.assertEqual(self.failed(candidate(map50=0.965, f1=0.945)), [])

    def test_worse_model_is_blocked(self):
        self.assertEqual(self.failed(candidate(map50=0.94)), ["map50"])
        self.assertEqual(self.failed(candidate(recall=0.90, f1=0.90)), ["f1", "recall"])

    def test_one_class_collapsing_is_blocked_even_if_the_mean_holds(self):
        self.assertEqual(self.failed(candidate(Short=0.80)), ["AP50 Short"])

    def test_committed_benchmark_matches_the_deployed_model(self):
        benchmark = json.loads(eval_gate.BENCHMARK.read_text(encoding="utf-8"))
        spec = json.loads(eval_gate.DEPLOY_SPEC.read_text(encoding="utf-8"))
        self.assertEqual(benchmark["model"]["version"], spec["version"])
        self.assertEqual(benchmark["test_set"]["images"], 100)
        self.assertTrue(set(eval_gate.GATED) <= set(benchmark["metrics"]))


class GateSetTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        lines = []
        for i in range(12):
            folder = self.root / "group1" / "1"
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), "white").save(folder / f"{i}_test.jpg")
            (self.root / "group1" / "1_not").mkdir(exist_ok=True)
            (self.root / "group1" / "1_not" / f"{i}.txt").write_text("1 1 4 4 1\n")
            lines.append(f"group1/1/{i}.jpg group1/1_not/{i}.txt")
        (self.root / "test.txt").write_text("\n".join(lines) + "\n")

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_every_fifth_image_and_hash_detects_label_edits(self):
        samples = eval_gate.gate_set(self.root)
        self.assertEqual([image.name for image, _ in samples], ["0_test.jpg", "5_test.jpg", "10_test.jpg"])
        before = eval_gate.gate_set_hash(samples, self.root)
        samples[1][1].write_text("1 1 4 4 2\n")
        self.assertNotEqual(before, eval_gate.gate_set_hash(samples, self.root))

    def test_hash_ignores_line_endings(self):
        samples = eval_gate.gate_set(self.root)
        before = eval_gate.gate_set_hash(samples, self.root)
        samples[0][1].write_bytes(b"1 1 4 4 1\r\n")
        self.assertEqual(before, eval_gate.gate_set_hash(samples, self.root))


class DataValidationTests(unittest.TestCase):
    def test_committed_inputs_pass(self):
        checks = validate_data.Checks()
        validate_data.validate_inputs(checks)
        self.assertEqual(checks.failed, [])

    def test_broken_catalog_and_quotes_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            inputs = Path(folder)
            for name in ("bom.csv", "board.net", "supplier_quotes.json"):
                shutil.copy(PROJECT_ROOT / "data/inputs" / name, inputs / name)
            catalog = json.loads((PROJECT_ROOT / "data/inputs/mosfet_catalog.json").read_text(encoding="utf-8"))
            catalog["candidates"][0]["specs"]["vds_max_v"] = -5
            catalog["candidates"][1]["pinout"] = {"1": "D", "2": "D", "3": "S"}
            (inputs / "mosfet_catalog.json").write_text(json.dumps(catalog))
            quotes = json.loads((inputs / "supplier_quotes.json").read_text(encoding="utf-8"))
            quotes["quotes"][0]["price_breaks"] = [{"min_qty": 100, "unit_price": 1}, {"min_qty": 1, "unit_price": 2}]
            (inputs / "supplier_quotes.json").write_text(json.dumps(quotes))

            checks = validate_data.Checks()
            validate_data.validate_inputs(checks, inputs)
        failed = {r["check"]: r["detail"] for r in checks.failed}
        self.assertIn("every part complete and physically valid", failed)
        self.assertIn("vds_max_v=-5", failed["every part complete and physically valid"])
        self.assertIn("pinout", failed["every part complete and physically valid"])
        self.assertIn("every quote valid", failed)

    def test_missing_deeppcb_is_a_failure(self):
        checks = validate_data.Checks()
        validate_data.validate_deeppcb(checks, root=Path(tempfile.gettempdir()) / "no-such-deeppcb")
        self.assertEqual([r["check"] for r in checks.failed], ["split files present"])


if __name__ == "__main__":
    unittest.main()
