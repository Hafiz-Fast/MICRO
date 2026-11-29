"""Model evaluation gate: block a detector that scores worse than production on a fixed test set.

    python -m evaluation.eval_gate                       # gate the version in models/serving/deploy.json
    python -m evaluation.eval_gate --weights some.pt     # gate a local exported model instead
    python -m evaluation.eval_gate --update-benchmark    # after a promotion: record this model as production

The fixed test set is every 5th image of the official DeepPCB test split (100 images).
evaluation/production_benchmark.json stores its content hash, the production model's
scores on it and the allowed tolerance per metric. The gate fails (exit code 1) when:

  * the test set changed (hash mismatch), so the comparison would be meaningless,
  * the weights are not the model version named in models/serving/deploy.json,
  * any gated metric (mAP50, mAP50:95, F1, recall) drops by more than its tolerance,
  * any single defect class loses more than `per_class_ap50` AP50.

Tolerances absorb CPU floating-point differences between machines; they are much smaller
than a real regression. The candidate is evaluated exactly as the API serves it
(app.inference.Detector, same enhancement, same score threshold).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from app.inference import Detector
from evaluation.metrics import detection_metrics
from preprocessing.dataset import CLASS_NAMES, DEFAULT_DATA_ROOT, PROJECT_ROOT, enhance_image

DEPLOY_SPEC = PROJECT_ROOT / "models/serving/deploy.json"
BENCHMARK = PROJECT_ROOT / "evaluation/production_benchmark.json"
CACHE_DIR = PROJECT_ROOT / "models/serving/cache"
GATE_EVERY = 5
GATED = ("map50", "map50_95", "f1", "recall")
DEFAULT_TOLERANCE = {"map50": 0.01, "map50_95": 0.015, "f1": 0.01, "recall": 0.01, "per_class_ap50": 0.03}


# ---------------------------------------------------------------- fixed test set

def gate_set(root=DEFAULT_DATA_ROOT, every=GATE_EVERY):
    """[(image_path, label_path)] for every `every`-th entry of the official test split."""
    root = Path(root)
    entries = [line.split() for line in (root / "test.txt").read_text(encoding="utf-8").splitlines() if line.split()]
    samples = []
    for image_ref, label_ref in entries[::every]:
        base = Path(image_ref)
        samples.append((root / base.with_name(f"{base.stem}_test.jpg"), root / label_ref))
    return samples


def gate_set_hash(samples, root=DEFAULT_DATA_ROOT):
    """Hash of names, image bytes and labels (LF), so any change to the set is detected."""
    digest = hashlib.sha256()
    for image, label in samples:
        digest.update(image.relative_to(root).as_posix().encode())
        digest.update(image.read_bytes())
        digest.update(label.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def load_target(label_path):
    boxes, labels = [], []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            x1, y1, x2, y2, class_id = map(int, line.split())
            boxes.append([x1, y1, x2, y2])
            labels.append(class_id)
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64)}


# ---------------------------------------------------------------- candidate model

def resolve_weights(spec, weights=None):
    """Use --weights if given, else the cached export of the spec's version, else download it."""
    if weights:
        return Path(weights)
    cached = CACHE_DIR / f"{spec['registered_model']}-v{spec['version']}.pt"
    if not cached.is_file():
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            raise SystemExit("No weights: pass --weights or set MLFLOW_TRACKING_URI (+ credentials) "
                             "so the model can be downloaded from the registry.")
        from app.export_model import export

        export(spec["registered_model"], spec["version"], cached)
    return cached


@torch.inference_mode()
def evaluate(detector, samples, progress_every=10):
    """Works with the PyTorch Detector and with app.onnx_inference.OnnxDetector (it has raw_predict)."""
    onnx = hasattr(detector, "raw_predict")
    model = None if onnx else detector.model
    predictions, targets, seconds = [], [], []
    for index, (image_path, label_path) in enumerate(samples, 1):
        with Image.open(image_path) as source:
            image = enhance_image(source.convert("RGB"))
        started = time.perf_counter()
        if onnx:
            raw = detector.raw_predict(image)
            output = {key: torch.from_numpy(raw[key]) for key in ("boxes", "scores", "labels")}
        else:
            output = model([to_tensor(image).to(detector.device)])[0]
        seconds.append(time.perf_counter() - started)
        predictions.append({key: value.cpu() for key, value in output.items()})
        targets.append(load_target(label_path))
        if index % progress_every == 0 or index == len(samples):
            print(f"  {index}/{len(samples)} images, {sum(seconds) / len(seconds):.2f} s/image", flush=True)
    threshold = detector.meta.get("score_threshold", 0.5)
    metrics = detection_metrics(predictions, targets, score_threshold=threshold)
    metrics["seconds_per_image"] = round(sum(seconds) / len(seconds), 3)
    return metrics


# ---------------------------------------------------------------- comparison

def compare(candidate, benchmark):
    """Rows of (metric, production, candidate, allowed drop, passed)."""
    tolerance = {**DEFAULT_TOLERANCE, **benchmark.get("tolerance", {})}
    production = benchmark["metrics"]
    rows = []
    for metric in GATED:
        drop = production[metric] - candidate[metric]
        rows.append({"metric": metric, "production": production[metric], "candidate": candidate[metric],
                     "allowed_drop": tolerance[metric], "passed": drop <= tolerance[metric]})
    for name, ap50 in production.get("per_class_ap50", {}).items():
        value = candidate["per_class"][name]["ap50"] or 0.0
        rows.append({"metric": f"AP50 {name}", "production": ap50, "candidate": value,
                     "allowed_drop": tolerance["per_class_ap50"],
                     "passed": ap50 - value <= tolerance["per_class_ap50"]})
    return rows


def summary_metrics(metrics):
    kept = {key: round(metrics[key], 4) for key in (*GATED, "precision")}
    kept["per_class_ap50"] = {name: round(metrics["per_class"][name]["ap50"] or 0.0, 4)
                              for name in CLASS_NAMES.values()}
    return kept


def markdown(report):
    verdict = "✅ **PASSED**: the candidate is at least as good as production." if report["passed"] else \
        "❌ **FAILED**: deployment is blocked. " + "; ".join(report["reasons"])
    lines = ["## Model evaluation gate", "",
             f"Candidate: `{report['candidate']['registered_model']}` v{report['candidate']['version']} · "
             f"production benchmark: v{report['production_version']} · fixed test set: "
             f"{report['test_set']['images']} DeepPCB test images (`{report['test_set']['sha256'][:12]}`)", "",
             verdict, ""]
    if report.get("rows"):
        lines += ["| Metric | Production | Candidate | Change | Allowed drop | Result |", "|---|---|---|---|---|---|"]
        for row in report["rows"]:
            change = row["candidate"] - row["production"]
            lines.append(f"| {row['metric']} | {row['production']:.4f} | {row['candidate']:.4f} | {change:+.4f} | "
                         f"{row['allowed_drop']:.3f} | {'✅' if row['passed'] else '❌'} |")
    if report.get("seconds_per_image"):
        lines += ["", f"CPU inference time: {report['seconds_per_image']:.2f} s/image (reported, not gated)."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--weights", help="exported detector (.pt or .onnx) to gate instead of downloading the deploy version")
    parser.add_argument("--update-benchmark", action="store_true",
                        help="store this model's scores as the production benchmark")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "outputs/eval_gate/report.json")
    parser.add_argument("--summary", type=Path, help="append the Markdown result (e.g. $GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)

    torch.manual_seed(0)
    spec = json.loads(DEPLOY_SPEC.read_text(encoding="utf-8"))
    samples = gate_set(args.root)
    test_set = {"split": "test", "every": GATE_EVERY, "images": len(samples),
                "sha256": gate_set_hash(samples, args.root)}
    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8")) if BENCHMARK.is_file() else None

    report = {"candidate": spec, "test_set": test_set, "reasons": [], "rows": [],
              "production_version": benchmark["model"]["version"] if benchmark else None}
    if benchmark and not args.update_benchmark and benchmark["test_set"]["sha256"] != test_set["sha256"]:
        report["reasons"].append("the fixed test set changed, so results are not comparable with the benchmark")

    weights = resolve_weights(spec, args.weights)
    if weights.suffix == ".onnx":
        from app.onnx_inference import OnnxDetector

        detector = OnnxDetector(weights)
    else:
        detector = Detector(weights, device="cpu")
    source = detector.meta.get("source", {})
    if str(source.get("version")) != str(spec["version"]) or source.get("registered_model") != spec["registered_model"]:
        report["reasons"].append(f"weights are {source.get('registered_model')} v{source.get('version')}, "
                                 f"but deploy.json names v{spec['version']}")

    if not report["reasons"]:
        print(f"Evaluating {spec['registered_model']} v{spec['version']} on {len(samples)} fixed test images ...",
              flush=True)
        metrics = evaluate(detector, samples)
        report["metrics"] = summary_metrics(metrics)
        report["seconds_per_image"] = metrics["seconds_per_image"]
        if args.update_benchmark:
            benchmark = {
                "comment": "Production detector scores on the fixed gate set. Update only when a better model "
                           "is promoted: python -m evaluation.eval_gate --update-benchmark",
                "model": {**{k: v for k, v in spec.items() if k != "comment"}, "run_id": source.get("run_id"),
                          "architecture": detector.meta.get("arch")},
                "test_set": test_set,
                "metrics": report["metrics"],
                "tolerance": {**DEFAULT_TOLERANCE, **(benchmark or {}).get("tolerance", {})},
                "recorded": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            BENCHMARK.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
            print(f"wrote {BENCHMARK}")
            report["production_version"] = spec["version"]
        elif benchmark is None:
            report["reasons"].append("no production benchmark recorded (run with --update-benchmark)")
        if benchmark:
            report["rows"] = compare(metrics, benchmark)
            report["reasons"] += [f"{row['metric']} fell from {row['production']:.4f} to {row['candidate']:.4f}"
                                  for row in report["rows"] if not row["passed"]]

    report["passed"] = not report["reasons"]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = markdown(report)
    print(text)
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as handle:
            handle.write(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
