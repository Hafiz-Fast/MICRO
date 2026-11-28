"""Input and prediction drift: compare recent requests with a reference profile using PSI.

The reference (monitoring/reference_profile.json, built by monitoring.build_reference)
describes the DeepPCB training boards:

  input features       brightness, contrast, copper_ratio, edge_density of the photo
  prediction features  defects per image, and the mix of defect classes

For each feature it stores bin edges, the share of reference samples per bin, and a
drift threshold. Live requests go into a sliding window; the Population Stability Index
(PSI) between the window's histogram and the reference says how far traffic has moved.

PSI on a small window is noisy even when nothing has changed: 50 clean DeepPCB boards
typically score 0.1-0.35. The textbook "PSI > 0.2 = drift" rule would fire on normal
traffic, so each feature's threshold is calibrated instead: the 99th percentile of PSI over
many random clean windows of MIN_WINDOW reference samples (never below PSI_DRIFT).
A feature is "drift" above its threshold and "moderate" above half of it.
"""

import io
import json
import math
import threading
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

REFERENCE_PATH = Path(__file__).resolve().parent / "reference_profile.json"
INPUT_FEATURES = ("brightness", "contrast", "copper_ratio", "edge_density")
PSI_DRIFT = 0.2       # floor for every threshold, and the default when a profile has none
MIN_WINDOW = 50
SMOOTHING = 0.5       # pseudo-count per bin, so one empty bin cannot blow PSI up
EPSILON = 1e-6


def image_features(image):
    """Cheap photo statistics on a 256 px grayscale copy (a few ms per image)."""
    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(image)) as source:
            image = source.convert("L")
    gray = image.convert("L")
    gray.thumbnail((256, 256))
    pixels = np.asarray(gray, dtype=np.float32) / 255.0
    edges = np.abs(np.diff(pixels, axis=0)).mean() + np.abs(np.diff(pixels, axis=1)).mean()
    return {
        "brightness": float(pixels.mean()),
        "contrast": float(pixels.std()),
        # DeepPCB boards are binarised: copper is dark. The dark share tracks the board's density.
        "copper_ratio": float((pixels < 0.5).mean()),
        "edge_density": float(edges / 2),
    }


def histogram(values, edges, smoothing=SMOOTHING):
    """Smoothed share of values per bin; the outer bins are open-ended so nothing falls outside."""
    counts = np.full(len(edges) + 1, float(smoothing))
    for value in values:
        counts[int(np.searchsorted(edges, value, side="right"))] += 1
    return counts / max(EPSILON, counts.sum())


def mix(classes, names, smoothing=SMOOTHING):
    """Smoothed share of each defect class among the detections."""
    counts = np.array([classes.count(name) + smoothing for name in names], dtype=float)
    return counts / counts.sum()


def psi(actual, expected):
    actual = np.clip(np.asarray(actual, dtype=float), EPSILON, None)
    expected = np.clip(np.asarray(expected, dtype=float), EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


class DriftMonitor:
    """Thread-safe sliding window of recent requests, scored against the reference profile."""

    def __init__(self, reference=None, window=200):
        if reference is None:
            reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8")) if REFERENCE_PATH.is_file() else None
        self.reference = reference
        self.inputs = deque(maxlen=window)
        self.defect_counts = deque(maxlen=window)
        self.classes = deque(maxlen=window * 10)
        self._lock = threading.Lock()

    @property
    def enabled(self):
        return self.reference is not None

    def observe(self, features, detections):
        with self._lock:
            self.inputs.append(features)
            self.defect_counts.append(len(detections))
            self.classes.extend(d["class_name"] for d in detections)

    def scores(self):
        """{(kind, feature): psi}, or {} until the window holds MIN_WINDOW requests."""
        if not self.enabled:
            return {}
        with self._lock:
            inputs, counts, classes = list(self.inputs), list(self.defect_counts), list(self.classes)
        if len(inputs) < MIN_WINDOW:
            return {}
        result = {}
        for name in INPUT_FEATURES:
            ref = self.reference["input"][name]
            result[("input", name)] = psi(histogram([f[name] for f in inputs], ref["edges"]), ref["shares"])
        ref = self.reference["prediction"]["defects_per_image"]
        result[("prediction", "defects_per_image")] = psi(histogram(counts, ref["edges"]), ref["shares"])
        ref = self.reference["prediction"]["class_mix"]
        if classes:
            result[("prediction", "class_mix")] = psi(mix(classes, list(ref)), list(ref.values()))
        return result

    def threshold(self, kind, feature):
        """Calibrated PSI threshold for one feature (PSI_DRIFT when the profile has none)."""
        thresholds = (self.reference or {}).get("thresholds", {})
        return max(PSI_DRIFT, float(thresholds.get(f"{kind}.{feature}", PSI_DRIFT)))

    def describe(self, scores):
        return describe(scores, self.threshold)

    def window_size(self):
        with self._lock:
            return len(self.inputs)


def describe(scores, threshold=lambda kind, feature: PSI_DRIFT):
    """Human-readable drift status, used by GET /api/monitoring/drift."""
    rows = []
    for (kind, feature), value in sorted(scores.items()):
        limit = threshold(kind, feature)
        level = "drift" if value > limit else "moderate" if value > limit / 2 else "stable"
        rows.append({"kind": kind, "feature": feature, "psi": round(value, 4),
                     "threshold": round(limit, 4), "status": level})
    return rows


def quantile_edges(values, bins=5):
    """Inner bin edges at reference quantiles (deduplicated), so each bin starts with ~equal mass."""
    edges = np.unique(np.quantile(np.asarray(values, dtype=float), np.linspace(0, 1, bins + 1)[1:-1]))
    return [float(e) for e in edges if math.isfinite(e)]
