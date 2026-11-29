"""Input and prediction drift: compare recent requests with a reference profile using PSI.

The reference (monitoring/reference_profile.json, built by monitoring.build_reference)
describes the DeepPCB training boards:

  input features       brightness, contrast, copper_ratio, edge_density and gray_ratio of the photo
  prediction features  defects per image, and the mix of defect classes

For each feature it stores bin edges, the share of reference samples per bin, and a
drift threshold. Live requests go into a sliding window; the Population Stability Index
(PSI) between the window's histogram and the reference says how far traffic has moved.

PSI on a small window is noisy even when nothing has changed (5 clean DeepPCB boards can
score well above 1). The textbook "PSI > 0.2 = drift" rule would fire on normal
traffic, so each feature's threshold is calibrated instead: the 99th percentile of PSI over
many random clean windows of MIN_WINDOW reference samples (never below PSI_DRIFT).
A feature is "drift" above its threshold and "moderate" above half of it.

Drift is scored once MIN_WINDOW (5) requests have arrived, over the latest DRIFT_WINDOW (default
20) requests. Thresholds are calibrated on 5-board windows, the noisiest case, so a full 20-request
window of clean traffic stays well below them; a real shift (e.g. blurry phone photos) shows within
a handful of requests, and the window turns back to normal after DRIFT_WINDOW new clean requests.
"""

import io
import json
import math
import os
import threading
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

REFERENCE_PATH = Path(__file__).resolve().parent / "reference_profile.json"
INPUT_FEATURES = ("brightness", "contrast", "copper_ratio", "edge_density", "gray_ratio")
PSI_DRIFT = 0.2       # floor for every threshold, and the default when a profile has none
MIN_WINDOW = 5
WINDOW = int(os.environ.get("DRIFT_WINDOW", "20"))
SMOOTHING = 0.5       # pseudo-count per bin, so one empty bin cannot blow PSI up
EPSILON = 1e-6


def image_features(image):
    """Cheap photo statistics on grayscale copies (a few ms per image)."""
    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(image)) as source:
            image = source.convert("L")
    gray = image.convert("L")
    # DeepPCB scans are binarised: at full resolution they have no mid-gray pixels at all. Blur,
    # sensor noise and real camera photos create them, so this share reveals such inputs even in a
    # handful of requests (the other four statistics barely move for a blurred scan).
    full = gray.copy()
    full.thumbnail((640, 640))
    full_pixels = np.asarray(full, dtype=np.float32) / 255.0
    gray_ratio = float(((full_pixels > 0.25) & (full_pixels < 0.75)).mean())
    gray.thumbnail((256, 256))
    pixels = np.asarray(gray, dtype=np.float32) / 255.0
    edges = np.abs(np.diff(pixels, axis=0)).mean() + np.abs(np.diff(pixels, axis=1)).mean()
    return {
        "brightness": float(pixels.mean()),
        "contrast": float(pixels.std()),
        # DeepPCB boards are binarised: copper is dark. The dark share tracks the board's density.
        "copper_ratio": float((pixels < 0.5).mean()),
        "edge_density": float(edges / 2),
        "gray_ratio": gray_ratio,
    }


def histogram(values, edges, smoothing=SMOOTHING, prior=None):
    """Smoothed share of values per bin; the outer bins are open-ended so nothing falls outside.

    prior: the reference shares. A live window's pseudo-counts are spread like the reference
    (not evenly), so a small window that matches the reference scores PSI ~0 instead of being
    pushed towards bins the reference almost never uses.
    """
    if prior is None:
        counts = np.full(len(edges) + 1, float(smoothing))
    else:
        counts = float(smoothing) * (len(edges) + 1) * np.asarray(prior, dtype=float)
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

    def __init__(self, reference=None, window=WINDOW):
        if reference is None:
            reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8")) if REFERENCE_PATH.is_file() else None
        self.reference = reference
        self.inputs = deque(maxlen=window)
        self.defect_counts = deque(maxlen=window)
        self.classes = deque(maxlen=window * 10)
        self._lock = threading.Lock()

    def reload_reference(self, path=REFERENCE_PATH):
        """Swap in a refreshed reference profile (after a promoted model was trained on new photos)."""
        reference = json.loads(Path(path).read_text(encoding="utf-8"))
        with self._lock:
            self.reference = reference

    @property
    def enabled(self):
        return self.reference is not None

    def observe(self, features, detections):
        with self._lock:
            self.inputs.append(features)
            self.defect_counts.append(len(detections))
            self.classes.extend(d["class_name"] for d in detections)

    def replace_window(self, rows):
        """Replace the window with stored rows [(features, defect_count, class_names)], oldest first."""
        with self._lock:
            self.inputs.clear()
            self.defect_counts.clear()
            self.classes.clear()
            for features, defects, classes in rows:
                self.inputs.append(features)
                self.defect_counts.append(defects)
                self.classes.extend(classes)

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
            result[("input", name)] = psi(histogram([f[name] for f in inputs], ref["edges"], prior=ref["shares"]),
                                          ref["shares"])
        ref = self.reference["prediction"]["defects_per_image"]
        result[("prediction", "defects_per_image")] = psi(histogram(counts, ref["edges"], prior=ref["shares"]),
                                                          ref["shares"])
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


def quantile_edges(values, bins=5, tails=True):
    """Bin edges at reference quantiles (deduplicated), so each bin starts with ~equal mass.

    tails=True adds edges just outside the 1st and 99th percentiles. Few reference samples fall
    beyond them, so even a handful of requests there scores a high PSI: that is what lets drift
    show after MIN_WINDOW requests instead of needing dozens.
    """
    values = np.asarray(values, dtype=float)
    edges = list(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
    if tails:
        low, high = np.percentile(values, [1, 99])
        margin = max(1e-4, (high - low) * 0.01)
        edges += [low - margin, high + margin]
    return [float(e) for e in np.unique(edges) if math.isfinite(e)]
