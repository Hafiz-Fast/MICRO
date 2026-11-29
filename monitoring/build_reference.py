"""Build monitoring/reference_profile.json: what "normal" traffic looks like, for drift detection.

    python -m monitoring.build_reference

Input features come from the DeepPCB board photos (trainval and test: every in-distribution
board, so the slight difference between the two splits is not reported as drift).
Prediction features come from their labels: the detector scores mAP50 0.98, so its outputs
on in-distribution boards closely follow the labels, and this needs no model run.

Each feature also gets a calibrated drift threshold: the 99th percentile of PSI between the
reference and random clean windows of MIN_WINDOW boards from one split (see monitoring.drift).
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from monitoring.drift import (INPUT_FEATURES, MIN_WINDOW, PSI_DRIFT, REFERENCE_PATH, histogram, image_features,
                              mix, psi, quantile_edges)
from preprocessing.dataset import CLASS_NAMES, DEFAULT_DATA_ROOT

SPLITS = ("trainval", "test")
# Defects per image: 0-1, 2-3, 4-5, 6-8, 9-11, 12+ (coarse bins keep PSI stable on small windows).
DEFECT_EDGES = [1.5, 3.5, 5.5, 8.5, 11.5]
BOOTSTRAP_WINDOWS = 5000
QUANTILE = 99.9


def load_boards(root, splits=SPLITS):
    """{split: [(photo features, defect class names), ...]} for every board in the given splits."""
    root = Path(root)
    boards = {}
    for split in splits:
        boards[split] = []
        for line in (root / f"{split}.txt").read_text(encoding="utf-8").splitlines():
            if not line.split():
                continue
            image_ref, label_ref = line.split()
            base = Path(image_ref)
            features = image_features((root / base.with_name(f"{base.stem}_test.jpg")).read_bytes())
            labels = [CLASS_NAMES[int(row.split()[4])]
                      for row in (root / label_ref).read_text(encoding="utf-8").splitlines() if row.strip()]
            boards[split].append((features, labels))
    return boards


def calibrate(boards, profile, window=MIN_WINDOW, repeats=BOOTSTRAP_WINDOWS, seed=0):
    """Per-feature PSI threshold: the QUANTILE-th percentile over random clean windows.

    Each window is drawn from a single split: live traffic comes from whatever boards are on
    the line, not a perfect mix of the whole reference, so the threshold must also absorb the
    normal difference between groups of DeepPCB boards.
    """
    rng = np.random.default_rng(seed)
    names = list(profile["prediction"]["class_mix"])
    groups = [group for group in boards.values() if group]
    samples = {}
    for repeat in range(repeats):
        group = groups[repeat % len(groups)]
        picked = [group[i] for i in rng.integers(0, len(group), size=window)]
        for name in INPUT_FEATURES:
            ref = profile["input"][name]
            samples.setdefault(f"input.{name}", []).append(
                psi(histogram([f[name] for f, _ in picked], ref["edges"], prior=ref["shares"]), ref["shares"]))
        ref = profile["prediction"]["defects_per_image"]
        samples.setdefault("prediction.defects_per_image", []).append(
            psi(histogram([len(labels) for _, labels in picked], ref["edges"], prior=ref["shares"]), ref["shares"]))
        classes = [name for _, labels in picked for name in labels]
        samples.setdefault("prediction.class_mix", []).append(
            psi(mix(classes, names), list(profile["prediction"]["class_mix"].values())))
    return {key: round(max(PSI_DRIFT, float(np.percentile(values, QUANTILE))), 4)
            for key, values in samples.items()}


def build(root=DEFAULT_DATA_ROOT, splits=SPLITS, extra=()):
    """`extra`: directories of newly accepted photos (DeepPCB layout with trainval.txt), e.g. the batch a
    promoted model was retrained on. Each becomes its own calibration group."""
    by_split = load_boards(root, splits)
    for directory in extra:
        by_split[f"incoming/{Path(directory).parent.name}"] = load_boards(directory, ("trainval",))["trainval"]
        splits = (*splits, f"incoming/{Path(directory).parent.name}")
    boards = [board for group in by_split.values() for board in group]
    profile = {"source": f"DeepPCB {'+'.join(splits)} ({len(boards)} boards)",
               "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "input": {}, "prediction": {}}
    for name in INPUT_FEATURES:
        values = [features[name] for features, _ in boards]
        edges = quantile_edges(values)
        profile["input"][name] = {"edges": edges, "shares": histogram(values, edges).round(6).tolist(),
                                  "mean": round(sum(values) / len(values), 6)}
    counts = [len(labels) for _, labels in boards]
    profile["prediction"]["defects_per_image"] = {"edges": DEFECT_EDGES,
                                                  "shares": histogram(counts, DEFECT_EDGES).round(6).tolist(),
                                                  "mean": round(sum(counts) / len(counts), 4)}
    classes = [name for _, labels in boards for name in labels]
    profile["prediction"]["class_mix"] = {name: round(float(share), 6) for name, share
                                          in zip(CLASS_NAMES.values(), mix(classes, list(CLASS_NAMES.values())))}
    profile["calibration"] = {"window": MIN_WINDOW, "windows": BOOTSTRAP_WINDOWS, "quantile": QUANTILE}
    profile["thresholds"] = calibrate(by_split, profile)
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=REFERENCE_PATH)
    args = parser.parse_args()
    profile = build(args.root)
    args.output.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} from {profile['source']}")
    for key, value in profile["thresholds"].items():
        print(f"  threshold {key:<30} {value}")


if __name__ == "__main__":
    main()
