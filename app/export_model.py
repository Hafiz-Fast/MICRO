"""Export a registered MLflow detector to a plain state_dict file for the API.

The API loads this file with models.detector.build_detector, so serving needs
only torch/torchvision, not MLflow or DagsHub credentials.

    python -m app.export_model --version 4
"""

import argparse
import json
import os
from pathlib import Path

import torch

from models.detector import ARCHITECTURES
from preprocessing.dataset import CLASS_NAMES, PROJECT_ROOT

DEFAULT_MODEL_NAME = "DeepPCB-FasterRCNN-Detector"
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "models/serving/detector.pt"
LABEL_TO_ARCH = {label: arch for arch, (_, _, label) in ARCHITECTURES.items()}


def export(model_name, version, output, tracking_uri=None):
    import mlflow
    from mlflow import MlflowClient

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    model_version = client.get_model_version(model_name, str(version))
    run = client.get_run(model_version.run_id)
    params, metrics = run.data.params, run.data.metrics
    arch = params.get("arch") or LABEL_TO_ARCH.get(params.get("architecture", ""))
    if arch not in ARCHITECTURES:
        raise ValueError(f"Run {run.info.run_id} has no known architecture (params: {params})")

    print(f"Downloading {model_name} v{version} ({run.info.run_name}, {arch}) ...", flush=True)
    model = mlflow.pytorch.load_model(f"models:/{model_name}/{version}", map_location="cpu")
    payload = {
        "model": model.state_dict(),
        "arch": arch,
        "image_size": int(params.get("image_size", 640)),
        "score_threshold": float(params.get("score_threshold", 0.5)),
        "class_names": CLASS_NAMES,
        "source": {
            "registered_model": model_name,
            "version": str(version),
            "run_id": run.info.run_id,
            "run_name": run.info.run_name,
            "metrics": {key: round(value, 4) for key, value in metrics.items()
                        if key.startswith("test_") and isinstance(value, float)},
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(output)
    print(f"Saved {output} ({output.stat().st_size / 1e6:.1f} MB)", flush=True)
    print(json.dumps(payload["source"], indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--version", default=os.environ.get("DETECTOR_MODEL_VERSION", "4"))
    parser.add_argument("--output", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI"))
    args = parser.parse_args()
    export(args.model_name, args.version, args.output, args.tracking_uri)


if __name__ == "__main__":
    main()
