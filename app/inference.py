"""Module 1 serving: load the exported Faster R-CNN detector and run it on one image."""

import io
import os
import threading
import time
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torchvision.transforms.functional import to_tensor

from app.explain import describe, detect_and_explain
from app.export_model import DEFAULT_WEIGHTS_PATH
from models.detector import architecture_label, build_detector
from preprocessing.dataset import CLASS_NAMES, enhance_image

MAX_IMAGE_PIXELS = 4096 * 4096


from app.onnx_inference import DetectorUnavailable  # noqa: E402  (one exception type for both backends)


class Detector:
    """Thread-safe wrapper; the weights load lazily on first use."""

    backend = "torch"

    def __init__(self, weights_path=None, device=None):
        self.weights_path = Path(weights_path or os.environ.get("DETECTOR_WEIGHTS", DEFAULT_WEIGHTS_PATH))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._model = None
        self._meta = None
        self._lock = threading.Lock()

    @classmethod
    def from_model(cls, model, meta):
        """Wrap an already built model (used by tests)."""
        detector = cls(weights_path=Path(os.devnull), device="cpu")
        detector._model = model.eval()
        detector._meta = meta
        return detector

    @property
    def available(self):
        return self._model is not None or self.weights_path.is_file()

    def load(self):
        with self._lock:
            if self._model is not None:
                return
            if not self.weights_path.is_file():
                raise DetectorUnavailable(
                    f"Detector weights not found at {self.weights_path}. "
                    "Run `python -m app.export_model --version 4` or set DETECTOR_WEIGHTS."
                )
            payload = torch.load(self.weights_path, map_location="cpu", weights_only=True)
            model = build_detector(pretrained=False, image_size=payload["image_size"], arch=payload["arch"])
            model.load_state_dict(payload["model"])
            self._model = model.to(self.device).eval()
            self._meta = {key: value for key, value in payload.items() if key != "model"}

    def reload(self):
        """Load the weights file again (after a promotion or rollback); the old model serves until then."""
        payload = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        model = build_detector(pretrained=False, image_size=payload["image_size"], arch=payload["arch"])
        model.load_state_dict(payload["model"])
        model = model.to(self.device).eval()
        with self._lock:
            self._model = model
            self._meta = {key: value for key, value in payload.items() if key != "model"}

    @property
    def loaded(self):
        return self._model is not None

    @property
    def model(self):
        """The loaded torch model (loads the weights on first use)."""
        self.load()
        return self._model

    @property
    def meta(self):
        self.load()
        return self._meta

    def info(self):
        if self._model is None and not self.available:
            return {"loaded": False, "weights_path": str(self.weights_path)}
        self.load()
        meta = self._meta
        return {
            "loaded": True,
            "arch": meta["arch"],
            "architecture": architecture_label(meta["arch"]),
            "image_size": meta["image_size"],
            "default_score_threshold": meta.get("score_threshold", 0.5),
            "classes": {int(k): v for k, v in meta.get("class_names", CLASS_NAMES).items()},
            "device": str(self.device),
            "source": meta.get("source", {}),
        }

    def predict(self, image_bytes, score_threshold=0.5, explain=False):
        """Detect defects; with explain=True also return a LayerCAM saliency map (see app/explain.py)."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise ValueError(f"Image is too large ({source.width}x{source.height})")
                image = source.convert("RGB")
        except UnidentifiedImageError as error:
            raise ValueError("File is not a readable image") from error

        self.load()
        tensor = to_tensor(enhance_image(image)).to(self.device)
        started = time.perf_counter()
        heat = None
        with self._lock:
            if explain:
                output, heat = detect_and_explain(
                    self._model, tensor, lambda scores: torch.where(scores >= score_threshold)[0])
            else:
                with torch.inference_mode():
                    output = self._model([tensor])[0]
        elapsed_ms = (time.perf_counter() - started) * 1000

        detections = []
        for box, label, score in zip(output["boxes"].tolist(), output["labels"].tolist(),
                                     output["scores"].tolist()):
            if score < score_threshold:
                continue
            detections.append({
                "box": [round(v, 1) for v in box],
                "class_id": int(label),
                "class_name": CLASS_NAMES.get(int(label), str(label)),
                "score": round(float(score), 4),
            })
        counts = {}
        for item in detections:
            counts[item["class_name"]] = counts.get(item["class_name"], 0) + 1
        result = {
            "image": {"width": image.width, "height": image.height},
            "score_threshold": score_threshold,
            "detection_count": len(detections),
            "counts_by_class": counts,
            "detections": detections,
            "inference_ms": round(elapsed_ms, 1),
        }
        if explain:
            result["explanation"] = describe(heat, detections) if heat is not None else None
        return result
