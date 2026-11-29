"""Module 1 serving without PyTorch: the exported ONNX detector on onnxruntime + numpy.

Same interface as app.inference.Detector (predict / info / load / reload / available), so the API
and the board report use either one. Used where PyTorch does not fit (Vercel's 500 MB Python
bundle); explanations use Eigen-CAM (app/saliency.py) because ONNX Runtime has no gradients.

The weights come from DETECTOR_ONNX (default models/serving/detector.onnx). If that file is
missing and DETECTOR_ONNX_URL is set, it is downloaded once to the temp folder (e.g. from Vercel
Blob or a GitHub release), so the model does not have to be inside the deployment bundle.
"""

import io
import json
import os
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from app import saliency
from preprocessing.imaging import CLASS_NAMES, PROJECT_ROOT, enhance_image

DEFAULT_ONNX_PATH = PROJECT_ROOT / "models/serving/detector.onnx"
MAX_IMAGE_PIXELS = 4096 * 4096
ARCH_LABELS = {"mobilenet_320": "fasterrcnn_mobilenet_v3_large_320_fpn",
               "mobilenet": "fasterrcnn_mobilenet_v3_large_fpn",
               "resnet50_v2": "fasterrcnn_resnet50_fpn_v2"}


class DetectorUnavailable(RuntimeError):
    pass


class OnnxDetector:
    """Thread-safe; the session is created lazily on first use."""

    backend = "onnx"

    def __init__(self, weights_path=None, url=None):
        self.weights_path = Path(weights_path or os.environ.get("DETECTOR_ONNX", DEFAULT_ONNX_PATH))
        self.url = url if url is not None else os.environ.get("DETECTOR_ONNX_URL")
        self.device = "cpu"
        self._session = None
        self._meta = None
        self._lock = threading.Lock()

    @property
    def available(self):
        return self._session is not None or self.weights_path.is_file() or bool(self.url)

    @property
    def loaded(self):
        return self._session is not None

    def _resolve(self):
        if self.weights_path.is_file():
            return self.weights_path
        if not self.url:
            raise DetectorUnavailable(f"Detector weights not found at {self.weights_path}. "
                                      "Run `python -m app.export_onnx` or set DETECTOR_ONNX_URL.")
        cached = Path(tempfile.gettempdir()) / "micro-detector.onnx"
        if not cached.is_file():
            partial = cached.with_suffix(".part")
            urllib.request.urlretrieve(self.url, partial)
            partial.replace(cached)
        return cached

    def _open(self):
        path = self._resolve()  # first, so a missing model is DetectorUnavailable even without onnxruntime
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        meta = json.loads(session.get_modelmeta().custom_metadata_map["micro"])
        meta["class_names"] = {int(k): v for k, v in meta.get("class_names", CLASS_NAMES).items()}
        return session, meta

    def load(self):
        with self._lock:
            if self._session is None:
                self._session, self._meta = self._open()

    def reload(self):
        session, meta = self._open()
        with self._lock:
            self._session, self._meta = session, meta

    @property
    def meta(self):
        self.load()
        return self._meta

    def info(self):
        if self._session is None and not self.available:
            return {"loaded": False, "weights_path": str(self.weights_path)}
        self.load()
        meta = self._meta
        return {
            "loaded": True,
            "arch": meta["arch"],
            "architecture": ARCH_LABELS.get(meta["arch"], meta["arch"]),
            "image_size": meta["image_size"],
            "default_score_threshold": meta.get("score_threshold", 0.5),
            "classes": meta["class_names"],
            "device": "cpu (onnxruntime)",
            "source": meta.get("source", {}),
        }

    # ------------------------------------------------------------ inference

    def _prepare(self, image):
        """Mirror torchvision's GeneralizedRCNNTransform: normalise, resize (max side = S), zero-pad to S x S."""
        meta = self._meta
        size = meta["input_size"]
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - np.array(meta["image_mean"], np.float32)) / np.array(meta["image_std"], np.float32)
        height, width = array.shape[:2]
        scale = min(size / min(height, width), size / max(height, width))
        new_h, new_w = min(size, int(height * scale)), min(size, int(width * scale))
        if (new_h, new_w) != (height, width):
            array = np.stack([saliency.resize(array[..., c], (new_h, new_w)) for c in range(3)], axis=-1)
        batch = np.zeros((1, 3, size, size), np.float32)
        batch[0, :, :new_h, :new_w] = array.transpose(2, 0, 1)
        return batch, (new_h, new_w)

    def raw_predict(self, image):
        """All candidates (score >= 0.001) for one enhanced RGB PIL image, in photo pixels."""
        self.load()
        batch, (new_h, new_w) = self._prepare(image)
        boxes, scores, labels, feature = self._session.run(None, {"image": batch})
        boxes = boxes.copy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, new_w) * (image.width / new_w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, new_h) * (image.height / new_h)
        return {"boxes": boxes, "scores": scores, "labels": labels.astype(np.int64),
                "feature": feature[0], "content_size": (new_h, new_w), "input_size": batch.shape[-2:]}

    def predict(self, image_bytes, score_threshold=0.5, explain=False):
        """Detect defects; with explain=True also return an Eigen-CAM saliency map."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise ValueError(f"Image is too large ({source.width}x{source.height})")
                image = source.convert("RGB")
        except UnidentifiedImageError as error:
            raise ValueError("File is not a readable image") from error

        started = time.perf_counter()
        output = self.raw_predict(enhance_image(image))
        names = self._meta["class_names"]
        detections = [
            {"box": [round(float(v), 1) for v in box], "class_id": int(label),
             "class_name": names.get(int(label), str(label)), "score": round(float(score), 4)}
            for box, label, score in zip(output["boxes"], output["labels"], output["scores"])
            if score >= score_threshold
        ]
        heat = None
        if explain and detections:
            raw = saliency.eigen_cam(output["feature"], output["content_size"], output["input_size"],
                                     (image.height, image.width))
            heat = saliency.normalise_per_box(raw, [item["box"] for item in detections], floor_percentile=60,
                                              focus=True)
        elapsed_ms = (time.perf_counter() - started) * 1000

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
            result["explanation"] = (saliency.describe(heat, detections, saliency.EIGEN_CAM_METHOD)
                                     if heat is not None else None)
        return result
