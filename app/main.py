"""MICRO FastAPI service: one backend and one web UI for all four modules.

    uvicorn app.main:app --host 0.0.0.0 --port 8000

One photo POST /api/analyze                       runs Modules 1-4 in order (what the UI uses)
Module 1  POST /api/detect                       PCB defect detection (Faster R-CNN), explain=true adds
                                                 a LayerCAM saliency map next to the confidence scores
Module 2  GET  /api/designs/{id}/circuit         BOM + KiCad netlist circuit map
Module 3  POST /api/designs/{id}/recommendations MOSFET replacement filtering
Module 4  POST /api/designs/{id}/ranking         supplier cost/performance ranking

Design "default" is the board in data/inputs; POST /api/designs uploads another
BOM + netlist pair and returns its id. The UI is served from app/static at "/".

Detector backend (DETECTOR_BACKEND): "torch" (app/inference.py, LayerCAM) when PyTorch is installed,
otherwise "onnx" (app/onnx_inference.py, Eigen-CAM), which is what the Vercel deployment uses.
"""

import hashlib
import hmac
import importlib.util
import os
import re
import shutil
import tempfile
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.onnx_inference import DetectorUnavailable
from app.report import analyze_board
from monitoring.drift import MIN_WINDOW as MIN_DRIFT_WINDOW
from monitoring.metrics import (drift_monitor, metrics_middleware, metrics_response, record_prediction,
                                sync_drift_window)
from monitoring.store import store as metrics_store
from components.circuit_map import (
    DEFAULT_BOM_PATH,
    DEFAULT_NETLIST_PATH,
    build_circuit_map,
    derive_component_operating_point,
)
from preprocessing.imaging import DEFAULT_DATA_ROOT, PROJECT_ROOT
from ranking.cost_performance import rank_eligible_candidates
from recommendations.recommender import recommend_replacements

STATIC_DIR = Path(__file__).resolve().parent / "static"
DESIGN_DIR = Path(os.environ.get("DESIGN_STORAGE", Path(tempfile.gettempdir()) / "micro_designs"))
SAMPLE_ROOT = Path(os.environ.get("SAMPLE_ROOT", DEFAULT_DATA_ROOT))
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_DESIGN_FILE_BYTES = 2 * 1024 * 1024
DESIGN_ID = re.compile(r"^(default|[0-9a-f]{16})$")

DETECTOR_BACKEND = os.environ.get("DETECTOR_BACKEND") or (
    "torch" if importlib.util.find_spec("torch") else "onnx")
if DETECTOR_BACKEND == "onnx":
    from app.onnx_inference import OnnxDetector

    detector = OnnxDetector()
else:
    from app.inference import Detector

    detector = Detector()


@asynccontextmanager
async def lifespan(_app):
    # Load (or first download) the weights in the background so the server answers immediately.
    if os.environ.get("PRELOAD_DETECTOR", "1") == "1":
        threading.Thread(target=_prepare_detector, daemon=True).start()
    yield


def _prepare_detector():
    version = os.environ.get("DETECTOR_MODEL_VERSION")
    if DETECTOR_BACKEND == "torch" and not detector.available and version and os.environ.get("MLFLOW_TRACKING_URI"):
        from app.export_model import DEFAULT_MODEL_NAME, export

        try:
            export(DEFAULT_MODEL_NAME, version, detector.weights_path)
        except Exception as error:  # keep serving Modules 2-4 even if the registry is unreachable
            print(f"Could not download detector v{version}: {error}", flush=True)
            return
    if detector.available:
        detector.load()


app = FastAPI(
    title="MICRO PCB Inspection & Component Sourcing API",
    version="1.0.0",
    description=__doc__,
    lifespan=lifespan,
)
app.middleware("http")(metrics_middleware)


# ---------------------------------------------------------------- helpers

def _public(value):
    """Drop server file-system paths from reports before returning them."""
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if not k.endswith("_path")}
    if isinstance(value, list):
        return [_public(v) for v in value]
    return value


def _design_files(design_id):
    if not DESIGN_ID.match(design_id):
        raise HTTPException(404, f"Unknown design '{design_id}'")
    if design_id == "default":
        return DEFAULT_BOM_PATH, DEFAULT_NETLIST_PATH
    folder = DESIGN_DIR / design_id
    bom, netlist = folder / "bom.csv", folder / "board.net"
    if not (bom.is_file() and netlist.is_file()):
        raise HTTPException(404, f"Unknown design '{design_id}'. Upload it again.")
    return bom, netlist


@lru_cache(maxsize=32)
def _circuit_map(design_id):
    bom, netlist = _design_files(design_id)
    return build_circuit_map(bom, netlist)


def _report_errors(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except (ValueError, KeyError, FileNotFoundError) as error:
        raise HTTPException(422, str(error).strip("'\"")) from error


async def _read_limited(upload, limit, label):
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"{label} is larger than {limit // (1024 * 1024)} MB")
    if not data:
        raise HTTPException(422, f"{label} is empty")
    return data


# ---------------------------------------------------------------- service

@app.get("/api/health")
def health():
    return {"status": "ok", "detector_weights_present": detector.available, "backend": DETECTOR_BACKEND}


@app.get("/metrics", include_in_schema=False)
def metrics():
    """Prometheus scrape endpoint (latency, errors, model behaviour, drift)."""
    return metrics_response(detector)


@app.get("/api/monitoring/drift")
def drift():
    """Input and prediction drift of the recent requests against the training-data reference."""
    sync_drift_window()  # serverless: the window comes from the metrics database
    return {"window_size": drift_monitor.window_size(), "min_window": MIN_DRIFT_WINDOW,
            "reference": (drift_monitor.reference or {}).get("source"),
            "features": drift_monitor.describe(drift_monitor.scores()),
            "source": "database" if metrics_store.enabled else "this process"}


@app.post("/api/admin/reload-model", include_in_schema=False)
async def reload_model(x_admin_token: Optional[str] = Header(None)):
    """Hot-swap to the weights and drift reference on disk (used by retraining.pipeline on promotion/rollback).

    Disabled unless MODEL_ADMIN_TOKEN is set; the caller must send it as X-Admin-Token.
    """
    expected = os.environ.get("MODEL_ADMIN_TOKEN")
    if not expected:
        raise HTTPException(403, "Model reload is disabled (MODEL_ADMIN_TOKEN is not set)")
    if not x_admin_token or not hmac.compare_digest(x_admin_token, expected):
        raise HTTPException(401, "Wrong admin token")
    try:
        await run_in_threadpool(detector.reload)
    except FileNotFoundError as error:
        raise HTTPException(503, f"No weights at {detector.weights_path}") from error
    if drift_monitor.reference is not None:
        await run_in_threadpool(drift_monitor.reload_reference)
    source = detector.info().get("source", {})
    return {"model": {"registered_model": source.get("registered_model"), "version": source.get("version"),
                      "run_id": source.get("run_id")},
            "drift_reference": (drift_monitor.reference or {}).get("source")}


@app.get("/api/model")
def model_info():
    try:
        return detector.info()
    except DetectorUnavailable as error:
        raise HTTPException(503, str(error)) from error


# ---------------------------------------------------------------- whole pipeline

@app.post("/api/analyze")
async def analyze(image: Optional[UploadFile] = File(None), sample_index: Optional[int] = Form(None),
                  explain: bool = Form(True)):
    """Check one board photo: defects (with confidence scores and a saliency map), circuit,
    replacement parts and where to buy them."""
    if image is not None:
        data, filename = await _read_limited(image, MAX_IMAGE_BYTES, "Image"), image.filename
    elif sample_index is not None:
        path = _sample(sample_index)[0]
        data, filename = path.read_bytes(), path.name
    else:
        raise HTTPException(422, "Send a board photo or pick an example")
    try:
        report = await run_in_threadpool(analyze_board, data, filename, detector, explain=explain)
    except DetectorUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    technical = report["technical"]
    await run_in_threadpool(record_prediction, "analyze", data, technical["raw_detections"],
                            technical["inference_ms"], detector)
    return report


# ---------------------------------------------------------------- Module 1

@app.post("/api/detect")
async def detect(image: UploadFile = File(...),
                 score_threshold: float = Form(0.5, ge=0.0, le=1.0),
                 explain: bool = Form(False, description="Add a LayerCAM saliency map (PNG overlay) "
                                                         "and per-detection evidence")):
    data = await _read_limited(image, MAX_IMAGE_BYTES, "Image")
    try:
        result = await run_in_threadpool(detector.predict, data, score_threshold, explain)
    except DetectorUnavailable as error:
        raise HTTPException(503, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    await run_in_threadpool(record_prediction, "detect", data, result["detections"], result["inference_ms"],
                            detector)
    result["filename"] = image.filename
    return result


@lru_cache(maxsize=1)
def _samples():
    split = SAMPLE_ROOT / "test.txt"
    if not split.is_file():
        return []
    samples = []
    for line in split.read_text().splitlines():
        fields = line.split()
        if len(fields) != 2:
            continue
        base = Path(fields[0])
        image = SAMPLE_ROOT / base.with_name(f"{base.stem}_test.jpg")
        label = SAMPLE_ROOT / fields[1]
        if image.is_file() and label.is_file():
            samples.append((image, label))
    return samples


@app.get("/api/samples")
def list_samples(limit: int = 24, offset: int = 0):
    samples = _samples()
    page = samples[offset:offset + max(1, min(limit, 100))]
    return {
        "total": len(samples),
        "samples": [{"index": offset + i, "name": image.name} for i, (image, _) in enumerate(page)],
    }


def _sample(index):
    samples = _samples()
    if not 0 <= index < len(samples):
        raise HTTPException(404, "Sample not found")
    return samples[index]


@app.get("/api/samples/{index}/image")
def sample_image(index: int):
    return FileResponse(_sample(index)[0], media_type="image/jpeg")


@app.get("/api/samples/{index}/ground-truth")
def sample_ground_truth(index: int):
    from preprocessing.imaging import CLASS_NAMES

    image, label = _sample(index)
    boxes = []
    for line in label.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            x1, y1, x2, y2, class_id = map(int, parts)
            boxes.append({"box": [x1, y1, x2, y2], "class_id": class_id,
                          "class_name": CLASS_NAMES.get(class_id, str(class_id))})
    return {"name": image.name, "detections": boxes}


# ---------------------------------------------------------------- Module 2

@app.post("/api/designs")
async def upload_design(bom: UploadFile = File(...), netlist: UploadFile = File(...)):
    bom_bytes = await _read_limited(bom, MAX_DESIGN_FILE_BYTES, "BOM")
    net_bytes = await _read_limited(netlist, MAX_DESIGN_FILE_BYTES, "Netlist")
    design_id = hashlib.sha256(bom_bytes + b"\0" + net_bytes).hexdigest()[:16]
    folder = DESIGN_DIR / design_id
    DESIGN_DIR.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="upload-", dir=DESIGN_DIR))
    try:
        (staging / "bom.csv").write_bytes(bom_bytes)
        (staging / "board.net").write_bytes(net_bytes)
        # Parse before keeping the files, so only valid designs are stored.
        _report_errors(build_circuit_map, staging / "bom.csv", staging / "board.net")
        if not folder.exists():
            staging.replace(folder)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _circuit_map.cache_clear()
    return {"design_id": design_id, **_circuit_summary(design_id)}


def _circuit_summary(design_id):
    circuit = _report_errors(_circuit_map, design_id)
    return {
        "design": circuit["design"],
        "validation": circuit["validation"],
        "category_summary": circuit["category_summary"],
        "mosfet_references": [c["reference"] for c in circuit["components"]
                              if c["reference"].upper().startswith("Q")],
    }


@app.get("/api/designs/{design_id}/circuit")
def circuit(design_id: str):
    circuit_map = _report_errors(_circuit_map, design_id)
    return _public({"design_id": design_id, **_circuit_summary(design_id),
                    "components": circuit_map["components"], "nets": circuit_map["nets"]})


@app.get("/api/designs/{design_id}/components/{reference}/operating-point")
def operating_point(design_id: str, reference: str):
    return _report_errors(derive_component_operating_point, reference, _circuit_map(design_id))


# ---------------------------------------------------------------- Modules 3 & 4

class Requirements(BaseModel):
    reference: str = Field("Q1", max_length=16, examples=["Q1"])
    min_vds_v: Optional[float] = Field(None, gt=0, description="Leave empty to derive from the netlist")
    min_id_a: Optional[float] = Field(None, gt=0)
    max_vgs_th_v: Optional[float] = Field(None, gt=0)
    max_rds_on_ohm: Optional[float] = Field(None, gt=0)
    min_pd_w: Optional[float] = Field(None, gt=0)
    strict_missing_specs: bool = False

    def recommender_kwargs(self):
        return self.model_dump(exclude={"reference", "quantity", "currency",
                                        "weight_cost", "weight_performance", "weight_stock"})


class RankingRequest(Requirements):
    quantity: int = Field(100, ge=1, le=1_000_000)
    currency: Literal["USD", "EUR", "GBP"] = "USD"
    weight_cost: float = Field(0.45, ge=0)
    weight_performance: float = Field(0.35, ge=0)
    weight_stock: float = Field(0.20, ge=0)


@app.post("/api/designs/{design_id}/recommendations")
def recommendations(design_id: str, request: Requirements):
    report = _report_errors(recommend_replacements, reference=request.reference,
                            circuit_map=_report_errors(_circuit_map, design_id),
                            **request.recommender_kwargs())
    return _public(report)


@app.post("/api/designs/{design_id}/ranking")
def ranking(design_id: str, request: RankingRequest):
    report = _report_errors(
        recommend_replacements, reference=request.reference,
        circuit_map=_report_errors(_circuit_map, design_id), **request.recommender_kwargs())
    ranked = _report_errors(
        rank_eligible_candidates, reference=request.reference, quantity=request.quantity,
        currency=request.currency, weight_cost=request.weight_cost,
        weight_performance=request.weight_performance, weight_stock=request.weight_stock,
        recommendations_report=report)
    return _public(ranked)


# ---------------------------------------------------------------- UI

@app.get("/", include_in_schema=False)
def index():
    # Stamp asset links with their modification time so browsers never pair a new page with an old script.
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for asset in ("app.css", "app.js"):
        version = int((STATIC_DIR / asset).stat().st_mtime)
        html = html.replace(f"/static/{asset}", f"/static/{asset}?v={version}")
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
