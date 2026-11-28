"""Prometheus metrics for the MICRO service, served at GET /metrics.

HTTP      micro_http_requests_total{method,route,status}, micro_http_request_duration_seconds,
          micro_http_requests_in_progress, micro_http_exceptions_total
Model     micro_model_loaded, micro_model_info, micro_model_inference_seconds,
          micro_model_predictions_total, micro_model_defects_per_image, micro_model_confidence,
          micro_model_detections_total{defect_class}
Inputs    micro_input_feature{feature} (photo statistics, histogram)
Drift     micro_drift_psi{kind,feature}, micro_drift_threshold{kind,feature},
          micro_drift_detected{kind,feature}, micro_drift_window_size

Routes are labelled with their template (/api/designs/{design_id}/circuit), never the raw URL,
so the number of time series stays bounded.
"""

import time

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, Info, generate_latest
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Match

from monitoring.drift import DriftMonitor, image_features

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 15, 20, 30, 45, 60, 120)

HTTP_REQUESTS = Counter("micro_http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LATENCY = Histogram("micro_http_request_duration_seconds", "HTTP request latency",
                         ["method", "route"], buckets=LATENCY_BUCKETS)
HTTP_IN_PROGRESS = Gauge("micro_http_requests_in_progress", "Requests being served", ["method", "route"])
HTTP_EXCEPTIONS = Counter("micro_http_exceptions_total", "Unhandled exceptions", ["route", "exception"])

MODEL_LOADED = Gauge("micro_model_loaded", "1 when the detector weights are loaded")
MODEL_INFO = Info("micro_model", "Detector being served")
INFERENCE_SECONDS = Histogram("micro_model_inference_seconds", "Detector forward pass time",
                              buckets=(0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30))
PREDICTIONS = Counter("micro_model_predictions_total", "Images run through the detector", ["endpoint"])
DEFECTS_PER_IMAGE = Histogram("micro_model_defects_per_image", "Defects found per image",
                              buckets=(0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 30))
CONFIDENCE = Histogram("micro_model_confidence", "Confidence of returned detections",
                       buckets=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 1.0))
DETECTIONS = Counter("micro_model_detections_total", "Returned detections", ["defect_class"])
INPUT_FEATURE = Histogram("micro_input_feature", "Photo statistics of incoming images (0-1)", ["feature"],
                          buckets=(0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))

DRIFT_PSI = Gauge("micro_drift_psi", "Population Stability Index of the recent window vs the reference",
                  ["kind", "feature"])
DRIFT_THRESHOLD = Gauge("micro_drift_threshold", "Calibrated PSI drift threshold per feature", ["kind", "feature"])
DRIFT_DETECTED = Gauge("micro_drift_detected", "1 when PSI is above the feature's threshold", ["kind", "feature"])
DRIFT_WINDOW = Gauge("micro_drift_window_size", "Requests in the drift window")

drift_monitor = DriftMonitor()


def _route(request):
    for route in request.app.router.routes:
        match, _ = route.matches(request.scope)
        if match == Match.FULL:
            return getattr(route, "path", "other")
    return "unmatched"


async def metrics_middleware(request: Request, call_next):
    route = _route(request)
    if route == "/metrics":
        return await call_next(request)
    method = request.method
    in_progress = HTTP_IN_PROGRESS.labels(method, route)
    in_progress.inc()
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    except Exception as error:
        HTTP_EXCEPTIONS.labels(route, type(error).__name__).inc()
        raise
    finally:
        HTTP_LATENCY.labels(method, route).observe(time.perf_counter() - started)
        HTTP_REQUESTS.labels(method, route, str(status)).inc()
        in_progress.dec()


def record_prediction(endpoint, image_bytes, detections, inference_ms):
    """Model and drift metrics for one image the detector has just processed."""
    PREDICTIONS.labels(endpoint).inc()
    INFERENCE_SECONDS.observe(inference_ms / 1000)
    DEFECTS_PER_IMAGE.observe(len(detections))
    for item in detections:
        CONFIDENCE.observe(item["score"])
        DETECTIONS.labels(item["class_name"]).inc()
    try:
        features = image_features(image_bytes)
    except Exception:  # never let monitoring break a request
        return
    for name, value in features.items():
        INPUT_FEATURE.labels(name).observe(value)
    drift_monitor.observe(features, detections)
    update_drift()


def update_drift():
    DRIFT_WINDOW.set(drift_monitor.window_size())
    for (kind, feature), value in drift_monitor.scores().items():
        limit = drift_monitor.threshold(kind, feature)
        DRIFT_PSI.labels(kind, feature).set(value)
        DRIFT_THRESHOLD.labels(kind, feature).set(limit)
        DRIFT_DETECTED.labels(kind, feature).set(1 if value > limit else 0)


def record_model(detector):
    MODEL_LOADED.set(1 if detector.loaded else 0)
    if detector.loaded:
        info = detector.info()
        source = info.get("source", {})
        MODEL_INFO.info({"architecture": str(info.get("architecture", "")),
                         "registered_model": str(source.get("registered_model", "")),
                         "version": str(source.get("version", "")), "device": str(info.get("device", ""))})


def metrics_response(detector):
    record_model(detector)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
