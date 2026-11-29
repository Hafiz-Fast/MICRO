"""Prometheus metrics for the MICRO service, served at GET /metrics.

HTTP      micro_http_requests_total{method,route,status}, micro_http_request_duration_seconds,
          micro_http_requests_in_progress, micro_http_exceptions_total
Model     micro_model_loaded, micro_model_info, micro_model_inference_seconds,
          micro_model_predictions_total, micro_model_defects_per_image, micro_model_confidence,
          micro_model_detections_total{defect_class}
Inputs    micro_input_feature{feature} (photo statistics, histogram)
Drift     micro_drift_psi{kind,feature}, micro_drift_threshold{kind,feature},
          micro_drift_detected{kind,feature}, micro_drift_window_size
Serverless (only with DATABASE_URL) computed from every instance's rows in Postgres:
          micro_db_requests_recent{route,status_class}, micro_db_requests_stored{route,status_class},
          micro_db_latency_seconds{quantile}, micro_db_predictions_recent, micro_db_inference_seconds{quantile},
          micro_db_defects_per_image, micro_db_confidence, micro_db_window_minutes, micro_db_up

When DATABASE_URL is set (serverless, e.g. Vercel) every API request and prediction is also written
to Postgres (monitoring/store.py), because Prometheus cannot scrape short-lived functions.

Routes are labelled with their template (/api/designs/{design_id}/circuit), never the raw URL,
so the number of time series stays bounded.
"""

import time

from fastapi.concurrency import run_in_threadpool
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, Info, generate_latest
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Match

from monitoring.drift import DriftMonitor, image_features
from monitoring.store import store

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

# Serverless: a Vercel instance only sees its own requests, so the scrape reports database aggregates.
DB_UP = Gauge("micro_db_up", "1 when the metrics database answered this scrape")
DB_WINDOW = Gauge("micro_db_window_minutes", "Length of the recent window the micro_db_* gauges cover")
DB_REQUESTS_RECENT = Gauge("micro_db_requests_recent", "API requests in the recent window (all instances)",
                           ["route", "status_class"])
DB_REQUESTS_STORED = Gauge("micro_db_requests_stored", "API requests kept in the database (30 days)",
                           ["route", "status_class"])
DB_LATENCY = Gauge("micro_db_latency_seconds", "Board-check latency in the recent window", ["quantile"])
DB_PREDICTIONS = Gauge("micro_db_predictions_recent", "Images checked in the recent window (all instances)")
DB_INFERENCE = Gauge("micro_db_inference_seconds", "Detector time in the recent window", ["quantile"])
DB_DEFECTS = Gauge("micro_db_defects_per_image", "Average defects per image in the recent window")
DB_CONFIDENCE = Gauge("micro_db_confidence", "Average detection confidence in the recent window")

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
        elapsed = time.perf_counter() - started
        HTTP_LATENCY.labels(method, route).observe(elapsed)
        HTTP_REQUESTS.labels(method, route, str(status)).inc()
        in_progress.dec()
        if store.enabled and route.startswith("/api"):
            await run_in_threadpool(store.record_request, route, method, status, elapsed * 1000)


def record_prediction(endpoint, image_bytes, detections, inference_ms, detector=None):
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
        features = None
    if store.enabled:
        source = detector.info().get("source", {}) if detector is not None and detector.loaded else {}
        store.record_prediction(endpoint, detections, inference_ms, features, source.get("version"),
                                getattr(detector, "backend", "torch") if detector is not None else None)
    if features is None:
        return
    for name, value in features.items():
        INPUT_FEATURE.labels(name).observe(value)
    drift_monitor.observe(features, detections)
    update_drift()


def sync_drift_window():
    """Serverless: rebuild the drift window from the newest stored predictions of all instances."""
    if store.enabled:
        drift_monitor.replace_window(store.recent_predictions(drift_monitor.inputs.maxlen))
        update_drift()


def update_drift():
    DRIFT_WINDOW.set(drift_monitor.window_size())
    for (kind, feature), value in drift_monitor.scores().items():
        limit = drift_monitor.threshold(kind, feature)
        DRIFT_PSI.labels(kind, feature).set(value)
        DRIFT_THRESHOLD.labels(kind, feature).set(limit)
        DRIFT_DETECTED.labels(kind, feature).set(1 if value > limit else 0)


def record_model(detector):
    # Serverless instances load the model on their first request, so "weights deployed" is what counts there.
    MODEL_LOADED.set(1 if detector.loaded or (store.enabled and detector.available) else 0)
    if detector.loaded:
        info = detector.info()
        source = info.get("source", {})
        MODEL_INFO.info({"architecture": str(info.get("architecture", "")),
                         "registered_model": str(source.get("registered_model", "")),
                         "version": str(source.get("version", "")), "device": str(info.get("device", ""))})


def record_database():
    summary = store.summary()
    DB_UP.set(1 if summary else 0)
    if not summary:
        return
    DB_WINDOW.set(summary["minutes"])
    DB_REQUESTS_RECENT.clear()
    DB_REQUESTS_STORED.clear()
    for route, status_class, recent, stored in summary["requests"]:
        DB_REQUESTS_RECENT.labels(route, status_class).set(recent)
        DB_REQUESTS_STORED.labels(route, status_class).set(stored)
    for quantile, value in zip(("0.5", "0.95"), summary["latency"]):
        DB_LATENCY.labels(quantile).set((value or 0) / 1000)
    if summary["model_version"]:
        # The instance answering the scrape may not have loaded the model yet: report what served last.
        MODEL_INFO.info({"architecture": "", "registered_model": "DeepPCB-FasterRCNN-Detector",
                         "version": str(summary["model_version"]), "device": "serverless"})
    count, defects, confidence, p50, p95, _ = summary["predictions"]
    DB_PREDICTIONS.set(count or 0)
    DB_DEFECTS.set(defects or 0)
    DB_CONFIDENCE.set(confidence or 0)
    for quantile, value in zip(("0.5", "0.95"), (p50, p95)):
        DB_INFERENCE.labels(quantile).set((value or 0) / 1000)


def metrics_response(detector):
    if store.enabled:
        sync_drift_window()
        record_database()
    record_model(detector)  # after the database, so a loaded model's own info wins
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
