"""Per-request monitoring rows in Postgres (Supabase), for serverless deployments such as Vercel.

Prometheus pulls counters from one long-running process, and serverless functions start fresh on
every cold start, so on Vercel each request instead pushes its own rows here:

  micro_requests     one row per API request: route, method, status, duration
  micro_predictions  one row per image the detector processed: model, inference time, defects,
                     classes, confidence and the photo statistics the drift monitor uses

Grafana reads these tables directly (PostgreSQL data source, monitoring/grafana/), and the drift
monitor rebuilds its window from the latest rows, so drift is computed over all instances' traffic.

Enabled when DATABASE_URL is set; use Supabase's transaction pooler (port 6543), which suits
short-lived functions. Monitoring never breaks a request: database errors are logged and dropped.
"""

import os
import random
import threading

SCHEMA = """
create table if not exists micro_requests (
    id bigserial primary key,
    created_at timestamptz not null default now(),
    route text not null,
    method text not null,
    status integer not null,
    duration_ms real not null
);
create index if not exists micro_requests_created_at on micro_requests (created_at);
create table if not exists micro_predictions (
    id bigserial primary key,
    created_at timestamptz not null default now(),
    endpoint text not null,
    model_version text,
    backend text,
    inference_ms real not null,
    defects integer not null,
    classes text[] not null default '{}',
    mean_confidence real,
    brightness real,
    contrast real,
    copper_ratio real,
    edge_density real
);
alter table micro_predictions add column if not exists gray_ratio real;
create index if not exists micro_predictions_created_at on micro_predictions (created_at);
"""
RETENTION_DAYS = 30


class MetricsStore:
    def __init__(self, url=None):
        self.url = url if url is not None else os.environ.get("DATABASE_URL")
        self._connection = None
        self._ready = False
        self._lock = threading.Lock()

    @property
    def enabled(self):
        return bool(self.url)

    def _connect(self):
        import psycopg

        # prepare_threshold=None: the transaction pooler cannot keep prepared statements.
        connection = psycopg.connect(self.url, autocommit=True, connect_timeout=5, prepare_threshold=None)
        if not self._ready:
            connection.execute(SCHEMA)
            self._ready = True
        return connection

    def _run(self, query, params=None, fetch=False):
        """Run one statement, reconnecting once if the pooled connection went stale."""
        with self._lock:
            for attempt in (1, 2):
                try:
                    if self._connection is None or self._connection.closed:
                        self._connection = self._connect()
                    cursor = self._connection.execute(query, params)
                    return cursor.fetchall() if fetch else None
                except Exception as error:  # noqa: BLE001 - monitoring must never break a request
                    if self._connection is not None:
                        try:
                            self._connection.close()
                        except Exception:  # noqa: BLE001
                            pass
                    self._connection = None
                    if attempt == 2:
                        print(f"metrics store: {type(error).__name__}: {error}", flush=True)
            return [] if fetch else None

    def record_request(self, route, method, status, duration_ms):
        if not self.enabled:
            return
        self._run("insert into micro_requests (route, method, status, duration_ms) values (%s, %s, %s, %s)",
                  (route, method, int(status), float(duration_ms)))
        if random.random() < 0.002:  # occasional clean-up keeps the free tier small
            self._run(f"delete from micro_requests where created_at < now() - interval '{RETENTION_DAYS} days'")
            self._run(f"delete from micro_predictions where created_at < now() - interval '{RETENTION_DAYS} days'")

    def record_prediction(self, endpoint, detections, inference_ms, features, model_version=None, backend=None):
        if not self.enabled:
            return
        scores = [item["score"] for item in detections]
        features = features or {}
        self._run(
            "insert into micro_predictions (endpoint, model_version, backend, inference_ms, defects, classes, "
            "mean_confidence, brightness, contrast, copper_ratio, edge_density, gray_ratio) "
            "values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (endpoint, model_version, backend, float(inference_ms), len(detections),
             [item["class_name"] for item in detections], sum(scores) / len(scores) if scores else None,
             features.get("brightness"), features.get("contrast"), features.get("copper_ratio"),
             features.get("edge_density"), features.get("gray_ratio")))

    def summary(self, minutes=5):
        """Aggregates over every instance's rows, for the Prometheus scrape of a serverless deployment."""
        if not self.enabled:
            return None
        since = f"now() - interval '{int(minutes)} minutes'"
        requests = self._run(
            "select route, case when status >= 500 then '5xx' when status >= 400 then '4xx' else '2xx' end, "
            f"count(*) filter (where created_at > {since}), count(*) from micro_requests group by 1, 2", fetch=True)
        latency = self._run(
            "select percentile_cont(0.5) within group (order by duration_ms), "
            "percentile_cont(0.95) within group (order by duration_ms) "
            f"from micro_requests where created_at > {since} and route in ('/api/analyze', '/api/detect')", fetch=True)
        predictions = self._run(
            "select count(*), avg(defects), avg(mean_confidence), "
            "percentile_cont(0.5) within group (order by inference_ms), "
            "percentile_cont(0.95) within group (order by inference_ms), max(model_version) "
            f"from micro_predictions where created_at > {since}", fetch=True)
        version = self._run("select model_version from micro_predictions where model_version is not null "
                            "order by created_at desc limit 1", fetch=True)
        if not requests and not predictions:
            return None  # database unreachable
        return {"requests": requests, "latency": latency[0] if latency else (None, None),
                "predictions": predictions[0] if predictions else (0, None, None, None, None, None),
                "model_version": version[0][0] if version else None, "minutes": minutes}

    def recent_predictions(self, limit):
        """Newest `limit` predictions, oldest first: [(features dict, defects, classes)]."""
        if not self.enabled:
            return []
        rows = self._run(
            "select brightness, contrast, copper_ratio, edge_density, gray_ratio, defects, classes "
            "from micro_predictions where gray_ratio is not null order by created_at desc limit %s", (int(limit),), fetch=True)
        return [({"brightness": r[0], "contrast": r[1], "copper_ratio": r[2], "edge_density": r[3],
                  "gray_ratio": r[4]}, r[5], r[6]) for r in reversed(rows)]


store = MetricsStore()
