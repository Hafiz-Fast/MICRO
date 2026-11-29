"""Drift-triggered retraining: champion vs challenger, then safe promotion or rollback.

    python -m retraining.pipeline run                 # 1-6 below, retrains only if drift is live
    python -m retraining.pipeline run --force         # skip the trigger (e.g. a scheduled run)
    python -m retraining.pipeline watch               # poll Prometheus; run when a drift alert fires
    python -m retraining.pipeline rollback            # put the previous champion back in production
    python -m retraining.pipeline status              # registry aliases and what is deployed

Vercel deployment: add --vercel (and --app-url https://micro-pcb.vercel.app). The trigger then reads the
Vercel app's drift (computed from the Supabase metrics database), and a promotion or rollback redeploys
Vercel: ONNX export of the new champion, int8 quantization, deploy/vercel/build.py (which also ships the
refreshed drift reference) and `vercel deploy --prod`. Needs the Vercel CLI logged in.

1. Trigger   The app's drift monitor (GET /api/monitoring/drift) or a firing Prometheus drift alert.
2. Data      A new labelled batch of drifted photos (data/incoming/<batch>/train), plus a held-out
             drifted evaluation set built from the official test split (.../eval). Labels are
             validated before training.
3. Retrain   Fine-tune the champion on the new batch plus an equal replay of clean training boards
             (so it does not forget them). Logged to MLflow; registered as a new version with the
             alias "challenger".
4. Compare   Both models on the drifted evaluation set; the challenger also on the fixed clean gate
             set, against the production benchmark (evaluation/eval_gate.py, same tolerances as CI).
5. Decide    PROMOTE only if the challenger passes the clean gate AND improves drifted mAP50 by at
             least --min-gain. Otherwise REJECT: the champion keeps serving and the challenger is
             tagged rejected.
6. Promote   Registry alias "champion" -> challenger (old one recorded as previous_champion),
             models/serving/deploy.json + evaluation/production_benchmark.json updated, weights
             exported to models/serving/detector.pt, drift reference refreshed to include the new
             photos, and the running app hot-reloads (POST /api/admin/reload-model).

Rollback reverses step 6 with the previous champion's cached weights and benchmark, so it needs
no retraining or download. Every run writes outputs/retraining/<run>/report.{json,md}.
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTERED_MODEL = "DeepPCB-FasterRCNN-Detector"
SERVING = PROJECT_ROOT / "models/serving"
WEIGHTS = SERVING / "detector.pt"
CACHE = SERVING / "cache"
DEPLOY_SPEC = SERVING / "deploy.json"
BENCHMARK = PROJECT_ROOT / "evaluation/production_benchmark.json"
BENCHMARK_HISTORY = PROJECT_ROOT / "evaluation/benchmarks"
INCOMING = PROJECT_ROOT / "data/incoming"
OUTPUTS = PROJECT_ROOT / "outputs/retraining"
STATE = OUTPUTS / "state.json"


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path, default=None):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else default


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def http_json(url, method="GET", headers=None, timeout=30):
    request = urllib.request.Request(url, method=method, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read() or b"null")


# ---------------------------------------------------------------- 1. trigger

def check_trigger(app_url, prometheus_url=None, deployment=None):
    """(triggered, reason). Prometheus alerts are preferred: they already require 1 min of sustained drift.

    deployment: only count alerts from that deployment label ("vercel" or "docker").
    """
    if prometheus_url:
        try:
            alerts = http_json(f"{prometheus_url.rstrip('/')}/api/v1/alerts")["data"]["alerts"]
            firing = [a for a in alerts if a["state"] == "firing" and "Drift" in a["labels"]["alertname"]
                      and (deployment is None or a["labels"].get("deployment") == deployment)]
            if firing:
                names = sorted({f"{a['labels']['alertname']}({a['labels'].get('feature', '')})" for a in firing})
                return True, "Prometheus alert firing: " + ", ".join(names)
        except (urllib.error.URLError, OSError, KeyError) as error:
            log(f"Prometheus not reachable ({error}); falling back to the app's drift endpoint")
    if not app_url:
        return False, "no --app-url to check drift on"
    try:
        drift = http_json(f"{app_url.rstrip('/')}/api/monitoring/drift")
    except (urllib.error.URLError, OSError) as error:
        return False, f"drift endpoint not reachable: {error}"
    drifting = [f"{row['kind']}.{row['feature']} PSI {row['psi']:.2f} > {row['threshold']:.2f}"
                for row in drift["features"] if row["status"] == "drift"]
    if drifting:
        return True, f"live drift on {drift['window_size']} requests: " + "; ".join(drifting)
    return False, f"no drift ({drift['window_size']} requests in the window)"


# ---------------------------------------------------------------- 2. data

def build_batch(batch_id, corruption="camera", train_images=60, eval_images=40, seed=0):
    """Write the new labelled batch and the drifted evaluation set in DeepPCB layout."""
    from PIL import Image

    from evaluation.eval_gate import gate_set
    from preprocessing.dataset import DEFAULT_DATA_ROOT, DeepPCBDataset
    from retraining.corruptions import corrupt

    root = INCOMING / batch_id
    manifest = read_json(PROJECT_ROOT / "data/splits/deeppcb.json")
    trainval = DeepPCBDataset(DEFAULT_DATA_ROOT).samples
    picked = random.Random(seed).sample(manifest["train_indices"], train_images)
    # Held-out: drifted copies of every 2nd gate image (official test split, never trained on).
    evaluation = gate_set(DEFAULT_DATA_ROOT)[::2][:eval_images]

    def write(subdir, list_name, samples, offset):
        target = root / subdir
        (target / "images").mkdir(parents=True, exist_ok=True)
        (target / "labels").mkdir(parents=True, exist_ok=True)
        lines = []
        for number, (image_path, label_path) in enumerate(samples):
            name = f"{image_path.parent.parent.name}_{image_path.stem.replace('_test', '')}"
            with Image.open(image_path) as source:
                corrupt(source, corruption, seed * 100_000 + offset + number).save(
                    target / "images" / f"{name}_test.jpg", quality=95)
            shutil.copyfile(label_path, target / "labels" / f"{name}.txt")
            lines.append(f"images/{name}.jpg labels/{name}.txt")
        (target / list_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return target

    train_dir = write("train", "trainval.txt", [trainval[i] for i in picked], 0)
    eval_dir = write("eval", "test.txt", evaluation, 50_000)
    info = {"batch": batch_id, "corruption": corruption, "created": now(), "seed": seed,
            "train_images": train_images, "eval_images": len(evaluation),
            "train_source": "DeepPCB trainval (train part of data/splits/deeppcb.json)",
            "eval_source": "DeepPCB test, every 2nd image of the fixed gate set (held out)"}
    write_json(root / "batch.json", info)
    return train_dir, eval_dir, info


def validate_batch(directory, split):
    """Load every sample through DeepPCBDataset, which checks files, classes and box bounds."""
    from preprocessing.dataset import DeepPCBDataset

    dataset = DeepPCBDataset(directory, split=split)
    boxes = 0
    for index in range(len(dataset)):
        _, target = dataset[index]
        if not len(target["boxes"]):
            raise ValueError(f"{dataset.samples[index][1]} has no defects")
        boxes += len(target["boxes"])
    return {"images": len(dataset), "boxes": boxes}


# ---------------------------------------------------------------- 3. retrain

def fine_tune(champion_weights, train_dir, replay_images, epochs, lr, seed, threads, output):
    """Fine-tune the champion; returns (payload ready for serving, training log)."""
    import torch
    from torch.utils.data import ConcatDataset, DataLoader, Subset

    from models.detector import build_detector
    from preprocessing.augment import AugmentedDataset
    from preprocessing.dataset import DEFAULT_DATA_ROOT, DeepPCBDataset, detection_collate
    from training.train import train_epoch, warmup_cosine

    torch.manual_seed(seed)
    random.seed(seed)
    torch.set_num_threads(threads)
    champion = torch.load(champion_weights, map_location="cpu", weights_only=True)
    model = build_detector(pretrained=False, image_size=champion["image_size"], arch=champion["arch"])
    model.load_state_dict(champion["model"])
    # Keep the low-level backbone (stem + first two stages) fixed: faster on CPU, and the
    # small batch cannot overwrite generic edge/texture filters.
    frozen = 0
    for name, parameter in model.backbone.body.named_parameters():
        if not name.startswith(("layer3", "layer4")):
            parameter.requires_grad_(False)
            frozen += parameter.numel()

    manifest = read_json(PROJECT_ROOT / "data/splits/deeppcb.json")
    clean = DeepPCBDataset(DEFAULT_DATA_ROOT)
    replay = random.Random(seed + 1).sample(manifest["train_indices"], replay_images)
    data = ConcatDataset([DeepPCBDataset(train_dir), Subset(clean, replay)])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(AugmentedDataset(data, seed=seed), batch_size=2, shuffle=True,
                        generator=generator, collate_fn=detection_collate)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(epochs * len(loader), 10))
    history = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        log(f"fine-tune epoch {epoch}/{epochs}: {len(data)} images ({len(data) - replay_images} new, "
            f"{replay_images} clean replay)")
        loss = train_epoch(model, loader, optimizer, scheduler, torch.device("cpu"))
        history.append({"epoch": epoch, "train_loss": round(loss, 4),
                        "seconds": round(time.perf_counter() - started, 1)})
        log(f"epoch {epoch}: loss {loss:.4f} ({history[-1]['seconds']:.0f} s)")
    model.eval()
    payload = {key: value for key, value in champion.items() if key != "model"}
    payload["model"] = model.state_dict()
    output.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output / "challenger.pt")
    return payload, {"history": history, "frozen_parameters": frozen, "train_images": len(data),
                     "replay_images": replay_images}


def register(payload, model, run_info, training, batch_info, champion_version):
    """Log the retraining run to MLflow and register the challenger. Returns the new version."""
    import mlflow
    import mlflow.pytorch  # noqa: F401
    from mlflow import MlflowClient

    from models.detector import build_detector

    mlflow.set_experiment("DeepPCB-Defect-Detection")
    with mlflow.start_run(run_name=f"retrain-{batch_info['batch']}") as run:
        mlflow.set_tags({"model_type": "primary_detector", "pipeline": "drift_retraining",
                         "trigger": run_info["trigger"]["reason"][:250], "parent_version": champion_version,
                         "batch": batch_info["batch"], "corruption": batch_info["corruption"]})
        mlflow.log_params({"arch": payload["arch"], "image_size": payload["image_size"],
                           "score_threshold": payload.get("score_threshold", 0.5),
                           "init": f"{REGISTERED_MODEL} v{champion_version}", "epochs": run_info["epochs"],
                           "lr": run_info["lr"], "train_images": training["train_images"],
                           "replay_images": training["replay_images"], "frozen": "backbone stem+layer1+layer2"})
        for row in training["history"]:
            mlflow.log_metric("train_loss", row["train_loss"], step=row["epoch"])
        net = build_detector(pretrained=False, image_size=payload["image_size"], arch=payload["arch"])
        net.load_state_dict(payload["model"])
        info = mlflow.pytorch.log_model(net.eval(), artifact_path="detector_model",
                                        registered_model_name=model, serialization_format="pickle")
        run_id = run.info.run_id
    client = MlflowClient()
    version = str(info.registered_model_version or max(
        int(v.version) for v in client.search_model_versions(f"name='{model}' and run_id='{run_id}'")))
    client.set_registered_model_alias(model, "challenger", version)
    client.set_model_version_tag(model, version, "role", "challenger")
    client.set_model_version_tag(model, version, "parent_version", champion_version)
    return version, run_id


def recover_registration(client, batch_info, champion_version):
    """Find the version a crashed run registered for this batch, finish its MLflow run and tag it."""
    runs = client.search_runs(
        [client.get_experiment_by_name("DeepPCB-Defect-Detection").experiment_id],
        filter_string=f"tags.batch = '{batch_info['batch']}' and tags.pipeline = 'drift_retraining'",
        order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        raise SystemExit(f"no MLflow run found for batch {batch_info['batch']}; run without --resume")
    run_id = runs[0].info.run_id
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL}' and run_id='{run_id}'")
    if not versions:
        raise SystemExit(f"MLflow run {run_id} has no registered model version; run without --resume")
    version = str(max(int(v.version) for v in versions))
    if runs[0].info.status == "RUNNING":
        client.set_terminated(run_id, "FINISHED")
    client.set_registered_model_alias(REGISTERED_MODEL, "challenger", version)
    client.set_model_version_tag(REGISTERED_MODEL, version, "role", "challenger")
    client.set_model_version_tag(REGISTERED_MODEL, version, "parent_version", champion_version)
    return version, run_id


def log_comparison(run_id, comparison, decision):
    import mlflow

    with mlflow.start_run(run_id=run_id):
        for model_name in ("champion", "challenger"):
            for metric, value in comparison["drifted"][model_name].items():
                if isinstance(value, float):
                    mlflow.log_metric(f"drift_{model_name}_{metric}", value)
        for metric, value in comparison["clean"]["challenger"].items():
            if isinstance(value, float):
                mlflow.log_metric(f"clean_challenger_{metric}", value)
        mlflow.set_tag("decision", decision["action"])


# ---------------------------------------------------------------- 4. compare + 5. decide

def evaluate_weights(weights, samples, label):
    import torch

    from app.inference import Detector
    from evaluation.eval_gate import evaluate, summary_metrics

    torch.manual_seed(0)
    log(f"evaluating {label} on {len(samples)} images")
    metrics = evaluate(Detector(weights, device="cpu"), samples, progress_every=20)
    return {**summary_metrics(metrics), "seconds_per_image": metrics["seconds_per_image"]}, metrics


def drifted_samples(eval_dir):
    from preprocessing.dataset import DeepPCBDataset

    return DeepPCBDataset(eval_dir, split="test").samples


def decide(clean_rows, drift_champion, drift_challenger, min_gain):
    """PROMOTE only when the clean gate passes and drifted mAP50 improves enough."""
    reasons = [f"clean {row['metric']} fell {row['production']:.4f} -> {row['candidate']:.4f} "
               f"(allowed drop {row['allowed_drop']})" for row in clean_rows if not row["passed"]]
    gain = drift_challenger["map50"] - drift_champion["map50"]
    if gain < min_gain:
        reasons.append(f"drifted mAP50 gain {gain:+.4f} is below the required {min_gain:+.4f}")
    return {"action": "reject" if reasons else "promote", "reasons": reasons, "drift_map50_gain": round(gain, 4)}


# ---------------------------------------------------------------- 6. promote / rollback

def serving_payload_for(version, payload, run_id):
    payload = dict(payload)
    payload["source"] = {"registered_model": REGISTERED_MODEL, "version": str(version), "run_id": run_id,
                         "run_name": "drift retraining"}
    return payload


def cached_weights(version):
    return CACHE / f"{REGISTERED_MODEL}-v{version}.pt"


def benchmark_for(version, run_id, arch, clean_metrics, test_set, tolerance):
    return {"comment": "Production detector scores on the fixed gate set. Written by retraining.pipeline "
                       "on promotion (or python -m evaluation.eval_gate --update-benchmark).",
            "model": {"registered_model": REGISTERED_MODEL, "version": str(version), "run_id": run_id,
                      "architecture": arch},
            "test_set": test_set,
            "metrics": {k: v for k, v in clean_metrics.items() if k != "seconds_per_image"},
            "tolerance": tolerance, "recorded": now()}


def deploy(version, weights_source, benchmark, app_url, admin_token, refresh_reference_with=None,
           vercel_scope=None):
    """Make `version` the served model: weights, deploy.json, benchmark, drift reference, app reload.

    vercel_scope: also (instead of the reload) redeploy the Vercel app under that Vercel scope.
    """
    spec = read_json(DEPLOY_SPEC)
    temporary = WEIGHTS.with_suffix(".pt.tmp")
    shutil.copyfile(weights_source, temporary)
    temporary.replace(WEIGHTS)
    write_json(DEPLOY_SPEC, {**spec, "version": str(version)})
    write_json(BENCHMARK, benchmark)
    write_json(BENCHMARK_HISTORY / f"v{version}.json", benchmark)
    if refresh_reference_with is not None:
        from monitoring.build_reference import build
        from monitoring.drift import REFERENCE_PATH

        log("refreshing the drift reference with the new photos")
        write_json(REFERENCE_PATH, build(extra=refresh_reference_with))
    if vercel_scope is not None:
        return deploy_vercel(vercel_scope)
    return reload_app(app_url, admin_token)


def deploy_vercel(scope):
    """Ship models/serving/detector.pt to Vercel: ONNX export, int8 build folder, production deploy."""
    from app.export_onnx import export as export_onnx
    from deploy.vercel.build import build as build_vercel

    log("Vercel: exporting the served model to ONNX")
    export_onnx(WEIGHTS)
    folder = build_vercel()
    command = [shutil.which("vercel") or "vercel", "deploy", "--prod", "--yes"] + (["--scope", scope] if scope else [])
    log("Vercel: deploying to production (takes about a minute)")
    try:
        result = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=900,
                                stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as error:
        log(f"Vercel deploy failed to run ({error}); deploy by hand: cd {folder} && vercel deploy --prod")
        return {"vercel": False, "reason": str(error)}
    output = result.stdout + result.stderr
    urls = [line.split()[-1] for line in output.splitlines() if line.strip().startswith(("Aliased:", "Production:"))]
    if result.returncode != 0:
        log(f"Vercel deploy failed (exit {result.returncode}): {output.strip()[-400:]}")
        return {"vercel": False, "reason": output.strip()[-400:]}
    log(f"Vercel: live at {urls[-1] if urls else '(see the Vercel dashboard)'}")
    return {"vercel": True, "urls": urls}


def reload_app(app_url, admin_token):
    if not app_url:
        return {"reloaded": False, "reason": "no --app-url"}
    try:
        result = http_json(f"{app_url.rstrip('/')}/api/admin/reload-model", method="POST",
                           headers={"X-Admin-Token": admin_token or ""}, timeout=300)
        log(f"app reloaded: now serving v{result['model']['version']}")
        return {"reloaded": True, **result}
    except (urllib.error.URLError, OSError) as error:
        log(f"app did not reload ({error}); restart the container to pick up the new weights")
        return {"reloaded": False, "reason": str(error)}


def set_champion(client, version, previous):
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", str(version))
    client.set_model_version_tag(REGISTERED_MODEL, str(version), "role", "champion")
    if previous and str(previous) != str(version):
        client.set_model_version_tag(REGISTERED_MODEL, str(previous), "role", "previous_champion")
        client.set_registered_model_tag(REGISTERED_MODEL, "previous_champion", str(previous))


# ---------------------------------------------------------------- commands

def run(args):
    from mlflow import MlflowClient

    from evaluation.eval_gate import DEFAULT_TOLERANCE, compare, gate_set, gate_set_hash
    from preprocessing.dataset import DEFAULT_DATA_ROOT

    started = time.perf_counter()
    if args.resume:
        # Continue a run that crashed after fine-tuning: reuse its report, batch and challenger.pt.
        out = Path(args.resume) if Path(args.resume).is_absolute() else OUTPUTS / args.resume
        report = read_json(out / "report.json")
        run_id = report["run"]
        args.batch = report["steps"]["data"]["batch"]
        args.force = True
    else:
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}"
        out = OUTPUTS / run_id
        report = {"run": run_id, "started": now(), "steps": {}}

    def save():
        report["minutes"] = round((time.perf_counter() - started) / 60, 1)
        write_json(out / "report.json", report)
        (out / "report.md").write_text(markdown(report), encoding="utf-8")

    # 1. trigger
    if args.resume:
        triggered, reason = True, report["trigger"]["reason"]
    else:
        triggered, reason = check_trigger(args.app_url, args.prometheus_url, "vercel" if args.vercel else None)
    if args.force and not args.resume:
        triggered, reason = True, f"forced ({reason})"
    report["trigger"] = {"triggered": triggered, "reason": reason}
    log(f"trigger: {reason}")
    if not triggered:
        report["decision"] = {"action": "skip", "reasons": ["no drift"]}
        save()
        return 0

    client = MlflowClient()
    champion = client.get_model_version_by_alias(REGISTERED_MODEL, "champion")
    champion_version = champion.version
    champion_weights = cached_weights(champion_version)
    if not champion_weights.is_file():
        import torch

        served = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        if str(served["source"].get("version")) == str(champion_version):
            CACHE.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(WEIGHTS, champion_weights)
        else:
            from app.export_model import export

            export(REGISTERED_MODEL, champion_version, champion_weights)
    benchmark = read_json(BENCHMARK)
    if str(benchmark["model"]["version"]) != str(champion_version):
        raise SystemExit(f"benchmark is for v{benchmark['model']['version']} but the champion is "
                         f"v{champion_version}; fix the registry or the benchmark first")
    if not (BENCHMARK_HISTORY / f"v{champion_version}.json").is_file():
        write_json(BENCHMARK_HISTORY / f"v{champion_version}.json", benchmark)
    report["champion"] = {"version": champion_version}
    log(f"champion: {REGISTERED_MODEL} v{champion_version}")

    # 2. data
    batch_id = args.batch or f"{args.corruption}-{run_id}"
    if args.resume and (INCOMING / batch_id / "batch.json").is_file():
        train_dir, eval_dir = INCOMING / batch_id / "train", INCOMING / batch_id / "eval"
        batch_info = read_json(INCOMING / batch_id / "batch.json")
    else:
        train_dir, eval_dir, batch_info = build_batch(batch_id, args.corruption, args.train_images,
                                                      args.eval_images, args.seed)
    report["steps"]["data"] = {**batch_info, "train": validate_batch(train_dir, "trainval"),
                               "eval": validate_batch(eval_dir, "test"), "path": str(train_dir.parent)}
    log(f"data: {report['steps']['data']['train']} new, {report['steps']['data']['eval']} held out")
    save()

    # 3. retrain
    if args.resume and (out / "challenger.pt").is_file():
        import torch

        payload = torch.load(out / "challenger.pt", map_location="cpu", weights_only=True)
        training = report["steps"].get("retrain") or {"resumed_from": str(out / "challenger.pt")}
        version, mlflow_run = recover_registration(client, batch_info, champion_version)
        log(f"resumed: challenger.pt already trained, registered as v{version}")
    else:
        payload, training = fine_tune(champion_weights, train_dir, args.replay_images or args.train_images,
                                      args.epochs, args.lr, args.seed, args.threads, out)
        report["steps"]["retrain"] = training
        save()
        version, mlflow_run = register(payload, REGISTERED_MODEL,
                                       {"trigger": report["trigger"], "epochs": args.epochs, "lr": args.lr},
                                       training, batch_info, champion_version)
    payload = serving_payload_for(version, payload, mlflow_run)
    import torch

    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cached_weights(version))
    report["challenger"] = {"version": version, "mlflow_run_id": mlflow_run}
    report["steps"]["retrain"] = training
    log(f"challenger registered: v{version} (alias 'challenger', run {mlflow_run})")
    save()

    # 4. compare
    drifted = drifted_samples(eval_dir)
    drift_champion, _ = evaluate_weights(champion_weights, drifted, f"champion v{champion_version} (drifted)")
    drift_challenger, _ = evaluate_weights(cached_weights(version), drifted, f"challenger v{version} (drifted)")
    samples = gate_set(DEFAULT_DATA_ROOT)
    test_set = {"split": "test", "every": 5, "images": len(samples), "sha256": gate_set_hash(samples)}
    clean_challenger, clean_full = evaluate_weights(cached_weights(version), samples,
                                                    f"challenger v{version} (clean gate set)")
    clean_rows = compare(clean_full, benchmark)
    report["comparison"] = {"drifted": {"images": len(drifted), "champion": drift_champion,
                                        "challenger": drift_challenger},
                            "clean": {"images": len(samples), "champion": benchmark["metrics"],
                                      "challenger": clean_challenger, "rows": clean_rows}}

    # 5. decide
    decision = decide(clean_rows, drift_champion, drift_challenger, args.min_gain)
    report["decision"] = decision
    log(f"decision: {decision['action'].upper()} " + ("; ".join(decision["reasons"]) or
                                                      f"(drifted mAP50 {decision['drift_map50_gain']:+.4f})"))
    log_comparison(mlflow_run, report["comparison"], decision)

    # 6. promote or reject
    if decision["action"] == "promote" and not args.dry_run:
        set_champion(client, version, champion_version)
        client.delete_registered_model_alias(REGISTERED_MODEL, "challenger")
        tolerance = {**DEFAULT_TOLERANCE, **benchmark.get("tolerance", {})}
        report["deployment"] = deploy(version, cached_weights(version),
                                      benchmark_for(version, mlflow_run, payload["arch"], clean_challenger,
                                                    test_set, tolerance),
                                      args.app_url, args.admin_token, refresh_reference_with=[train_dir],
                                      vercel_scope=args.vercel_scope if args.vercel else None)
        report["deployment"]["serving"] = f"v{version}"
    else:
        client.set_model_version_tag(REGISTERED_MODEL, version, "role", "rejected")
        client.set_model_version_tag(REGISTERED_MODEL, version, "rejected_because",
                                     "; ".join(decision["reasons"])[:250] or "dry run")
        client.delete_registered_model_alias(REGISTERED_MODEL, "challenger")
        report["deployment"] = {"serving": f"v{champion_version}", "changed": False}
        log(f"champion v{champion_version} keeps serving; challenger v{version} tagged rejected")
    state = read_json(STATE, {})
    write_json(STATE, {**state, "last_run": run_id, "last_decision": decision["action"], "finished": now()})
    save()
    print(markdown(report))
    return 0


def rollback(args):
    from mlflow import MlflowClient

    client = MlflowClient()
    current = client.get_model_version_by_alias(REGISTERED_MODEL, "champion").version
    target = args.to or client.get_registered_model(REGISTERED_MODEL).tags.get("previous_champion")
    if not target or str(target) == str(current):
        raise SystemExit(f"nothing to roll back to (champion v{current}, previous_champion {target})")
    weights = cached_weights(target)
    if not weights.is_file():
        from app.export_model import export

        export(REGISTERED_MODEL, target, weights)
    benchmark = read_json(BENCHMARK_HISTORY / f"v{target}.json")
    if benchmark is None:
        raise SystemExit(f"no recorded benchmark for v{target} in {BENCHMARK_HISTORY}")
    log(f"rolling back: champion v{current} -> v{target} ({args.reason})")
    client.set_registered_model_alias(REGISTERED_MODEL, "champion", str(target))
    client.set_model_version_tag(REGISTERED_MODEL, str(target), "role", "champion")
    client.set_model_version_tag(REGISTERED_MODEL, str(current), "role", "rolled_back")
    client.set_model_version_tag(REGISTERED_MODEL, str(current), "rolled_back_because", args.reason[:250])
    client.set_registered_model_tag(REGISTERED_MODEL, "previous_champion", str(current))
    result = deploy(target, weights, benchmark, args.app_url, args.admin_token,
                    vercel_scope=args.vercel_scope if args.vercel else None)
    event = {"event": "rollback", "from": current, "to": target, "reason": args.reason, "at": now(),
             "deployment": result}
    write_json(OUTPUTS / f"rollback-{datetime.now():%Y%m%d-%H%M%S}.json", event)
    log(f"rolled back: serving v{target}")
    return 0


def status(args):
    from mlflow import MlflowClient

    client = MlflowClient()
    model = client.get_registered_model(REGISTERED_MODEL)
    print(f"{REGISTERED_MODEL}: aliases {model.aliases}, previous_champion {model.tags.get('previous_champion')}")
    for version in sorted(client.search_model_versions(f"name='{REGISTERED_MODEL}'"), key=lambda v: int(v.version)):
        print(f"  v{version.version}: role={version.tags.get('role', '-')} aliases={version.aliases}")
    print(f"deploy.json: v{read_json(DEPLOY_SPEC)['version']} · benchmark: v{read_json(BENCHMARK)['model']['version']}")
    try:
        served = http_json(f"{args.app_url.rstrip('/')}/api/model")
        print(f"app ({args.app_url}): serving v{served.get('source', {}).get('version')}")
    except (urllib.error.URLError, OSError) as error:
        print(f"app not reachable: {error}")
    return 0


def watch(args):
    """Poll for drift; run the pipeline once per drift episode (cooldown after each run)."""
    log(f"watching {args.prometheus_url or args.app_url} every {args.interval}s")
    while True:
        state = read_json(STATE, {})
        finished = state.get("finished")
        cooling = finished and (datetime.now(timezone.utc) - datetime.strptime(finished, "%Y-%m-%dT%H:%M:%SZ")
                                .replace(tzinfo=timezone.utc)).total_seconds() < args.cooldown
        triggered, reason = check_trigger(args.app_url, args.prometheus_url, "vercel" if args.vercel else None)
        if triggered and not cooling:
            log(f"drift detected: {reason}; starting retraining")
            run(args)
        elif triggered:
            log("drift still present but in cooldown after the last run")
        if args.once:
            return 0
        time.sleep(args.interval)


def markdown(report):
    lines = [f"# Retraining run {report['run']}", "",
             f"**Trigger:** {report.get('trigger', {}).get('reason', '-')}", ""]
    data = report.get("steps", {}).get("data")
    if data:
        lines += [f"**New batch:** `{data['batch']}`: {data['train']['images']} {data['corruption']} photos "
                  f"({data['train']['boxes']} labelled defects) + {data['eval']['images']} held-out drifted test "
                  f"photos", ""]
    if "challenger" in report:
        lines += [f"**Champion:** v{report['champion']['version']} · **challenger:** "
                  f"v{report['challenger']['version']} (MLflow run `{report['challenger']['mlflow_run_id']}`)", ""]
    comparison = report.get("comparison")
    if comparison:
        lines += ["| Test set | Metric | Champion | Challenger | Change |", "|---|---|---|---|---|"]
        for metric in ("map50", "map50_95", "recall", "precision", "f1"):
            a, b = comparison["drifted"]["champion"][metric], comparison["drifted"]["challenger"][metric]
            lines.append(f"| drifted ({comparison['drifted']['images']}) | {metric} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
        for metric in ("map50", "map50_95", "recall", "f1"):
            a, b = comparison["clean"]["champion"][metric], comparison["clean"]["challenger"][metric]
            lines.append(f"| clean gate ({comparison['clean']['images']}) | {metric} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
        failed = [row["metric"] for row in comparison["clean"]["rows"] if not row["passed"]]
        lines += ["", f"Clean gate: {'passed' if not failed else 'failed on ' + ', '.join(failed)}", ""]
    decision = report.get("decision")
    if decision:
        verdict = {"promote": "✅ PROMOTE", "reject": "↩️ REJECT (champion keeps serving)",
                   "skip": "⏸ SKIP"}[decision["action"]]
        lines += [f"**Decision:** {verdict}"] + [f"- {reason}" for reason in decision["reasons"]] + [""]
    deployment = report.get("deployment")
    if deployment:
        lines += [f"**Serving:** {deployment.get('serving')} · app reloaded: {deployment.get('reloaded', False)}", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--app-url", default=os.environ.get("APP_URL", "http://localhost:8000"))
    common.add_argument("--admin-token", default=os.environ.get("MODEL_ADMIN_TOKEN"))
    common.add_argument("--vercel", action="store_true",
                        help="promotion/rollback also redeploys the Vercel app (ONNX int8 build)")
    common.add_argument("--vercel-scope", default=os.environ.get("VERCEL_SCOPE", "hafiz-fasts-projects"),
                        help="Vercel team/scope for `vercel deploy` (default: $VERCEL_SCOPE)")
    training = argparse.ArgumentParser(add_help=False)
    training.add_argument("--prometheus-url", default=os.environ.get("PROMETHEUS_URL"))
    training.add_argument("--force", action="store_true", help="retrain even without live drift")
    training.add_argument("--corruption", default="camera")
    training.add_argument("--batch", help="batch id (default: <corruption>-<timestamp>)")
    training.add_argument("--train-images", type=int, default=60)
    training.add_argument("--replay-images", type=int, default=0, help="clean boards mixed in (default: same)")
    training.add_argument("--eval-images", type=int, default=40)
    training.add_argument("--epochs", type=int, default=1)
    training.add_argument("--lr", type=float, default=0.004)
    training.add_argument("--min-gain", type=float, default=0.02, help="required drifted mAP50 improvement")
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    training.add_argument("--dry-run", action="store_true", help="compare and decide, but never promote")
    training.add_argument("--resume", metavar="RUN",
                          help="continue a crashed run (outputs/retraining/<RUN>) from its challenger.pt")
    sub.add_parser("run", parents=[common, training])
    watch_parser = sub.add_parser("watch", parents=[common, training])
    watch_parser.add_argument("--interval", type=int, default=60)
    watch_parser.add_argument("--cooldown", type=int, default=6 * 3600)
    watch_parser.add_argument("--once", action="store_true")
    rollback_parser = sub.add_parser("rollback", parents=[common])
    rollback_parser.add_argument("--to", help="version to restore (default: previous_champion)")
    rollback_parser.add_argument("--reason", default="manual rollback")
    sub.add_parser("status", parents=[common])
    args = parser.parse_args(argv)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    # MLflow prints emoji; a Windows console or a redirected log (cp1252) would crash on them.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    return {"run": run, "watch": watch, "rollback": rollback, "status": status}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
