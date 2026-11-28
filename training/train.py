"""Train the DeepPCB Faster R-CNN defect detector with MLflow tracking.

Validation uses the group-disjoint split in data/splits/deeppcb.json. The official
500-image test set is only touched when --evaluate-test is passed, once, after
training, on the best (validation-selected) checkpoint.
"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader, Subset

from baselines.difference_detector import DEFAULT_EXPERIMENT, DEFAULT_TRACKING_URI, read_dvc_version
from evaluation.metrics import evaluate
from models.detector import ARCHITECTURES, DEFAULT_ARCH, architecture_label, build_detector
from preprocessing.augment import AugmentedDataset
from preprocessing.dataset import CLASS_NAMES, DEFAULT_DATA_ROOT, PROJECT_ROOT, DeepPCBDataset, detection_collate
from preprocessing.splits import DEFAULT_SPLIT_PATH, load_or_create_split

DEFAULT_REGISTERED_MODEL = "DeepPCB-FasterRCNN-Detector"


def sanitize_metric_name(name):
    return name.lower().replace(" ", "_").replace("-", "_")


def save_checkpoint(checkpoint, path):
    temporary = path.with_suffix(".pt.tmp")
    with temporary.open("wb") as handle:
        torch.save(checkpoint, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def warmup_cosine(total_iters, warmup_iters, min_factor=0.01):
    """LR multiplier: linear warmup, then cosine decay to min_factor of the base LR."""
    warmup_iters = min(warmup_iters, max(0, total_iters - 1))

    def factor(iteration):
        if iteration < warmup_iters:
            return 0.001 + (1 - 0.001) * iteration / warmup_iters
        progress = (iteration - warmup_iters) / max(1, total_iters - warmup_iters)
        return min_factor + (1 - min_factor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return factor


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for step, (images, targets) in enumerate(loader, 1):
        images = [image.to(device) for image in images]
        targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
        optimizer.zero_grad(set_to_none=True)
        losses = model(images, targets)
        loss = sum(losses.values())
        if not math.isfinite(float(loss.detach())):
            raise RuntimeError(f"Non-finite loss at batch {step}: {losses}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        total_loss += float(loss.detach())
        if step == 1 or step % 25 == 0 or step == len(loader):
            print(f"  training batch {step}/{len(loader)}: loss={float(loss.detach()):.4f} "
                  f"lr={optimizer.param_groups[0]['lr']:.5f}", flush=True)
    return total_loss / len(loader)


def flatten_metrics(metrics, prefix):
    """Scalar MLflow metrics: overall values plus per-class AP/precision/recall/F1."""
    flat = {f"{prefix}_{key}": float(metrics[key]) for key in (
        "map50", "map50_95", "precision", "recall", "f1",
        "best_f1", "best_f1_threshold", "best_f1_precision", "best_f1_recall")}
    for class_name, values in metrics["per_class"].items():
        name = sanitize_metric_name(class_name)
        for key in ("ap50", "ap50_95", "precision", "recall", "f1"):
            if values[key] is not None:
                flat[f"{prefix}_{key}_{name}"] = float(values[key])
    return flat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arch", choices=sorted(ARCHITECTURES), default=DEFAULT_ARCH)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--warmup-iters", type=int, default=200,
                        help="Linear LR warmup iterations before cosine decay")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable random flips/90-degree rotations of training images")
    parser.add_argument("--score-threshold", type=float, default=0.5,
                        help="Confidence threshold for precision/recall/F1")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="After training, evaluate the best checkpoint once on the official test set")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path, help="Continue a checkpoint in a new output directory; epochs is the total target")
    parser.add_argument("--no-pretrained", action="store_true", help="Random initialization; no downloads")
    parser.add_argument("--smoke-test", action="store_true", help="One epoch on 2 train and 2 validation images at 320px")
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI,
                        help="MLflow tracking URI (default: $MLFLOW_TRACKING_URI, else sqlite:///.../mlflow.db)")
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT,
                        help="MLflow experiment name")
    parser.add_argument("--run-name", default=None,
                        help="Optional MLflow run name")
    parser.add_argument("--register-model", default=DEFAULT_REGISTERED_MODEL,
                        help="Model name in MLflow Model Registry (empty string to skip)")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="Disable MLflow tracking and model registration")
    parser.add_argument("--overwrite-output", action="store_true",
                        help="Allow overwriting an existing output directory (used by DVC repro)")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs, batch size, threads, and learning rate must be positive")
    if args.image_size < 64:
        parser.error("image size must be at least 64")
    if not 0 <= args.score_threshold <= 1:
        parser.error("score threshold must be between 0 and 1")
    if args.smoke_test:
        args.epochs, args.batch_size, args.image_size = 1, 2, 320
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment. Use --device cpu or install a compatible GPU build.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    dataset = DeepPCBDataset(args.root)
    manifest = load_or_create_split(dataset, args.split_file, args.val_fraction, args.seed)
    resume = None
    best_checkpoint = None
    start_epoch = 1
    if args.resume:
        if args.smoke_test:
            parser.error("Resume cannot be combined with smoke-test")
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        start_epoch = resume["epoch"] + 1
        if start_epoch > args.epochs:
            parser.error("Checkpoint already reached the requested total epochs")
        for key in ("batch_size", "image_size", "lr", "seed", "no_pretrained"):
            if resume["config"][key] != getattr(args, key):
                parser.error(f"Resume requires the original {key}: {resume['config'][key]}")
        if resume["config"].get("arch", DEFAULT_ARCH) != args.arch:
            parser.error(f"Resume requires the original arch: {resume['config'].get('arch', DEFAULT_ARCH)}")
        previous_split = json.loads((args.resume.parent / "split.json").read_text(encoding="utf-8"))
        if previous_split != manifest:
            parser.error("Resume dataset/split does not match the saved run")
        previous_source = (args.resume.parent / "dataset_source.py").read_text(encoding="utf-8")
        if previous_source != (PROJECT_ROOT / "preprocessing/dataset.py").read_text(encoding="utf-8"):
            parser.error("Dataset preprocessing changed since the saved run")
        if resume["metrics"]["map50"] == resume["best_map50"]:
            best_checkpoint = resume
        else:
            best_checkpoint = torch.load(args.resume.parent / "best.pt", map_location="cpu", weights_only=True)
            if best_checkpoint["metrics"]["map50"] != resume["best_map50"]:
                parser.error("Saved best checkpoint does not match the resumed run")
    train_ids, val_ids = manifest["train_indices"], manifest["val_indices"]
    if args.smoke_test:
        train_ids, val_ids = train_ids[:2], val_ids[:2]
    generator = torch.Generator().manual_seed(args.seed)
    train_subset = Subset(dataset, train_ids)
    if not args.no_augment:
        train_subset = AugmentedDataset(train_subset, seed=args.seed)
    train_loader = DataLoader(train_subset, batch_size=args.batch_size,
                              shuffle=True, generator=generator, num_workers=args.workers,
                              collate_fn=detection_collate)
    val_loader = DataLoader(Subset(dataset, val_ids), batch_size=args.batch_size,
                            num_workers=args.workers, collate_fn=detection_collate)
    kind = "smoke" if args.smoke_test else "run"
    output = args.output or PROJECT_ROOT / "outputs/training" / f"{kind}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    if output.exists() and any(output.iterdir()) and not args.overwrite_output:
        parser.error(f"Output directory is not empty: {output}. Choose a new --output or pass --overwrite-output.")
    if output.exists() and args.overwrite_output:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(PROJECT_ROOT / "checkpoints/torch_hub"))
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(device=str(device), output=str(output), train_samples=len(train_ids),
                  val_samples=len(val_ids), torch_version=str(torch.__version__),
                  torchvision_version=str(torchvision.__version__),
                  architecture=architecture_label(args.arch),
                  augmentation="none" if args.no_augment else "random hflip/vflip/rot90",
                  lr_schedule=f"linear warmup {args.warmup_iters} iters + cosine decay",
                  preprocessing="RGB + existing enhance_image in preprocessing/dataset.py")
    # Preserve the exact loader used, including the user's enhancement settings.
    loader_source = (PROJECT_ROOT / "preprocessing/dataset.py").read_text(encoding="utf-8")
    (output / "dataset_source.py").write_text(loader_source, encoding="utf-8")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (output / "split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    dvc_info = read_dvc_version()
    split_sha256 = hashlib.sha256((output / "split.json").read_bytes()).hexdigest()
    mlflow_mod = None
    active_run = None
    if not args.no_mlflow:
        import mlflow as mlflow_mod
        import mlflow.pytorch  # noqa: F401  (registers the flavour on the module)

        mlflow_mod.set_tracking_uri(args.tracking_uri)
        mlflow_mod.set_experiment(args.experiment_name)
        run_label = args.run_name or f"{args.arch}-{kind}-epochs{args.epochs}-lr{args.lr}"
        active_run = mlflow_mod.start_run(run_name=run_label)
        mlflow_mod.set_tags({
            "model_type": "primary_detector",
            "architecture": config["architecture"],
            "smoke_test": str(args.smoke_test),
            "dataset": "DeepPCB",
            "dvc_rev_lock": dvc_info["dvc_rev_lock"],
            "dvc_md5": dvc_info["dvc_md5"],
        })
        mlflow_mod.log_params({
            "architecture": config["architecture"],
            "arch": args.arch,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "lr": args.lr,
            "lr_schedule": config["lr_schedule"],
            "warmup_iters": args.warmup_iters,
            "augmentation": config["augmentation"],
            "optimizer": "SGD",
            "momentum": 0.9,
            "weight_decay": 0.0005,
            "pretrained": not args.no_pretrained,
            "score_threshold": args.score_threshold,
            "seed": args.seed,
            "val_fraction": args.val_fraction,
            "train_samples": len(train_ids),
            "val_samples": len(val_ids),
            "device": str(device),
            "source_sha256": manifest["source_sha256"],
            "split_sha256": split_sha256,
            "dvc_rev_lock": dvc_info["dvc_rev_lock"],
            "dvc_md5": dvc_info["dvc_md5"],
            "validation_groups": ",".join(manifest["val_groups"]),
            "smoke_test": args.smoke_test,
        })
    print(f"Device: {device} | Arch: {args.arch} | Training: {len(train_ids)} | Validation: {len(val_ids)}", flush=True)
    print(f"Output: {output}", flush=True)
    if args.smoke_test:
        print("SMOKE TEST: these checkpoints and metrics are only for verifying the pipeline.", flush=True)
    model = build_detector(not args.no_pretrained, args.image_size, args.arch).to(device)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                                lr=args.lr, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(args.epochs * len(train_loader), args.warmup_iters))
    best = -1.0
    if resume is not None:
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        if "scheduler" in resume:
            scheduler.load_state_dict(resume["scheduler"])
        else:
            # Older checkpoints had a constant LR: jump the schedule to the resumed position.
            for _ in range(resume["epoch"] * len(train_loader)):
                scheduler.step()
        best = resume["best_map50"]
        save_checkpoint(best_checkpoint, output / "best.pt")
        if "rng_state" in resume:
            torch.set_rng_state(resume["rng_state"])
            generator.set_state(resume["loader_rng_state"])
            random.setstate(resume["python_rng_state"])
            if device.type == "cuda" and resume.get("cuda_rng_states"):
                torch.cuda.set_rng_state_all(resume["cuda_rng_states"])
        else:
            # Older checkpoints did not save random state; use a fresh, repeatable shuffle.
            torch.manual_seed(args.seed + resume["epoch"])
            random.seed(args.seed + resume["epoch"])
            generator.manual_seed(args.seed + resume["epoch"])
            print("Older checkpoint: model and optimizer restored; random sampling is reseeded.", flush=True)
        print(f"Resuming after epoch {resume['epoch']} | Best AP50: {best:.4f}", flush=True)
        del resume, best_checkpoint
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        metrics = evaluate(model, val_loader, device, args.score_threshold)
        improved = metrics["map50"] > best
        best = max(best, metrics["map50"])
        checkpoint = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(),
                      "epoch": epoch, "best_map50": best, "metrics": metrics,
                      "config": config, "classes": CLASS_NAMES,
                      "rng_state": torch.get_rng_state(), "loader_rng_state": generator.get_state(),
                      "python_rng_state": random.getstate(),
                      "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
        save_checkpoint(checkpoint, output / "last.pt")
        if improved:
            save_checkpoint(checkpoint, output / "best.pt")
        record = {"epoch": epoch, "train_loss": loss, "lr": optimizer.param_groups[0]["lr"],
                  "validation": metrics, "seconds": time.perf_counter() - started}
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        summary_metrics = {
            "best_val_map50": float(best),
            "val_map50": float(metrics["map50"]),
            "val_map50_95": float(metrics["map50_95"]),
            "val_precision": float(metrics["precision"]),
            "val_recall": float(metrics["recall"]),
            "val_f1": float(metrics["f1"]),
            "val_best_f1": float(metrics["best_f1"]),
            "val_best_f1_threshold": float(metrics["best_f1_threshold"]),
            "final_train_loss": float(loss),
            "epochs_completed": epoch,
            "train_samples": len(train_ids),
            "val_samples": len(val_ids),
        }
        (output / "summary_metrics.json").write_text(json.dumps(summary_metrics, indent=2) + "\n", encoding="utf-8")
        if mlflow_mod is not None:
            step_metrics = {
                "train_loss": float(loss),
                "lr": float(record["lr"]),
                "best_val_map50": float(best),
                "epoch_seconds": float(record["seconds"]),
                **flatten_metrics(metrics, "val"),
            }
            mlflow_mod.log_metrics(step_metrics, step=epoch)
        print(f"Loss: {loss:.4f} | Val mAP50: {metrics['map50']:.4f} | mAP50:95: {metrics['map50_95']:.4f} | "
              f"P/R/F1@{args.score_threshold}: {metrics['precision']:.3f}/{metrics['recall']:.3f}/{metrics['f1']:.3f} | "
              f"best F1 {metrics['best_f1']:.3f}@{metrics['best_f1_threshold']} | {record['seconds']:.1f}s", flush=True)
    if args.evaluate_test:
        best_ckpt = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(best_ckpt["model"])
        test_dataset = DeepPCBDataset(args.root, split="test")
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                                 num_workers=args.workers, collate_fn=detection_collate)
        print(f"Final evaluation of best checkpoint (epoch {best_ckpt['epoch']}) on "
              f"{len(test_dataset)} official test images", flush=True)
        test_metrics = evaluate(model, test_loader, device, args.score_threshold)
        (output / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8")
        print(f"TEST mAP50: {test_metrics['map50']:.4f} | mAP50:95: {test_metrics['map50_95']:.4f} | "
              f"P/R/F1: {test_metrics['precision']:.3f}/{test_metrics['recall']:.3f}/{test_metrics['f1']:.3f}", flush=True)
        if mlflow_mod is not None:
            mlflow_mod.log_metrics(flatten_metrics(test_metrics, "test"))
    if mlflow_mod is not None and active_run is not None:
        try:
            for artifact_name in ("config.json", "split.json", "dataset_source.py", "metrics.jsonl",
                                  "summary_metrics.json", "test_metrics.json"):
                artifact_file = output / artifact_name
                if artifact_file.is_file():
                    mlflow_mod.log_artifact(str(artifact_file), artifact_path="training_outputs")
            if args.register_model and args.smoke_test:
                print("Smoke test: skipping Model Registry (pipeline check, not a usable model).", flush=True)
            elif args.register_model:
                best_ckpt = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
                best_model = build_detector(pretrained=False, image_size=args.image_size, arch=args.arch)
                best_model.load_state_dict(best_ckpt["model"])
                best_model.eval()
                try:
                    model_info = mlflow_mod.pytorch.log_model(
                        pytorch_model=best_model,
                        artifact_path="detector_model",
                        registered_model_name=args.register_model,
                        serialization_format="pickle",
                    )
                except TypeError:
                    model_info = mlflow_mod.pytorch.log_model(
                        pytorch_model=best_model,
                        artifact_path="detector_model",
                        registered_model_name=args.register_model,
                    )
                print(
                    f"Registered top-performing model '{args.register_model}' in MLflow Registry "
                    f"(URI: {model_info.model_uri})",
                    flush=True,
                )
            print(f"MLflow training run logged: {active_run.info.run_id} ({args.tracking_uri})", flush=True)
        finally:
            mlflow_mod.end_run()
    print(f"Finished. Best checkpoint: {output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
