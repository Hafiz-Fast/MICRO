"""Assemble a PyTorch-free deployment folder for Vercel and report its size.

    python -m app.export_onnx                    # once: models/serving/detector.onnx
    python -m deploy.vercel.build                # -> .vercel-build/ (int8 model, ~44 MB)
    cd .vercel-build && npx vercel deploy --prod

Why a separate folder: the repository root has the training requirements.txt (PyTorch, MLflow),
and Vercel installs whatever dependency file it finds, with every reachable file counting toward
the 500 MB Python bundle. The folder holds only what serving needs: the API and UI code, the ONNX
detector, data/inputs, the drift reference and the 500 DeepPCB test boards shown as examples.

The model: the fp32 export (173 MB) plus the dependencies (~360 MB, half of it OpenCV) does not
fit in 500 MB, so by default the build stores int8 weights (dynamic quantization, ~44 MB). Gate it first:
    python -m evaluation.eval_gate --weights models/serving/detector.int8.onnx
Or keep fp32 outside the bundle with --model-url (downloaded once per instance, DETECTOR_ONNX_URL).

Nothing secret is copied. In the Vercel project's Environment Variables set DATABASE_URL (Supabase
transaction pooler) and, with --model-url, DETECTOR_ONNX_URL. The app picks the ONNX backend by
itself because PyTorch is not installed.
"""

import argparse
import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / ".vercel-build"
SERVING = PROJECT_ROOT / "models/serving"
SAMPLES = PROJECT_ROOT / "data/raw/DeepPCB/PCBData"
LIMIT_MB = 500

CODE = {
    "app": ["__init__.py", "main.py", "onnx_inference.py", "saliency.py", "report.py", "static"],
    "monitoring": ["__init__.py", "drift.py", "metrics.py", "store.py", "reference_profile.json"],
    "preprocessing": ["__init__.py", "imaging.py"],
    "components": ["__init__.py", "circuit_map.py", "image_to_circuit.py"],
    "recommendations": ["__init__.py", "recommender.py"],
    "ranking": ["__init__.py", "cost_performance.py"],
    "models": ["__init__.py", "ml_extensions.py"],
    "baselines": ["__init__.py", "difference_detector.py"],
    "data/inputs": None,  # whole folder
}

VERCEL_JSON = {
    "$schema": "https://openapi.vercel.sh/vercel.json",
    # Without this, a project created from the CLI gets the "Other" preset and ignores app/main.py.
    "framework": "fastapi",
    "functions": {"app/main.py": {"maxDuration": 120}},
}

PYPROJECT = """[project]
name = "micro-pcb-inspection"
version = "1.0.0"
requires-python = ">=3.12"
# From requirements-vercel.txt. Vercel installs from pyproject.toml when it exists and
# then ignores requirements.txt, so the list has to be here.
dependencies = [
{dependencies}
]

[tool.vercel]
entrypoint = "app.main:app"
"""


def quantize(source, target):
    """int8 weights for Conv/MatMul/Gemm; keeps the MICRO metadata the server reads."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(source), str(target), weight_type=QuantType.QUInt8,
                     op_types_to_quantize=["Conv", "MatMul", "Gemm"])
    meta = {p.key: p.value for p in onnx.load(str(source)).metadata_props}
    model = onnx.load(str(target))
    model.metadata_props.clear()
    entry = model.metadata_props.add()
    entry.key, entry.value = "micro", meta["micro"]
    onnx.save(model, str(target))
    return target


def copy_samples(target):
    """The test split's photos and labels in DeepPCB layout (what /api/samples lists)."""
    lines = []
    for line in (SAMPLES / "test.txt").read_text().splitlines():
        fields = line.split()
        if len(fields) != 2:
            continue
        image = Path(fields[0])
        files = [image.with_name(f"{image.stem}_test.jpg"), Path(fields[1])]
        if all((SAMPLES / rel).is_file() for rel in files):
            for rel in files:
                (target / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(SAMPLES / rel, target / rel)
            lines.append(line)
    (target / "test.txt").write_text("\n".join(lines) + "\n")
    return len(lines)


def size_mb(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def build(model="int8", model_url=None, samples=True):
    # Keep .vercel/ (the CLI's link to the Vercel project) across rebuilds.
    if OUT.exists():
        for child in OUT.iterdir():
            if child.name != ".vercel":
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    OUT.mkdir(exist_ok=True)

    for folder, names in CODE.items():
        source, target = PROJECT_ROOT / folder, OUT / folder
        if names is None:
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
            continue
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            if (source / name).is_dir():
                shutil.copytree(source / name, target / name, ignore=shutil.ignore_patterns("__pycache__"))
            else:
                shutil.copy2(source / name, target / name)

    if model_url:
        print(f"model not bundled: set DETECTOR_ONNX_URL={model_url} in the Vercel project")
    else:
        fp32 = SERVING / "detector.onnx"
        source = SERVING / "detector.int8.onnx" if model == "int8" else fp32
        # Re-quantize whenever the fp32 export is newer (e.g. after a promotion or rollback).
        if model == "int8" and (not source.is_file() or source.stat().st_mtime < fp32.stat().st_mtime):
            quantize(fp32, source)
        (OUT / "models/serving").mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, OUT / "models/serving/detector.onnx")

    count = copy_samples(OUT / "data/raw/DeepPCB/PCBData") if samples else 0
    requirements = [line.split("#")[0].strip() for line in
                    (PROJECT_ROOT / "requirements-vercel.txt").read_text(encoding="utf-8").splitlines()]
    dependencies = "\n".join(f'    "{line}",' for line in requirements if line)
    (OUT / "pyproject.toml").write_text(PYPROJECT.format(dependencies=dependencies), encoding="utf-8")
    (OUT / ".python-version").write_text("3.12\n", encoding="utf-8")
    (OUT / "vercel.json").write_text(json.dumps(VERCEL_JSON, indent=2) + "\n", encoding="utf-8")
    (OUT / ".gitignore").write_text(".vercel\n", encoding="utf-8")

    files = size_mb(OUT)
    print(f"wrote {OUT}: {files:.0f} MB of files ({count} example boards)")
    print(f"dependencies add ~360 MB on Linux (OpenCV ~170, onnxruntime ~75, numpy ~60): "
          f"~{files + 360:.0f} MB of the {LIMIT_MB} MB limit")
    return OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["int8", "fp32"], default="int8")
    parser.add_argument("--model-url", help="download the model at runtime instead of bundling it")
    parser.add_argument("--no-samples", action="store_true", help="leave out the 500 example boards (~19 MB)")
    args = parser.parse_args()
    build(args.model, args.model_url, not args.no_samples)


if __name__ == "__main__":
    main()
