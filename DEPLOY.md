# Deploying MICRO

The whole application runs in **one container**: the FastAPI backend serves the REST API (`/api/...`, docs at `/docs`)
and the browser UI (`/`). The UI and API share an origin, so you don't need CORS, a separate frontend host or a reverse proxy to get started.

| File | Purpose |
|---|---|
| `Dockerfile.api` | Production image: CPU PyTorch, the service code, the detector weights and the 500 DeepPCB test boards used as examples in the UI |
| `Dockerfile.api.dockerignore` | Build context for that image (keeps `models/serving/detector.pt`, drops training data and notebooks) |
| `docker-compose.yml` | One-command run on any Docker host (your PC, or an EC2 instance) |
| `.env.example` | Settings template; copy it to `.env` |

## 1. Build and test locally

```bash
dvc pull data/raw/DeepPCB.dvc               # example boards for the UI (optional)
python -m app.export_model --version 4      # writes models/serving/detector.pt (needs MLFLOW_TRACKING_* for DagsHub)
docker compose up --build -d
curl http://localhost:8000/api/health       # {"status":"ok","detector_weights_present":true}
```

Open http://localhost:8000, pick an example board and check that step 1 shows the faults with confidence scores. Then turn on
"Show what the AI looked at" to see the saliency map.

The image is about 2 GB (most of it CPU PyTorch). The container needs about 1.5 GB of RAM while the ResNet50 detector runs.
A full board check takes 10–20 s on 2 vCPUs.

## 2. Deploy on AWS

Pick one of these. **Option A** is the simplest way to show the app to other people.

### Option A: one EC2 instance (simplest)

1. Launch an EC2 instance: Ubuntu 24.04, **t3.large** (2 vCPU, 8 GB) or **c7i.xlarge** (4 vCPU, faster checks), 30 GB disk.
   In the security group, allow inbound TCP **80** (and 22 for SSH) from the people who should see it.
2. Install Docker on it:
   ```bash
   sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2
   sudo usermod -aG docker ubuntu && newgrp docker
   ```
3. Get the image onto the instance. Pick one:
   - **Build there:** `git clone` the repo, copy `models/serving/detector.pt` over with `scp` (it is gitignored), then
     `HOST_PORT=80 docker compose up --build -d`.
   - **Push from your PC through ECR** (no weights to copy, see Option B steps 1–2), then on EC2:
     `docker run -d --restart unless-stopped -p 80:8000 --name micro-app <ecr-uri>:latest`
     (the instance needs an IAM role with `AmazonEC2ContainerRegistryReadOnly`).
4. Open `http://<instance public IP>/`. Add an Elastic IP if the address should stay the same after a stop/start.

For HTTPS, put an Application Load Balancer with an ACM certificate in front of port 80, or run Caddy on the instance.

### Option B: ECR + App Runner (managed, HTTPS included)

1. Create a repository and log in (replace `<account>` and `<region>`):
   ```bash
   aws ecr create-repository --repository-name micro-app --region <region>
   aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com
   ```
2. Tag and push the image you built in step 1:
   ```bash
   docker tag micro-app:latest <account>.dkr.ecr.<region>.amazonaws.com/micro-app:latest
   docker push <account>.dkr.ecr.<region>.amazonaws.com/micro-app:latest
   ```
3. App Runner → Create service → Container registry → Amazon ECR → that image.
   Port **8000**, CPU **2 vCPU**, memory **4 GB**, health check **HTTP** path **`/api/health`**.
4. App Runner gives you an `https://….awsapprunner.com` URL.

ECS Fargate works the same way: a task definition with the ECR image, port 8000, 2 vCPU / 4 GB and the same health check.

## Configuration

Set these as environment variables (in `.env` for compose, `-e` for `docker run`, or in the App Runner / ECS service settings).

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | `8000` | Port the server listens on inside the container |
| `WEB_CONCURRENCY` | `1` | Uvicorn workers. Each one loads its own copy of the model, so scale with more containers instead |
| `PRELOAD_DETECTOR` | `1` | Load the model in the background at start-up (`0` waits for the first request) |
| `DETECTOR_WEIGHTS` | `models/serving/detector.pt` | Path to the exported weights |
| `DETECTOR_MODEL_VERSION`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | unset | If no weights file is present, download this registry version from DagsHub on start-up |
| `SAMPLE_ROOT` | `/app/data/raw/DeepPCB/PCBData` | Example boards shown in the UI |

Keep DagsHub tokens out of the image and out of git: pass them as environment variables, or on AWS keep them in Secrets Manager.

## What the service returns

- `POST /api/analyze`: the whole board check (all four modules) for one photo, as plain-language results. Every fault includes its
  **confidence score** and a **LayerCAM saliency map** (`inspection.explanation.overlay_png`, a transparent PNG at the photo's
  size). Each defect also gets `saliency.evidence_area` and `saliency.peak`.
- `POST /api/detect` with `explain=true`: Module 1 only, with the same saliency overlay.
- `GET /api/health` (health check) and `GET /api/model` (which model is loaded, and its test metrics).
