How the Modules Connect: Module 1 operates as a standalone computer-vision inspection pipeline that detects 6 classes of bare-board fabrication defects using Faster R-CNN. Modules 2, 3, and 4 form a sequential engineering and supply-chain pipeline: Module 2 parses and cross-validates the BOM (bom.csv) and KiCad netlist (board.net) to extract each component's footprint and pin-to-net connectivity; Module 3 consumes a selected component's footprint and pinout from Module 2 alongside operating requirements to filter catalog MOSFETs by package, pinout, and electrical limits with datasheet evidence; and Module 4 takes the eligible candidates from Module 3 and ranks them across timestamped supplier quotes by normalized price, stock, and electrical trade-offs. All four modules are served together through a unified FastAPI backend and web UI (see "Web app" below).


## Web app (FastAPI backend + UI)

One FastAPI service serves the REST API and the browser UI for all four modules. The UI is plain HTML/JS in `app/static`, so it needs no separate frontend build.

The UI asks for one thing: a photo of a bare board. `POST /api/analyze` (`app/report.py`) then runs the whole chain on the server: Module 1 detects defects, the image-to-circuit engine estimates the BOM and netlist from the copper pattern, Module 2 builds the circuit map, Module 3 finds replacements for every transistor and Module 4 ranks suppliers for each one. The response includes plain-language explanations. The browser shows the results one step at a time (faults → circuit → parts → where to buy → summary). Technical tables are hidden behind "details" toggles.

**Model explanations.** Every detected fault comes with its confidence score and a LayerCAM saliency map (`app/explain.py`): the gradient of the detection's class log-probability with respect to the FPN feature maps, taken through the box head. In step 1 the UI can lay the heat map over the photo ("Show what the AI looked at"), and a "Why the AI flagged each fault" card shows, for each fault, a zoomed photo next to its heat map with a confidence bar. Explaining costs about 0.5 s on top of detection because only the box head runs with gradients. `POST /api/detect` returns the same overlay when `explain=true`.

```bash
# 1. Export the registered detector (ResNet50-FPN-v2, registry v4) to a plain weights file
python -m app.export_model --version 4        # needs the MLFLOW_TRACKING_* variables for DagsHub
# 2. Start the server
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 for the UI and http://localhost:8000/docs for the interactive API docs.

| Module | Endpoint |
|---|---|
| All four, from one photo (used by the UI) | `POST /api/analyze` (image file, or `sample_index`) |
| 1. Defect detection | `POST /api/detect` (image file, `score_threshold`, `explain`) · `GET /api/samples` |
| 2. Circuit map | `POST /api/designs` (BOM + netlist upload) · `GET /api/designs/{id}/circuit` |
| 3. Replacements | `POST /api/designs/{id}/recommendations` |
| 4. Supplier ranking | `POST /api/designs/{id}/ranking` |

Design `default` is the board in `data/inputs`. Set `DETECTOR_WEIGHTS` to serve a different exported model; MobileNet (registry v3) is much faster on CPU.

### Docker and AWS

The whole application (API and UI) ships as one container:

```bash
python -m app.export_model --version 4   # bake the weights into the image
docker compose up --build -d             # -> http://localhost:8000
```

See [DEPLOY.md](DEPLOY.md) for running it on AWS (EC2, or ECR + App Runner).

## Eval-gated CI/CD (GitHub Actions)

`.github/workflows/ci.yml` runs on every pull request to `main` and on every push to `main`:

| Job | What it does | Fails when |
|---|---|---|
| **Unit tests** | `python -m unittest discover -s tests` (API, explanations, all four modules, the gates themselves) | any test fails |
| **Data validation** | `dvc pull` of DeepPCB from DagsHub, then `python -m evaluation.validate_data --require-deeppcb` | split files differ from `data/deeppcb_contract.json`, a file is missing or unreadable, a label is invalid, splits overlap, or the BOM/netlist, MOSFET catalog or supplier quotes are inconsistent |
| **Model evaluation gate** | Downloads the detector version in `models/serving/deploy.json` from the MLflow registry and scores it on a **fixed test set** (every 5th DeepPCB test image, 100 images, content-hashed) with `python -m evaluation.eval_gate` | mAP50, mAP50:95, F1 or recall falls below `evaluation/production_benchmark.json` by more than its tolerance, any class loses more than 0.03 AP50, the test set changed, or the weights aren't the named version |
| **Build and deploy** | Push to `main` only, and only after all three jobs pass. Builds `Dockerfile.api` with the exact weights that passed the gate, smoke-tests `/api/health` and `/api/analyze`, and pushes to Amazon ECR when AWS is configured | the container doesn't start or returns no explanation |

The results tables appear on each run's summary page. The JSON reports are uploaded as artifacts.

**Promoting a new model:** register it in MLflow, set its version in `models/serving/deploy.json` and open a PR. The gate compares it with production. If it passes and is merged, record it as the new production benchmark:

```bash
python -m evaluation.eval_gate --update-benchmark   # writes evaluation/production_benchmark.json
```

**Setup:** add the repository secrets `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN`. For ECR, also add the variables `AWS_REGION` and `ECR_REPOSITORY` and the secrets `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. Then mark *Unit tests*, *Data validation* and *Model evaluation gate* as required status checks for `main` (Settings → Branches), so a PR that fails a gate cannot be merged.

Run the same checks locally:

```bash
python -m unittest discover -s tests -p "test_*.py"
python -m evaluation.validate_data --require-deeppcb
python -m evaluation.eval_gate --weights models/serving/detector.pt
```
