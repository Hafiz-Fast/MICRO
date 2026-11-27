How the Modules Connect: Module 1 operates as a standalone computer-vision inspection pipeline that detects 6 classes of bare-board fabrication defects using Faster R-CNN. Modules 2, 3, and 4 form a sequential engineering and supply-chain pipeline: Module 2 parses and cross-validates the BOM (bom.csv) and KiCad netlist (board.net) to extract each component's footprint and pin-to-net connectivity; Module 3 consumes a selected component's footprint and pinout from Module 2 alongside operating requirements to filter catalog MOSFETs by package, pinout, and electrical limits with datasheet evidence; and Module 4 takes the eligible candidates from Module 3 and ranks them across timestamped supplier quotes by normalized price, stock, and electrical trade-offs. All four modules are served together through a unified FastAPI backend and web UI (see "Web app" below).


## Web app (FastAPI backend + UI)

One FastAPI service serves the REST API and the browser UI for all four modules. The UI is plain HTML/JS in `app/static`, so it needs no separate frontend build.

The UI asks for one thing: a photo of a bare board. `POST /api/analyze` (`app/report.py`) then runs the whole chain on the server: Module 1 detects defects, the image-to-circuit engine estimates the BOM and netlist from the copper pattern, Module 2 builds the circuit map, Module 3 finds replacements for every transistor and Module 4 ranks suppliers for each one. The response includes plain-language explanations. The browser shows the results one step at a time (faults → circuit → parts → where to buy → summary). Technical tables are hidden behind "details" toggles.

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
| 1. Defect detection | `POST /api/detect` (image file, `score_threshold`) · `GET /api/samples` |
| 2. Circuit map | `POST /api/designs` (BOM + netlist upload) · `GET /api/designs/{id}/circuit` |
| 3. Replacements | `POST /api/designs/{id}/recommendations` |
| 4. Supplier ranking | `POST /api/designs/{id}/ranking` |

Design `default` is the board in `data/inputs`. For deployment, build `Dockerfile.api` (see its header for the two ways to provide the weights). Set `DETECTOR_WEIGHTS` to serve a different exported model; MobileNet (registry v3) is much faster on CPU.
