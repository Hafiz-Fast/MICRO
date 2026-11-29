# MICRO demo guide: monitoring, drift, retraining and promotion

This guide is for presenting the MLOps loop of the MICRO PCB inspection app.

1. The app runs live on **Vercel**.
2. **Prometheus** and **Grafana** watch it.
3. When the incoming photos change (**drift**), an alert fires.
4. The **retraining pipeline** trains a new candidate model and compares it with the current one.
5. It then either **promotes** the candidate (upgrade, redeploying Vercel) or **rejects** it.
6. A **rollback** command undoes a promotion (downgrade).

All commands are for Windows **PowerShell**, run from `D:\SEVENTH SEMESTER\MICRO`.

| What | Where |
|---|---|
| Live app (UI and API) | https://micro-pcb.vercel.app |
| Drift status (JSON) | https://micro-pcb.vercel.app/api/monitoring/drift |
| Which model is serving | https://micro-pcb.vercel.app/api/model |
| Grafana dashboards | http://localhost:3000 (login: `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` from `.env`; viewing needs no login) |
| Prometheus alerts | http://localhost:9090/alerts |
| MLflow model registry | DagsHub → Hafiz-Fast/MICRO → Experiments / Models |
| Metrics database | Supabase project → Table editor → `micro_requests`, `micro_predictions` |

---

## 1. The ideas in simple words

### What the model does
The detector looks at a photo of a printed circuit board and draws a box around each defect. There are six defect types:
broken track, short circuit, mouse bite, spur, extra copper and pin hole. It learned from the **DeepPCB** dataset.
DeepPCB images are clean, flat-bed scans in pure black and white.

### What "drift" means
A model is only reliable on photos that look like the ones it learned from. **Drift** means the photos arriving now look
different from the training photos. Examples: a phone camera instead of a scanner, blur, sensor noise, dark lighting. The
model was never trained on such photos, so it quietly starts making more mistakes. That is **model degradation**. Nobody
gets an error message; the answers just get worse.

### How the app notices drift
The app can't know whether its answers are right, because nobody labels live photos. It can notice that the *inputs*
look unusual, though.

1. For every photo it measures five simple statistics:
   - brightness
   - contrast
   - how much copper (dark area) there is
   - how many edges there are
   - **gray ratio**: the share of mid-gray pixels
2. It also records what the model answered: the number of defects, and which types.
3. These numbers go into a database (Supabase) together with every request.
4. It compares the **latest 20 requests** with a **reference profile**. The reference profile records what those
   statistics look like on the 1,500 training and test boards.
5. The comparison score is called **PSI** (Population Stability Index). 0 means "looks the same", and bigger means
   "more different".
6. Every statistic has its own **threshold**. It is calibrated so that clean boards almost never cross it: fewer than
   2% of windows at 5 requests, and none at 10 or more. A score above the threshold means **drift**.
7. Scoring starts once **5 requests** have arrived.

The gray ratio is the key signal. DeepPCB scans contain **no** mid-gray pixels at all. Any blurry, noisy or phone photo
contains many. So 5 camera photos are enough to show drift, and in tests that caught it 100% of the time.

### How we *know* drift was detected
You can see it in four places, and they all agree:
1. `GET /api/monitoring/drift` lists each statistic with its PSI, its threshold and a status. The status is `stable`,
   `moderate` or `drift`.
2. The Grafana dashboard: **"Features drifting"** turns red, and the line in **"PSI ÷ threshold"** rises above 1.
3. Prometheus raises the alerts **`MicroInputDrift`** (the photos changed) and **`MicroPredictionDrift`** (the model's
   answers changed). They fire once drift has lasted **1 minute**.
4. The retraining pipeline prints `drift detected: ...` and starts a run.

### What retraining does
Retraining teaches the model the new kind of photo without making it forget the old kind.

1. **New data.** It collects a batch of new photos *with correct labels*, for example camera photos that a person has
   checked. In this project the batch is made by applying the same camera blur and noise to DeepPCB boards whose
   labels are known. It also keeps a separate set of drifted photos the model never trains on, used only for testing.
2. **Fine-tune.** It starts from the current model (the **champion**, v4) and trains a little more on the new photos,
   mixed with an equal number of normal boards so it doesn't forget them. The result is the **challenger**, a new
   version registered in MLflow.
3. **Compare.** Both models take the same exam:
   - On the **drifted test photos**, the challenger should be clearly better.
   - On the fixed **100 clean test boards** (the same "gate" CI uses), the challenger must not be worse than
     production.

### Upgrade and downgrade (promotion and rollback)
- **Promotion (upgrade)** happens only when the challenger passes the clean gate **and** improves drifted mAP50 by at
  least 0.02. The pipeline then:
  - moves the MLflow alias `champion` to the new version, and records the old one as `previous_champion`;
  - saves the new production benchmark;
  - refreshes the drift reference to include the new photos, so they are no longer "unusual";
  - redeploys Vercel with `--vercel`: exports to ONNX, compresses to int8, builds the bundle and runs
    `vercel deploy --prod`.

  After that, `/api/model` shows the new version.
- **Reject**: if either check fails, nothing changes for users. The champion keeps serving, and the challenger is
  tagged `rejected` with the reason. This is the safety net: retraining can never make production worse without
  someone noticing.
- **Rollback (downgrade)**: if a promoted model later causes problems, one command puts the previous champion back
  and redeploys. No retraining is needed, because the old weights and benchmark are cached.

**What happened in our real run (29 Nov 2026).** Challenger v5 improved on drifted photos (mAP50 0.764 → 0.895), but on
clean boards its precision fell (0.926 → 0.726). It raised too many false alarms, so the pipeline **rejected** it, and
v4 kept serving. That is the system working as designed.

---

## 2. Before the demo (do this 30–60 minutes ahead)

This PC has little memory and almost no space on C:. Training crashes when memory runs out.

1. **Free memory.** Stop the containers of other projects (Airflow, Mongo) that start automatically with WSL:
   ```powershell
   wsl -d Ubuntu -- docker ps --format "{{.Names}}"
   wsl -d Ubuntu -- docker stop <names of the non-MICRO containers>
   ```
   Do **not** start `micro-app` (the local PyTorch app): the demo uses Vercel.
2. **Check the logins:**
   ```powershell
   vercel whoami                                   # should print hafiz-fast
   echo $env:MLFLOW_TRACKING_URI                   # https://dagshub.com/Hafiz-Fast/MICRO.mlflow
   ```
3. **Wake the Vercel app** (the first request after idle is a cold start of about 10 s):
   ```powershell
   curl.exe https://micro-pcb.vercel.app/api/health
   ```
4. Optional: **start a retraining run in advance**, because a full run takes about an hour on this PC (see section 5).

---

## 3. Start Prometheus and Grafana (Docker in WSL Ubuntu)

Docker runs only inside the WSL distro **Ubuntu**, which lives on D:. Never use the default `docker-desktop` distro, which is on C:.

**Terminal 1: keep WSL awake.** WSL shuts down after a few idle minutes and takes the containers with it. Leave this
running for the whole demo:
```powershell
wsl -d Ubuntu -- sleep infinity
```

**Terminal 2: start only Prometheus and Grafana.** `--no-deps` stops `micro-app` from starting too:
```powershell
wsl -d Ubuntu -- bash -lc "cd '/mnt/d/SEVENTH SEMESTER/MICRO' && docker compose up -d --no-deps prometheus grafana"
wsl -d Ubuntu -- docker ps --format "{{.Names}}  {{.Status}}"
```
If it says Docker isn't running: `wsl -d Ubuntu -- sudo service docker start`, then run the command again.

**Check that it works:**
- http://localhost:9090/targets: `micro-vercel` (https://micro-pcb.vercel.app/metrics) should be **UP**. `micro-app`
  shows DOWN, which is fine because the local app isn't running.
- http://localhost:3000: open the dashboard **"MICRO – Vercel deployment (Supabase + Prometheus)"**.

**How the pieces connect:**
```
Vercel app ──writes one row per request──▶ Supabase Postgres ◀──SQL── Grafana (traffic, model, photo statistics panels)
     │ /metrics (totals and drift computed from Supabase)
     ▼
Prometheus (scrapes every 30 s, evaluates alert rules) ──▶ Grafana (drift panels, firing alerts)
     │ firing drift alert
     ▼
retraining.pipeline watch ──▶ retrain → compare → promote (redeploy Vercel) or reject
```
Vercel runs many short-lived copies of the app, and none of them keeps counters between requests. That's why every
request is written to Supabase, and why Vercel's `/metrics` reports totals and drift computed from that database.

**Stopping after the demo:**
```powershell
wsl -d Ubuntu -- bash -lc "cd '/mnt/d/SEVENTH SEMESTER/MICRO' && docker compose stop prometheus grafana"
```
Then close terminal 1.

---

## 4. The demo, step by step

**Step 1: the app on normal boards.** Open https://micro-pcb.vercel.app, pick an example board and run the check.
- Point out the defects with their confidence scores.
- Turn on **"Show what the AI looked at"**. This is the Eigen-CAM saliency map.
- Point out the circuit, replacement parts and supplier steps.

**Step 2: everything is green.** Send some normal traffic (each request takes about 10 s):
```powershell
.venv\Scripts\python.exe -m monitoring.simulate_traffic --url https://micro-pcb.vercel.app --requests 5 --drift none
```
Show https://micro-pcb.vercel.app/api/monitoring/drift: every feature is `stable`. On the Grafana dashboard,
"Features drifting" is 0 and every drift line is below 1.

**Step 3: the photos change (drift).** Send blurry, noisy "phone camera" photos:
```powershell
.venv\Scripts\python.exe -m monitoring.simulate_traffic --url https://micro-pcb.vercel.app --requests 6 --drift camera
```
Other modes: `dark` (under-exposed), `blur` (out of focus), `phone` (rotated, rescaled, noisy). You can also upload a
real phone photo of a board in the UI.

The script prints the drift table, and `gray_ratio` shows **drift**: PSI about 2.9 against a threshold of 0.65.
`defects_per_image` usually drifts too, because the model's answers change on these photos.

**Step 4: show that drift was detected.**
- Open `/api/monitoring/drift` in the browser.
- Grafana: "Features drifting" is red, and the `gray_ratio` line is well above 1.
- After about 1 minute, http://localhost:9090/alerts shows `MicroInputDrift` and `MicroPredictionDrift` as
  **FIRING** (`deployment="vercel"`). The Grafana stat "Drift alerts firing" turns red too.

**Step 5: retraining starts from the alert.**
```powershell
.venv\Scripts\python.exe -m retraining.pipeline watch --once --vercel --app-url https://micro-pcb.vercel.app --prometheus-url http://localhost:9090
```
The log shows each step:
`trigger: Prometheus alert firing ...` → `data: 60 new, 40 held out` → `fine-tune epoch 1/1` → `challenger registered: v6` →
`evaluating ...` → `decision: PROMOTE / REJECT`.

**Step 6: the decision.** Open the report `outputs\retraining\<run>\report.md`. It has a table comparing champion and
challenger, and the reasons for the decision. In DagsHub MLflow, show the aliases (`champion`, `challenger`) and the
version tags (`role`, `rejected_because`).
- **PROMOTE:** the log ends with `Vercel: live at https://micro-pcb.vercel.app`, and `/api/model` shows the new version.
- **REJECT:** `champion v4 keeps serving`.

**Step 7: rollback (only after a promotion).**
```powershell
.venv\Scripts\python.exe -m retraining.pipeline rollback --vercel --reason "demo rollback"
.venv\Scripts\python.exe -m retraining.pipeline status --app-url https://micro-pcb.vercel.app
```

---

## 5. Retraining timing, and how to fit it into a demo

On this PC (CPU only) a full run takes about **30 minutes of training plus 30–40 minutes of evaluation**. Options:

- **Shorter run:** fewer images, about 30–45 minutes:
  ```powershell
  .venv\Scripts\python.exe -m retraining.pipeline run --force --vercel --app-url https://micro-pcb.vercel.app --train-images 20 --eval-images 20
  ```
- **Start it before the demo.** In the demo, show the live log and then the finished report. The run from 29 Nov is in
  `outputs\retraining\20261129-154707\report.md` (v5 rejected).
- **If a run crashes after training**, continue it without retraining:
  `... run --resume <run folder name> --vercel --app-url https://micro-pcb.vercel.app`.
- **Memory:** if training dies with `exit code 139` (segmentation fault), memory ran out. Stop the other projects'
  containers, or run `wsl --shutdown`, which also stops Prometheus and Grafana. Then start the run again with `--resume`.

---

## 6. Reset after a demo

The drift window holds the latest 20 requests. It returns to "stable" once 20 normal requests have pushed the
drifted ones out:
```powershell
.venv\Scripts\python.exe -m monitoring.simulate_traffic --url https://micro-pcb.vercel.app --requests 20 --drift none
```
The Prometheus alerts resolve about 1 minute later.

---

## 7. Key numbers to mention

| | |
|---|---|
| Production model | Faster R-CNN ResNet50-FPN v2, MLflow `DeepPCB-FasterRCNN-Detector` v4 (`champion`) |
| Accuracy on the 100-board gate set | mAP50 0.986, F1 0.954 (PyTorch, and the fp32 ONNX export, which matches exactly) |
| Model on Vercel | int8 ONNX, 44 MB: mAP50 0.985, F1 0.931. Accepted to fit Vercel's 500 MB limit. Registered as `DeepPCB-FasterRCNN-Detector-ONNX` v1 |
| Board check on Vercel | about 11 s (CPU) |
| Drift | scored from 5 requests over the latest 20; camera drift caught 100%, false alarms 0% at 10 or more requests |
| Alerts | drift alerts fire after 1 minute; promotion needs the clean gate passed and at least +0.02 drifted mAP50 |
| Last retraining | v5 rejected: drifted mAP50 0.764 → 0.895, but clean F1 0.954 → 0.832 |

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| Grafana or Prometheus page won't open | WSL went to sleep: keep `wsl -d Ubuntu -- sleep infinity` running, then start the containers again (section 3) |
| `micro-vercel` target DOWN | Open https://micro-pcb.vercel.app/api/health once (cold start), then wait 30 s |
| Drift never shows | At least 5 requests must be stored. Check `window_size` in `/api/monitoring/drift`. Use `--drift camera` |
| Drift won't go away | Send 20 normal requests (section 6) |
| Retraining `exit code 139` | Out of memory: see section 5 |
| Vercel deploy step fails in the pipeline | Run `vercel whoami`, then deploy by hand: `.venv\Scripts\python.exe -m deploy.vercel.build`, `cd .vercel-build`, `vercel deploy --prod --scope hafiz-fasts-projects` |
