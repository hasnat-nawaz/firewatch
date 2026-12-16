# FireWatch-PK

**Domain: Earth & Environmental Intelligence.** FireWatch-PK predicts which 5 km forest blocks in northern
Pakistan (Islamabad/Margalla, Swat, Buner, Dir, Muzaffarabad …) are likely to have a **wildfire in the next
3 days**. It also estimates **how big** the fire could be, recommends **where to send K drones**, groups those
blocks into **patrol zones**, and gives a **weekly regional outlook**.

It is a complete MLOps system: a data pipeline → Prefect training pipeline → FastAPI service in Docker,
tested with pytest, Pandera and DeepChecks, and automated with GitHub Actions (CI → training → CD).
CS351 Artificial Intelligence semester project, GIKI.

**Live API:** https://firewatch-api-latest.onrender.com/docs (free plan: the first request after a quiet
period can take ~50 s while it wakes up). **Image:** `ghcr.io/hasnat-nawaz/firewatch-api:latest`.

> **New here, cloning or forking?** Read [`instructions.md`](instructions.md) for step-by-step setup.
> The original brief and design decisions are in [`docs/CONTEXT.md`](docs/CONTEXT.md).

---

## 1. How it fits together

```
 raw data (NASA FIRMS fires, ESA WorldCover, Open-Meteo weather)          [local only, not in git]
        │
 ① DATA PIPELINE  data_pipeline/flow.py  (Prefect flow "firewatch-data-pipeline")
        │  clean fires → forest blocks → features + targets + time split → Pandera checks
        ▼
 data/processed/training_table.parquet   (5.8 M rows: 1 forest block x 1 day)
        │
 ② TRAINING PIPELINE  model_pipeline/flow.py  (Prefect flow "firewatch-training")
        │  classification · regression · recommendation + DBSCAN zones · time series · association rules
        │  → quality gate → models/versions/v… → promote to models/production/ → Discord alert
        ▼
 models/production/   (1.8 MB, committed)  ──►  ③ API  api/main.py (FastAPI)  ──►  Docker image (GHCR)
                                                    tested by pytest + DeepChecks in CI, deployed by CD
```

The two pipelines are separate. The model stage only reads the finished table (`model_pipeline/data.py`).

## 2. Folder layout

| Path | What it is |
|---|---|
| `data_pipeline/` | Stage 1: raw files → training table. `flow.py` is the entry point; `setup_once/` holds the one-time steps |
| `model_pipeline/` | Stage 2: `classify.py`, `regress.py`, `recommend.py` (ranking + DBSCAN), `timeseries.py`, `rules.py`, `registry.py` (versioning), `flow.py` (Prefect) |
| `api/` | FastAPI app (`main.py`), request/response schemas, model loader, minimal web UI (`static/index.html`) |
| `ml_tests/` | DeepChecks suites (own Python 3.11 env) + script that prepares their input |
| `tests/` | `unit/`, `data/`, `ml/`, `api/` pytest suites; `fixtures/sample.parquet` (20k real rows used by CI) |
| `models/production/`, `models/current.json` | The live model the API serves (versions history in `models/versions/`, local only) |
| `reports/` | `experiments.csv` (every run), `latest_metrics.json`, `deepchecks/summary.json` |
| `common/notify.py` | Discord success/failure messages (Prefect hooks) |
| `Dockerfile`, `Dockerfile.train`, `docker-compose.yml` | API image, pipelines image, full stack |
| `.github/workflows/` | `ci.yml`, `train.yml`, `cd.yml` |
| `data/` | Raw and processed data. **Never in git** (≈ 500 MB) |

## 3. The data (stage 1)

Sources: NASA FIRMS VIIRS fires 2012-01-20 → 2026-10-31, ESA WorldCover 2021 (10 m), and Open-Meteo ERA5 daily
weather for 25 points (CC BY 4.0). Steps: unzip FIRMS *(one-time)* → forest share per 0.05° block from
WorldCover *(one-time)* → load weather *(downloaded once; takes ~5 h, never re-run inside the flow)* → clean fires
(box, no low confidence, vegetation only, Pakistan local date, forest blocks only) → build the table → Pandera
checks → save the table, a 20k-row sample, `data/processed/pipeline_report.json` (every count) and the summary below.

The table has 36 features: weather today, 7/30-day weather history, fire history in the block, neighbour fires,
same-season fire history from earlier years only, calendar, K-Means `block_type` and 6 PCA weather components.
It has 3 targets: `fire_tomorrow`, `fire_next_3d` and `frp_next_3d`. Features only use days ≤ t, and K-Means and
PCA are fit on train years only. The split is by time: **train** 2012–2021, **val** 2022–2023, **test** 2024–Oct 2026.

<!-- TABLE_SUMMARY_START -->
_Auto-written by the data pipeline on 2026-12-14. Full numbers: `data/processed/pipeline_report.json`._

- **Rows:** 5,822,046 (= 1086 forest blocks x 5,361 days)
- **Columns:** 42 = 3 id columns + 36 features + 3 targets
- **Dates:** 2012-02-18 to 2026-10-28
- **File size:** 165.3 MB parquet (777.3 MB in memory)
- **Fire detections used:** 32,463 (from 44,767 raw)
- **Block types (K-Means, k=4 + quiet):** type 0: 215 blocks, type 1: 316 blocks, type 2: 294 blocks, type 3: 185 blocks, type 4: 76 blocks
- **PCA:** 6 components keep 90.1% of the weather variance
- **Empty values:** only in `seasonal_years_with_fire`, `seasonal_fire_days_avg` (no earlier year available yet, mostly 2012)

| Split | Dates | Rows | fire_tomorrow = 1 | fire_next_3d = 1 | median FRP when fire (MW) |
|---|---|---|---|---|---|
| train | 2012-02-18 to 2021-12-28 | 3,911,772 | 9,135 (0.234%) | 23,890 (0.611%) | 3.5 |
| val | 2022-01-01 to 2023-12-28 | 789,522 | 2,266 (0.287%) | 5,877 (0.744%) | 3.72 |
| test | 2024-01-01 to 2026-10-28 | 1,120,752 | 4,217 (0.376%) | 11,008 (0.982%) | 3.86 |
<!-- TABLE_SUMMARY_END -->

## 4. ML tasks and results (stage 2)

Every run is logged in [`reports/experiments.csv`](reports/experiments.csv). Latest full numbers are in
[`reports/latest_metrics.json`](reports/latest_metrics.json) and `models/current.json`.

| Task | Method (baseline → improved) | Result on test (2024–2026) |
|---|---|---|
| **Classification** (fire in next 3 days) | recent-fire rule → logistic regression → random forest → **LightGBM** (+ isotonic calibration, F1-tuned threshold) | **PR-AUC 0.130** (fire rate 0.98%, so ~13x better than chance), ROC-AUC 0.88, F1 0.22, recall 23% at 20% precision |
| **Regression** (fire size, hurdle model) | median → Ridge → **LightGBM** on log1p(FRP) | MAE 0.70 (log), R² 0.12 |
| **Recommendation** (top-10 blocks per day) | random → historically fire-prone → **risk x expected FRP** | hit rate **7.9%** vs 3.8% vs 0.9%; covers 12% of fire power vs 3.4% vs 0.8% |
| **Clustering** | K-Means block types (data stage); **DBSCAN** patrol zones (haversine, 8 km) | 4 K-Means types (silhouette 0.23) + 1 type for never-burned blocks; ~6 zones per day for 10 blocks |
| **Dimensionality reduction** | PCA on 14 weather columns | 6 components keep 90% of variance; adding them did **not** help (val PR-AUC 0.151 vs 0.152) |
| **Time series** (weekly fire count) | seasonal naive → **SARIMAX + yearly Fourier terms** | MASE 0.89 vs 1.31 (1 week ahead) |
| **Association rules** | FP-Growth on yes/no conditions | top rule: *recent fire in block + low humidity + spring-burner block → fire*, lift 4.5 |

**Observations**
- **Best model:** LightGBM without the seasonal-history features (val PR-AUC 0.160). Seasonal features did not
  add signal beyond recent fires and the block type.
- **Accuracy is misleading:** "never fire" scores 99% accuracy, so we use PR-AUC, recall at a fixed precision,
  F1 and Brier score.
- **Over/under-fitting:** random forest has the biggest train–val gap (0.23 → 0.16). LightGBM's gap is smaller.
  Logistic regression underfits (0.09 train / 0.13 val). Test < val (0.13 vs 0.16) shows some drift over time,
  which DeepChecks also flags.
- **Data quality:** 17% of raw detections removed (7% low confidence, 10% non-vegetation), 4.6k crop/plains fires
  removed by the forest filter, and the weather is coarse (25 points), so mountain blocks share valley weather.
- **Reliability (Prefect):** file-reading steps retry 3x; any failure marks the run Failed and sends a Discord
  alert (tested by hiding `weather.parquet`). A model is only promoted if it passes the quality gate. A fixed
  seed makes retraining give the same numbers.
- **Speed (CI/CD):** one push runs everything in about 6 minutes with no manual steps: CI 2m 45s (tests 1m 2s,
  DeepChecks 1m 38s), Train 1m 21s, CD 2m 53s (first, uncached build 2m 5s). pip and Docker layer caches make
  repeat runs faster. The API image is 231 MB compressed.

## 5. API

The model is loaded once at startup, and the API never trains. A web dashboard is served at **`/`** with
two pages on one map: **Patrol & Risk** (every 5 km block coloured by risk, red block grid, blue weather grid,
gray non-forest blocks, numbered drone blocks, block inspector) and **Insights** (blocks coloured by K-Means type,
weekly outlook for the whole area, fire rules, model card, FIRMS CSV zoning). Interactive docs are at **`/docs`**. Every request is logged as JSON, with its time in the
`X-Process-Time-ms` header.

| Endpoint | Input | Output |
|---|---|---|
| `GET /health`, `GET /model-info` | – | status, model version, metrics, features, dates |
| `POST /predict/risk` | JSON `{cell_id}` or `{lat, lon}` (+ optional `date`), **or** `{features: {...}}` (numeric) | risk score, level, alert, expected fire size, matching rules |
| `POST /predict/intensity` | numeric `features` | fire size if fire, expected size |
| `POST /zones/from-csv` | **file upload**: a FIRMS CSV | cleaning counts, DBSCAN zones as GeoJSON |
| `POST /recommend/patrol` | `n_drones`, optional `date`, `base_lat/lon`, `range_km` | ranked blocks, zones, visit order |
| `GET /forecast/weekly?weeks=4` | – | weekly fire count with an 80% range |
| `GET /rules?min_lift=2` | – | association rules |
| `GET /map/blocks` | optional `date` | every 5 km block in the box (forest blocks with risk, non-forest marked) and the 25 weather cells, for the dashboard map |

The API scores the last 60 days of the data (**2026-08-30 to 2026-10-28**). Leave `date` out to use the latest
day; a date outside this window returns 404. In `/docs`, replace Swagger's example body with e.g.
`{"n_drones": 5}`. A live daily feed is future work (section 10).

## 6. Run it

All commands are for PowerShell, run from the repo root. Full setup (first time, forks, secrets, deploy) is
in [`instructions.md`](instructions.md).

**Only use the API (Docker, nothing else needed)**
```powershell
docker run -p 8000:8000 ghcr.io/hasnat-nawaz/firewatch-api:latest
```
Then open http://127.0.0.1:8000/docs. To build it yourself instead: `docker build -t firewatch-api .` then `docker run -p 8000:8000 firewatch-api`.

**Whole stack in containers** (API + Prefect server + Postgres; bonus)
```powershell
docker compose up -d --build
```
API at :8000, Prefect UI at :4200. Retrain inside a container: `docker compose --profile train run --rm trainer`.
Run DeepChecks: `docker compose --profile checks run --rm deepchecks`.

**Local Python (to develop or re-run the pipelines)**
```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements-dev.txt
```
```powershell
uvicorn api.main:app --reload
```

## 7. Replicate everything from the raw data

You need the raw files in `data/raw/`. Where to get them is in [`instructions.md`](instructions.md#3-get-the-data-only-to-rebuild-the-table-or-retrain).

| Step | Command | Time |
|---|---|---|
| 1. Build the training table (one-time steps skipped if done) | `python -m data_pipeline.flow` | ~30 s (+10 s first time) |
| 2. Train all models, gate, version, promote | `python -m model_pipeline.flow` | ~2.5 min |
| 1+2 in one go | `python -m model_pipeline.flow --rebuild-data` | ~3 min |
| Quick training check on the 20k sample (no promotion, writes `reports/latest_metrics_sample.json`) | `python -m model_pipeline.flow --sample` | ~15 s |
| Weather download (only if `weather.parquet` is lost) | `python -m data_pipeline.setup_once.download_weather` | ~5 h |
| Optional full CSV of the table (1.4 GB) | `python -m data_pipeline.flow --csv` | +25 s |

Results land in `models/production/`, `reports/experiments.csv` and `reports/latest_metrics.json`. To see runs
in the Prefect dashboard, start a server (`docker compose up -d` or `prefect server start`), set
`$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"` in the same window, run the flow, then open
http://127.0.0.1:4200. Put `DISCORD_WEBHOOK_URL` in `.env` (copy `.env.example`) to get the alerts.

## 8. Testing

| Layer | Tool | Command |
|---|---|---|
| Code checks | ruff | `ruff check .` |
| Unit tests: cleaning, grid, features, no leakage, flow wiring | pytest | `pytest tests/unit` |
| Data validation: schema, ranges, split dates, target logic | Pandera | `python -m data_pipeline.validate tests/fixtures/sample.parquet` |
| ML tests: shape, minimum PR-AUC, worse weather → higher risk, zones | pytest | `pytest tests/ml` |
| API tests: every endpoint, upload, errors | pytest + TestClient | `pytest tests/api` |
| Data integrity, drift, model performance | **DeepChecks** | `python -m ml_tests.make_input`, then `docker compose --profile checks run --rm deepchecks` |

DeepChecks runs in its own Python 3.11 environment, because it does not support Python 3.14 or pandas 3 yet.
It reads a file of features, labels and model probabilities, so it never loads the models. It fails on
critical problems (mixed types, duplicates, label drift, new categories, or PR-AUC below the minimum). Normal
time drift (2012–21 vs 2024–26) is reported but not blocking: see `reports/deepchecks/summary.json`.

## 9. CI/CD (GitHub Actions)

| Workflow | When | What |
|---|---|---|
| `ci.yml` | every push / PR | no files > 10 MB → ruff → unit → Pandera → data → ML → API tests → **DeepChecks** job (blocks CD if it fails) |
| `train.yml` | model code changes, every Monday, or manual | runs the Prefect training flow on the sample and uploads the model + metrics (the training trigger) |
| `cd.yml` | after CI passes on `main` | Buildx build with layer cache → container smoke test (`/health`, `/recommend/patrol`) → push to **GHCR** → Render deploy hook (if the secret is set) |

The full data never goes to GitHub: CI uses the 20k-row sample and the committed production model.

## 10. Limitations and future work

**Limitations:** weather is coarse (~25–50 km); there is no terrain layer; human-caused fires can't be predicted
from weather; clouds and smoke hide fires; VIIRS passes only about twice a day; association-rule support is
distorted by sampling; the API serves fixed recent days, not live data; the free Render plan sleeps when idle.

**Future work:** a daily Prefect flow pulling live FIRMS (NOAA-20/21) and Open-Meteo forecast data; elevation
and slope features; SHAP explanations; probability maps on a dashboard.

**Credits:** NASA FIRMS, ESA WorldCover 2021, and Open-Meteo (ERA5, CC BY 4.0).

**Troubleshooting:** on Windows, a `ConnectionResetError` printed *after* "Finished in state Completed" is just
Python closing its connection to the Prefect server, and is harmless.
