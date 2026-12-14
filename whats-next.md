# FireWatch-PK: project specification and what's next

This file is a self-contained spec. A developer (or their LLM) should be able to read only this file and
continue the project. For the full original design notes, see `docs/CONTEXT.md`. For run commands, see `README.md`.

---

## 1. Goal

Predict which **5 km forest blocks in northern Pakistan** are likely to have a **wildfire tomorrow and in the
next 3 days**, estimate **how big** the fire will be, and **recommend which zones K drones should patrol**.
It is served as a tested, containerized, automated ML system (FastAPI, Prefect, GitHub Actions, Docker, DeepChecks).

This is a university ML-engineering project (CS351). Domain: **Earth & Environmental Intelligence**.

### What gets graded (must all exist at the end)
1. ML models served with **FastAPI**: JSON input, a **file upload** endpoint, numeric features, models loaded
   once at startup, logging.
2. **CI/CD with GitHub Actions**: lint, unit + ML tests, data validation, training trigger, Docker image build,
   deployment.
3. **Prefect** orchestration: ingest, features, train, evaluate, save/version the model, with **retries** and
   **success/failure notifications** (Discord).
4. **Automated ML testing** with **DeepChecks** (or Evidently): data integrity, drift and model performance,
   run in CI before deploy.
5. **Docker**: an optimized Dockerfile for the API. docker-compose is a bonus.
6. **Experiments**: several runs with logged metrics, baseline vs improved, and written observations.
7. **Several ML task types** in one workflow: classification, regression, clustering, recommendation,
   dimensionality reduction (plus time series and association rules if there is time).
8. A **report** with: intro, experiments, architecture diagram, containerization, CI/CD, Prefect flow,
   methodology diagram, observations, limitations, future work.

---

## 2. Fixed decisions (do not change without a strong reason)

| Topic | Decision |
|---|---|
| Study box | lon 71.8–73.8, lat 33.4–35.3 (Islamabad/Margalla, Swat, Buner, Dir, Muzaffarabad …) |
| Fire block | 0.05° cell (~5 km). `cell_id = f"{floor(round(lat/0.05,6))}_{floor(round(lon/0.05,6))}"` |
| Forest filter | ESA WorldCover 2021, classes 10/20/30. Block is forest if `forest_frac > 0.5` (1,086 blocks) |
| Fires | NASA FIRMS VIIRS S-NPP 375 m, 2012-01-20 to 2026-10-31. Drop confidence `l`, keep `type 0` |
| Dates | All days are **Pakistan local dates** (UTC+5). Night satellite passes move to the next day |
| Weather | Open-Meteo ERA5 archive, 25 points (0.5° grid), nearest point per block. CC BY 4.0, credit it |
| Split | By time only. train 2012–2021, val 2022–2023, test 2024–Oct 2026 |
| Main model | LightGBM (fallback XGBoost). Handles NaN natively |
| Metrics | PR-AUC, recall at fixed precision, F1 at tuned threshold, Brier. **Never accuracy** (~99.7% negatives) |
| Live data (later) | FIRMS API with NOAA-20/21 NRT (S-NPP stopped Nov 2026). Key in `.env` as `FIRMS_MAP_KEY` |
| Docker image | Code + model files + small tables only. Never the raw data or the full training table |

---

## 3. Architecture (two stages + serving)

```
STAGE 1  data_pipeline/   (DONE)
  raw FIRMS + WorldCover + weather
    -> clean fires, forest blocks, features, targets, split
    -> data/processed/training_table.parquet  (+ transforms/)

STAGE 2  model_pipeline/  (TODO)  reads ONLY the training table (model_pipeline/data.py)
    -> classification (risk)  +  regression (fire size)
    -> recommendation (rank blocks)  ->  DBSCAN (patrol zones)
    -> evaluate, gate, save to models/v{timestamp}/, update models/current.json

SERVING  api/  (TODO)
  FastAPI loads models/current.json at startup; daily Prefect flow builds today's features from live data
```

Rule: the model stage never reads `data/raw/` and never imports data-pipeline internals.
It only uses `data/processed/training_table.parquet` and `data/processed/transforms/`.

---

## 4. Done so far

| # | Step | Where | Result |
|---|---|---|---|
| 1 | Download fires (FIRMS zip) | `data/raw/firms/` | 44,767 detections |
| 2 | Download WorldCover tiles N33E069, N33E072 | `data/raw/worldcover/` | 2 x 150 MB |
| 3 | Download weather (one-time, ~5 h, resumable) | `data_pipeline/setup_once/download_weather.py` | `weather.parquet`, 134,975 rows |
| 4 | Forest share per block (one-time) | `data_pipeline/setup_once/build_cells.py` | `cells.parquet`, 1,520 blocks, 1,086 forest |
| 5 | Clean fires | `data_pipeline/fires.py` | 37,046 clean, 32,463 in forest blocks |
| 6 | Build training table | `data_pipeline/features.py` | 5,822,046 rows x 42 columns |
| 7 | K-Means block types + weather PCA (fit on train only) | `data_pipeline/transforms.py` | 4 clusters + "quiet"; 6 PCA comps = 90% variance |
| 8 | Pandera schemas for all tables | `data_pipeline/validate.py` | run fails on bad data |
| 9 | Prefect flow with retries + Discord hooks | `data_pipeline/flow.py`, `common/notify.py` | `python -m data_pipeline.flow`, ~30 s |
| 10 | 20k-row sample for CI | `tests/fixtures/sample.parquet` | fire rows boosted to ~10% |
| 11 | Tests (19) | `tests/unit`, `tests/data` | cleaning, leakage, splits, end-to-end build |
| 12 | CI workflow | `.github/workflows/ci.yml` | ruff, pytest, Pandera on sample, no files > 10 MB |
| 13 | Independent check of 600 random rows | (one-off script) | 0 mismatches |

### The training table (input to everything next)

One row = one forest block on one day. `data/processed/training_table.parquet`.

- **IDs (not features):** `cell_id`, `date`, `split`
- **Features (36):** block (`lat`, `lon`, `forest_frac`, `block_type`); 8 weather-today columns; weather history
  (`rain_7d`, `rain_30d`, `days_since_rain`, `tmax_7d_mean`, `rh_min_7d_mean`, `vpd_7d_mean`); fire history
  (`fires_1d`, `fires_7d`, `fires_30d`, `days_since_fire` (capped at 3650), `frp_7d`); `nbr_fires_7d`;
  seasonal (`seasonal_years_with_fire`, `seasonal_fire_days_avg`, `seasonal_years_available`; NaN in the
  first year); calendar (`month`, `doy_sin`, `doy_cos`); `pca_1..pca_6`
- **Targets:** `fire_tomorrow` (0/1), `fire_next_3d` (0/1), `frp_next_3d` (MW, 0 if no fire)
- **No leakage:** features use days ≤ t; targets use days t+1..t+3; seasonal uses earlier years only; the last
  3 days of train and val are dropped; K-Means and PCA are fit on train days only.

| Split | Rows | fire_tomorrow | fire_next_3d |
|---|---|---|---|
| train | 3,911,772 | 0.234% | 0.611% |
| val | 789,522 | 0.287% | 0.744% |
| test | 1,120,752 | 0.376% | 0.982% |

Load it with `from model_pipeline.data import load_split; df = load_split("train")`
(`sample=True` reads the small fixture instead).

---

## 5. What's left (in order)

Priority: **P0** must have, **P1** should have, **P2** cut first if time runs out.

### Step 0: Python version check (P0, do first)
- The local machine and CI use Python 3.14. Check that `lightgbm`, `deepchecks` and `shap` install and import
  on 3.14. If not, move the whole project to Python 3.12 (venv, CI, Docker) and re-pin `requirements.txt`.
- Pin DeepChecks early; it often clashes with pandas/numpy versions. Use Evidently if it won't install.

### Step 1: Classification, the fire-risk model (P0)
- Files: `model_pipeline/classify.py`.
- Train on `train`, tune and calibrate on `val`, report on `test`. Never use a random split.
- Negatives are huge: keep all positives plus ~10% of negatives for training, with class weights.
  **Always evaluate on the full val/test.**
- Runs: logistic regression (baseline) -> Random Forest -> **LightGBM**; with vs without seasonal features;
  with vs without PCA columns; target `fire_tomorrow` vs `fire_next_3d` (keep the better one by PR-AUC,
  report both).
- Calibrate probabilities on val (isotonic or Platt) and tune the decision threshold on val.
- Output: `risk_score` per block-day. Metrics: PR-AUC, recall at fixed precision, F1, Brier.
- Done when: LightGBM beats the baseline on val PR-AUC and the test numbers are logged.

### Step 2: Experiment log (P0)
- One results file (`models/experiments.csv` or JSON): run id, model, features, target, split, metrics, time.
- Every training run appends to it. The report's experiment section is built from this file.

### Step 3: Regression, fire size (P1)
- `model_pipeline/regress.py`. Hurdle model: LightGBM regressor on `log1p(frp_next_3d)`, trained only on rows
  where `fire_next_3d == 1`. `expected_frp = risk_score x predicted_frp_if_fire`.
- Baselines: median -> Ridge -> LightGBM. Metrics: MAE, RMSE, R² (expect a modest R²).

### Step 4: Recommendation + patrol zones (P1)
- `model_pipeline/recommend.py`: `priority = risk_score x expected_frp`; take the top K blocks per day.
- `model_pipeline/cluster.py`: DBSCAN on those block centres (haversine, `eps = 8/6371` rad, `min_samples=2`)
  -> patrol zones.
- Baselines: random K blocks; "historically most fire-prone" K blocks.
- Metrics: hit rate at K on test days (share of recommended blocks that burned within 3 days), share of
  total FRP covered.
- Note: K-Means `block_type` and PCA already exist in the table (data stage); just report on them.

### Step 5: Save, version, gate (P0)
- Save to `models/v{timestamp}/`: model files, `metrics.json`, copy of `data/processed/transforms/`, small serving
  tables (`cells.parquet`, recent features).
- Update `models/current.json` only if the new model is **not worse** than the current one on val PR-AUC.

### Step 6: Training Prefect flow (P0)
- `model_pipeline/flow.py`: train -> evaluate -> gate -> save -> notify (reuse `common/notify.py` hooks,
  retries on IO steps). Weekly schedule (local). It can call the data pipeline flow first.

### Step 7: FastAPI service (P0)
- Folder `api/`: `main.py`, `schemas.py` (Pydantic on every endpoint), lifespan hook loads `models/current.json`
  once, request-latency middleware, JSON logging. Never trains on a request.

| Endpoint | Input | Output |
|---|---|---|
| `GET /health`, `GET /model-info` | – | status, model version, metrics |
| `POST /predict/risk` | JSON: `cell_id` or lat/lon + date, or the raw feature values | `risk_score`, risk level |
| `POST /predict/intensity` | numeric features | expected FRP |
| `POST /zones/from-csv` | **file upload**: a FIRMS CSV | cleaned rows, counts, DBSCAN zones as GeoJSON |
| `POST /recommend/patrol` | date, `n_drones`, base location, `range_km` | ranked blocks and zones |
| `GET /forecast/weekly` (P2) | weeks | regional fire-count forecast |
| `GET /rules` (P2) | min_lift | association rules |

- `/zones/from-csv` should reuse `data_pipeline.fires.clean_fires` (same cleaning as training).

### Step 8: Tests (P0)
- `tests/ml/`: model loads and returns the right shape; minimum PR-AUC on the fixture; directional check
  (hotter + drier never lowers risk).
- `tests/api/`: FastAPI `TestClient` for every endpoint, including the file upload.
- **DeepChecks** suites on the fixture: data integrity, train-test drift, model evaluation. A failed check sets a
  non-zero exit code. Drift demos for the report: 2012–2016 vs 2024–2026 weather; an unfiltered crop-burning
  file must be blocked; a bad-schema file must fail.

### Step 9: Docker (P0)
- Multi-stage `Dockerfile`, slim Python base, non-root user, `HEALTHCHECK` on `/health`, `.dockerignore` that
  excludes `data/`, `.venv/`, tests. Record the image size before and after optimizing.
- Bonus (P2): `docker-compose.yml` with API + Prefect server (+ database).

### Step 10: CI/CD (P0)
- Extend `ci.yml`: add `tests/ml`, `tests/api`, DeepChecks.
- `train.yml`: on changes to `model_pipeline/**`, weekly, or manual; runs the training flow **on the fixture**
  and uploads the artifacts.
- `cd.yml`: on `main`, Docker Buildx with cache -> push to GHCR -> deploy (Render or Hugging Face Spaces free
  tier) -> smoke-test `/health`.
- GitHub secrets: `FIRMS_MAP_KEY`, `DISCORD_WEBHOOK_URL`. Record workflow times before/after caching (report).

### Step 11: Daily live flow (P1)
- Prefect flow: pull the last 1–2 days from the FIRMS API (NOAA-20/21 NRT) and recent weather from the
  Open-Meteo **forecast** API (`past_days` for the 30-day windows; 25 calls; check variable names match),
  build today's row for every forest block **with the same feature code**, predict, save
  `latest_predictions.parquet` + patrol plan.

### Step 12: Extras (P2, cut in this order if late: MLP, time series, association rules)
- SHAP on ~20k rows; small `MLPClassifier` comparison; weekly fire-count forecast (seasonal naive vs SARIMA or
  Prophet, MAE/MASE); FP-Growth association rules (report lift and confidence).

### Step 13: Report (P0)
- Sections listed in section 1. Case study: the late-May 2026 Margalla fires (in the test set).
- Limitations to state: ~25–50 km weather (mountain blocks share valley weather), no terrain layer, human
  ignition is unpredictable, clouds/smoke hide fires, VIIRS passes ~twice a day, S-NPP training vs NOAA-20/21
  live data, ERA5 vs forecast weather shift.
- Credits: NASA FIRMS, ESA WorldCover, Open-Meteo (CC BY 4.0).

---

## 6. Rules for whoever continues

- Keep the stage boundary: model code reads only the training table.
- Code style: 2–3 lines at the top of each file saying what it does, one comment line above each function, few
  other comments.
- Use pathlib (the main developer is on Windows/PowerShell). Use float32/int8 and parquet for big tables.
- Never commit `data/` or `.env`. CI must only use `tests/fixtures/sample.parquet`.
- Never run `download_weather.py` again unless `weather.parquet` is lost.
- Update `README.md` and this file (move items from section 5 to section 4) after every finished step.
