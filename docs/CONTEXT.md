# FireWatch-PK: project context for Claude Code

Read this whole file before writing any code. It replaces the older PROJECT_CONTEXT.md, which is out of date (wrong box, wrong column names, wrong live satellite, only one target).

Suggested: copy this file to the repo root as `CLAUDE.md` so Claude Code loads it every session.

---

## 0. Read first

- **Student:** Yahya (BS CS, GIKI). Course: CS351 Artificial Intelligence, instructor Dr. Ali Imran Sandhu.
- **Deadline: Friday 18 December 2026.** Today is Monday 14 December. About 4 working days. Prefer simple, working, tested code over impressive code. If a request grows past the deadline, say so honestly and cut scope.
- **Machine:** Yahya works on Windows (PowerShell). Use `pathlib` for paths, no bash-only commands in scripts. Ask whether Docker Desktop is installed before relying on it.
- **Domain (must appear in the report intro):** Earth & Environmental Intelligence.
- **How to start:** look at what already exists in the repo and in `data/`, then continue from section 12 (status). Only ask Yahya for things you cannot find on disk.

### How to talk to Yahya
- English only, easy words, short paragraphs.
- Explain every library function or term the first time it appears, even small ones.
- Code should look human-written, with minimal comments.
- Give honest pushback on scope. Do not silently add features.
- Address him as "Yahya".

---

## 1. What FireWatch-PK is

FireWatch-PK predicts which 5 km forest blocks in northern Pakistan are likely to have a wildfire in the **next day and the next 3 days**, estimates how big the fire will be, and recommends which zones K drones should patrol. It is served through a containerized, tested, automated MLOps pipeline (FastAPI, GitHub Actions, Prefect, DeepChecks, Docker).

The idea came from a friend ("FireWatch-PK"). The drone angle also fits Yahya's drone team.

---

## 2. What the assignment requires (this is what gets graded)

Source: `CS351_Project_Statement_ML_Engineering.pdf`.

1. **ML models served with FastAPI.** Real-time predictions. Endpoints must handle **JSON**, **file uploads** and **numeric features**. Load models once at startup. Logging. Clean structure.
2. **CI/CD with GitHub Actions.** Code checks, unit tests and ML tests, data validation, model training trigger, container image build, deployment.
3. **Prefect orchestration.** Data ingestion, feature engineering, training, evaluation, saving and versioning the model. Needs **error handling, retries, and success/failure notifications** (Discord, email or Slack).
4. **Automated ML testing** with DeepChecks (or an equivalent such as Evidently): data integrity, drift, performance validation. Must run in CI before deploy.
5. **Docker.** Dockerfile for the FastAPI service, an optimized image, services in containers. Bonus: docker-compose for API + Prefect + database.
6. **Experiments.** Several runs, logged metrics (accuracy, RMSE, F1 and so on), baseline vs improved, plus written observations on: best model, data quality issues, over/underfitting, deployment speed gains from CI/CD, reliability gains from Prefect.
7. **Multiple ML task types in one workflow:** classification, regression, dimensionality reduction, recommendation, time series, clustering, association. The statement says "multiple", not "all seven", but each one has a real use here (section 8).

**Deliverables:** GitHub repo (FastAPI app, Prefect flow, Dockerfile, training scripts, tests, GitHub Actions workflow) and a report: introduction and problem, experiments and comparison, system architecture diagram, containerization workflow, CI/CD explanation, Prefect flow, methodology flow diagram, observations, limitations, future work.

A frontend is **not** required. FastAPI `/docs` is enough. A Streamlit page is an optional extra only.

---

## 3. Decisions already made (do not re-open these)

| Topic | Decision |
|---|---|
| Study box | West 71.8, East 73.8, South 33.4, North 35.3 (extended north to include Swat, Buner, Shangla, Dir, Malakand, Muzaffarabad). Plains (Rawalpindi, Taxila, Attock, Mardan, Swabi, Nowshera) are removed later by the forest filter. |
| Fire block | 0.05 degree cells, about 5 km. Box has 40 columns x 38 rows = 1,520 blocks before the forest filter. |
| Forest filter | ESA WorldCover 2021 v200. Keep classes 10 (tree), 20 (shrub), 30 (grass). A block counts as forest when `forest_frac > 0.5`. Removes crop burning on plains. |
| Weather source | Open-Meteo archive (ERA5, about 25 km native resolution). Free, no key, **CC BY 4.0, credit it in the report**. |
| Weather grid | 5 x 5 = 25 points, 0.5 degree apart (about 50 km). Each fire block uses the **nearest** point. No averaging. Already downloaded. |
| Known weather limitation | Mountain blocks share valley weather (about 6 C drop per 1,000 m). State this as a limitation in the report. Not fixing it before the deadline. |
| Terrain layer | **Skipped** (no elevation or slope), for lack of time. |
| Targets | Two classification targets, `fire_tomorrow` and `fire_next_3d`, plus one regression target `frp_next_3d`. All three go in the table. Train on both classification targets and keep the better one by PR-AUC, report both. |
| Main model | LightGBM (fall back to XGBoost if install problems). It accepts empty values natively. |
| Seasonal history feature | Included (section 5.4). |
| Live satellite | **VIIRS NOAA-20 / NOAA-21 NRT.** Suomi NPP stopped producing new data on 2 Nov 2026, so do not use `VIIRS_SNPP_NRT` for the live API. MODIS Terra ended 1 Dec 2026 (not used). |
| MAP_KEY | Obtained and working. 5,000 transactions per 10 minutes. Used only for the live daily API. Stored in `.env` as `FIRMS_MAP_KEY`, and as GitHub secret `FIRMS_MAP_KEY`. `.env` and `data/` must be in `.gitignore`. |
| Docker image | Holds code + model files + small tables only. **Never** the big training data, WorldCover or the full panel. |
| Training | Local, using local data. Weekly Prefect flow. The API never retrains on a request. |

---

## 4. Data

### 4.1 What already exists
| File | Status | Notes |
|---|---|---|
| `data/raw/firms/fire_archive_SV-C2_863323.csv` | Done | 44,645 rows, 2012-01-20 to 2026-08-30. Science-quality VIIRS S-NPP. |
| `data/raw/firms/fire_nrt_SV-C2_863323.csv` | Done | 122 rows, 2026-09-03 to 2026-10-31. Near-real-time. **No `type` column.** |
| `data/processed/weather.parquet` | Done | 134,975 rows = 25 points x 5,399 days. No empty values, no duplicates. Do **not** re-download. |
| `weather.py` | Done, working | Resumable downloader. Do not run it again unless the parquet is lost. It is slow because of Open-Meteo quotas. Keep it in `src/data/` for the report. |
| ESA WorldCover tiles | **Check `data/raw/worldcover/`.** If missing, Yahya must download them. | See 4.4. |
| `firms.py`, `make_fake_firms.py` | Drafts | `firms.py` needs the fixes in 4.2. Delete `fake_firms.csv` from `data/raw/firms/` if it exists, because `load_fires` reads every CSV in that folder. |

Every point in the FIRMS files is inside the box. The data covers 2012-01-20 to 2026-10-31 (there is a gap from 2026-08-31 to 2026-09-02 between archive and NRT, ignore it).

### 4.2 FIRMS columns and cleaning
Real columns: `latitude, longitude, brightness, scan, track, acq_date, acq_time, satellite, instrument, confidence, version, bright_t31, frp, daynight, type`. (NOT `bright_ti4/ti5`, those are in the live API / other products.)
- `confidence` is a letter: `l` low, `n` nominal, `h` high. Archive has about 3,214 `l`.
- `type`: keep only `0` (vegetation fire). NRT file has no `type`, so assume 0.
- `acq_date` and `acq_time` (HHMM) are in **UTC**.

Cleaning steps (log the count after each step, it is report material):
1. Keep points inside the box.
2. Drop `confidence == 'l'`.
3. Keep `type == 0` (or assign 0 when the column is missing).
4. Keep columns `latitude, longitude, acq_date, acq_time, confidence, frp, type`.
5. Build `local_date`: combine `acq_date` and `acq_time` as UTC, add 5 hours (Asia/Karachi), take the date. **Important:** the night pass at about 01:30 local time is stamped with the previous UTC date, and the weather table uses Asia/Karachi days. Without this, night fires land on the wrong day.
6. Build `cell_id`.
7. Drop fires whose block is not forest (after the grid step).

Reference numbers from the real archive: after dropping `l` and keeping type 0 there are 37,046 points. A crude hill/plains split gave about 26,800 hill and 10,200 plains. About 13,564 fire block-days over 847 blocks before the forest filter. Fire months peak in May to June (about 12k) and again Nov to Feb (about 8k, spread out, so the top 10 cells hold only 8.6% of them).

Sanity gate: after the forest filter there should still be roughly 2,000 or more fire detections. If not, tell Yahya before going on.

### 4.3 Grid
```python
row = floor(round(lat / 0.05, 6))
col = floor(round(lon / 0.05, 6))
cell_id = f"{row}_{col}"
```
Round before `floor`. Without it, floating point errors move points between blocks (for example `0.35 // 0.05`). The id encodes bounds: south = row x 0.05, west = col x 0.05. Block centre = ((row + 0.5) x 0.05, (col + 0.5) x 0.05).

### 4.4 WorldCover to `cells.parquet` (one-time, `src/data/grid.py`)
- Tiles: `N33E072` and `N33E069` (tile names are the south-west corner of a 3 degree tile; the box spans both). URL pattern: `https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N33E072_Map.tif` (swap the tile id for the second one).
- 10 m pixels: 1 degree = 12,000 pixels, so one 0.05 degree block = 600 x 600 pixels, and block edges line up exactly with pixel edges.
- **Do not load a whole tile into memory.** Read it with `rasterio` windows, one strip of blocks at a time. For each block compute `forest_frac` = share of pixels in classes 10, 20, 30.
- Output `data/processed/cells.parquet`, about 1,520 rows, tiny: `cell_id, row, col, lat_c, lon_c, forest_frac, is_forest, w_lat, w_lon`.
- `w_lat, w_lon` = nearest weather point, via `nearest_point()` in `weather.py` (snaps to the grid lat 33.25 to 35.25, lon 71.75 to 73.75, step 0.5, clamped at the edges).
- Expect roughly 500 to 900 forest blocks. This number sets the training table size.

### 4.5 Weather table
`weather.parquet` columns: `date` (datetime64), `temperature_2m_max, temperature_2m_min, relative_humidity_2m_min, wind_speed_10m_max, wind_gusts_10m_max, precipitation_sum, et0_fao_evapotranspiration, vapour_pressure_deficit_max`, `w_lat, w_lon`. Join to each block on `(w_lat, w_lon, date)`.

---

## 5. The training table (`data/processed/training_table.parquet`)

One row = one **forest block** on one **day**. About 5,370 days per block (the first 30 days are lost to rolling windows, the last 3 have no full future window). Expected size: roughly **3 to 5 million rows**. Use `float32` and `int8/int16` where possible and keep it as parquet. Do not load everything into a pandas frame with float64.

### 5.1 Columns
| Group | Columns |
|---|---|
| ID, not features | `cell_id`, `date`, `split` (`train`/`val`/`test`) |
| Block | `lat`, `lon`, `forest_frac`, `block_type` |
| Weather today (8) | the 8 weather columns for `date` at the block's nearest point |
| Weather history (about 6) | `rain_7d`, `rain_30d`, `days_since_rain` (rain over 1 mm), `tmax_7d_mean`, `rh_min_7d_mean`, `vpd_7d_mean` |
| Fire history in the block (about 5) | `fires_1d`, `fires_7d`, `fires_30d` (count of detections), `days_since_fire`, `frp_7d` |
| Neighbours (1) | `nbr_fires_7d` (detections in the 8 surrounding blocks, last 7 days) |
| Seasonal (3) | `seasonal_years_with_fire`, `seasonal_fire_days_avg`, `seasonal_years_available` |
| Calendar (3) | `month`, `doy_sin`, `doy_cos` |
| PCA (added by step 5.5) | `pca_1 ... pca_k` |
| **Targets** | `fire_tomorrow`, `fire_next_3d`, `frp_next_3d` |

About 29 features before PCA. `days_since_fire` when a block never burned yet: use a large cap (for example 3650) or leave empty. Pick one and say which.

### 5.2 Targets (let `t` = the row's date)
- `fire_tomorrow` = 1 if the block has at least one cleaned detection on `t+1`.
- `fire_next_3d` = 1 if at least one detection on `t+1, t+2 or t+3`.
- `frp_next_3d` = sum of `frp` of detections on `t+1..t+3` (0 if none).
- A feature on row `t` may only use data up to and including day `t`. No exceptions.
- Fires are rare: expect about **0.2 to 0.4%** positive rows for `fire_tomorrow` and about 0.5 to 1% for `fire_next_3d`.

### 5.3 Time split (never random)
- train: 2012-01-20 to 2021-12-31
- val: 2022-01-01 to 2023-12-31
- test: 2024-01-01 to 2026-10-31
- Because `fire_next_3d` looks 3 days ahead, **drop the last 3 days of train and the last 3 days of val** so no answer window crosses a split boundary.
- Late-May 2026 Margalla fires sit in the test set. Use them as the headline case study in the report.

### 5.4 Seasonal history feature (this one is easy to get wrong)
For a row on date `t`, let `d = t + 1` (the day being predicted). For each earlier year offset `k = 1, 2, ...` take the window `[d - 10 days, d + 10 days]` shifted back `k` years (use `DateOffset(years=k)`). Because `k >= 1`, the window is always fully in the past of `t`.
- `seasonal_years_with_fire` = share of the available earlier years that had **any** fire in the block in that window (0 to 1; multiply by 10 if a score out of 10 is wanted).
- `seasonal_fire_days_avg` = average number of fire days in that window per available year.
- `seasonal_years_available` = how many earlier years had the full window inside the data range.
- Years with no data for the full window do not count as zero, they are not available.
- 2012 rows have no history: leave the seasonal values empty (NaN). LightGBM handles NaN. The `seasonal_years_available` column tells the model how much to trust it. Keep 2012 and 2013 rows.
- **Never average over all years.** Only earlier years. Otherwise a row's own fire sits inside its own feature and the test score becomes fake.

### 5.5 Things that must be fit on the train years only (2012 to 2021), then applied to all rows
- `block_type`: K-Means on each block's 12-month fire profile (normalized) plus `forest_frac`. Use k around 3 to 4. Blocks with no train-period fires go to their own "quiet" type. The data shows two fire seasons (May-June and Nov-Feb), so expect "spring burners" and "winter burners".
- PCA on the standardized weather columns. Keep components covering about 90% of the variance. The PCA columns are **added**; the PCA experiment trains one model with them and one without.
- Any scaler, imputer or encoder.

### 5.6 Practical notes
- Negative rows are huge. For training you may keep all positive rows plus a random sample of negatives (for example 10%) and use class weights, but **always evaluate on the full val and test sets**.
- Commit a small stratified `tests/fixtures/sample.parquet` (about 20k rows, with all columns) for CI. CI never touches the full data.

---

## 6. ML tasks and how they connect

Flow:
```
training table
  -> K-Means (adds block_type) and PCA (adds pca_*)  -> final feature table
  -> Classification (risk) and Regression (fire size)
  -> Recommendation (rank blocks) -> DBSCAN (patrol zones)
side branches (report/dashboard only): time series, association rules, SHAP, optional MLP
```

| Task | Method | Baseline to improved | Predicts / used for | Metrics |
|---|---|---|---|---|
| **Classification** (core) | Logistic regression, Random Forest, **LightGBM**; class weights; isotonic or Platt **calibration** on val; threshold tuning | logistic regression -> LightGBM; with and without seasonal features; `fire_tomorrow` vs `fire_next_3d` | `risk_score` per block (the API risk output) | **PR-AUC**, recall at a fixed precision, F1 at the tuned threshold, Brier score. **Not accuracy**: always predicting "no fire" is about 99.7% accurate. |
| **Regression** (core) | Hurdle model: LightGBM regressor on `log1p(frp_next_3d)` trained only on rows where `fire_next_3d == 1`; `expected_frp = risk_score x predicted_frp_if_fire` | median -> Ridge -> LightGBM | expected fire size per block | MAE, RMSE, R2 (expect modest R2) |
| **Clustering** (core) | **K-Means** on block profiles -> `block_type`. **DBSCAN** on the centres of the day's top-ranked blocks -> patrol zones: haversine metric, `eps` about 8 km (`8/6371` radians), `min_samples=2` (5 km blocks need an eps above 7.1 km to link diagonal neighbours; isolated blocks stay as their own zone) | none | block types, patrol zones | number of zones, share of noise |
| **Recommendation** (core) | Content-based top-K ranking: `priority = risk_score x expected_frp`, take top K blocks per day, then DBSCAN them into zones. It is a ranking, not "users who liked X" (say so in the report) | random; "historically most fire-prone blocks" | which blocks and zones to send K drones to | hit rate at K on test days (share of the K recommended blocks that really burned within 3 days), share of total FRP covered |
| **Dimensionality reduction** (light) | PCA | model with vs without PCA columns | fewer correlated weather inputs; 2D plot of fire days vs no-fire days | explained variance, model PR-AUC difference |
| **Time series** (medium) | Weekly total fire counts across all forest blocks, 1 to 4 weeks ahead. Seasonal decomposition. Pick **one** of SARIMA or Prophet | seasonal naive -> SARIMA or Prophet | regional season outlook for the dashboard | MAE, MASE, rolling-origin cross validation |
| **Association rules** (light) | FP-Growth or Apriori (`mlxtend`) on bucketed conditions (high heat, low humidity, no rain for 7 days, month, block_type) with consequent `fire = yes`. Use a sample: all fire rows plus a sample of non-fire rows | none | readable rules that explain alerts | report **lift** and confidence (support is distorted by the sampling) |
| **Deep learning** (optional) | Small sklearn `MLPClassifier` on the same table | compare to LightGBM | comparison only, expect LightGBM to win | PR-AUC |

Extras worth doing: probability calibration, threshold tuning plus class weights, SHAP on a sample of about 20k rows (shows whether the seasonal and neighbour features matter).

**If time gets tight, cut in this order:** MLP, time series, association rules. Never cut classification, regression, clustering or the recommendation ranking. They are the product.

Log every run in one results table (CSV or JSON, MLflow only if time): run id, model, features used, target, split, metrics. The report's experiment section is built from this.

---

## 7. System architecture

### Weekly training flow (Prefect, `src/flows/pipeline.py`)
1. **Ingest** (retries=3): read local FIRMS CSVs, optionally append recent detections from the FIRMS API if `FIRMS_MAP_KEY` is set, read `weather.parquet` and `cells.parquet`.
2. **Validate**: Pandera schema plus DeepChecks data integrity.
3. **Build features**: write `training_table.parquet`.
4. **Train** all tasks.
5. **Evaluate** with a gate: fail the run if the new model is worse than the current one, or if drift is flagged.
6. **Save and version**: `models/v{timestamp}/` holding model files, `metrics.json`, and the small serving tables; update `models/current.json` to point at the best version only if it passed the gate.
7. **Notify**: Discord webhook on success and failure using Prefect `on_completion` and `on_failure` hooks (webhook in `DISCORD_WEBHOOK_URL`).

### Daily flow (Prefect)
Pull the last 1 to 2 days of detections from the FIRMS area API (NOAA-20 and NOAA-21 NRT, `FIRMS_MAP_KEY`), pull recent weather from the Open-Meteo forecast API (`past_days` for the rolling windows, 25 calls for the 25 weather points; check that the daily variable names match the archive names), build today's feature row for every forest block, predict, save `latest_features.parquet`, `latest_predictions.parquet` and the patrol plan.

### Serving (FastAPI)
- Loads models once at startup (lifespan hook). Never trains on a request.
- The image includes: `cells.parquet`, a small cleaned fires table (about 37k rows), `latest_features.parquet`, model files. Nothing large.
- Distribution note for the report: training weather is ERA5 reanalysis, live weather is forecast-model data, and live fires come from NOAA-20/21 while training used Suomi NPP. Same VIIRS instrument, small shift.

| Endpoint | Input | Output |
|---|---|---|
| `GET /health`, `GET /model-info` | none | status, model version, metrics |
| `POST /predict/risk` | JSON: `cell_id` or lat/lon plus date; or the numeric feature values directly | `risk_score`, risk level, matching rules |
| `POST /predict/intensity` | numeric features | expected FRP |
| `POST /zones/from-csv` | **file upload**: a FIRMS CSV | cleaned rows, counts, DBSCAN zones as GeoJSON |
| `GET /forecast/weekly?weeks=4` | none | regional fire-count forecast with interval |
| `POST /recommend/patrol` | date, `n_drones`, base location, `range_km` | ranked blocks and zones, simple nearest-neighbour route |
| `GET /rules?min_lift=2` | none | top association rules |

Pydantic schemas on every endpoint, request-latency middleware, JSON logging.

### Testing
- **DeepChecks** suites: `data_integrity`, `train_test_validation` (drift), `model_evaluation`. A failed check sets a non-zero exit code in CI. Pin the version; if it will not install, use Evidently. Run on the **sample fixture**, not on millions of rows.
- Drift demos for the report: 2012 to 2016 vs 2024 to 2026 weather; inject an unfiltered crop-burning file (it must be blocked); a bad schema file.
- `pytest`: model loads and returns the right shape; minimum PR-AUC on the fixture; a directional check (hotter and drier never lowers risk); API tests with FastAPI `TestClient` including the upload endpoint; cleaning-function tests (box, low confidence, type, `local_date`, `cell_id` edge cases).

### CI/CD (GitHub Actions)
- `ci.yml` on push and pull request: `ruff`, `pytest`, Pandera and DeepChecks on the fixture.
- `train.yml` on changes to `src/models/**`, a weekly schedule, or manual: run the Prefect flow on the fixture (the full retrain happens locally), upload artifacts.
- `cd.yml` on `main`: Docker Buildx with cache, push to GHCR, deploy to Render or Hugging Face Spaces (free tier), smoke-test `/health`.
- Secrets: `FIRMS_MAP_KEY`, `DISCORD_WEBHOOK_URL`. Record workflow durations before and after caching (report material for "deployment speed").

### Docker
Multi-stage build, `python:3.11-slim`, non-root user, `HEALTHCHECK`, `.dockerignore` (must exclude `data/`). Record the image size before and after optimization. docker-compose (API + Prefect + database) only as a bonus.

---

## 8. Repo layout
```
firewatch-pk/
  src/
    data/        firms.py, weather.py, grid.py
    features/    build_table.py
    models/      classify.py, regress.py, cluster.py, pca.py, timeseries.py, rules.py, recommend.py
    api/         main.py, schemas.py, deps.py
    flows/       pipeline.py, daily.py, notify.py
  tests/         unit/, ml/, api/, fixtures/sample.parquet
  validation/    deepchecks_suites.py, pandera_schemas.py
  models/        versioned model folders + current.json   (small ones may be committed or built in CI)
  data/          raw/, processed/        (gitignored)
  .github/workflows/  ci.yml, train.yml, cd.yml
  Dockerfile, requirements.txt, .env (gitignored), .gitignore, .dockerignore
  CLAUDE.md (this file), README.md
  report/
```

---

## 9. Plan for the 4 days (adjust honestly if it slips)

| Day | Goal |
|---|---|
| **Mon 14** | Fix `firms.py` (4.2). Get WorldCover tiles and run `grid.py` -> `cells.parquet`. Build `build_table.py` -> `training_table.parquet` with all targets and the time split. Save the sample fixture. |
| **Tue 15** | Baseline then LightGBM classification (both targets), calibration, regression (hurdle), first results table. Minimal FastAPI (`/health`, `/predict/risk`) and a working Dockerfile. |
| **Wed 16** | Prefect weekly flow with retries, Discord alert and versioning. K-Means, DBSCAN, recommendation ranking, PCA, time series, association rules. All remaining endpoints. |
| **Thu 17** | DeepChecks and pytest. `ci.yml`, `train.yml`, `cd.yml`, deploy and smoke test. Finish experiments, SHAP, case study. Optimize image. |
| **Fri 18** | Report (all required sections and diagrams), fresh-clone test (clone, install, run tests, build image), submit. |

Priority tiers: **P0** table, classification, FastAPI, Docker, CI, Prefect with retries and notification, DeepChecks, experiment table, report. **P1** regression, clustering, recommendation, PCA. **P2** time series, association rules, SHAP, MLP, compose, dashboard.

---

## 10. Report notes (collect material as you build)
- Log counts before and after every cleaning filter, and the forest-filter effect.
- State limitations honestly: weather is about 50 km resolution and mountain blocks share valley weather; no terrain layer; arson and human ignition cannot be predicted from weather; clouds and smoke hide fires; VIIRS passes only about twice a day; small fires go undetected; NRT data is replaced by science-quality data months later; live data comes from NOAA-20/21 while training used Suomi NPP; ERA5 vs forecast shift.
- Mention the class imbalance (about 0.2 to 0.4% positive) and why accuracy is not used.
- Credit Open-Meteo (CC BY 4.0), NASA FIRMS and ESA WorldCover.
- Example of "reliability gain from Prefect": show a run where a retry saved the pipeline.

---

## 11. Gotchas collected so far
- Floating point `cell_id` errors: round before `floor` (4.3).
- UTC vs local date for fires (4.2 step 5).
- FIRMS `confidence` is a letter, not a number, for VIIRS.
- The NRT file has no `type` column.
- `load_fires` reads every CSV in its folder, so test files must not sit there.
- Open-Meteo counts one call per 14 days of data per request and has per-minute, hourly and daily limits, which is why the weather download was slow. The data is already downloaded, so this only matters for the daily flow (25 small requests a day is fine).
- Large tables: use `float32`, parquet and chunked or grouped operations. Do not build 5 million rows with Python loops; use vectorized `groupby`/`rolling` per block.
- DeepChecks versions can clash with pandas or numpy. Pin and test early (Mon or Tue), not on Thursday.

---

## 12. Status at the time of writing (Mon 14 Dec 2026)
- Done: FIRMS archive and NRT downloaded; weather downloaded and verified; MAP_KEY obtained; decisions in section 3; design of the table, targets, seasonal features and ML flow.
- Not done or unknown: WorldCover tiles (check `data/raw/worldcover/`); `grid.py`; the fixed `firms.py`; the training table; everything from the models onward; repo skeleton and CI; report.
- First actions for Claude Code: inspect the repo, then do the Monday items in section 9.
