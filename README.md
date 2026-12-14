# FireWatch-PK

Predicts which 5 km forest blocks in northern Pakistan are likely to have a wildfire **tomorrow** and in the
**next 3 days**, and how big the fire may be. Domain: *Earth & Environmental Intelligence* (CS351 project).

The project has two separate stages:

1. **Data pipeline** (`data_pipeline/`): raw downloads in, one clean training table out. **Done.**
2. **Model pipeline** (`model_pipeline/`): reads only that table, then trains and evaluates the models. **Next.**

**Spec and roadmap (what's done, what's left): [`whats-next.md`](whats-next.md).**

The model stage never touches the raw data. The only thing passed between the two stages is
`data/processed/training_table.parquet`, plus the fitted transforms in `data/processed/transforms/`.

---

## Status

| Part | State |
|---|---|
| Raw data (fires, weather, land cover) | on disk, in `data/raw/` |
| Data pipeline → training table | **done and tested** (5.8 M rows) |
| Prefect flow (retries + Discord alerts) | done, for the data pipeline |
| CI (GitHub Actions: lint, tests, data checks) | written and passing locally; runs on GitHub after the first push |
| Models, FastAPI, Docker, CD, DeepChecks | not started (next stage) |

---

## Folder layout

```
firewatch/
  data_pipeline/            STAGE 1: raw files -> training table
    config.py               all paths, box, dates, split dates, settings (one place)
    grid.py                 lat/lon -> 5 km block id, nearest weather point
    fires.py                load + clean NASA FIRMS fire points
    features.py             build the (block x day) table: features + targets + split
    transforms.py           K-Means block types + weather PCA (fit on train years only)
    validate.py             Pandera schemas for every table (also a CLI)
    outputs.py              save table / sample / report / README summary
    flow.py                 the Prefect flow that runs all of the above  <- entry point
    setup_once/             ONE-TIME steps (skipped automatically once done)
      unpack_firms.py       unzip the FIRMS download
      build_cells.py        WorldCover tiles -> forest share per block (cells.parquet)
      download_weather.py   Open-Meteo weather download (slow, already done)
  model_pipeline/           STAGE 2 (next): models; reads only the training table
    data.py                 load_split("train"/"val"/"test") from the table
  common/notify.py          Discord success/failure messages (used by Prefect hooks)
  tests/
    unit/                   tests for cleaning, grid, features, flow wiring
    data/                   tests on the committed sample table
    fixtures/sample.parquet 20k-row sample of the real table, used by CI (committed)
  .github/workflows/ci.yml  CI on every push / pull request
  pyproject.toml            pytest + ruff settings
  requirements*.txt         pinned packages (dev adds pytest + ruff)
  .env.example              copy to .env for secrets (Discord webhook, FIRMS key)
  docs/CONTEXT.md           full project brief and design decisions
  data/                     NOT in git (see below)
    raw/firms/              FIRMS zip + the 2 CSVs (archive + near-real-time)
    raw/worldcover/         2 ESA WorldCover tiles (N33E069, N33E072)
    raw/weather/            25 weather point CSVs + download log + quota ledger
    processed/              weather.parquet, cells.parquet, fires_clean.parquet,
                            training_table.parquet, training_table_sample.csv,
                            pipeline_report.json, transforms/
```

---

## How the data pipeline works (step by step)

Every step below runs inside the Prefect flow `firewatch-data-pipeline` (`data_pipeline/flow.py`).

| # | Step | What it does | Output |
|---|---|---|---|
| 1 | **Unpack FIRMS** *(one-time)* | Unzips the NASA FIRMS VIIRS download. | `data/raw/firms/fire_*.csv` |
| 2 | **Build cells** *(one-time)* | Splits the box (lon 71.8–73.8, lat 33.4–35.3) into 0.05° blocks (40 x 38 = 1,520). For each block it reads the WorldCover tiles in small strips and computes `forest_frac` (share of tree, shrub or grass pixels). A block is forest if `forest_frac > 0.5`. Each block also gets its nearest of the 25 weather points. | `cells.parquet` (1,520 blocks, **1,086 forest**) |
| 3 | **Load weather** | Reads the weather table, already downloaded (8 daily ERA5 variables x 25 points x 5,399 days). | checked in memory |
| 4 | **Clean fires** | Keeps points in the box, drops low confidence (`l`), keeps vegetation fires (`type 0`; the NRT file has no type, so it is set to 0), removes duplicates, converts UTC to the **Pakistan local date** (night passes at ~21:00 UTC belong to the next day), adds `cell_id`, keeps only fires inside forest blocks. Stops if fewer than 2,000 fires are left. | `fires_clean.parquet` |
| 5 | **Build table** | Makes one row per forest block per day, with weather, weather history, fire history, neighbour fires, seasonal history, calendar, block type, PCA and the 3 targets. Uses fast numpy grids, with no loops over rows. | `training_table.parquet` |
| 6 | **Validate** | Every table is checked with a Pandera schema: types, ranges, no duplicate rows, split dates, target logic. The run fails if a check fails. | pass / fail |
| 7 | **Write outputs** | Saves the fitted PCA and block types, a 20k-row sample (CI fixture + CSV), `pipeline_report.json`, and refreshes the summary section of this README. | see the `processed/` list above |

Fire counts after each cleaning step (from `pipeline_report.json`):

| raw | in box | no low conf. | vegetation only | no duplicates | in date range | **in forest blocks** |
|---|---|---|---|---|---|---|
| 44,767 | 44,767 | 41,550 | 37,046 | 37,046 | 37,045 | **32,463** |

The forest filter keeps 951 of the 1,261 blocks that had fires and removes about 4,600 crop and plains fires.

### One-time steps (they do not run every time)

| Step | When it runs | How to force it |
|---|---|---|
| `setup_once/unpack_firms.py` | only if `data/raw/firms/fire_*.csv` is missing | `--force-setup` |
| `setup_once/build_cells.py` | only if `cells.parquet` is missing (it reads 300 MB of tiles, about 10 s) | `--force-setup` |
| `setup_once/download_weather.py` | **never inside the flow.** It took ~5 hours because of Open-Meteo limits. Run it by hand only if `weather.parquet` is lost. It is resumable: finished points are kept in `data/raw/weather/points/`. | `python -m data_pipeline.setup_once.download_weather` |

---

## The training table

**One row = one forest block on one day.** File: `data/processed/training_table.parquet`. Small types
(`float32`, `int8`, `int16`) keep it at ~165 MB on disk.

| Group | Columns |
|---|---|
| IDs (not features) | `cell_id`, `date`, `split` (`train` / `val` / `test`) |
| Block | `lat`, `lon` (block centre), `forest_frac`, `block_type` |
| Weather today (8) | `temperature_2m_max`, `temperature_2m_min`, `relative_humidity_2m_min`, `wind_speed_10m_max`, `wind_gusts_10m_max`, `precipitation_sum`, `et0_fao_evapotranspiration`, `vapour_pressure_deficit_max` |
| Weather history (6) | `rain_7d`, `rain_30d`, `days_since_rain` (rain > 1 mm), `tmax_7d_mean`, `rh_min_7d_mean`, `vpd_7d_mean` |
| Fire history (5) | `fires_1d` (today), `fires_7d`, `fires_30d` (number of detections), `days_since_fire`, `frp_7d` |
| Neighbours (1) | `nbr_fires_7d`: detections in the 8 surrounding blocks over the last 7 days |
| Seasonal (3) | `seasonal_years_with_fire`, `seasonal_fire_days_avg`, `seasonal_years_available` |
| Calendar (3) | `month`, `doy_sin`, `doy_cos` |
| PCA (6) | `pca_1` … `pca_6` (from the 14 weather columns) |
| **Targets** | `fire_tomorrow` (fire on t+1), `fire_next_3d` (fire on t+1..t+3), `frp_next_3d` (total fire power on t+1..t+3, MW) |

**Rules that keep it honest (no leakage):**
- A feature on day *t* only uses data up to and including day *t*. Targets only use days after *t*.
- Seasonal features look at ±10 days around *t+1* in **earlier years only**. Years without a full window
  are "not available", not zero. In the first year these values are empty (NaN).
- The split is by time, never random: **train** 2012–2021, **val** 2022–2023, **test** 2024 to Oct 2026.
  The last 3 days of train and val are dropped, so no 3-day target window crosses into the next split.
- `block_type` (K-Means) and PCA are **fit on train days only**, then applied to every row.
- The first 29 days (no full 30-day history) and the last 3 days (no full future) are not in the table.

### Summary of the final table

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

**Block types** (K-Means on each block's monthly fire pattern in 2012–2021, plus `forest_frac`; k picked by
silhouette score):
0 = quiet (no fires in the train years), 1 = mostly winter with some spring (peak Feb),
2 = spring burners (peak June, 68% in May–June), 3 and 4 = winter burners (peak Dec / Nov, about 80% in Nov–Feb).

---

## How to run

All commands are for PowerShell, run from the project folder.

**First time only: set up Python** (the project uses Python 3.14, the same version as CI)
```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements-dev.txt
```
If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

**Optional: Discord alerts.** Copy `.env.example` to `.env` and paste your webhook into `DISCORD_WEBHOOK_URL`.

**Run the data pipeline** (about 30 seconds; the one-time steps are skipped once done)
```powershell
python -m data_pipeline.flow
```
Options: `--csv` also writes the full `training_table.csv` (big, about 1.5 GB, adds ~25 s). `--force-setup` redoes the one-time steps.

**Look at the result**
```powershell
python -c "import pandas as pd; df = pd.read_parquet('data/processed/training_table.parquet'); print(df.shape); print(df.head()); print(df.groupby('split', observed=True)[['fire_tomorrow','fire_next_3d']].mean())"
```
- Open `data/processed/training_table_sample.csv` in Excel for a quick look (20k rows).
- Read `data/processed/pipeline_report.json` for every number (counts, rates, block types, PCA).

**Run the checks (the same ones CI runs)**
```powershell
ruff check .
```
```powershell
pytest
```
```powershell
python -m data_pipeline.validate tests/fixtures/sample.parquet
```

**Optional: see the runs in the Prefect dashboard**
```powershell
prefect server start
```
Then open http://127.0.0.1:4200. Without a server, each run starts a temporary one by itself (that is the
"Starting temporary server" line in the log).

---

## Prefect flow (orchestration)

`data_pipeline/flow.py` turns the steps into Prefect **tasks** inside one **flow**:
- **Retries:** steps that read files retry 2–3 times with a short wait. A temporary problem, such as a locked
  file, does not kill the run.
- **Notifications:** `on_completion` and `on_failure` hooks send a Discord message (`common/notify.py`).
  If no webhook is set, the message is only printed.
- **Fail loudly:** schema checks and the "at least 2,000 forest fires" gate raise errors, so a bad run is marked
  *Failed* and you get the failure alert.
- **Logs:** every print goes into the Prefect log, with the fire counts after each cleaning step.

## CI/CD (GitHub Actions)

`.github/workflows/ci.yml` runs on every push and pull request (and by hand from the Actions tab):
1. Installs the pinned packages (with a pip cache, so later runs are faster).
2. Fails if any file over 10 MB is committed (data must stay out of git).
3. `ruff`: code style and simple bug checks.
4. `pytest tests/unit`: cleaning rules, grid edge cases, feature windows, no-leakage checks, an end-to-end
   build on synthetic data, and the flow wiring.
5. Pandera validation of `tests/fixtures/sample.parquet`, a real 20k-row sample of the table.
6. `pytest tests/data`: sample shape and split boundaries.

CI never sees the full data. The full table is built on your machine. Still to add with the model stage:
`train.yml` (training on the sample), `cd.yml` (Docker build and deploy), and DeepChecks.

---

## Choices made (worth knowing)

- **Parquet, not CSV, is the main table.** CSV is about 1.5 GB and slow to load. The 20k-row sample is
  given as CSV, and `--csv` writes the full CSV when needed.
- **1,086 forest blocks** (the brief guessed 500–900). That is because grass counts as forest, as decided.
  So the table has 5.8 M rows instead of 3–5 M.
- `days_since_fire`: if a block has had no fire yet, the value is **3650** (a cap, not empty).
- `days_since_rain`: if there was no rain yet since the data starts, it counts from the start date (a lower bound).
- `nbr_fires_7d` counts only cleaned, forest-block fires. Crop fires were already removed.
- `fires_1d` is today's detection count.
- Rows are kept for all days; there is no negative sampling here. Sampling negatives for training belongs to
  the model stage. The CI sample is boosted to ~10% fire rows so model tests have signal; the real rate is ~0.3%.
- Accuracy is useless here (always saying "no fire" is ~99.7% accurate). Use PR-AUC, recall, F1 and Brier.

## Known limitations

Weather is ~25–50 km resolution (25 points), so mountain blocks share valley weather. There is no terrain
layer. Human-caused fires cannot be predicted from weather. Clouds and smoke hide fires. VIIRS passes only
about twice a day. Training data is Suomi NPP; live data will come from NOAA-20/21.

## Data sources and credits

- Fires: NASA FIRMS, VIIRS S-NPP 375 m (archive 2012-01-20 to 2026-08-30, NRT 2026-09-03 to 2026-10-31).
- Land cover: ESA WorldCover 10 m 2021 v200.
- Weather: Open-Meteo historical archive (ERA5), **CC BY 4.0**.

## Change log

- **2026-12-14:** Repo set up. Files moved into `data/raw` and `data/processed`. `weather.py` became
  `data_pipeline/setup_once/download_weather.py`, with the same logic and new paths. Built `cells.parquet`
  (WorldCover), cleaned the fires, built the training table (5,822,046 rows, 42 columns), added Pandera schemas,
  the Prefect flow with retries and Discord hooks, 19 tests, the CI workflow and the 20k-row sample.
