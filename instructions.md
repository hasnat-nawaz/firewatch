# Setup guide

How to use, run or fork FireWatch-PK. What the project does is in [`README.md`](README.md).
All commands are for PowerShell, run from the repo root.

---

## 1. Just use the API

**Hosted:** open https://firewatch-api-latest.onrender.com/docs. The free plan sleeps when idle, so the first
request can take about 50 seconds.

**On your own machine** (needs only Docker Desktop):
```powershell
docker run -p 8000:8000 ghcr.io/hasnat-nawaz/firewatch-api:latest
```
Then open http://127.0.0.1:8000/docs. In the request box, replace Swagger's example with, for example,
`{"n_drones": 5}`. The API has data for 2026-08-30 to 2026-10-28; leave `date` out to use the latest day.

## 2. Set up for development

Install Python 3.14 and Git, then:
```powershell
git clone https://github.com/hasnat-nawaz/firewatch.git
```
```powershell
cd firewatch
```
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
pytest
```
All tests run without the full data: they use `tests/fixtures/sample.parquet` and the committed model in
`models/production/`. Start the API with `uvicorn api.main:app --reload`.

For Discord alerts, copy `.env.example` to `.env` and fill in `DISCORD_WEBHOOK_URL` (Discord channel settings,
then Integrations, then Webhooks). Never commit `.env`.

## 3. Get the data (only to rebuild the table or retrain)

| File | Put it in | How to get it |
|---|---|---|
| `DL_FIRE_SV-C2_*.zip` | `data/raw/firms/` | firms.modaps.eosdis.nasa.gov/download: custom box W 71.8, E 73.8, S 33.4, N 35.3, VIIRS S-NPP 375 m, 2012-01-20 to 2026-10-31, CSV. If the file name differs, update `FIRMS_ZIP` in `data_pipeline/config.py` |
| `ESA_WorldCover_10m_2021_v200_N33E069_Map.tif` and `..._N33E072_Map.tif` | `data/raw/worldcover/` | `https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N33E072_Map.tif` (change the tile id for the second one) |
| `weather.parquet` | `data/processed/` | `python -m data_pipeline.setup_once.download_weather` (free, no key, about 5 hours, resumes if stopped) |

## 4. Run the pipelines

```powershell
python -m model_pipeline.flow --rebuild-data
```
This builds the training table and then trains, checks, versions and promotes all models (about 3 minutes).
The steps one by one are in README section 7. Results go to `models/production/`, `reports/experiments.csv`
and `reports/latest_metrics.json`. Commit and push the changed `models/` folder to ship a new model.

## 5. Run everything in containers (API + Prefect + Postgres)

Docker Desktop must be running ("Engine running"). If `wsl --update` fails with a 403 error, use
`wsl --install --web-download --no-distribution` and restart.
```powershell
docker compose up -d --build
```
API at http://127.0.0.1:8000/docs, Prefect UI at http://127.0.0.1:4200. To send your local flow runs to this
Prefect server, run this in the same window before the flow:
```powershell
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
```
Other commands:
```powershell
docker compose --profile train run --rm trainer
```
```powershell
python -m ml_tests.make_input
```
```powershell
docker compose --profile checks run --rm deepchecks
```
```powershell
docker compose down
```
The first retrains inside a container. The second and third run the DeepChecks suites. The last stops everything.

## 6. Set up CI/CD in a fork

1. Open the **Actions** tab of your fork and enable workflows. CI runs on every push.
2. CD runs after CI passes on `main` and pushes the image to `ghcr.io/<your-username>/firewatch-api`. Make it
   public: your profile, then **Packages**, then `firewatch-api`, then **Package settings**, then
   **Change visibility** to **Public**.
3. Optional secrets (repo **Settings**, then **Secrets and variables**, then **Actions**):
   - `DISCORD_WEBHOOK_URL`: alerts from the Train workflow.
   - `RENDER_DEPLOY_HOOK_URL`: on render.com create a **Web Service** from **an existing image**
     (`ghcr.io/<your-username>/firewatch-api:latest`, port 8000, health check `/health`), then copy its
     **Deploy Hook** from the service settings. Without this secret, CD still builds, tests and pushes the
     image and only skips the deploy.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `docker` is not recognized | Install Docker Desktop, restart, open a new PowerShell window |
| 404 "no features for ..." from the API | Use a date between 2026-08-30 and 2026-10-28, or leave `date` out |
| 404 "... is not a forest block" | That location is not forest; use a `cell_id` from `/recommend/patrol` |
| `ConnectionResetError` after "Finished in state Completed" | Harmless Windows message, the run succeeded |
| Flow run not in the Prefect UI | Set `PREFECT_API_URL` (step 5) in the same window before running the flow |
| `[notify] ... not sent` | Add `DISCORD_WEBHOOK_URL` to `.env` |
