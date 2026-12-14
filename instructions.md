# Instructions: setting up and finishing FireWatch-PK

The code is complete: data pipeline, training pipeline, API, tests, DeepChecks, Docker and CI/CD.
What's left are the steps only a person can do: pushing, GitHub settings, accounts, and collecting report material.
Do them in order.

---

## 1. Push to GitHub (you)

Commit everything shown by `git status`, **including** `models/production/`, `models/current.json` and
`reports/`. CI and the Docker image need the production model. `data/`, `.env`, `models/versions/` and the big
DeepChecks HTML files are already ignored.

After the push, open the repo's **Actions** tab. You should see:
- **CI**: 2 jobs (`tests`, then `deepchecks`). Both should go green.
- **Train**: runs because `model_pipeline/` changed.
- **CD**: starts after CI succeeds on `main`. It builds, smoke-tests and pushes the image to GHCR.

If a job fails, open it, read the red step, and fix that.

## 2. GitHub settings (one time, ~5 min)

1. **Make the image public** so anyone can `docker run` it: GitHub profile → **Packages** → `firewatch-api` →
   *Package settings* → *Change visibility* → **Public**.
2. **Discord alerts (for the Prefect notifications):** in a Discord server → channel settings → *Integrations* →
   *Webhooks* → *New Webhook* → copy the URL.
   - Put it in a local `.env` file (copy `.env.example`) as `DISCORD_WEBHOOK_URL=...`
   - Add it as a GitHub secret: repo → *Settings* → *Secrets and variables* → *Actions* → *New repository
     secret* → name `DISCORD_WEBHOOK_URL`.
3. **Deployment (Render free tier):** on render.com → *New* → *Web Service* → *Deploy an existing image* →
   `ghcr.io/hasnat-nawaz/firewatch-api:latest` → instance type *Free* → port `8000` → health check path
   `/health`. Then open the service → *Settings* → copy the **Deploy Hook** URL → add it as the GitHub secret
   `RENDER_DEPLOY_HOOK_URL`. From then on, every green CI run on `main` redeploys automatically.
   Without this secret, CD still builds, tests and pushes the image; it just skips the deploy step.

## 3. Get the data (only to retrain)

The API and CI work without the data. You only need it to rebuild the table or retrain. On this PC it is
already in `data/raw/`. On a new machine or a fork:

| File | Where to put it | How to get it |
|---|---|---|
| `DL_FIRE_SV-C2_*.zip` | `data/raw/firms/` | firms.modaps.eosdis.nasa.gov/download → *Create new request* → custom box W 71.8, E 73.8, S 33.4, N 35.3 → VIIRS S-NPP 375 m → 2012-01-20 to 2026-10-31 → CSV. Update `FIRMS_ZIP` in `data_pipeline/config.py` if the file name differs |
| `ESA_WorldCover_10m_2021_v200_N33E069_Map.tif`, `..._N33E072_Map.tif` | `data/raw/worldcover/` | `https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N33E072_Map.tif` (swap the tile id for the second one) |
| `weather.parquet` | `data/processed/` | `python -m data_pipeline.setup_once.download_weather` (free, no key, ~5 h, resumable) |

Then run `python -m model_pipeline.flow --rebuild-data`, or follow README section 7.

## 4. Set up on a new machine / after forking

- **Only want the API:** install Docker Desktop, then `docker run -p 8000:8000 ghcr.io/hasnat-nawaz/firewatch-api:latest`
  and open http://127.0.0.1:8000/docs. In a fork, the image is `ghcr.io/<your-username>/firewatch-api` once
  your CD has run.
- **Develop:** install Python 3.14, then:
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
  All tests work without the data: they use the committed sample and model.
- **A fork needs:** Actions enabled (*Actions* tab → enable), the two optional secrets from step 2, and its own
  GHCR package made public after the first CD run. Nothing else is hard-coded.

## 5. Try Docker locally (Docker Desktop must be running)

```powershell
docker build -t firewatch-api .
```
```powershell
docker run -p 8000:8000 firewatch-api
```
```powershell
docker compose up -d --build
```
```powershell
docker compose --profile checks run --rm deepchecks
```
```powershell
docker compose down
```
After `docker compose up`, the API is at http://127.0.0.1:8000/docs and the Prefect UI at http://127.0.0.1:4200.
To retrain inside Docker (shows in the Prefect UI): `docker compose --profile train run --rm trainer`.
Run `python -m ml_tests.make_input` first, so DeepChecks has fresh input.

## 6. Collect report material (the report itself is yours to write)

| Report section (from the project statement) | Where the material is |
|---|---|
| Introduction & problem (mention the **domain**) | README top + `docs/CONTEXT.md` section 1 |
| ML experiments & comparison | `reports/experiments.csv`, `reports/latest_metrics.json`, README section 4 |
| System architecture diagram | README section 1 (redraw it in draw.io or similar) |
| Containerization workflow | `Dockerfile` (multi-stage, slim, non-root, healthcheck), `docker-compose.yml`. Record the image size: `docker image ls firewatch-api` |
| CI/CD explanation | README section 9 + screenshots of the 3 workflows in the Actions tab. Note the first-run vs cached-run durations (deployment speed) |
| Prefect flow | Screenshot of the flow run graph in the Prefect UI (`prefect server start`, then run a flow), and a Discord alert screenshot |
| Methodology flow diagram | README sections 1 and 3 (raw → clean → features → models → API) |
| Observations, limitations, future work | README sections 4 and 10 |
| DeepChecks evidence | CI run → *deepchecks-reports* artifact (HTML), `reports/deepchecks/summary.json` |

Two quick demos are worth screenshots:
- **Retry and failure alert:** temporarily rename `data/processed/weather.parquet`, run `python -m data_pipeline.flow`
  (3 retries, then a Failed run and a Discord alert), then rename it back.
- **Quality gate:** set `MIN_PR_AUC["full"]` in `model_pipeline/settings.py` to `0.9`, run the training flow (it
  is blocked from promotion), then set it back to `0.05`.

## 7. Before submitting: checklist

- [ ] CI, Train and CD are all green on `main`
- [ ] `docker run ... ghcr.io/hasnat-nawaz/firewatch-api:latest` works on a clean machine
- [ ] The Render URL answers `/health` (if you set up deploy)
- [ ] The report has every section from step 6, with the domain stated in the introduction
- [ ] Fresh-clone test: clone into a new folder → `pip install -r requirements-dev.txt` → `pytest` passes
