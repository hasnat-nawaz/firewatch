# FireWatch-PK: specification and status

This is a self-contained spec for a developer (or their LLM) who continues the project.
**How it works and how to run it:** `README.md`. **Setup and the remaining manual steps:** `instructions.md`.
**Original brief and every design decision:** `docs/CONTEXT.md`.

## Goal

Predict wildfire risk for 5 km forest blocks in northern Pakistan for the next 3 days, estimate fire size,
recommend drone patrol zones, and serve it as a tested, containerized, automated ML system.
Domain: Earth & Environmental Intelligence (CS351 project).

## Fixed decisions

Study box lon 71.8–73.8, lat 33.4–35.3. Blocks are 0.05°, forest if WorldCover tree/shrub/grass > 50%.
Fire data: FIRMS VIIRS S-NPP. Weather: Open-Meteo ERA5, 25 points. Dates are Pakistan local. The split is by time
(train 2012–21, val 2022–23, test 2024–Oct 2026). Main target `fire_next_3d`; metrics are PR-AUC, recall at a
fixed precision, F1 and Brier, never accuracy. The model stage reads only `data/processed/training_table.parquet`.

## Status: requirement → where it is

| Requirement (project statement) | Status | Where |
|---|---|---|
| ML models + FastAPI (JSON, file upload, numeric features, load once, logging) | done | `api/` |
| CI/CD: code checks, unit + ML tests, data validation, training trigger, image build, deploy | done | `.github/workflows/ci.yml`, `train.yml`, `cd.yml` |
| Prefect: ingest, features, training, evaluation, save + version, retries, notifications | done | `data_pipeline/flow.py`, `model_pipeline/flow.py`, `model_pipeline/registry.py`, `common/notify.py` |
| DeepChecks: integrity, drift, performance, in CI before deploy | done | `ml_tests/`, `ci.yml` job `deepchecks` |
| Docker: Dockerfile, optimized image, all services in containers (+ compose bonus) | done | `Dockerfile`, `Dockerfile.train`, `docker-compose.yml` |
| Experiments: several runs, logged metrics, baseline vs improved | done | `reports/experiments.csv`, README section 4 |
| Classification, regression, clustering, recommendation, dim. reduction, time series, association | done | `model_pipeline/*.py`, `data_pipeline/transforms.py` |
| Push, GitHub secrets, GHCR visibility, Render deploy | **manual** | `instructions.md` steps 1–2 |
| Project report + screenshots | **manual** | `instructions.md` step 6 |

## Ideas after submission

Daily live flow (FIRMS NOAA-20/21 + Open-Meteo forecast → today's features → predictions); terrain features;
SHAP; a map dashboard; moving the DeepChecks job to the main environment once DeepChecks supports pandas 3.
