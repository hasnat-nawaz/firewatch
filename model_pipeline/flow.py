"""
The training pipeline as one Prefect flow: (optional data rebuild) -> ingest + validate -> classification
-> regression -> recommendation/zones -> time series -> association rules -> quality gate ->
save + version (+ promote) -> Discord notification.
Run:  python -m model_pipeline.flow                 (full data, ~3 min)
      python -m model_pipeline.flow --sample        (20k-row sample, ~15 s, never promotes; used by CI)
      python -m model_pipeline.flow --rebuild-data  (run the data pipeline first: true end to end)
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from common.notify import on_failure, on_success
from data_pipeline.validate import TABLE_SCHEMA
from model_pipeline import settings as S
from model_pipeline.classify import proba, run_classification
from model_pipeline.data import feature_sets, load_all
from model_pipeline.recommend import run_recommendation, serving_table
from model_pipeline.registry import passes_gate, promote, save_version
from model_pipeline.regress import run_regression
from model_pipeline.rules import run_rules
from model_pipeline.timeseries import run_timeseries

TASK = dict(cache_policy=NO_CACHE)


# Ingest: read the training table and check it against the data contract (Pandera schema).
@task(retries=3, retry_delay_seconds=10, **TASK)
def ingest(sample):
    df = load_all(sample=sample)
    TABLE_SCHEMA.validate(df.head(200_000), lazy=True)
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    print(f"  loaded {len(df):,} rows: " + ", ".join(f"{k} {len(v):,}" for k, v in parts.items()))
    return df, parts


# Classification experiments + final calibrated model.
@task(**TASK)
def train_classifier(parts, fsets, run_id, data):
    return run_classification(parts["train"], parts["val"], parts["test"], fsets, run_id, data)


# Regression (fire size) experiments + final model.
@task(**TASK)
def train_regressor(parts, feats, run_id, data):
    return run_regression(parts["train"], parts["val"], parts["test"], feats, run_id, data)


# Recommendation ranking + DBSCAN patrol zones, evaluated on the test days.
@task(**TASK)
def evaluate_recommendation(parts, clf, reg, risk_test):
    test = parts["test"]
    expected = np.expm1(reg["model"].predict(test[reg["features"]]))
    return run_recommendation(parts["train"], test, risk_test, expected)


# Weekly fire-count forecast (time series).
@task(retries=1, **TASK)
def forecast_weekly(df):
    return run_timeseries(df)


# Association rules that explain alerts.
@task(**TASK)
def mine_rules(parts):
    return run_rules(parts["train"])


# Rows (features + label + model probability) for the DeepChecks job, which runs in its own Python 3.11 env.
@task(**TASK)
def write_deepchecks_input(parts, clf, data):
    rng = np.random.default_rng(S.SEED)
    out = []
    for split in ("train", "test"):
        d = parts[split]
        d = d.iloc[rng.choice(len(d), min(len(d), 20_000), replace=False)]
        p = clf["calibrator"].predict(proba(clf["model"], d[clf["features"]]))
        out.append(d[clf["features"] + [clf["target"]]].assign(split=split, proba=p))
    df = pd.concat(out, ignore_index=True)
    df.attrs = {}
    path = S.REPORTS_DIR / "deepchecks_input.parquet"
    df.to_parquet(path, index=False)
    (S.REPORTS_DIR / "deepchecks_meta.json").write_text(json.dumps(
        {"label": clf["target"], "threshold": clf["threshold"], "data": data,
         "min_pr_auc": S.MIN_PR_AUC[data]}, indent=2))
    return path


# Gate, save the version, and promote it if it passed (never promotes on the sample).
@task(**TASK)
def save_and_version(clf, reg, serving, forecast, rules, metrics, data):
    ok, why = passes_gate(metrics, data)
    metrics["gate"] = {"passed": ok, "reason": why}
    vdir = save_version(clf, reg, serving, forecast, rules, metrics)
    print(f"  saved {vdir.name}; gate: {why}")
    if not ok:
        raise RuntimeError(f"Quality gate failed: {why}")
    if data == "full":
        promote(vdir, metrics, data)
        print(f"  promoted {vdir.name} to models/production/")
    return vdir


# The whole training pipeline.
@flow(name="firewatch-training", log_prints=True, on_completion=[on_success], on_failure=[on_failure])
def training_pipeline(sample: bool = False, rebuild_data: bool = False):
    t0 = time.time()
    if rebuild_data:
        from data_pipeline.flow import data_pipeline
        data_pipeline()
    data = "sample" if sample else "full"
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    df, parts = ingest(sample)
    fsets = feature_sets(df)
    clf, clf_metrics, risk_test = train_classifier(parts, fsets, run_id, data)
    reg, reg_metrics = train_regressor(parts, fsets["full"], run_id, data)
    rec = evaluate_recommendation(parts, clf, reg, risk_test)
    ts, forecast = forecast_weekly(df) if not sample else ({}, [])
    rules = mine_rules(parts)
    write_deepchecks_input(parts, clf, data)
    metrics = {"data": data, "run_id": run_id, "classification": clf_metrics,
               "classifier": {"name": clf["name"], "feature_set": clf["feature_set"], "threshold": clf["threshold"]},
               "regression": reg_metrics, "regressor": reg["name"], "recommendation": rec, "timeseries": ts,
               "rules_found": len(rules["rules"]), "train_seconds": round(time.time() - t0)}
    name = "latest_metrics.json" if data == "full" else "latest_metrics_sample.json"
    (S.REPORTS_DIR / name).write_text(json.dumps(metrics, indent=2, default=str))
    serving = serving_table(parts["test"], clf["features"] + reg["features"] + ["lat", "lon"])
    vdir = save_and_version(clf, reg, serving, forecast, rules, metrics, data)
    print(f"DONE in {time.time() - t0:.0f}s -> {vdir}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FireWatch-PK training pipeline")
    ap.add_argument("--sample", action="store_true", help="train on the 20k-row sample (fast, no promotion)")
    ap.add_argument("--rebuild-data", action="store_true", help="run the data pipeline first")
    a = ap.parse_args()
    training_pipeline(sample=a.sample, rebuild_data=a.rebuild_data)
