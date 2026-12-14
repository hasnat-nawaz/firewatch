"""
The data pipeline as one Prefect flow: raw files -> checks -> training table.
One-time steps are skipped when their output already exists (use --force-setup to redo them).
Run:  python -m data_pipeline.flow            (add --csv to also write the full CSV)
"""
import argparse
import time

import pandas as pd
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from common.notify import on_failure, on_success
from data_pipeline import config as C
from data_pipeline.features import build_training_table
from data_pipeline.fires import build_fires
from data_pipeline.outputs import (
    make_sample,
    save_csv,
    save_report,
    save_sample,
    save_table,
    table_stats,
    update_readme,
)
from data_pipeline.setup_once.build_cells import main as build_cells
from data_pipeline.setup_once.unpack_firms import unpack_firms
from data_pipeline.validate import CELLS_SCHEMA, FIRES_SCHEMA, TABLE_SCHEMA, WEATHER_SCHEMA, check

TASK = dict(cache_policy=NO_CACHE)


# One-time: unzip the FIRMS CSVs unless they are already in data/raw/firms/.
@task(retries=2, retry_delay_seconds=5, **TASK)
def setup_firms(force):
    have = sorted(C.FIRMS_DIR.glob("fire_*.csv"))
    if have and not force:
        print(f"skip (one-time): {len(have)} FIRMS CSVs already unpacked")
        return have
    return unpack_firms(overwrite=True)


# One-time: build cells.parquet from WorldCover unless it already exists (reading the tiles takes a few minutes).
@task(retries=2, retry_delay_seconds=5, **TASK)
def setup_cells(force):
    if C.CELLS_FILE.exists() and not force:
        print(f"skip (one-time): {C.CELLS_FILE.name} already exists")
        cells = pd.read_parquet(C.CELLS_FILE)
    else:
        cells = build_cells()
    return check(cells, CELLS_SCHEMA, "cells")


# Read the weather table. It is downloaded once by a separate slow script, never inside the flow.
@task(retries=3, retry_delay_seconds=10, **TASK)
def load_weather():
    if not C.WEATHER_FILE.exists():
        raise FileNotFoundError(f"{C.WEATHER_FILE} is missing. "
                                "Run once: python -m data_pipeline.setup_once.download_weather")
    return check(pd.read_parquet(C.WEATHER_FILE), WEATHER_SCHEMA, "weather")


# Load, clean and forest-filter the fire detections, check them and save fires_clean.parquet.
@task(retries=3, retry_delay_seconds=10, **TASK)
def clean_fires(cells):
    fires, counts = build_fires(cells)
    check(fires, FIRES_SCHEMA, "fires")
    fires.to_parquet(C.FIRES_FILE, index=False)
    for step, n in counts.items():
        print(f"  fires {step:<26} {n:>8,}")
    return fires, counts


# Build the training table, check it against the schema and save it with its fitted transforms.
@task(**TASK)
def build_table(fires, cells, weather):
    t0 = time.time()
    df, transforms, info = build_training_table(fires, cells, weather)
    print(f"  built {len(df):,} rows x {df.shape[1]} columns in {time.time() - t0:.0f}s")
    check(df, TABLE_SCHEMA, "training table")
    save_table(df, transforms)
    return df, info


# Write the CI sample, the optional full CSV, the JSON report and the README summary.
@task(**TASK)
def write_outputs(df, counts, info, export_csv):
    save_sample(make_sample(df))
    if export_csv:
        print(f"  wrote {save_csv(df)}")
    report = save_report({"fire_cleaning": counts, "build": info, "table": table_stats(df)})
    if update_readme(report):
        print("  README.md summary updated")
    return report


# The whole data pipeline, from raw files to data/processed/training_table.parquet.
@flow(name="firewatch-data-pipeline", log_prints=True, on_completion=[on_success], on_failure=[on_failure])
def data_pipeline(force_setup: bool = False, export_csv: bool = False):
    setup_firms(force_setup)
    cells = setup_cells(force_setup)
    weather = load_weather()
    fires, counts = clean_fires(cells)
    df, info = build_table(fires, cells, weather)
    report = write_outputs(df, counts, info, export_csv)
    print(f"DONE: {C.TABLE_FILE} ({report['table']['rows']:,} rows)")
    return report["table"]["rows"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="FireWatch-PK data pipeline")
    ap.add_argument("--force-setup", action="store_true", help="redo the one-time steps (FIRMS unzip, WorldCover)")
    ap.add_argument("--csv", action="store_true", help="also write the full training_table.csv (~1.5 GB)")
    args = ap.parse_args()
    data_pipeline(force_setup=args.force_setup, export_csv=args.csv)
