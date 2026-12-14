"""
The ONLY way the model stage reads data: the finished training table from the data pipeline
(plus its fitted transforms). The model stage never touches data/raw/ or data-pipeline internals.
"""
import pandas as pd

from data_pipeline.config import FIXTURE_FILE, TABLE_FILE, TRANSFORMS_DIR

ID_COLS = ["cell_id", "date", "split"]
TARGETS = ["fire_tomorrow", "fire_next_3d", "frp_next_3d"]
SEASONAL = ["seasonal_years_with_fire", "seasonal_fire_days_avg", "seasonal_years_available"]
WEATHER_PCA_INPUT = [
    "temperature_2m_max", "temperature_2m_min", "relative_humidity_2m_min", "wind_speed_10m_max",
    "wind_gusts_10m_max", "precipitation_sum", "et0_fao_evapotranspiration", "vapour_pressure_deficit_max",
    "rain_7d", "rain_30d", "days_since_rain", "tmax_7d_mean", "rh_min_7d_mean", "vpd_7d_mean",
]


# Path of the table to use: the full table, or the small committed sample (CI and quick runs).
def table_path(sample=False):
    path = FIXTURE_FILE if sample else TABLE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the data pipeline first: python -m data_pipeline.flow")
    return path


# Load one split ("train", "val" or "test"), optionally only some columns.
def load_split(split, columns=None, sample=False):
    return pd.read_parquet(table_path(sample), columns=columns, filters=[("split", "==", split)])


# Load the whole table (all splits).
def load_all(columns=None, sample=False):
    return pd.read_parquet(table_path(sample), columns=columns)


# Feature column names = everything except ids and targets.
def feature_columns(df):
    return [c for c in df.columns if c not in ID_COLS + TARGETS]


# The three feature sets compared in the experiments.
def feature_sets(df):
    allf = feature_columns(df)
    pca = [c for c in allf if c.startswith("pca_")]
    no_seasonal = [c for c in allf if c not in pca + SEASONAL]
    return {"no_seasonal": no_seasonal, "full": no_seasonal + SEASONAL, "full_pca": no_seasonal + SEASONAL + pca}


# Folder with the fitted PCA and block types (copied into each model version).
def transforms_dir():
    return TRANSFORMS_DIR
