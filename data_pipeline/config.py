"""
Settings shared by every step of the data pipeline: folders, file names,
the study box, grid size, weather points, dates and the train/val/test split.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"

FIRMS_DIR = RAW / "firms"
FIRMS_ZIP = FIRMS_DIR / "DL_FIRE_SV-C2_863323.zip"
WORLDCOVER_DIR = RAW / "worldcover"
WORLDCOVER_TILES = ["N33E069", "N33E072"]
WEATHER_RAW_DIR = RAW / "weather"

WEATHER_FILE = PROCESSED / "weather.parquet"
CELLS_FILE = PROCESSED / "cells.parquet"
FIRES_FILE = PROCESSED / "fires_clean.parquet"
TABLE_FILE = PROCESSED / "training_table.parquet"
TABLE_CSV = PROCESSED / "training_table.csv"
SAMPLE_CSV = PROCESSED / "training_table_sample.csv"
REPORT_FILE = PROCESSED / "pipeline_report.json"
TRANSFORMS_DIR = PROCESSED / "transforms"
FIXTURE_FILE = ROOT / "tests" / "fixtures" / "sample.parquet"
README_FILE = ROOT / "README.md"

# Study box in degrees. A point is inside when west <= lon < east and south <= lat < north.
WEST, EAST, SOUTH, NORTH = 71.8, 73.8, 33.4, 35.3
CELL = 0.05
FOREST_CLASSES = (10, 20, 30)
FOREST_MIN_FRAC = 0.5
MIN_FOREST_FIRES = 2000

WEATHER_LATS = [33.25, 33.75, 34.25, 34.75, 35.25]
WEATHER_LONS = [71.75, 72.25, 72.75, 73.25, 73.75]
WEATHER_STEP = 0.5
WEATHER_VARS = [
    "temperature_2m_max", "temperature_2m_min", "relative_humidity_2m_min",
    "wind_speed_10m_max", "wind_gusts_10m_max", "precipitation_sum",
    "et0_fao_evapotranspiration", "vapour_pressure_deficit_max",
]

START, END = "2012-01-20", "2026-10-31"
LOCAL_UTC_OFFSET_HOURS = 5
SPLITS = {
    "train": ("2012-01-20", "2021-12-31"),
    "val": ("2022-01-01", "2023-12-31"),
    "test": ("2024-01-01", "2026-10-31"),
}

HISTORY_DAYS = 30
HORIZON_DAYS = 3
RAIN_DAY_MM = 1.0
DAYS_SINCE_FIRE_CAP = 3650
SEASONAL_HALF_WINDOW = 10
BLOCK_TYPE_K_OPTIONS = (3, 4)
PCA_VARIANCE = 0.90
FIXTURE_ROWS = 20_000
FIXTURE_POS_SHARE = 0.10
RANDOM_SEED = 42
