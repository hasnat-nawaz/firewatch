"""
The ONLY way the model stage reads data: the finished training table from the data pipeline.
The model stage never touches data/raw/ or the data pipeline code.
"""
import pandas as pd

from data_pipeline.config import FIXTURE_FILE, TABLE_FILE, TRANSFORMS_DIR

ID_COLS = ["cell_id", "date", "split"]
TARGETS = ["fire_tomorrow", "fire_next_3d", "frp_next_3d"]


# Load one split ("train", "val" or "test"); use sample=True to read the small CI fixture instead.
def load_split(split, columns=None, sample=False):
    path = FIXTURE_FILE if sample else TABLE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the data pipeline first: python -m data_pipeline.flow")
    return pd.read_parquet(path, columns=columns, filters=[("split", "==", split)])


# Feature column names = everything except ids and targets.
def feature_columns(df):
    return [c for c in df.columns if c not in ID_COLS + TARGETS]


# Folder with the fitted PCA and block types (needed again at prediction time).
def transforms_dir():
    return TRANSFORMS_DIR
