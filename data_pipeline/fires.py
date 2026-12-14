"""
Load the NASA FIRMS VIIRS fire detections and clean them: keep the study box,
drop low confidence, keep vegetation fires, add the Pakistan local date and
the block id, then keep only fires that fall in forest blocks.
"""
import pandas as pd

from data_pipeline import config as C
from data_pipeline.grid import cell_index, make_cell_id

KEEP_COLS = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "type"]


# Read every fire_*.csv in the folder (archive + NRT) into one table; NRT has no `type`, so set it to 0.
def load_raw_fires(folder=C.FIRMS_DIR):
    files = sorted(folder.glob("fire_*.csv"))
    if not files:
        raise FileNotFoundError(f"No fire_*.csv files in {folder}")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        if "type" not in df.columns:
            df["type"] = 0
        df["source"] = f.stem
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# Combine UTC date + HHMM time and shift to Pakistan time (UTC+5); return the local calendar day.
def to_local_date(acq_date, acq_time):
    t = pd.to_numeric(acq_time).astype(int)
    utc = pd.to_datetime(acq_date) + pd.to_timedelta(t // 100, unit="h") + pd.to_timedelta(t % 100, unit="m")
    return (utc + pd.Timedelta(hours=C.LOCAL_UTC_OFFSET_HOURS)).dt.normalize()


# Apply cleaning steps 1-6 and record how many rows survive each step.
def clean_fires(raw, counts=None):
    counts = {} if counts is None else counts
    df = raw.copy()
    counts["raw"] = len(df)

    df = df[(df["longitude"] >= C.WEST) & (df["longitude"] < C.EAST)
            & (df["latitude"] >= C.SOUTH) & (df["latitude"] < C.NORTH)]
    counts["in_box"] = len(df)

    df = df[df["confidence"].astype(str).str.lower() != "l"]
    counts["no_low_confidence"] = len(df)

    df = df[pd.to_numeric(df["type"]) == 0]
    counts["vegetation_only"] = len(df)

    df = df.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time"])
    counts["no_duplicates"] = len(df)

    df = df[KEEP_COLS].copy()
    # Night passes (~21:00 UTC) belong to the next Pakistan day, which is how the weather table is dated.
    df["local_date"] = to_local_date(df["acq_date"], df["acq_time"])
    df = df[(df["local_date"] >= C.START) & (df["local_date"] <= C.END)]
    counts["in_date_range"] = len(df)

    row, col = cell_index(df["latitude"], df["longitude"])
    df["cell_id"] = make_cell_id(row, col)
    df["frp"] = df["frp"].astype("float32")
    df["type"] = df["type"].astype("int8")
    return df.reset_index(drop=True), counts


# Step 7: keep only detections inside forest blocks and stop if too few are left.
def keep_forest_fires(fires, cells, counts=None):
    counts = {} if counts is None else counts
    forest_ids = set(cells.loc[cells["is_forest"], "cell_id"])
    out = fires[fires["cell_id"].isin(forest_ids)].reset_index(drop=True)
    counts["in_forest_blocks"] = len(out)
    if len(out) < C.MIN_FOREST_FIRES:
        raise ValueError(f"Only {len(out)} fires left after the forest filter (expected >= {C.MIN_FOREST_FIRES}).")
    return out, counts


# Full fire step: load, clean, forest filter. Returns the cleaned table and the step counts.
def build_fires(cells, folder=C.FIRMS_DIR):
    fires, counts = clean_fires(load_raw_fires(folder))
    counts["fire_cells_before_forest"] = int(fires["cell_id"].nunique())
    fires, counts = keep_forest_fires(fires, cells, counts)
    counts["fire_cells_after_forest"] = int(fires["cell_id"].nunique())
    counts["fire_block_days"] = int(fires[["cell_id", "local_date"]].drop_duplicates().shape[0])
    return fires, counts
