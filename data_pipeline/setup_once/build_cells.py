"""
ONE-TIME step: read the two ESA WorldCover 2021 tiles and work out, for every
0.05 degree block in the study box, what share of it is tree/shrub/grass.
Writes data/processed/cells.parquet (one row per block, ~1,520 rows).
"""
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from data_pipeline import config as C
from data_pipeline.grid import box_rows_cols, make_cell_id, nearest_weather_point

PIXELS_PER_DEG = 12_000
PIXELS_PER_CELL = round(C.CELL * PIXELS_PER_DEG)


# Path of one WorldCover tile, e.g. N33E072.
def tile_path(tile):
    return C.WORLDCOVER_DIR / f"ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"


# Forest share for every block in one strip (one block row) of one tile.
def strip_forest_frac(src, row, cols):
    top, left = src.bounds.top, src.bounds.left
    north = (row + 1) * C.CELL
    west = cols[0] * C.CELL
    win = Window(col_off=round((west - left) * PIXELS_PER_DEG), row_off=round((top - north) * PIXELS_PER_DEG),
                 width=len(cols) * PIXELS_PER_CELL, height=PIXELS_PER_CELL)
    # Read only a 600-pixel-high strip so the 36,000 x 36,000 tile never sits in memory.
    pix = src.read(1, window=win)
    forest = np.isin(pix, C.FOREST_CLASSES)
    blocks = forest.reshape(PIXELS_PER_CELL, len(cols), PIXELS_PER_CELL)
    return blocks.mean(axis=(0, 2))


# Loop over all block rows and both tiles and collect forest_frac per block.
def compute_forest_frac():
    rows, cols = box_rows_cols()
    out = []
    for tile in C.WORLDCOVER_TILES:
        path = tile_path(tile)
        if not path.exists():
            raise FileNotFoundError(f"Missing WorldCover tile {path}. Download it first (see README).")
        with rasterio.open(path) as src:
            b = src.bounds
            tile_cols = cols[(cols * C.CELL >= b.left - 1e-9) & ((cols + 1) * C.CELL <= b.right + 1e-9)]
            if len(tile_cols) == 0:
                continue
            for row in rows:
                frac = strip_forest_frac(src, row, tile_cols)
                out.append(pd.DataFrame({"row": row, "col": tile_cols, "forest_frac": frac}))
    return pd.concat(out, ignore_index=True)


# Build the full cells table: ids, centres, forest flag and nearest weather point.
def build_cells():
    df = compute_forest_frac().sort_values(["row", "col"]).reset_index(drop=True)
    df["cell_id"] = make_cell_id(df["row"], df["col"])
    df["lat_c"] = ((df["row"] + 0.5) * C.CELL).round(4)
    df["lon_c"] = ((df["col"] + 0.5) * C.CELL).round(4)
    df["is_forest"] = df["forest_frac"] > C.FOREST_MIN_FRAC
    df["w_lat"], df["w_lon"] = nearest_weather_point(df["lat_c"], df["lon_c"])
    df["row"] = df["row"].astype("int16")
    df["col"] = df["col"].astype("int16")
    df["forest_frac"] = df["forest_frac"].astype("float32")
    return df[["cell_id", "row", "col", "lat_c", "lon_c", "forest_frac", "is_forest", "w_lat", "w_lon"]]


# Build and save cells.parquet, then print a short summary.
def main():
    cells = build_cells()
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(C.CELLS_FILE, index=False)
    print(f"Saved {C.CELLS_FILE.name}: {len(cells)} blocks, {int(cells['is_forest'].sum())} forest blocks")
    return cells


if __name__ == "__main__":
    main()
