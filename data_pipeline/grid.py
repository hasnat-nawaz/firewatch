"""
Grid helpers: turn lat/lon into 0.05 degree fire blocks (cell_id),
list every block in the study box and find each block's nearest weather point.
"""
import numpy as np

from data_pipeline import config as C


# Row/col index of the block that contains each point (round first so 0.35/0.05 does not become 6.999).
def cell_index(lat, lon):
    row = np.floor(np.round(np.asarray(lat, dtype=float) / C.CELL, 6)).astype(int)
    col = np.floor(np.round(np.asarray(lon, dtype=float) / C.CELL, 6)).astype(int)
    return row, col


# Text id "row_col" for each block, e.g. "680_1450".
def make_cell_id(row, col):
    return np.char.add(np.char.add(np.asarray(row).astype(str), "_"), np.asarray(col).astype(str))


# Every block row and column inside the study box (38 rows x 40 columns).
def box_rows_cols():
    rows = np.arange(round(C.SOUTH / C.CELL), round(C.NORTH / C.CELL))
    cols = np.arange(round(C.WEST / C.CELL), round(C.EAST / C.CELL))
    return rows, cols


# Snap a lat/lon to the closest of the 25 weather points, clamped at the edges of the weather grid.
def nearest_weather_point(lat, lon):
    lats, lons = C.WEATHER_LATS, C.WEATHER_LONS
    wlat = np.round(np.round((np.asarray(lat) - lats[0]) / C.WEATHER_STEP) * C.WEATHER_STEP + lats[0], 2)
    wlon = np.round(np.round((np.asarray(lon) - lons[0]) / C.WEATHER_STEP) * C.WEATHER_STEP + lons[0], 2)
    return np.clip(wlat, lats[0], lats[-1]), np.clip(wlon, lons[0], lons[-1])
