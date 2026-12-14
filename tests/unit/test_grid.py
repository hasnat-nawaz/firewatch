"""Tests for the 0.05 degree block grid and the nearest-weather-point lookup."""
import numpy as np

from data_pipeline.grid import box_rows_cols, cell_index, make_cell_id, nearest_weather_point


# 0.35 / 0.05 is 6.999... in floating point; rounding first must still give block 7.
def test_cell_index_float_edge():
    row, col = cell_index([0.35, 33.4, 34.0499999], [72.35, 71.8, 73.7999])
    assert list(row) == [7, 668, 680]
    assert list(col) == [1447, 1436, 1475]


# The id is "row_col".
def test_make_cell_id():
    assert list(make_cell_id(np.array([668, 705]), np.array([1436, 1475]))) == ["668_1436", "705_1475"]


# The box is 38 rows x 40 columns = 1,520 blocks.
def test_box_size():
    rows, cols = box_rows_cols()
    assert (len(rows), len(cols)) == (38, 40)
    assert (rows[0], cols[0]) == (668, 1436)


# Points snap to the closest weather point and are clamped to the 5 x 5 grid.
def test_nearest_weather_point():
    lat, lon = nearest_weather_point(np.array([33.425, 34.1, 36.0]), np.array([71.825, 72.6, 70.0]))
    assert list(lat) == [33.25, 34.25, 35.25]
    assert list(lon) == [71.75, 72.75, 71.75]
