"""
Tests for the feature builder: window helpers, no look-ahead, seasonal history,
split boundaries, and one end-to-end build on small synthetic data.
"""
import numpy as np
import pandas as pd

from data_pipeline import config as C
from data_pipeline.features import (
    all_days,
    build_training_table,
    days_since,
    future_sum,
    neighbour_sum,
    rolling_sum,
    seasonal_features,
    split_and_keep,
)
from data_pipeline.validate import TABLE_SCHEMA


# Rolling sums include today and the past only; future sums include only the next days.
def test_rolling_and_future_sum():
    a = np.array([[1, 0, 2, 0, 3]], dtype=float)
    assert rolling_sum(a, 2).tolist() == [[1, 1, 2, 2, 3]]
    assert future_sum(a, 2).tolist() == [[2, 2, 3, 3, 0]]


# Days since the last event; before the first event we get the `never` value.
def test_days_since():
    ev = np.array([[False, True, False, False, True]])
    assert days_since(ev, never=99).tolist() == [[99, 0, 1, 2, 0]]


# Neighbour sum counts the 8 surrounding blocks but not the block itself.
def test_neighbour_sum():
    g = np.zeros((3, 3, 1))
    g[1, 1, 0] = 5
    g[0, 0, 0] = 1
    out = neighbour_sum(g)[:, :, 0]
    assert out[1, 1] == 1 and out[0, 0] == 5 and out[2, 2] == 5 and out[0, 2] == 5


# Seasonal features only use earlier years; the row's own year never leaks in.
def test_seasonal_no_leak():
    days = pd.date_range("2012-01-01", "2015-12-31")
    fire = np.zeros((1, len(days)), bool)
    fire[0, days.get_loc(pd.Timestamp("2013-06-15"))] = True
    share, avg, avail = seasonal_features(fire, days)
    at = lambda d: days.get_loc(pd.Timestamp(d))  # noqa: E731
    assert np.isnan(share[0, at("2012-06-14")]) and avail[0, at("2012-06-14")] == 0  # no earlier year yet
    assert share[0, at("2013-06-14")] == 0 and avail[0, at("2013-06-14")] == 1      # 2013 fire is still future
    assert share[0, at("2014-06-14")] == 0.5 and avail[0, at("2014-06-14")] == 2    # 2013 yes, 2012 no
    assert np.isclose(share[0, at("2015-06-14")], 1 / 3) and avg[0, at("2015-06-14")] == 1 / 3


# Train and val lose their last 3 days, and the first 29 days have no full 30-day history.
def test_split_and_keep():
    days = all_days()
    split, keep = split_and_keep(days)
    kept = pd.Series(split[keep], index=days[keep])
    assert kept.index.min() == pd.Timestamp(C.START) + pd.Timedelta(days=C.HISTORY_DAYS - 1)
    assert kept[kept == "train"].index.max() == pd.Timestamp("2021-12-28")
    assert kept[kept == "val"].index.max() == pd.Timestamp("2023-12-28")
    assert kept[kept == "test"].index.max() == pd.Timestamp(C.END) - pd.Timedelta(days=C.HORIZON_DAYS)


# Small synthetic world: 8 forest blocks, flat weather, a few fires. The output must pass the schema.
def test_build_training_table_end_to_end():
    ids = [(680 + i // 4, 1460 + i % 4) for i in range(8)] + [(700, 1440)]
    cells = pd.DataFrame({"row": [r for r, _ in ids], "col": [c for _, c in ids]})
    cells["cell_id"] = cells["row"].astype(str) + "_" + cells["col"].astype(str)
    cells["lat_c"], cells["lon_c"] = (cells["row"] + 0.5) * C.CELL, (cells["col"] + 0.5) * C.CELL
    cells["forest_frac"] = np.float32(0.9)
    cells["is_forest"] = [True] * 8 + [False]
    cells["w_lat"], cells["w_lon"] = 34.25, 73.25

    days = all_days()
    weather = pd.DataFrame([(la, lo) for la in C.WEATHER_LATS for lo in C.WEATHER_LONS], columns=["w_lat", "w_lon"])
    weather = weather.merge(pd.DataFrame({"date": days}), how="cross")
    rng = np.random.default_rng(0)
    for v in C.WEATHER_VARS:
        weather[v] = rng.uniform(0, 30, len(weather))

    fire_rows = []
    for i, (r, c) in enumerate(ids[:8]):
        for year in (2013, 2016, 2019, 2022, 2025):
            d = pd.Timestamp(f"{year}-{1 + (i * 3) % 12:02d}-10")
            fire_rows.append({"latitude": (r + 0.5) * C.CELL, "longitude": (c + 0.5) * C.CELL,
                              "local_date": d, "frp": np.float32(4.0), "cell_id": f"{r}_{c}"})
    fires = pd.DataFrame(fire_rows)

    df, transforms, info = build_training_table(fires, cells, weather)
    TABLE_SCHEMA.validate(df, lazy=True)
    assert df["cell_id"].nunique() == 8
    assert df["fire_tomorrow"].sum() == len(fires)
    one = df[(df["cell_id"] == "680_1460") & (df["date"] == pd.Timestamp("2013-01-09"))].iloc[0]
    assert one["fire_tomorrow"] == 1 and one["fires_1d"] == 0
    after = df[(df["cell_id"] == "680_1460") & (df["date"] == pd.Timestamp("2013-01-12"))].iloc[0]
    assert after["fires_7d"] == 1 and after["days_since_fire"] == 2 and after["fire_next_3d"] == 0
    assert set(transforms["block_types"]["cell_id"]) == set(df["cell_id"].astype(str))
    assert info["pca"]["total_explained"] >= C.PCA_VARIANCE
