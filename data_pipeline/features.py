"""
Build the training table: one row per forest block per day, with weather,
fire history, neighbour, seasonal and calendar features plus the three targets.
Everything is computed on (block x day) numpy grids, so there are no Python loops over rows.
Rule: a feature on day t only uses data up to and including day t.
"""
import numpy as np
import pandas as pd

from data_pipeline import config as C
from data_pipeline.grid import box_rows_cols, cell_index
from data_pipeline.transforms import add_pca, fit_block_types, fit_pca

WEATHER_HISTORY = ["rain_7d", "rain_30d", "days_since_rain", "tmax_7d_mean", "rh_min_7d_mean", "vpd_7d_mean"]
FIRE_HISTORY = ["fires_1d", "fires_7d", "fires_30d", "days_since_fire", "frp_7d"]
SEASONAL = ["seasonal_years_with_fire", "seasonal_fire_days_avg", "seasonal_years_available"]
CALENDAR = ["month", "doy_sin", "doy_cos"]
TARGETS = ["fire_tomorrow", "fire_next_3d", "frp_next_3d"]
WEATHER_FEATURES = C.WEATHER_VARS + WEATHER_HISTORY


# Every calendar day from START to END.
def all_days():
    return pd.date_range(C.START, C.END, freq="D")


# Sum over the last `w` days including today, along the last axis.
def rolling_sum(a, w):
    cs = np.cumsum(a, axis=-1, dtype="float64")
    out = cs.copy()
    out[..., w:] = cs[..., w:] - cs[..., :-w]
    return out


# Sum over the next `h` days (t+1 .. t+h), not including today. The last h days only see what is left.
def future_sum(a, h):
    zero = np.zeros(a.shape[:-1] + (1,))
    cs = np.concatenate([zero, np.cumsum(a, axis=-1, dtype="float64")], axis=-1)
    n = a.shape[-1]
    t = np.arange(n)
    return cs[..., np.minimum(t + 1 + h, n)] - cs[..., t + 1]


# Days since the last day the event happened (0 = today). `never` is used when it has not happened yet.
def days_since(event, never):
    idx = np.arange(event.shape[-1])
    last = np.maximum.accumulate(np.where(event, idx, -1), axis=-1)
    return np.where(last < 0, never, idx - last)


# Sum of the 8 surrounding blocks for a (rows, cols, days) grid; the block itself is not counted.
def neighbour_sum(grid):
    p = np.pad(grid, ((1, 1), (1, 1), (0, 0)))
    out = np.zeros_like(grid)
    r, c = grid.shape[:2]
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                out += p[1 + dr:1 + dr + r, 1 + dc:1 + dc + c]
    return out


# Daily detection count and FRP sum on the full box grid: arrays of shape (rows, cols, days).
def fire_grids(fires, days):
    rows, cols = box_rows_cols()
    r, c = cell_index(fires["latitude"], fires["longitude"])
    d = (fires["local_date"].values - days[0].to_datetime64()) // np.timedelta64(1, "D")
    counts = np.zeros((len(rows), len(cols), len(days)))
    frp = np.zeros_like(counts)
    np.add.at(counts, (r - rows[0], c - cols[0], d), 1)
    np.add.at(frp, (r - rows[0], c - cols[0], d), fires["frp"].values)
    return counts, frp


# Weather today + 7/30 day history for each of the 25 points: dict of name -> (points, days) array.
def weather_features(weather, points, days):
    w = weather.set_index(["w_lat", "w_lon", "date"]).sort_index()
    out = {}
    for v in C.WEATHER_VARS:
        out[v] = np.stack([w.loc[(la, lo), v].reindex(days).to_numpy(dtype="float64") for la, lo in points])
    if any(np.isnan(a).any() for a in out.values()):
        raise ValueError("weather.parquet is missing days for some points")
    rain = out["precipitation_sum"]
    idx = np.arange(len(days))
    out["rain_7d"] = rolling_sum(rain, 7)
    out["rain_30d"] = rolling_sum(rain, 30)
    # No rain seen yet means "at least this many days since the data started".
    out["days_since_rain"] = days_since(rain > C.RAIN_DAY_MM, never=idx + 1)
    out["tmax_7d_mean"] = rolling_sum(out["temperature_2m_max"], 7) / 7
    out["rh_min_7d_mean"] = rolling_sum(out["relative_humidity_2m_min"], 7) / 7
    out["vpd_7d_mean"] = rolling_sum(out["vapour_pressure_deficit_max"], 7) / 7
    return out


# Seasonal history: for the predicted day d=t+1, look at [d-10, d+10] in each EARLIER year only.
def seasonal_features(fire_day, days):
    cum = np.concatenate([np.zeros((fire_day.shape[0], 1)), np.cumsum(fire_day, axis=1)], axis=1)
    n = len(days)
    t_idx = np.arange(n)
    years_with_fire = np.zeros(fire_day.shape)
    fire_days_sum = np.zeros(fire_day.shape)
    available = np.zeros(n)
    target_day = days + pd.Timedelta(days=1)
    for k in range(1, 30):
        centre = target_day - pd.DateOffset(years=k)
        s = (centre - pd.Timedelta(days=C.SEASONAL_HALF_WINDOW) - days[0]).days.to_numpy()
        e = (centre + pd.Timedelta(days=C.SEASONAL_HALF_WINDOW) - days[0]).days.to_numpy()
        ok = s >= 0
        if not ok.any():
            break
        # Safety net against leakage: every window used must end on or before the row's own day.
        assert (e[ok] <= t_idx[ok]).all()
        n_fire_days = cum[:, e[ok] + 1] - cum[:, s[ok]]
        years_with_fire[:, ok] += n_fire_days > 0
        fire_days_sum[:, ok] += n_fire_days
        available[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(available > 0, years_with_fire / available, np.nan)
        avg = np.where(available > 0, fire_days_sum / available, np.nan)
    return share, avg, np.broadcast_to(available, fire_day.shape)


# Split label for each day, and which days become rows (full 30-day history, full 3-day future window).
def split_and_keep(days):
    split = np.full(len(days), "", dtype=object)
    keep = np.zeros(len(days), dtype=bool)
    keep[C.HISTORY_DAYS - 1: len(days) - C.HORIZON_DAYS] = True
    for name, (a, b) in C.SPLITS.items():
        inside = (days >= a) & (days <= b)
        split[inside] = name
        if name != "test":
            # Drop the last 3 days of train and val so no target window crosses into the next split.
            keep &= ~((days > pd.Timestamp(b) - pd.Timedelta(days=C.HORIZON_DAYS)) & (days <= b))
    keep &= split != ""
    return split, keep


# Glue everything together into one DataFrame; also returns fitted transforms and stats for the report.
def build_training_table(fires, cells, weather):
    days = all_days()
    split, keep = split_and_keep(days)
    forest = cells[cells["is_forest"]].sort_values(["row", "col"]).reset_index(drop=True)
    rows, cols = box_rows_cols()
    ri, ci = forest["row"].to_numpy() - rows[0], forest["col"].to_numpy() - cols[0]

    counts_g, frp_g = fire_grids(fires, days)
    nbr_g = neighbour_sum(counts_g)
    counts, frp, nbr = counts_g[ri, ci], frp_g[ri, ci], nbr_g[ri, ci]
    fire_day = counts > 0

    feats = {
        "fires_1d": counts,
        "fires_7d": rolling_sum(counts, 7),
        "fires_30d": rolling_sum(counts, 30),
        "days_since_fire": np.minimum(days_since(fire_day, never=C.DAYS_SINCE_FIRE_CAP), C.DAYS_SINCE_FIRE_CAP),
        "frp_7d": np.maximum(rolling_sum(frp, 7), 0),
        "nbr_fires_7d": rolling_sum(nbr, 7),
        "fire_tomorrow": np.concatenate([fire_day[:, 1:], np.zeros((len(forest), 1), bool)], axis=1),
        "fire_next_3d": future_sum(counts, C.HORIZON_DAYS) > 0,
        "frp_next_3d": np.maximum(future_sum(frp, C.HORIZON_DAYS), 0),
    }
    share, avg, avail = seasonal_features(fire_day, days)
    feats.update(seasonal_years_with_fire=share, seasonal_fire_days_avg=avg, seasonal_years_available=avail)

    cell_points = list(zip(forest["w_lat"].round(2), forest["w_lon"].round(2), strict=True))
    points = sorted(set(cell_points))
    wfeat = weather_features(weather, points, days)
    p_of_cell = np.array([points.index(p) for p in cell_points])

    train_days = keep & (split == "train")
    block_type, block_info = fit_block_types(fire_day, days, forest["forest_frac"].to_numpy(), train_days)
    pca_model, pca_info = fit_pca(wfeat, WEATHER_FEATURES, train_days)

    n_cells, n_keep = len(forest), int(keep.sum())
    kd = days[keep]
    flat = lambda a: np.asarray(a)[:, keep].ravel()  # noqa: E731
    per_cell = lambda v: np.repeat(np.asarray(v), n_keep)  # noqa: E731

    table = {
        "cell_id": pd.Categorical(per_cell(forest["cell_id"])),
        "date": np.tile(kd.values, n_cells),
        "split": pd.Categorical(np.tile(split[keep], n_cells), categories=list(C.SPLITS)),
        "lat": per_cell(forest["lat_c"]).astype("float32"),
        "lon": per_cell(forest["lon_c"]).astype("float32"),
        "forest_frac": per_cell(forest["forest_frac"]).astype("float32"),
        "block_type": per_cell(block_type).astype("int8"),
    }
    for v in WEATHER_FEATURES:
        table[v] = flat(wfeat[v][p_of_cell]).astype("float32")
    for v in ["fires_1d", "fires_7d", "fires_30d", "days_since_fire"]:
        table[v] = flat(feats[v]).astype("int16")
    table["days_since_rain"] = table["days_since_rain"].astype("int16")
    table["frp_7d"] = flat(feats["frp_7d"]).astype("float32")
    table["nbr_fires_7d"] = flat(feats["nbr_fires_7d"]).astype("int16")
    table["seasonal_years_with_fire"] = flat(share).astype("float32")
    table["seasonal_fire_days_avg"] = flat(avg).astype("float32")
    table["seasonal_years_available"] = flat(avail).astype("int8")
    table["month"] = np.tile(kd.month.to_numpy(), n_cells).astype("int8")
    doy = np.tile(kd.dayofyear.to_numpy(), n_cells)
    table["doy_sin"] = np.sin(2 * np.pi * doy / 365.25).astype("float32")
    table["doy_cos"] = np.cos(2 * np.pi * doy / 365.25).astype("float32")
    table.update(add_pca(pca_model, wfeat, WEATHER_FEATURES, p_of_cell, keep))
    table["fire_tomorrow"] = flat(feats["fire_tomorrow"]).astype("int8")
    table["fire_next_3d"] = flat(feats["fire_next_3d"]).astype("int8")
    table["frp_next_3d"] = flat(feats["frp_next_3d"]).astype("float32")

    df = pd.DataFrame(table)
    transforms = {"pca": pca_model, "block_types": pd.DataFrame({"cell_id": forest["cell_id"],
                                                                 "block_type": block_type.astype("int8")})}
    info = {"forest_blocks": n_cells, "days_per_block": n_keep, "weather_points_used": len(points),
            "block_types": block_info, "pca": pca_info}
    return df, transforms, info


# The feature columns only (no ids, no targets), in table order.
def feature_columns(df):
    skip = {"cell_id", "date", "split", *TARGETS}
    return [c for c in df.columns if c not in skip]
