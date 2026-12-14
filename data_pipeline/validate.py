"""
Data checks (Pandera schemas) for every table the pipeline reads or writes:
weather, cells, cleaned fires and the final training table.
Run on any training table file:  python -m data_pipeline.validate tests/fixtures/sample.parquet
"""
import sys
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

from data_pipeline import config as C

Check, Col = pa.Check, pa.Column

WEATHER_SCHEMA = pa.DataFrameSchema(
    {
        "date": Col("datetime64[us]", coerce=True),
        **{v: Col(float, nullable=False, coerce=True) for v in C.WEATHER_VARS},
        "w_lat": Col(float, Check.isin(C.WEATHER_LATS)),
        "w_lon": Col(float, Check.isin(C.WEATHER_LONS)),
    },
    unique=["w_lat", "w_lon", "date"],
)

CELLS_SCHEMA = pa.DataFrameSchema(
    {
        "cell_id": Col(str, Check.str_matches(r"^\d+_\d+$"), unique=True),
        "forest_frac": Col("float32", Check.in_range(0, 1)),
        "is_forest": Col(bool),
        "w_lat": Col(float, Check.isin(C.WEATHER_LATS)),
        "w_lon": Col(float, Check.isin(C.WEATHER_LONS)),
    },
)

FIRES_SCHEMA = pa.DataFrameSchema(
    {
        "latitude": Col(float, Check.in_range(C.SOUTH, C.NORTH, include_max=False)),
        "longitude": Col(float, Check.in_range(C.WEST, C.EAST, include_max=False)),
        "confidence": Col(str, Check.isin(["n", "h"])),
        "frp": Col("float32", Check.ge(0)),
        "type": Col("int8", Check.eq(0)),
        "local_date": Col("datetime64[us]", Check.in_range(pd.Timestamp(C.START), pd.Timestamp(C.END)), coerce=True),
        "cell_id": Col(str, Check.str_matches(r"^\d+_\d+$")),
    },
)

f32 = lambda *checks, nullable=False: Col("float32", list(checks), nullable=nullable)  # noqa: E731
i16 = lambda *checks: Col("int16", list(checks))  # noqa: E731

TABLE_SCHEMA = pa.DataFrameSchema(
    {
        "cell_id": Col("category"),
        "date": Col("datetime64[us]", Check.in_range(pd.Timestamp(C.START), pd.Timestamp(C.END)), coerce=True),
        "split": Col("category", Check.isin(list(C.SPLITS))),
        "lat": f32(Check.in_range(C.SOUTH, C.NORTH)),
        "lon": f32(Check.in_range(C.WEST, C.EAST)),
        "forest_frac": f32(Check.in_range(C.FOREST_MIN_FRAC, 1)),
        "block_type": Col("int8", Check.ge(0)),
        **{v: f32() for v in C.WEATHER_VARS},
        "rain_7d": f32(Check.ge(0)),
        "rain_30d": f32(Check.ge(0)),
        "days_since_rain": i16(Check.ge(0)),
        "tmax_7d_mean": f32(),
        "rh_min_7d_mean": f32(Check.in_range(0, 100)),
        "vpd_7d_mean": f32(Check.ge(0)),
        "fires_1d": i16(Check.ge(0)),
        "fires_7d": i16(Check.ge(0)),
        "fires_30d": i16(Check.ge(0)),
        "days_since_fire": i16(Check.in_range(0, C.DAYS_SINCE_FIRE_CAP)),
        "frp_7d": f32(Check.ge(0)),
        "nbr_fires_7d": i16(Check.ge(0)),
        "seasonal_years_with_fire": f32(Check.in_range(0, 1), nullable=True),
        "seasonal_fire_days_avg": f32(Check.ge(0), nullable=True),
        "seasonal_years_available": Col("int8", Check.ge(0)),
        "month": Col("int8", Check.in_range(1, 12)),
        "doy_sin": f32(Check.in_range(-1, 1)),
        "doy_cos": f32(Check.in_range(-1, 1)),
        r"^pca_\d+$": Col("float32", regex=True),
        "fire_tomorrow": Col("int8", Check.isin([0, 1])),
        "fire_next_3d": Col("int8", Check.isin([0, 1])),
        "frp_next_3d": f32(Check.ge(0)),
    },
    checks=[
        Check(lambda d: (d["fire_next_3d"] >= d["fire_tomorrow"]).all(), error="fire_tomorrow=1 needs fire_next_3d=1"),
        Check(lambda d: (d.loc[d["fire_next_3d"] == 0, "frp_next_3d"] == 0).all(), error="FRP without a fire"),
        Check(lambda d: (d["fires_1d"] <= d["fires_7d"]).all() & (d["fires_7d"] <= d["fires_30d"]).all(),
              error="fire counts must grow with the window"),
        Check(lambda d: d["seasonal_years_with_fire"].isna().eq(d["seasonal_years_available"] == 0).all(),
              error="seasonal values must be empty exactly when no earlier year is available"),
        Check(lambda d: all(d.loc[d["split"] == s, "date"].between(a, b).all() for s, (a, b) in C.SPLITS.items()),
              error="split labels must match the split dates"),
    ],
    unique=["cell_id", "date"],
    strict=True,
)


# Validate a DataFrame against a schema; lazy=True collects every failure instead of stopping at the first.
def check(df, schema, name):
    schema.validate(df, lazy=True)
    print(f"[ok] {name}: {len(df):,} rows pass all schema checks")
    return df


# Command line: validate a training table parquet file and exit non-zero if it fails.
def main(path):
    df = pd.read_parquet(path)
    try:
        check(df, TABLE_SCHEMA, Path(path).name)
    except pa.errors.SchemaErrors as e:
        print(e.failure_cases.head(30).to_string())
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else C.FIXTURE_FILE)
