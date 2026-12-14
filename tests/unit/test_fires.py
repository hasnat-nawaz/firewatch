"""Tests for FIRMS cleaning: box, confidence, type, duplicates, local date and the forest filter."""
import pandas as pd
import pytest

from data_pipeline import config as C
from data_pipeline.fires import clean_fires, keep_forest_fires, load_raw_fires, to_local_date


# Build a tiny raw FIRMS-like table.
def raw(rows):
    cols = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "type"]
    return pd.DataFrame(rows, columns=cols)


# Each cleaning rule removes exactly the row it should.
def test_clean_fires_filters():
    df = raw([
        [34.0, 73.0, "2020-05-01", 900, "n", 5.0, 0],    # kept
        [34.0, 75.0, "2020-05-01", 900, "n", 5.0, 0],    # outside box
        [34.0, 73.0, "2020-05-01", 900, "l", 5.0, 0],    # low confidence
        [34.1, 73.1, "2020-05-01", 900, "h", 5.0, 2],    # not vegetation
        [34.0, 73.0, "2020-05-01", 900, "n", 5.0, 0],    # duplicate of row 1
        [35.3, 73.0, "2020-05-01", 900, "n", 5.0, 0],    # on the north edge = outside
    ])
    out, counts = clean_fires(df)
    assert len(out) == 1
    assert counts == {"raw": 6, "in_box": 4, "no_low_confidence": 3, "vegetation_only": 2,
                      "no_duplicates": 1, "in_date_range": 1}
    assert out.loc[0, "cell_id"] == "680_1460"


# A night pass at 21:30 UTC is 02:30 the next day in Pakistan; a day pass stays on the same day.
def test_local_date_night_pass():
    got = to_local_date(pd.Series(["2020-05-01", "2020-05-01"]), pd.Series([2130, 845]))
    assert list(got.dt.strftime("%Y-%m-%d")) == ["2020-05-02", "2020-05-01"]


# The near-real-time file has no `type` column, so the loader sets it to 0; other CSVs are ignored.
def test_load_raw_fires_nrt_without_type(tmp_path):
    raw([[34.0, 73.0, "2020-05-01", 900, "n", 5.0, 0]]).to_csv(tmp_path / "fire_archive_x.csv", index=False)
    raw([[34.0, 73.0, "2020-05-02", 900, "n", 5.0, 0]]).drop(columns="type").to_csv(tmp_path / "fire_nrt_x.csv",
                                                                                     index=False)
    pd.DataFrame({"junk": [1]}).to_csv(tmp_path / "fake.csv", index=False)
    df = load_raw_fires(tmp_path)
    assert len(df) == 2 and (df["type"] == 0).all()


# Fires outside forest blocks are dropped, and too few fires stops the pipeline.
def test_keep_forest_fires(monkeypatch):
    fires = pd.DataFrame({"cell_id": ["1_1", "1_2", "1_2"]})
    cells = pd.DataFrame({"cell_id": ["1_1", "1_2"], "is_forest": [False, True]})
    monkeypatch.setattr(C, "MIN_FOREST_FIRES", 2)
    out, _ = keep_forest_fires(fires, cells)
    assert list(out["cell_id"]) == ["1_2", "1_2"]
    monkeypatch.setattr(C, "MIN_FOREST_FIRES", 3)
    with pytest.raises(ValueError):
        keep_forest_fires(fires, cells)
