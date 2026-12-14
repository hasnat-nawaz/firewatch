"""
Data tests on the committed sample of the training table (tests/fixtures/sample.parquet).
CI runs these instead of touching the full table, which never leaves your machine.
"""
import pandas as pd
import pytest

from data_pipeline import config as C
from data_pipeline.validate import TABLE_SCHEMA


# Load the fixture once for all tests in this file.
@pytest.fixture(scope="module")
def sample():
    return pd.read_parquet(C.FIXTURE_FILE)


# The sample passes the same schema as the full table.
def test_sample_matches_schema(sample):
    TABLE_SCHEMA.validate(sample, lazy=True)


# Every split is there, roughly equal in size, with fire rows boosted to about 10%.
def test_sample_shape(sample):
    counts = sample["split"].value_counts()
    assert set(counts.index) == set(C.SPLITS)
    assert counts.min() >= 0.9 * counts.max()
    assert 0.05 <= sample["fire_next_3d"].mean() <= 0.15


# No row in train/val has a target window that reaches into the next split.
def test_no_target_crosses_split(sample):
    for s in ("train", "val"):
        end = pd.Timestamp(C.SPLITS[s][1])
        assert sample.loc[sample["split"] == s, "date"].max() <= end - pd.Timedelta(days=C.HORIZON_DAYS)
