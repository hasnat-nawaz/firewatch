"""
ML tests on the production model (models/production/) using the committed sample table:
it loads, gives the right shape, scores well enough, and behaves sensibly when weather gets worse.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from api.model_store import ModelStore
from data_pipeline import config as C
from model_pipeline.data import WEATHER_PCA_INPUT
from model_pipeline.recommend import make_zones


# Load the model and the sample once.
@pytest.fixture(scope="module")
def setup():
    s = ModelStore()
    df = pd.read_parquet(C.FIXTURE_FILE)
    return s, df[df["split"].isin(["val", "test"])].reset_index(drop=True)


# The model returns one probability between 0 and 1 per row, and a positive fire size.
def test_shapes(setup):
    s, df = setup
    p, frp = s.risk(df[s.all_features]), s.frp_if_fire(df[s.all_features])
    assert p.shape == (len(df),) and frp.shape == (len(df),)
    assert ((p >= 0) & (p <= 1)).all() and (frp >= 0).all()


# On unseen years (val + test rows of the sample, ~10% fires) PR-AUC must be well above chance.
def test_min_pr_auc(setup):
    s, df = setup
    pr = average_precision_score(df[s.clf["target"]], s.risk(df[s.all_features]))
    assert pr > 2 * df[s.clf["target"]].mean()


# Hotter, drier and windier weather must not lower the average risk.
def test_worse_weather_raises_risk(setup):
    s, df = setup
    worse = df.copy()
    for c, d in (("temperature_2m_max", 5), ("tmax_7d_mean", 5), ("vapour_pressure_deficit_max", 1),
                 ("vpd_7d_mean", 1), ("wind_gusts_10m_max", 10)):
        worse[c] = worse[c] + d
    for c in ("relative_humidity_2m_min", "rh_min_7d_mean"):
        worse[c] = np.maximum(worse[c] - 15, 1)
    worse["rain_7d"], worse["precipitation_sum"] = 0.0, 0.0
    pca_cols = [c for c in s.all_features if c.startswith("pca_")]
    if pca_cols:
        worse[pca_cols] = s.pca.transform(worse[WEATHER_PCA_INPUT].to_numpy(float))[:, :len(pca_cols)]
    assert s.risk(worse[s.all_features]).mean() >= s.risk(df[s.all_features]).mean()


# DBSCAN links neighbouring blocks (~5 km apart) and keeps a far block as its own zone.
def test_zones():
    z = make_zones(np.array([34.0, 34.05, 35.0]), np.array([73.0, 73.0, 72.0]))
    assert z[0] == z[1] and z[2] != z[0]
