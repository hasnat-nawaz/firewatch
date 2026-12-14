"""
Loads the production model folder ONCE at API startup and does all the scoring the endpoints need.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from model_pipeline.data import WEATHER_PCA_INPUT
from model_pipeline.settings import CURRENT_FILE, PRODUCTION_DIR


class ModelStore:
    # Read every artifact from models/production/ into memory.
    def __init__(self, folder: Path = PRODUCTION_DIR):
        if not (folder / "classifier.joblib").exists():
            raise FileNotFoundError(f"No model in {folder}. Train one: python -m model_pipeline.flow")
        self.clf = joblib.load(folder / "classifier.joblib")
        self.reg = joblib.load(folder / "regressor.joblib")
        self.pca = joblib.load(folder / "weather_pca.joblib")
        self.serving = pd.read_parquet(folder / "serving_features.parquet")
        self.forest_cells = set(pd.read_parquet(folder / "block_types.parquet")["cell_id"].astype(str))
        rules = json.loads((folder / "rules.json").read_text())
        self.rules, self.cuts = rules["rules"], rules["cutoffs"]
        self.forecast = json.loads((folder / "forecast.json").read_text())
        self.metrics = json.loads((folder / "metrics.json").read_text())
        self.current = json.loads(CURRENT_FILE.read_text()) if CURRENT_FILE.exists() else {}
        self.version = self.metrics.get("version", "unknown")
        self.dates = sorted(self.serving["date"].dt.date.unique())
        self.all_features = list(dict.fromkeys(self.clf["features"] + self.reg["features"]))

    # Turn a dict of raw feature values into a 1-row frame, adding the PCA columns if the model needs them.
    def frame_from_features(self, feats):
        df = pd.DataFrame([feats])
        pca_cols = [c for c in self.all_features if c.startswith("pca_")]
        if pca_cols and not set(pca_cols) <= set(df.columns):
            missing = [c for c in WEATHER_PCA_INPUT if c not in df.columns]
            if missing:
                raise KeyError(missing)
            z = self.pca.transform(df[WEATHER_PCA_INPUT].to_numpy(dtype=float))
            for i, c in enumerate(pca_cols):
                df[c] = z[:, i]
        missing = [c for c in self.all_features if c not in df.columns]
        if missing:
            raise KeyError(missing)
        return df[self.all_features].astype(float)

    # Calibrated fire probability (next 3 days) for each row.
    def risk(self, df):
        raw = self.clf["model"].predict_proba(df[self.clf["features"]])[:, 1]
        return self.clf["calibrator"].predict(raw)

    # Expected total fire power (MW) if a fire happens.
    def frp_if_fire(self, df):
        return np.expm1(self.reg["model"].predict(df[self.reg["features"]]))

    # Low / medium / high from the tuned decision threshold.
    def level(self, p):
        thr = self.clf["threshold"]
        return "high" if p >= thr else "medium" if p >= thr / 2 else "low"

    # Rules whose conditions are all true for this row (explains an alert in plain words).
    def matching_rules(self, row, top=3):
        c = self.cuts
        checks = {
            "hot": row.get("temperature_2m_max", -99) > c["tmax"],
            "low_humidity": row.get("relative_humidity_2m_min", 999) < c["rh"],
            "windy": row.get("wind_gusts_10m_max", -99) > c["gust"],
            "high_vpd": row.get("vapour_pressure_deficit_max", -99) > c["vpd"],
            "fire_in_block_7d": row.get("fires_7d", 0) > 0, "fire_nearby_7d": row.get("nbr_fires_7d", 0) > 0,
            "no_rain_7d": row.get("rain_7d", 99) < 1, "season_spring": row.get("month") in (4, 5, 6),
            "season_winter": row.get("month") in (11, 12, 1, 2),
            "burned_same_season_before": (row.get("seasonal_years_with_fire") or 0) > 0.3,
        }
        checks.update({f"block_type_{t}": row.get("block_type") == t for t in range(10)})
        hits = [r for r in self.rules if all(checks.get(cond, False) for cond in r["if"])]
        return hits[:top]

    # Rows of the serving table for one day (latest day if not given).
    def day(self, date=None):
        d = pd.Timestamp(date or self.dates[-1])
        return self.serving[self.serving["date"] == d]
