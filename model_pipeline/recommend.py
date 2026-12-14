"""
RECOMMENDATION + CLUSTERING (core tasks): rank blocks by priority = risk x expected fire size,
send the K drones to the top-K blocks, then group those blocks into patrol zones with DBSCAN.
Evaluated on test days against a random pick and a "historically most fire-prone blocks" pick.
Also used by the API (rank_blocks, make_zones).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from model_pipeline import settings as S

EARTH_KM = 6371.0


# Group block centres into patrol zones (haversine DBSCAN, eps ~8 km). Lone blocks become their own zone.
def make_zones(lat, lon, eps_km=S.ZONE_EPS_KM):
    if len(lat) == 0:
        return np.array([], dtype=int)
    X = np.radians(np.column_stack([lat, lon]))
    labels = DBSCAN(eps=eps_km / EARTH_KM, min_samples=2, metric="haversine").fit_predict(X)
    lone = labels == -1
    labels[lone] = labels.max() + 1 + np.arange(lone.sum())
    return labels


# Top-K blocks for one day by priority, with their patrol zone.
def rank_blocks(day, k=S.TOP_K):
    top = day.sort_values("priority", ascending=False).head(k).copy()
    top["zone"] = make_zones(top["lat"].to_numpy(), top["lon"].to_numpy())
    return top


# Score a ranking on test days: share of picked blocks that really burned, and share of fire power covered.
def evaluate_ranking(df, score_col, k=S.TOP_K):
    hits, cover = [], []
    for _, day in df.groupby("date", sort=False):
        top = day.nlargest(k, score_col)
        hits.append(top[S.MAIN_TARGET].mean())
        total = day["frp_next_3d"].sum()
        if total > 0:
            cover.append(top["frp_next_3d"].sum() / total)
    return {f"hit_rate_at_{k}": float(np.mean(hits)), "frp_covered": float(np.mean(cover))}


# Compare model ranking vs baselines on the test days and describe the patrol zones it makes.
def run_recommendation(train, test, risk, expected_frp):
    rng = np.random.default_rng(S.SEED)
    hist = train.groupby("cell_id", observed=True)["fires_1d"].sum()
    df = test[["cell_id", "date", "lat", "lon", S.MAIN_TARGET, "frp_next_3d"]].copy()
    df["priority"] = risk * expected_frp
    df["random"] = rng.random(len(df))
    df["historical"] = df["cell_id"].map(hist).astype(float).fillna(0) + rng.random(len(df)) * 1e-6
    out = {name: evaluate_ranking(df, col) for name, col in
           (("model_priority", "priority"), ("random", "random"), ("historical_fire_prone", "historical"))}
    zones = [rank_blocks(day)["zone"].nunique() for _, day in df.groupby("date", sort=False)]
    out["zones"] = {"mean_zones_per_day": float(np.mean(zones)), "k": S.TOP_K, "eps_km": S.ZONE_EPS_KM}
    return out


# The days of features the API ships with (latest SERVING_DAYS days of the table, ids + features only).
def serving_table(df, feats):
    last = df["date"].max()
    recent = df[df["date"] > last - pd.Timedelta(days=S.SERVING_DAYS)]
    cols = ["cell_id", "date"] + [c for c in feats if c not in ("cell_id", "date")]
    out = recent[list(dict.fromkeys(cols))].copy()
    out["cell_id"] = out["cell_id"].astype(str)
    return out.reset_index(drop=True)
