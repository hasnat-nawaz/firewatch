"""
ASSOCIATION RULES: which simple conditions go together with a fire in the next 3 days?
FP-Growth (mlxtend) on bucketed conditions, using all fire rows of the train years plus 4x as many
no-fire rows. Because of that sampling, support is distorted: rank rules by lift and confidence.
"""
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth

from model_pipeline import settings as S


# Turn one row of features into yes/no conditions (cut-offs come from the train data).
def to_items(d, cuts):
    items = {
        "hot": d["temperature_2m_max"] > cuts["tmax"],
        "low_humidity": d["relative_humidity_2m_min"] < cuts["rh"],
        "no_rain_7d": d["rain_7d"] < 1,
        "windy": d["wind_gusts_10m_max"] > cuts["gust"],
        "high_vpd": d["vapour_pressure_deficit_max"] > cuts["vpd"],
        "fire_in_block_7d": d["fires_7d"] > 0,
        "fire_nearby_7d": d["nbr_fires_7d"] > 0,
        "burned_same_season_before": d["seasonal_years_with_fire"].fillna(0) > 0.3,
        "season_spring": d["month"].isin([4, 5, 6]),
        "season_winter": d["month"].isin([11, 12, 1, 2]),
    }
    items.update({f"block_type_{t}": d["block_type"] == t for t in sorted(d["block_type"].unique())})
    items["FIRE"] = d[S.MAIN_TARGET] == 1
    return pd.DataFrame(items).astype(bool)


# Mine the rules whose right-hand side is FIRE; return the cut-offs used and the strongest rules by lift.
def run_rules(train, min_support=0.02, top=25):
    rng = np.random.default_rng(S.SEED)
    pos = train[train[S.MAIN_TARGET] == 1]
    neg = train[train[S.MAIN_TARGET] == 0]
    neg = neg.iloc[rng.choice(len(neg), min(len(neg), 4 * len(pos)), replace=False)]
    d = pd.concat([pos, neg])
    cuts = {"tmax": train["temperature_2m_max"].quantile(0.75), "rh": train["relative_humidity_2m_min"].quantile(0.25),
            "gust": train["wind_gusts_10m_max"].quantile(0.75),
            "vpd": train["vapour_pressure_deficit_max"].quantile(0.75)}
    freq = fpgrowth(to_items(d, cuts), min_support=min_support, use_colnames=True, max_len=4)
    rules = association_rules(freq, metric="lift", min_threshold=1.0)
    rules = rules[rules["consequents"] == frozenset({"FIRE"})].sort_values(["lift", "confidence"], ascending=False)
    found = [{"if": sorted(r.antecedents), "then": "FIRE", "lift": round(float(r.lift), 3),
              "confidence": round(float(r.confidence), 3), "support": round(float(r.support), 4)}
             for r in rules.head(top).itertuples()]
    return {"cutoffs": {k: round(float(v), 3) for k, v in cuts.items()}, "rules": found}
