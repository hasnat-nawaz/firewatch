"""
REGRESSION (core task): how big will the fire be? Hurdle model: trained only on rows where a fire
happens in the next 3 days, predicting log1p(total FRP). expected_frp = risk_score x predicted FRP if fire.
Baselines: median -> Ridge -> LightGBM.
"""
import lightgbm as lgb
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model_pipeline import settings as S
from model_pipeline.experiments import log_runs, reg_metrics


# The three regression models compared.
def make_regressor(name):
    if name == "median":
        return DummyRegressor(strategy="median")
    if name == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=S.SEED, verbose=-1)


# Train all regressors on fire rows only, keep the best by val MAE, return it with its test metrics.
def run_regression(train, val, test, feats, run_id, data="full"):
    fire = lambda d: d[d[S.MAIN_TARGET] == 1]  # noqa: E731
    tr, va, te = fire(train), fire(val), fire(test)
    y = lambda d: np.log1p(d["frp_next_3d"].to_numpy())  # noqa: E731
    best = None
    for name in ("median", "ridge", "lightgbm"):
        model = make_regressor(name).fit(tr[feats], y(tr))
        m = {s: reg_metrics(y(d), model.predict(d[feats])) for s, d in (("train", tr), ("val", va), ("test", te))}
        log_runs(run_id, "regression", name, "full", "log1p(frp_next_3d)", m, data)
        print(f"  {name:<10} val MAE(log) {m['val']['mae_log']:.3f}  R2 {m['val']['r2_log']:.3f}")
        if best is None or m["val"]["mae_log"] < best[2]["val"]["mae_log"]:
            best = (name, model, m)
    name, model, m = best
    return {"model": model, "features": feats, "name": name}, m
