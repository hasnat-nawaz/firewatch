"""
CLASSIFICATION (core task): will a forest block have a fire in the next 3 days (or tomorrow)?
Runs baseline -> improved experiments, picks the best by validation PR-AUC, calibrates it on val,
tunes the decision threshold on val and reports the final numbers on the untouched test set.
"""
import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model_pipeline import settings as S
from model_pipeline.experiments import best_threshold, clf_metrics, log_runs


# Training rows: every fire row plus a random share of no-fire rows (fires are only ~0.7% of rows).
def sample_train(train, target, neg_share=S.NEG_SAMPLE):
    rng = np.random.default_rng(S.SEED)
    keep = (train[target].to_numpy() == 1) | (rng.random(len(train)) < neg_share)
    return train[keep]


# The candidate models, from simple baseline to LightGBM.
def make_model(name, pos_weight):
    if name == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=1000, class_weight="balanced"))
    if name == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=20,
                                                    class_weight="balanced", n_jobs=-1, random_state=S.SEED))
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              scale_pos_weight=pos_weight, random_state=S.SEED, verbose=-1)


# Probability of class 1 for any of our models.
def proba(model, X):
    return model.predict_proba(X)[:, 1]


# Train one model on one feature set / target and return it with val (and train) metrics.
def fit_one(name, feats, target, train, val, train_eval):
    tr = sample_train(train, target)
    pos_weight = (len(tr) - tr[target].sum()) / max(tr[target].sum(), 1)
    model = make_model(name, pos_weight).fit(tr[feats], tr[target])
    pv = proba(model, val[feats])
    return model, pv, {"train": clf_metrics(train_eval[target].to_numpy(), proba(model, train_eval[feats])),
                       "val": clf_metrics(val[target].to_numpy(), pv)}


# Run every classification experiment, then calibrate + threshold the winner and score it on test.
def run_classification(train, val, test, fsets, run_id, data="full"):
    rng = np.random.default_rng(S.SEED)
    train_eval = train[rng.random(len(train)) < (S.TRAIN_EVAL_SAMPLE if data == "full" else 1.0)]
    results = []

    # Heuristic baseline: "recent fires in or around the block" as the risk score.
    for target in ("fire_next_3d", "fire_tomorrow"):
        score = lambda d: (d["fires_7d"] + 0.5 * d["nbr_fires_7d"]).to_numpy(float)  # noqa: E731
        m = {"train": clf_metrics(train_eval[target].to_numpy(), score(train_eval) / (1 + score(train_eval))),
             "val": clf_metrics(val[target].to_numpy(), score(val) / (1 + score(val)))}
        log_runs(run_id, "classification", "recent_fire_rule", "fires_7d+nbr", target, m, data)

    experiments = [("logreg", "full", S.MAIN_TARGET), ("random_forest", "full", S.MAIN_TARGET),
                   ("lightgbm", "no_seasonal", S.MAIN_TARGET), ("lightgbm", "full", S.MAIN_TARGET),
                   ("lightgbm", "full_pca", S.MAIN_TARGET), ("lightgbm", "full", "fire_tomorrow")]
    for name, fset, target in experiments:
        model, pv, m = fit_one(name, fsets[fset], target, train, val, train_eval)
        log_runs(run_id, "classification", name, fset, target, m, data)
        results.append({"model": model, "name": name, "fset": fset, "target": target, "pv": pv,
                        "val_pr_auc": m["val"]["pr_auc"]})
        print(f"  {name:<14} {fset:<12} {target:<14} val PR-AUC {m['val']['pr_auc']:.4f}  "
              f"train PR-AUC {m['train']['pr_auc']:.4f}")

    # Pick the best model for the main target, then calibrate on val (isotonic) and tune the threshold on val.
    best = max((r for r in results if r["target"] == S.MAIN_TARGET), key=lambda r: r["val_pr_auc"])
    feats, target = fsets[best["fset"]], best["target"]
    calib = IsotonicRegression(out_of_bounds="clip").fit(best["pv"], val[target].to_numpy())
    pv_cal = calib.predict(best["pv"])
    thr = best_threshold(val[target].to_numpy(), pv_cal)
    pt_cal = calib.predict(proba(best["model"], test[feats]))
    final = {"val": clf_metrics(val[target].to_numpy(), pv_cal, thr),
             "test": clf_metrics(test[target].to_numpy(), pt_cal, thr)}
    log_runs(run_id, "classification", f"{best['name']}+isotonic", best["fset"], target, final, data)
    print(f"  BEST {best['name']} ({best['fset']}) calibrated: test PR-AUC {final['test']['pr_auc']:.4f}, "
          f"F1 {final['test']['f1']:.3f} at threshold {thr:.3f}")
    artifact = {"model": best["model"], "calibrator": calib, "features": feats, "threshold": thr,
                "target": target, "name": best["name"], "feature_set": best["fset"]}
    return artifact, final, pt_cal
