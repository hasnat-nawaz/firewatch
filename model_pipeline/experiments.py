"""
Metrics shared by all models and the experiment log (reports/experiments.csv).
Every training run appends one row per model, so baseline vs improved can be compared later.
"""
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
)

from model_pipeline import settings as S


# Classification metrics; accuracy is included only to show why it is useless here.
def clf_metrics(y, p, threshold=0.5):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= S.PRECISION_FOR_RECALL
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        f"recall_at_p{int(S.PRECISION_FOR_RECALL * 100)}": float(rec[ok].max()) if ok.any() else 0.0,
        "f1": float(f1_score(y, p >= threshold)),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "accuracy": float(((p >= threshold) == y).mean()),
        "positive_rate": float(np.mean(y)),
    }


# Threshold on val that gives the best F1.
def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[np.argmax(f1[:-1])])


# Regression metrics on the log1p(FRP) scale plus MAE in megawatts.
def reg_metrics(y_log, p_log):
    return {
        "mae_log": float(mean_absolute_error(y_log, p_log)),
        "rmse_log": float(np.sqrt(mean_squared_error(y_log, p_log))),
        "r2_log": float(r2_score(y_log, p_log)),
        "mae_mw": float(mean_absolute_error(np.expm1(y_log), np.expm1(p_log))),
    }


# Append one experiment row per (model, split) to reports/experiments.csv.
def log_runs(run_id, task, model, features, target, metrics_by_split, data="full"):
    rows = [{"run_id": run_id, "time": datetime.now().isoformat(timespec="seconds"), "data": data, "task": task,
             "model": model, "features": features, "target": target, "split": s, **m}
            for s, m in metrics_by_split.items()]
    S.EXPERIMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    if S.EXPERIMENTS_FILE.exists():
        df = pd.concat([pd.read_csv(S.EXPERIMENTS_FILE), df], ignore_index=True)
    df.to_csv(S.EXPERIMENTS_FILE, index=False)
    return rows
