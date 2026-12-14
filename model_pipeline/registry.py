"""
Saving and versioning models: every run goes to models/versions/v{timestamp}/. A run is promoted to
models/production/ (what the API and Docker image serve) only if it passes the quality gate and is not
worse than the model already in production. models/current.json says which version is live.
"""
import json
import shutil
from datetime import datetime

import joblib

from model_pipeline import settings as S
from model_pipeline.data import transforms_dir


# Write every artifact of one run into a new version folder and return its path.
def save_version(clf, reg, serving, forecast, rules, metrics):
    version = datetime.now().strftime("v%Y%m%d_%H%M%S")
    d = S.VERSIONS_DIR / version
    d.mkdir(parents=True)
    joblib.dump(clf, d / "classifier.joblib", compress=3)
    joblib.dump(reg, d / "regressor.joblib", compress=3)
    serving.to_parquet(d / "serving_features.parquet", index=False)
    for name in ("weather_pca.joblib", "block_types.parquet"):
        src = transforms_dir() / name
        if src.exists():
            shutil.copy(src, d / name)
    (d / "forecast.json").write_text(json.dumps(forecast, indent=2))
    (d / "rules.json").write_text(json.dumps(rules, indent=2))
    (d / "metrics.json").write_text(json.dumps({"version": version, **metrics}, indent=2, default=str))
    return d


# Metrics of the model currently in production (None if there is none yet).
def current_metrics():
    if not S.CURRENT_FILE.exists():
        return None
    return json.loads(S.CURRENT_FILE.read_text())


# Quality gate: good enough on its own, and not worse than production on validation PR-AUC.
def passes_gate(metrics, data):
    val, test = metrics["classification"]["val"]["pr_auc"], metrics["classification"]["test"]["pr_auc"]
    if test < S.MIN_PR_AUC[data]:
        return False, f"test PR-AUC {test:.4f} below minimum {S.MIN_PR_AUC[data]}"
    cur = current_metrics()
    if cur and cur.get("data") == data and val < cur["val_pr_auc"] - 0.005:
        return False, f"val PR-AUC {val:.4f} worse than production {cur['val_pr_auc']:.4f}"
    return True, "passed"


# Copy a version folder into models/production/ and record it in models/current.json.
def promote(version_dir, metrics, data):
    if S.PRODUCTION_DIR.exists():
        shutil.rmtree(S.PRODUCTION_DIR)
    shutil.copytree(version_dir, S.PRODUCTION_DIR)
    S.CURRENT_FILE.write_text(json.dumps({
        "version": version_dir.name, "data": data, "promoted_at": datetime.now().isoformat(timespec="seconds"),
        "val_pr_auc": metrics["classification"]["val"]["pr_auc"],
        "test": metrics["classification"]["test"],
    }, indent=2))
