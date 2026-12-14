"""
Writes the DeepChecks input for the model that is actually deployed (models/production/), scored on the
committed sample table. CI runs this (Python 3.14) before the DeepChecks job (Python 3.11).
Run:  python -m ml_tests.make_input
"""
import json

import pandas as pd

from api.model_store import ModelStore
from data_pipeline.config import FIXTURE_FILE
from model_pipeline.settings import MIN_PR_AUC, REPORTS_DIR


# Score the sample's train and test rows with the production model and save them with the labels.
def main():
    s = ModelStore()
    df = pd.read_parquet(FIXTURE_FILE)
    df = df[df["split"].isin(["train", "test"])].reset_index(drop=True)
    target = s.clf["target"]
    out = df[s.clf["features"] + [target]].assign(split=df["split"].astype(str), proba=s.risk(df[s.all_features]))
    REPORTS_DIR.mkdir(exist_ok=True)
    out.to_parquet(REPORTS_DIR / "deepchecks_input.parquet", index=False)
    meta = {"label": target, "threshold": s.clf["threshold"], "data": "sample", "min_pr_auc": MIN_PR_AUC["sample"],
            "model_version": s.version}
    (REPORTS_DIR / "deepchecks_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote DeepChecks input for {s.version}: {len(out):,} rows")


if __name__ == "__main__":
    main()
