"""
DeepChecks ML tests: data integrity, train-vs-test drift and model performance.
Runs in its OWN Python 3.11 environment (DeepChecks does not support Python 3.14 / pandas 3 yet), so it
reads a file instead of loading the models: reports/deepchecks_input.parquet (features, label, model
probability), written by the training flow. HTML reports go to reports/deepchecks/.
Exits with code 1 if a critical check fails, so CI stops before deployment.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from deepchecks.tabular import Dataset
from deepchecks.tabular.suites import data_integrity, model_evaluation, train_test_validation
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "deepchecks"
CAT = ["block_type", "month"]
CRITICAL = {"Mixed Nulls", "Mixed Data Types", "String Mismatch", "Data Duplicates", "Feature Label Correlation Change",
            "Label Drift", "New Category Train Test", "Train Test Samples Mix"}


# Build the train and test DeepChecks datasets plus the model probabilities from the input file.
def load():
    df = pd.read_parquet(REPORTS / "deepchecks_input.parquet")
    meta = json.loads((REPORTS / "deepchecks_meta.json").read_text())
    label = meta["label"]
    feats = [c for c in df.columns if c not in ("split", "proba", label)]
    parts = {}
    for s in ("train", "test"):
        d = df[df["split"] == s].reset_index(drop=True)
        ds = Dataset(d[feats + [label]], label=label, cat_features=[c for c in CAT if c in feats])
        parts[s] = (ds, d["proba"].to_numpy(), d[label].to_numpy())
    return parts, meta


# Names of the checks whose conditions did not pass in a suite result.
def failed_checks(result):
    return sorted({r.get_header() for r in result.get_not_passed_checks()})


# Run the three suites, save HTML reports, and decide pass/fail.
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    parts, meta = load()
    (tr, p_tr, _), (te, p_te, y_te) = parts["train"], parts["test"]
    proba = lambda p: np.c_[1 - p, p]  # noqa: E731
    results = {
        "data_integrity": data_integrity().run(tr),
        "train_test_drift": train_test_validation().run(tr, te),
        "model_evaluation": model_evaluation().run(tr, te, y_proba_train=proba(p_tr), y_proba_test=proba(p_te)),
    }
    problems = []
    summary = {}
    for name, res in results.items():
        html = OUT / f"{name}.html"
        html.unlink(missing_ok=True)
        res.save_as_html(str(html), as_widget=False)
        failed = failed_checks(res)
        summary[name] = failed
        problems += [f"{name}: {c}" for c in failed if c in CRITICAL]
        print(f"{name}: {len(failed)} warnings {failed}")

    pr_auc = float(average_precision_score(y_te, p_te))
    summary["test_pr_auc"] = pr_auc
    if pr_auc < meta["min_pr_auc"]:
        problems.append(f"test PR-AUC {pr_auc:.4f} < {meta['min_pr_auc']}")
    print(f"test PR-AUC {pr_auc:.4f} (minimum {meta['min_pr_auc']})")
    (OUT / "summary.json").write_text(json.dumps({"critical_failures": problems, **summary}, indent=2))
    if problems:
        print("CRITICAL FAILURES:", problems)
        sys.exit(1)
    print("DeepChecks: all critical checks passed")


if __name__ == "__main__":
    main()
