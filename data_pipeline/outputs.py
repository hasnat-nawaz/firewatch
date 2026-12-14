"""
Everything the pipeline writes at the end: the training table (parquet, optional CSV),
the fitted transforms, the small CI sample, a JSON report and the summary section in README.md.
"""
import json
from datetime import datetime

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv

from data_pipeline import config as C
from data_pipeline.features import TARGETS, feature_columns

SUMMARY_START = "<!-- TABLE_SUMMARY_START -->"
SUMMARY_END = "<!-- TABLE_SUMMARY_END -->"


# Save the training table as parquet, plus the fitted PCA and block types the model stage will need.
def save_table(df, transforms):
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(C.TABLE_FILE, index=False)
    C.TRANSFORMS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(transforms["pca"], C.TRANSFORMS_DIR / "weather_pca.joblib")
    transforms["block_types"].to_parquet(C.TRANSFORMS_DIR / "block_types.parquet", index=False)


# Write the full table as CSV (about 1.5 GB, so only when asked). pyarrow is much faster than pandas here.
def save_csv(df, path=C.TABLE_CSV):
    out = df.assign(cell_id=df["cell_id"].astype(str), split=df["split"].astype(str),
                    date=df["date"].dt.strftime("%Y-%m-%d"))
    pacsv.write_csv(pa.Table.from_pandas(out, preserve_index=False), path)
    return path


# Small sample for CI and quick looks: each split gets the same share, with fire rows boosted to ~10%.
def make_sample(df, n=C.FIXTURE_ROWS, pos_share=C.FIXTURE_POS_SHARE):
    rng = np.random.default_rng(C.RANDOM_SEED)
    parts = []
    per_split = n // len(C.SPLITS)
    for s in C.SPLITS:
        part = df[df["split"] == s]
        pos = part.index[part["fire_next_3d"] == 1].to_numpy()
        neg = part.index[part["fire_next_3d"] == 0].to_numpy()
        n_pos = min(len(pos), round(per_split * pos_share))
        parts += [rng.choice(pos, n_pos, replace=False), rng.choice(neg, per_split - n_pos, replace=False)]
    sample = df.loc[np.sort(np.concatenate(parts))].reset_index(drop=True)
    sample["cell_id"] = sample["cell_id"].cat.remove_unused_categories()
    return sample


# Save the sample as the committed CI fixture and as a CSV you can open in Excel.
def save_sample(sample):
    C.FIXTURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(C.FIXTURE_FILE, index=False)
    sample.to_csv(C.SAMPLE_CSV, index=False)


# Collect the numbers that describe the final table (rows, positives per split, missing values, ...).
def table_stats(df):
    splits = {}
    for s in C.SPLITS:
        part = df[df["split"] == s]
        fires = part[part["fire_next_3d"] == 1]["frp_next_3d"]
        splits[s] = {
            "rows": int(len(part)),
            "from": str(part["date"].min().date()),
            "to": str(part["date"].max().date()),
            "fire_tomorrow_rate_pct": round(100 * float(part["fire_tomorrow"].mean()), 3),
            "fire_next_3d_rate_pct": round(100 * float(part["fire_next_3d"].mean()), 3),
            "fire_tomorrow_positives": int(part["fire_tomorrow"].sum()),
            "fire_next_3d_positives": int(part["fire_next_3d"].sum()),
            "frp_next_3d_median_when_fire": round(float(fires.median()), 2) if len(fires) else None,
        }
    missing = df.isna().sum()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "feature_columns": feature_columns(df),
        "targets": TARGETS,
        "blocks": int(df["cell_id"].nunique()),
        "date_from": str(df["date"].min().date()),
        "date_to": str(df["date"].max().date()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 2**20, 1),
        "parquet_mb": round(C.TABLE_FILE.stat().st_size / 2**20, 1) if C.TABLE_FILE.exists() else None,
        "splits": splits,
        "missing_values": {k: int(v) for k, v in missing[missing > 0].items()},
    }


# Write the full pipeline report as JSON (step counts, table stats, block types, PCA).
def save_report(report):
    report = {"generated_at": datetime.now().isoformat(timespec="seconds"), **report}
    C.REPORT_FILE.write_text(json.dumps(report, indent=2))
    return report


# Turn the report into a short markdown section.
def summary_markdown(r):
    t, f = r["table"], r["fire_cleaning"]
    lines = [
        f"_Auto-written by the data pipeline on {r['generated_at'][:10]}. "
        "Full numbers: `data/processed/pipeline_report.json`._",
        "",
        f"- **Rows:** {t['rows']:,} (= {t['blocks']} forest blocks x {r['build']['days_per_block']:,} days)",
        f"- **Columns:** {t['columns']} = 3 id columns + {len(t['feature_columns'])} features + 3 targets",
        f"- **Dates:** {t['date_from']} to {t['date_to']}",
        f"- **File size:** {t['parquet_mb']} MB parquet ({t['memory_mb']} MB in memory)",
        f"- **Fire detections used:** {f['in_forest_blocks']:,} (from {f['raw']:,} raw)",
        f"- **Block types (K-Means, k={r['build']['block_types']['k_chosen']} + quiet):** "
        + ", ".join(f"type {b['block_type']}: {b['blocks']} blocks" for b in r["build"]["block_types"]["types"]),
        f"- **PCA:** {r['build']['pca']['n_components']} components keep "
        f"{100 * r['build']['pca']['total_explained']:.1f}% of the weather variance",
        f"- **Empty values:** only in {', '.join(f'`{k}`' for k in t['missing_values']) or 'none'} "
        "(no earlier year available yet, mostly 2012)",
        "",
        "| Split | Dates | Rows | fire_tomorrow = 1 | fire_next_3d = 1 | median FRP when fire (MW) |",
        "|---|---|---|---|---|---|",
    ]
    for s, v in t["splits"].items():
        lines.append(f"| {s} | {v['from']} to {v['to']} | {v['rows']:,} | {v['fire_tomorrow_positives']:,} "
                     f"({v['fire_tomorrow_rate_pct']}%) | {v['fire_next_3d_positives']:,} "
                     f"({v['fire_next_3d_rate_pct']}%) | {v['frp_next_3d_median_when_fire']} |")
    return "\n".join(lines)


# Replace the text between the summary markers in README.md with the fresh summary.
def update_readme(report):
    if not C.README_FILE.exists():
        return False
    text = C.README_FILE.read_text(encoding="utf-8")
    if SUMMARY_START not in text or SUMMARY_END not in text:
        return False
    head, rest = text.split(SUMMARY_START, 1)
    _, tail = rest.split(SUMMARY_END, 1)
    new = f"{head}{SUMMARY_START}\n{summary_markdown(report)}\n{SUMMARY_END}{tail}"
    C.README_FILE.write_text(new, encoding="utf-8")
    return True
