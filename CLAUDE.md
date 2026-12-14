# Notes for Claude Code

- Full project brief and decisions: `docs/CONTEXT.md` (read it first). It is a guide, not a hard rule.
- What is actually built, the real folder layout and how to run things: `README.md`. Where the two differ, README wins
  (e.g. code lives in `data_pipeline/` and `model_pipeline/`, not `src/`).
- Stage boundary: `model_pipeline/` only reads `data/processed/training_table.parquet` and `data/processed/transforms/`
  (via `model_pipeline/data.py`). It never reads `data/raw/` or imports data-pipeline internals.
- Keep README.md updated after every change. The block between `TABLE_SUMMARY_START/END` is written by the pipeline.
- Code style: a few lines at the top of each file, one comment line above each function, minimal comments otherwise.
- Windows + PowerShell, Python venv in `.venv`. Never run `download_weather.py` unless `weather.parquet` is lost.
