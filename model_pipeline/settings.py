"""
Settings for the model stage: where models and experiment logs go, and the main training choices.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
VERSIONS_DIR = MODELS_DIR / "versions"          # every training run (not in git)
PRODUCTION_DIR = MODELS_DIR / "production"      # the promoted model the API serves (in git, small)
CURRENT_FILE = MODELS_DIR / "current.json"      # which version is in production + its metrics
EXPERIMENTS_FILE = ROOT / "reports" / "experiments.csv"
REPORTS_DIR = ROOT / "reports"

MAIN_TARGET = "fire_next_3d"
NEG_SAMPLE = 0.10           # share of no-fire rows kept for training (all fire rows are kept)
TRAIN_EVAL_SAMPLE = 0.10    # natural-rate slice of train used to measure over-fitting
PRECISION_FOR_RECALL = 0.20
TOP_K = 10                  # blocks recommended per day (drones)
ZONE_EPS_KM = 8.0
SERVING_DAYS = 60           # last days of features shipped with the API
SEED = 42
MIN_PR_AUC = {"full": 0.05, "sample": 0.20}   # quality gate (full data has ~0.7% positives, sample ~10%)
