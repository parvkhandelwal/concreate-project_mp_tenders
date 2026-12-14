from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

RAW_CSV = DATA_DIR / "raw_tenders.csv"
REAL_CSV = DATA_DIR / "real_tenders.csv"
CLEAN_CSV = DATA_DIR / "clean_tenders.csv"
FEATURES_CSV = DATA_DIR / "features.csv"
AUDIT_JSON = RESULTS_DIR / "audit.json"
AUDIT_CSV = RESULTS_DIR / "audit_completeness.csv"

SEED = 42
TRAIN_YEAR = 2024
TEST_YEAR = 2025
RATIO_LOW = 0.5
RATIO_HIGH = 2.0
HISTORY_WINDOW_DAYS = 365
MIN_COMPARABLES = 3
MIN_GROUP = 3
