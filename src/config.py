from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw_data"
PROCESSED_DIR = ROOT / "processed"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"
DATA_FILE = RAW_DIR / "hillstrom.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
PRIMARY_OUTCOME = "visit"
SECONDARY_OUTCOMES = ["conversion", "spend"]
TREATMENTS = ["Mens E-Mail", "Womens E-Mail"]
CONTROL = "No E-Mail"

NUMERIC_FEATURES = ["recency", "history", "mens", "womens", "newbie"]
CATEGORICAL_FEATURES = ["history_segment", "zip_code", "channel"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
OUTCOMES = ["visit", "conversion", "spend"]
