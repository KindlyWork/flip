from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "dataset"
OUTPUT_DIR = ROOT / "outputs"

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"
SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"
INSIGHTS_DIR = OUTPUT_DIR / "insights"

TRAIN_DAY = 48
VAL_DAY = 49
RANDOM_STATE = 42
