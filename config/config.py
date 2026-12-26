from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TRANSACTION_PATH = ROOT / "data" / "raw" / "train_transaction.csv"
IDENTITY_PATH = ROOT / "data" / "raw" / "train_identity.csv"

MERGE_PATH = ROOT / "data" / "processed" / "data.csv"


# Column
TARGET = "isFraud"
DROP_COLS = ["TransactionID"]

# Split
SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15


# Tuning
N_TRIALS = 50
CV_FOLDS = 5
SCORING = "average_precision"

# MlFlow
MLFLOW_URI = "http://localhost:5000"
EXPERIMENT = "Argus-Experiments"