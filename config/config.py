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


# Mappings
TF_MAP = {
    "T": 1,
    "F": 0,
    "missing": -1
}

FOUND_MAP = {
    "Found": 1,
    "NotFound": 0,
    "missing": -1
}

Tf_COLS = [
    "M1", "M2", "M3", "M5", "M6",
    "M7", "M8", "M9", "id_35", "id_36",
    "id_37", "id_38"
]

FOUND_COL = ["id_12", "id_16", "id_29","id_28"]

OD = [
    "ProductCD", "card4", "card6",
    "P_emaildomain", "R_emaildomain", "M4",
    "id_15", "id_30", "id_31", "id_33",
    "id_34", "DeviceType", "DeviceInfo"
]

MAPPING_DICT = {
    **{col: TF_MAP for col in Tf_COLS},
    **{col: FOUND_MAP for col in FOUND_COL}
}