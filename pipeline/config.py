TRANSACTION_PATH = "data/raw/train_transaction.csv"
IDENTITY_PATH = "data/raw/train_identity.csv"

BEST_PARAM = {
    'booster': 'dart',
    'lambda': 0.020507053463667487,
    'alpha': 0.00020247471800450897,
    'subsample': 0.90645212033356,
    'colsample_bytree': 0.8518761057364588,
    'max_depth': 9, 
    'min_child_weight': 2,
    'eta': 0.2523170285096964,
    'gamma': 1.6249998983347517e-08,
    'grow_policy': 'depthwise',
    'sample_type': 'weighted',
    'normalize_type': 'tree',
    'rate_drop': 0.00015447413824553802,
    'skip_drop': 0.4215117346958817,
    'num_boost_round': 380
    }


ORDINAL_COLUMNS = [
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "M4",
    "id_15",
    "id_30",
    "id_31",
    "id_33",
    "id_34",
    "id_27",
    "id_23",
    "DeviceType",
    "DeviceInfo"
]

TF_COLUMNS = [
    "M1", "M2", "M3",
    "M5", "M6", "M7", "M8", "M9",
    "id_35", "id_36", "id_37", "id_38"
]

FOUND_COLUMNS = ["id_12", "id_16", "id_29"]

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

ID28_MAP = {
    "Found": 1,
    "New": 0,
    "missing": -1
}