import pandas as pd

from pathlib import Path
from src.utils.logger import get_logger
from config.config import (
    TRANSACTION_PATH,
    IDENTITY_PATH,
    MERGE_PATH,
    TARGET,
    DROP_COLS,
    SEED,
    TEST_SIZE,
    VAL_SIZE
)

from sklearn.model_selection import train_test_split

logger = get_logger(__name__)



def merge_data(path : str) -> pd.DataFrame:
    if Path.exists(path):
        return None
    
    transaction = pd.read_csv(TRANSACTION_PATH)
    identity = pd.read_csv(IDENTITY_PATH)

    logger.info(f"Shapes of transaction {transaction.shape}")
    logger.info(f"Shapes of identity {identity.shape}")

    data = transaction.merge(
        identity,
        on="TransactionID",
        how="left"
    )

    # Temporary for fast exacuation
    data = data.head(n=10000)

    data.to_csv(path, index=False)

    logger.info(f"merge file save succesfully at {path}")

    return data

def load_data(
    df : pd.DataFrame | None = None
) -> pd.DataFrame:
    try:
        if df is None:
            df = pd.read_csv(MERGE_PATH)

        row, col = df.shape

        missing_cols = [
            col for col in DROP_COLS
            if col not in df.columns
        ]

        if missing_cols:
            logger.warning(f"Columns not found: {missing_cols}")

        df = df.drop(
            columns=DROP_COLS,
            errors="ignore"
        )

        logger.info(f"Row: {row}, Columns: {col}")
        logger.info(f"There are {df.isnull().any().sum()} columns in train dataset with missing values.")

        return df

    except Exception as e:
        logger.exception(e)


def split_data(df: pd.DataFrame):
    X = df.drop(columns=TARGET)
    y = df[TARGET]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=VAL_SIZE / (1 - TEST_SIZE),
        random_state=SEED,
        stratify=y_temp,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())
    print(X_train.shape, X_val.shape, X_test.shape)
    print(y_train.mean(), y_val.mean(), y_test.mean())