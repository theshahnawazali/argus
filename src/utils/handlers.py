import pandas as pd
from ..utils.logger import get_logger

logger = get_logger(__name__)

def get_features_types(df : pd.DataFrame):
    feature_cols = [col for col in df.columns if col not in ['isFraud', 'TransactionID']]

    numerical_cols = df[feature_cols].select_dtypes(include=['int', 'float']).columns.tolist()
    categorical_cols = df[feature_cols].select_dtypes(include=['object']).columns.tolist()

    logger.info(f"Numerical: {len(numerical_cols)}, Categorical: {len(categorical_cols)}")

    return feature_cols, numerical_cols, categorical_cols