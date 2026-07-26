import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


def split_dataset(
    X : pd.DataFrame,
    y : pd.DataFrame,
    test_size : float,
    random_state : int = None,
    stratify : str =None
): 
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        random_state=random_state,
        stratify=stratify,
        test_size=test_size
    )

    return X_train, X_test, y_train, y_test
