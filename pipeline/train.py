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

def train_xgb_model(
    X_train : pd.DataFrame,
    y_train : pd.DataFrame,
    param : dict,
    device : str = None,
    model_name : str = "xgb_model",
    tree_method='hist',
    eval_metric="aucpr",
    objective="binary:logistic",

):
    model = XGBClassifier(
        param=param,
        tree_method=tree_method,
        device=device,
        eval_metric=eval_metric,
        objective=objective
    )

    model.fit(
        X_train,
        y_train
    )

    joblib.dump(model, f"../models/{model_name}.pkl")

        