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

def train_model_pipeline(
    X_train : pd.DataFrame,
    y_train : pd.DataFrame,
    param : dict,
    n_estimators,
    device : str = None,
    model_name : str = "pipeline_xgb_model",
    tree_method='hist',
    eval_metric="aucpr",
    objective="binary:logistic",
    random_state : int = None

):
    model = XGBClassifier(
        **param,
        tree_method=tree_method,
        n_estimators=n_estimators,
        device=device,
        eval_metric=eval_metric,
        objective=objective,
        random_state=random_state
    )

    model.fit(
        X_train,
        y_train
    )

    joblib.dump(model, f"models/{model_name}.pkl")

        