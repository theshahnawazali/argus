from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, FunctionTransformer
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from pipeline.transformers import MissingValueHandler
from pipeline.config import (
    TF_MAP,
    FOUND_MAP,
    ID28_MAP,
)


class ManualMapper(BaseEstimator, TransformerMixin):
    def __init__(self, mapping_dict, columns):
        self.mapping_dict = mapping_dict
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            if col in X.columns:
                X[col] = X[col].map(self.mapping_dict)
        return X


def apply_manual_filling(X, tf_cols, found_cols):
        X = X.copy()
        for col in tf_cols:
            if col in X.columns:
                X[col] = X[col].map(TF_MAP)

        for col in found_cols:
            if col in X.columns:
                X[col] = X[col].map(FOUND_MAP)
                

        if "id_28" in X.columns:
            X["id_28"] = X["id_28"].map(ID28_MAP)

        return X

def build_full_xgb_pipeline(
    ordinal_cols,
    tf_cols,
    found_cols,
    best_params,
    n_estimators
):
    missing_handler = MissingValueHandler() 

    manual_map_transformer = FunctionTransformer(
        apply_manual_filling,
        kw_args={
           "tf_cols": tf_cols,
            "found_cols": found_cols 
        }
    )

    ordinal_transformer = ColumnTransformer(
        transformers = [
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1), ordinal_cols)
        ],
        remainder='passthrough',
        verbose_feature_names_out=False
    )

    ordinal_transformer.set_output(transform="pandas")

    pipeline = Pipeline([
        ('missing_handler', missing_handler),
        ('manual_maps', manual_map_transformer),
        ('ordinal_encode', ordinal_transformer),
        ('classifier', XGBClassifier(**best_params, n_estimators=n_estimators, device="cuda", random_state=42, eval_metric="aucpr"))
    ])

    return pipeline
    
def build_full_gbm_pipeline(
    ordinal_cols,
    tf_cols,
    found_cols,
    best_params,
):
    missing_handler = MissingValueHandler() 

    manual_map_transformer = FunctionTransformer(
        apply_manual_filling,
        kw_args={
           "tf_cols": tf_cols,
            "found_cols": found_cols 
        }
    )

    ordinal_transformer = ColumnTransformer(
        transformers = [
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1), ordinal_cols)
        ],
        remainder='passthrough',
        verbose_feature_names_out=False
    )

    ordinal_transformer.set_output(transform="pandas")

    pipeline = Pipeline([
        ('missing_handler', missing_handler),
        ('manual_maps', manual_map_transformer),
        ('ordinal_encode', ordinal_transformer),
        ('classifier', LGBMClassifier(**best_params,verbosity = -1, random_state=42))
    ])

    return pipeline

