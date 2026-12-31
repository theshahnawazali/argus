import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class MissingHandler(BaseEstimator, TransformerMixin):

    def __init__(self, threshold_high=90, threshold_low=40,
                strategy="median"):
        self.threshold_high = threshold_high
        self.threshold_low = threshold_low
        self.strategy = strategy

    def fit(self, X, y=None):
        missing_pct = X.isna().mean() * 100

        self.drop_cols_ = [
            col for col in X.columns
            if missing_pct[col] > self.threshold_high
        ]

        cols = [col for col in X.columns if col not in self.drop_cols_]

        if self.strategy == "median":
            self.fill_values_ = X[cols].median().to_dict()
        else:
            self.fill_values_ = {
                col: X[col].mode().iloc[0]
                if missing_pct[col] < self.threshold_low
                else "missing"
                for col in cols
            }

        self.indicator_cols_ = [
            col for col in cols
            if missing_pct[col] >= self.threshold_low
        ]

        return self

    def transform(self, X):
        X = X.copy()

        cols = [col for col in self.indicator_cols_ if col in X.columns]

        if cols:
            missing_flags = X[cols].isna().astype(int)
            missing_flags.columns = [
                f"{col}_was_missing" for col in cols
            ]

            X = pd.concat([X, missing_flags], axis=1)

        for col, value in self.fill_values_.items():
            if col in X.columns:
                X[col] = X[col].fillna(value)

        return X.drop(columns=self.drop_cols_, errors="ignore")