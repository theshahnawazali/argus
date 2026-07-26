from sklearn.base import BaseEstimator, TransformerMixin


class MissingValueHandler(BaseEstimator, TransformerMixin):
    def __init__(self, threshold_high=90, threshold_low=40):
        self.threshold_high = threshold_high
        self.threshold_low = threshold_low

    def fit(
        self,
        X,
        y=None
    ):
        X = X.copy()
        self.drop_cols_ = []
        self.mean_fill_cols_ = {}
        self.median_fill_cols_ = {}
        self.mode_fill_cols_ = {}
        self.missing_flag_cols_ = []

        for col in X.columns:
            missing_pct = X[col].isna().mean() * 100
            if missing_pct == 0:
                continue
            elif missing_pct > self.threshold_high:
                self.drop_cols_.append(col)
            elif missing_pct < self.threshold_low:
                if X[col].dtype in ['object', 'string']:
                    self.mode_fill_cols_[col] = X[col].mode()[0]
                else:
                    self.mean_fill_cols_[col] = X[col].mean()
            else:
                self.missing_flag_cols_.append(col)
                if X[col].dtype in ['object', 'string']:
                    self.mode_fill_cols_[col] = "missing"
                else:
                    self.median_fill_cols_[col] = X[col].median()

        return self


    def transform(self, X):
        X = X.copy()

        # naye "was_missing" flags pehle bana lo (drop se pehle)
        for col in self.missing_flag_cols_:
            if col in X.columns:
                X[f'{col}_was_missing'] = X[col].isna().astype(int)

        # drop
        X = X.drop(columns=[c for c in self.drop_cols_ if c in X.columns], errors='ignore')

        # fill
        for col, val in self.mean_fill_cols_.items():
            if col in X.columns:
                X[col] = X[col].fillna(val)
        for col, val in self.median_fill_cols_.items():
            if col in X.columns:
                X[col] = X[col].fillna(val)
        for col, val in self.mode_fill_cols_.items():
            if col in X.columns:
                X[col] = X[col].fillna(val)

        return X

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