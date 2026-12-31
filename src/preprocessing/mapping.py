from sklearn.base import BaseEstimator, TransformerMixin

class ManualMapping(BaseEstimator, TransformerMixin):

    def __init__(self, mappings):
        self.mappings = mappings

    def fit(self, X, y=None):
        self.is_fitted_ = True   # error ka fix
        return self

    def transform(self, X):
        X = X.copy()

        for col, mapping in self.mappings.items():
            if col in X.columns:
                X[col] = X[col].map(mapping).fillna(-1)

        return X