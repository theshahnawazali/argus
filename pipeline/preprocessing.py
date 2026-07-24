import pandas as pd
from pipeline.config import (
    TF_COLUMNS,
    FOUND_COLUMNS,
    ORDINAL_COLUMNS,
    TF_MAP,
    FOUND_MAP,
    ID28_MAP
)
from sklearn.preprocessing import OrdinalEncoder


def handle_missing_numerical(df, columns, threshold_high=90, threshold_low=40):
    new_cols  = {}
    
    for col in columns:
        missing_pct = df[col].isna().mean() * 100

        if missing_pct == 0:
            continue
        elif missing_pct > threshold_high:
            df.drop(columns=[col], inplace=True)
        elif missing_pct < threshold_low:
            df[col] = df[col].fillna(df[col].median())
        else:
            new_cols[f'{col}_was_missing'] = df[col].isna().astype(int)
            df[col] = df[col].fillna(df[col].median())
            
    df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)

    return df


def handle_missing_categorical(df, columns, threshold_high=90, threshold_low=40):
    new_cols  = {}
    
    for col in columns:
        missing_pct = df[col].isna().mean() * 100
        
        if missing_pct == 0:
            continue
        elif missing_pct > threshold_high:
            df.drop(columns=[col], inplace=True)
        elif missing_pct < threshold_low:
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            new_cols[f'{col}_was_missing'] = df[col].isna().astype(int)
            df[col] = df[col].fillna("missing")

    df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)
    
    return df

def handle_manual_filling(
    X_train : pd.DataFrame,
    X_test : pd.DataFrame
):
    columns = X_train.select_dtypes(include="object").columns

    for col in columns:
        if col in ORDINAL_COLUMNS:
            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            )

            X_train[col] = encoder.fit_transform(X_train[[col]])
            X_test[col] = encoder.transform(X_test[[col]])

        elif col in TF_COLUMNS:
            X_train[col] = X_train[col].map(TF_MAP)
            X_test[col] = X_test[col].map(TF_MAP)

        elif col in FOUND_COLUMNS:
            X_train[col] = X_train[col].map(FOUND_MAP)
            X_test[col] = X_test[col].map(FOUND_MAP)

        elif "id_28" in columns:
            X_train["id_28"] = X_train["id_28"].map(ID28_MAP)
            X_test["id_28"] = X_test["id_28"].map(ID28_MAP)

    return X_train, X_test

