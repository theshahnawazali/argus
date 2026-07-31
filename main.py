import fastapi 
import pandas as pd
import joblib
from pipeline.data_loader import load_training_data
from schemas.predict import EvaluationModel
from pipeline.explain import explain_prediction
from pipeline.train import train_test_split
from pipeline.config import (
    FOUND_COLUMNS,
    ORDINAL_COLUMNS,
    TF_COLUMNS,
    TRANSACTION_PATH,
    IDENTITY_PATH,
    BEST_PARAM,
    GBM_BEST_PARAM
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from pipeline.pipeline_builder import build_full_xgb_pipeline, build_full_gbm_pipeline
import warnings
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)


pipeline = joblib.load("models/xgb_pipeline.pkl")

app = fastapi.FastAPI()

@app.get("/model/train/xgb")
def train_xgb_pipeline_model():
    print("Loading data")
    df = load_training_data(TRANSACTION_PATH, IDENTITY_PATH)

    print("Spliting data into x and y")
    X = df.drop(columns=['isFraud'])
    y = df['isFraud']

    print("Spliting data into train test")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    n_estimators = BEST_PARAM.pop('num_boost_round')

    print("Building pipeline")
    pipeline = build_full_xgb_pipeline(
        ordinal_cols=ORDINAL_COLUMNS,
        tf_cols=TF_COLUMNS,
        found_cols=FOUND_COLUMNS,
        # numerical_cols=None,
        best_params=BEST_PARAM,
        n_estimators=n_estimators
    )

    print("Training on pipeline")
    pipeline.fit(X_train, y_train)
    print("Training complete")

    print("Saving pipeline")
    joblib.dump(pipeline, "models/xgb_pipeline.pkl")
    print("Pipeline Saved succesfully.")

@app.get("/model/train/gbm")
def train_gbm_pipeline_model():
    print("Loading data")
    df = load_training_data(TRANSACTION_PATH, IDENTITY_PATH)

    print("Spliting data into x and y")
    X = df.drop(columns=['isFraud'])
    y = df['isFraud']

    print("Spliting data into train test")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    print("Building pipeline")
    pipeline = build_full_gbm_pipeline(
        ordinal_cols=ORDINAL_COLUMNS,
        tf_cols=TF_COLUMNS,
        found_cols=FOUND_COLUMNS,
        best_params=GBM_BEST_PARAM
    )

    print("Training on pipeline")
    pipeline.fit(X_train, y_train)
    print("Training complete")

    print("Saving pipeline")
    joblib.dump(pipeline, "models/gbm_pipeline.pkl")
    print("Pipeline Saved succesfully.")


@app.get("/model/evaluation")
def model_evaluation_scores():
    print("Loading data..........")
    train = load_training_data(
        transaction_path=TRANSACTION_PATH,
        identity_path=IDENTITY_PATH
    )

    X = train.drop('isFraud', axis=1)
    y = train['isFraud']
    
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    return {
        "Accuracy" : accuracy_score(y_test, y_pred),
        "Precision" : precision_score(y_test, y_pred),
        "Recall"   : recall_score(y_test, y_pred),
        "F1 Score" : f1_score(y_test, y_pred),
        "ROC AUC" : roc_auc_score(y_test, y_prob)
    }

@app.post('/model/eplaination/{model_name}')
def model_explainations(
    data : EvaluationModel
):
    train = load_training_data(
        transaction_path=TRANSACTION_PATH,
        identity_path=IDENTITY_PATH
    )
    
    X = train.drop('isFraud', axis=1)
    y = train['isFraud']
    
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    input_df = X_test.iloc[[0]] 

    res = explain_prediction(
        input_df=input_df,
        model_name=data.model_name
    )

    return res