import fastapi 
import joblib
from pipeline.data_loader import load_training_data
from pipeline.preprocessing import (
    handle_missing_categorical,
    handle_manual_filling,
    handle_missing_numerical
)
from pipeline.train import (
    train_test_split,
    train_model_pipeline
)
from pipeline.evaluation import model_evaluation
from pipeline.config import (
    TRANSACTION_PATH,
    IDENTITY_PATH,
    BEST_PARAM
)

app = fastapi.FastAPI()

@app.get("/model/train")
def train_xgb_model():

    print("Loading data..........")
    train = load_training_data(
        transaction_path=TRANSACTION_PATH,
        identity_path=IDENTITY_PATH
    )
    feature_cols = [col for col in train.columns if col not in ['isFraud', 'TransactionID']]

    numerical_cols = train[feature_cols].select_dtypes(include=['int', "float"]).columns.tolist()
    categorical_cols = train[feature_cols].select_dtypes(include=['object', 'string']).columns.tolist()

    
    print("Filling numerical missing data.......")
    df = handle_missing_numerical(
        train,
        numerical_cols
    )

    print("Filling categorical missing data.......")
    df = handle_missing_categorical(
        df,
        categorical_cols
    )

    X = train.drop('isFraud', axis=1)
    y = train['isFraud']

    print("Train test split........")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print("Converting categorical data into numericals.")
    X_train_filled, X_test_filled = handle_manual_filling(
        X_train=X_train,
        X_test=X_test
    )
    n_estimators = BEST_PARAM.pop("num_boost_round")

    print("Training model")
    model = train_model_pipeline(
        X_train_filled,
        y_train,
        param = BEST_PARAM,
        device="cuda",
        objective="binary:logistic",
        eval_metric="aucpr",
        random_state=42,
        n_estimators=n_estimators
    )
    print("Model saved successfull.")

@app.get("/model/evaluation")
def model_evaluation_scores(
    # model_name : str
):
    print("Loading data..........")
    train = load_training_data(
        transaction_path=TRANSACTION_PATH,
        identity_path=IDENTITY_PATH
    )
    feature_cols = [col for col in train.columns if col not in ['isFraud', 'TransactionID']]

    numerical_cols = train[feature_cols].select_dtypes(include=['int', "float"]).columns.tolist()
    categorical_cols = train[feature_cols].select_dtypes(include=['object', 'string']).columns.tolist()

    
    print("Filling numerical missing data.......")
    df = handle_missing_numerical(
        train,
        numerical_cols
    )

    print("Filling categorical missing data.......")
    df = handle_missing_categorical(
        df,
        categorical_cols
    )

    X = train.drop('isFraud', axis=1)
    y = train['isFraud']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Converting categorical data into numericals.")

    X_train_filled, X_test_filled = handle_manual_filling(
        X_train=X_train,
        X_test=X_test
    )
    
    res = model_evaluation(
        model_name="pipeline_xgb_model.pkl",
        X_test=X_test_filled,
        y_test=y_test
    )

    return res

