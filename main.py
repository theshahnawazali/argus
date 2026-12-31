from src.utils.logger import get_logger, configured_logging
from src.data.data_loader import load_data, merge_data, split_data
from config.config import MERGE_PATH
from src.preprocessing.preprocessor import PreprocessorBuilder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

configured_logging()

logger = get_logger(__name__)

# logger.info("ML Project Started")
# logger.warning("Dataset has missing values")
# logger.error("Model training failed")

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

def evaluate_model(name, y_true, y_pred):
    print("\n" + "=" * 60)
    print(f"{name} REPORT")
    print("=" * 60)

    print(f"Accuracy  : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision : {precision_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"F1 Score  : {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    logger.info("Training Started")
    logger.info("Using only first 10k row for fast execution")

    # TODO: 1. Merge transaction and Identity data
    data = merge_data(MERGE_PATH)
    logger.info("Merged Transaction and Identity data")

    # TODO: 2. Merge dataset and save it
    df = load_data(df=data)
    logger.info("Merge data loaded")

    # TODO: categorize data into categorical column and numerical column
    feature_cols = [col for col in df.columns if col not in ['isFraud', 'TransactionID']]

    numerical_cols = df[feature_cols].select_dtypes(include=['int','float']).columns.tolist()
    categorical_cols = df[feature_cols].select_dtypes(include=['object', 'str', 'category']).columns.tolist()

    logger.info(f"Numerical: {len(numerical_cols)}, Categorical: {len(categorical_cols)}")

    # TODO: 3. Find missing percentage and sort it into accending order
    missing_percent = (df.isnull().sum() / len(df)) * 100
    missing_percent.sort_values(ascending=False)

    high_missing = missing_percent[missing_percent > 90]
    medium_missing = missing_percent[(missing_percent > 40) & (missing_percent <= 90)]
    low_missing = missing_percent[missing_percent <= 40]

    logger.info("Calculated missing percentage and divide into high, medium and low")

    # TODO: 4. Split the dataset
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df=df
    )
    logger.info("Split the dataset")

    # TODO: 5. Fill missing cat and num columns
    preprocessor = PreprocessorBuilder(
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols
    ).build()

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X=X_train,y=y_train)

    y_train_pred = pipeline.predict(X_train)
    y_val_pred = pipeline.predict(X_val)
    y_test_pred = pipeline.predict(X_test)


    evaluate_model("TRAIN", y_train, y_train_pred)
    evaluate_model("VALIDATION", y_val, y_val_pred)
    evaluate_model("TEST", y_test, y_test_pred)

    # TODO: 6. encoding, imputation and manual mapping
    # TODO: 7. import ml model and train