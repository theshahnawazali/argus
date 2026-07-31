import shap
import joblib
import pandas as pd

xgb_pipeline = joblib.load("models/xgb_pipeline.pkl")
gbm_pipeline = joblib.load("models/xgb_pipeline.pkl")

def choose_pipeline(
    model_name : str
):
    if model_name == "xgb":
        pipeline = xgb_pipeline
    else:
        pipeline = gbm_pipeline

    model = pipeline.named_steps["classifier"]
    explainer = shap.TreeExplainer(model)

    return pipeline, model, explainer


def explain_prediction(
    input_df : pd.DataFrame,
    model_name : str,
    top_n : int = 5,
) -> list:

    model = choose_pipeline(model_name)

    X_processed = model[0][:-1].transform(input_df)
    shap_values = model[2].shap_values(X_processed)
    
    feature_impact = list(zip(input_df.columns, shap_values[0]))
    
    feature_impact_sorted = sorted(feature_impact, key=lambda x: abs(x[1]), reverse=True)
    
    top_features = feature_impact_sorted[:top_n]
    
    result = []
    for feature, impact in top_features:
        result.append({
            "feature": feature,
            "impact": round(float(impact), 4),
            "direction": "increases fraud risk" if impact > 0 else "decreases fraud risk"
        })
    
    return result