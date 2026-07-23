import shap
import joblib
import pandas as pd


final_model = joblib.load('models/final_model.pkl')
explainer = shap.TreeExplainer(final_model)

def explain_prediction(input_df: pd.DataFrame, top_n: int = 5) -> list:
    shap_values = explainer.shap_values(input_df)
    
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