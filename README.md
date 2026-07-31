# 🛡️ Argus — Production-Ready Financial Fraud Detection Platform

> Real-time and explainable fraud detection leveraging the IEEE-CIS Fraud Detection dataset through XGBoost, Optuna, and SHAP.

Argus is a complete machine learning system for real-time fraud detection of financial transactions. Not only does Argus detect such transactions, but it also provides an explanation to justify the detection decision made.

---

- **Classification with a strong imbalance** was performed using real-world transaction data (~0.17% fraud rate)
- **Tuned hyperparameters for XGBoost** using Optuna (with Bayesian optimization and pruning)
- **Explainable AI** with SHAP — each prediction is explained on a feature level
- **Decisions backed by empirical evidence** — for example, SMOTE vs. built-in class imbalance handling comparison rather than an assumption
- **Modular and production-ready pipeline** — clearly separated data ingestion, pre-processing, model training, evaluation, and inference steps
- **API-first approach** (in development) — designed to deliver predictions and explanations via FastAPI


---

## 📊 Performance Metrics
  
Two datasets joined by `TransactionID`: `train_transaction.csv` + `train_identity.csv` (IEEE-CIS Fraud Detection Competition).
  
| Metric    | XGB Baseline | XGB Optimal Model | LightGBM Baseline | LightGBM Optimal Model |
|-----------|--------------|-------------------|-------------------|------------------------|
| Accuracy  | 97.96%       | 98.69%            | 97.83%            |  98.80%                |
| Precision | 89.44%       | 94.83%            | 89.08%            |  96.89%                |
| Recall    | 47.16%       | **66.08%**        | 43.45%            |  67.77%                |
| F1-score  | 61.76%       | **77.88%**        | 58.41%            |  79.76%                |
| ROC-AUC   | 0.9259       | **0.9707**        | 0.7163            |  0.9757                |
| AUPRC     | —            | **0.84**          | 40.69%            |  -                     |

![XGB vs GBM](images\xgb-vs-gbm.png)

**The significance of these results:** In the case of fraud detection, accuracy is irrelevant because of the strong class imbalance — the model could just predict "no fraud" for all transactions and still have 99.8% accuracy. Argus' performance is assessed mainly through **AUPRC and Recall** because any false negative frauds have a cost in dollars.


---

### SMOTE vs. Native Imbalance Handling — An Empirical Finding

Instead of making an assumption about the necessity of oversampling, both methods were evaluated:

| Method | AUPRC |
|---|---|
| Oversampling with SMOTE technique | 0.27 – 0.59 (not stable between runs) |
| Built-in approach (XGBoost + hyperparameter tuning) | **0.84** |

The synthetic examples created via SMOTE failed to generalize well on the unseen and unaltered test distribution. The built-in method from XGBoost (tree-based approach with tuning) performed way better. These results are reflected in the exploration notebook.


---

## 🧠 Tech Stack

| Layer           | Tools |
|-----------------|-------|
| **Modeling**    | XGBoost, LightGBM, scikit-learn |
| **Optimization**| Optuna (with `MedianPruner`) |
| **Interpretability**| SHAP (`TreeExplainer`) |
| **Preprocessing**| pandas, NumPy |
| **Experimenting**| Jupyter Notebook |
| **Backend**     | FastAPI|

---


## 📁 Project Structure
 
```
Argus/
│
├── pipeline/
│   ├── __init__.py
│   ├── config.py             # paths, column lists, best hyperparameters
│   ├── data_loader.py         # loads & merges transaction + identity data
│   ├── transformers.py         # custom sklearn-compatible transformer classes
│   ├── train.py                # model training entrypoint
│   ├── pipeline_builder.py     # assembles the full sklearn Pipeline
│   ├── train.py                # train test split
│   └── explain.py              # SHAP-based prediction explanations
│
├── models/                     # final pipeline
├── data/
│   └── raw/                       # place train_transaction.csv & train_identity.csv here (gitignored)
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_hyperparameter_tuning.ipynb
│   ├── 06_optuna_analysis.ipynb
│   ├── 07_final_model.ipynb
│   ├── 08_evaluation_and_visualization.ipynb
│   └── 09_shap_explainability.ipynb
│
├── main.py                       # pipeline runner
├── requirements.txt
├── .gitignore
└── README.md
```
> **Note:** Preprocessing is implemented as a single sklearn.pipeline.Pipeline (custom transformers + XGBClassifier as the final step) rather than standalone functions. This means the entire preprocessing + model is saved and loaded as one artifact (models/xgb_pipeline.pkl), eliminating the need to separately track encoders/scalers and reducing the risk of train/inference mismatch.
 
---

## ⚙️ How It Works

```
train_transaction.csv ─┐
                        ├──> merge on TransactionID ──> preprocessing ──> XGBoost model ──> prediction
train_identity.csv    ─┘                                                       │
                                                                                 └──> SHAP explanation
```

1. **Data Loading** — The transaction and identity datasets are merged with left join (many transactions do not have any information in the identity dataset, and that is an important signal).
2. **Preprocessing** — Missing values are filled for each column according to its missingness percentage: columns with more than 90% missing values are dropped; columns with less than 40% missing values are filled with mean/mode, and in-between columns have both a filled value and an additional "was_missing" feature.
3. **Encoding** — Categorical features are manually/ordinal encoded, using only training data.
4. **Training** — XGBoost is trained with hyperparameters tuned using Optuna with at least 50 trials and pruning.
5. **Evaluation** — Metrics used for evaluation: AUPRC, precision, recall, F1 and ROC-AUC; not accuracy.
6. **Explainability** — SHAP explains what features were responsible for each prediction.

---

 
## 🚀 Getting Started
 
```bash
# Clone the repository
git clone https://github.com/theshahnawazali/argus.git
cd argus
 
# Set up environment
conda create -n argus python=3.11
conda activate argus
pip install -r requirements.txt

# Run the training pipeline
uvicorn main:app
```

**Dataset:** [IEEE-CIS Fraud Detection (Kaggle)](https://www.kaggle.com/c/ieee-fraud-detection)

---

## 🗺️ Roadmap

- [x] Data pipeline (loading, merging, preprocessing)
- [x] Baseline XGBoost model
- [x] Hyperparameter tuning with Optuna
- [x] SMOTE vs. native imbalance comparison
- [x] SHAP explainability
- [X] FastAPI backend (`/predict`, `/explain`, `/model/metrics`)
- [ ] React dashboard with live SHAP visualizations
- [ ] Docker Compose deployment (FastAPI + React + PostgreSQL + Redis)
- [ ] MLOps layer — model versioning / drift monitoring
- [ ] Live deployment (Railway / Render)
---

## 📈 Sample Explanation Output

```json
{
  "is_fraud": true,
  "fraud_probability": 0.87,
  "top_contributing_features": [
    {"feature": "TransactionAmt", "impact": 0.34, "direction": "increases fraud risk"},
    {"feature": "id_02", "impact": 0.09, "direction": "increases fraud risk"},
    {"feature": "card1", "impact": -0.12, "direction": "decreases fraud risk"}
  ]
}
```

---

## 📄 License

This project is open-sourced for educational and portfolio purposes.

---

## 🙋 About

Built by Shahnawaz Ali as a production-oriented portfolio project demonstrating applied ML, explainable AI, and MLOps engineering practices.