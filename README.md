# Customer Churn Prediction Pipeline

## Project Overview

An end-to-end Machine Learning project combining Data Engineering and supervised classification to predict customer churn using the IBM Telco Customer Churn dataset.

## Architecture

CSV Dataset → PostgreSQL → Feature Engineering → ML Pipeline → Model Evaluation → Model Persistence → Inference

## Technologies

- Python
- PostgreSQL
- SQLAlchemy
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Joblib
- Git and GitHub

## Dataset

- 7,043 customers
- 21 original columns
- Target: Churn (Yes/No)
- Class imbalance: approximately 26.5% churn

## Machine Learning Workflow

- SQL data extraction
- Exploratory Data Analysis and Data Quality
- Automated Feature Engineering
- Stratified Train/Test Split
- Preprocessing with Pipeline and ColumnTransformer
- Baseline and Model Comparison
- Hyperparameter Tuning with GridSearchCV
- Final Model Evaluation
- Model Persistence and Inference

## Model Comparison

| Model | F1 Before Tuning | F1 After Tuning |
|---|---:|---:|
| Logistic Regression | 0.605 | 0.629 |
| Random Forest | 0.530 | 0.637 |

## Final Model

Random Forest Classifier:

- n_estimators: 200
- max_depth: 10
- min_samples_leaf: 5
- class_weight: balanced
- random_state: 42

## Test Set Performance

| Metric | Score |
|---|---:|
| Accuracy | 0.759 |
| Precision | 0.532 |
| Recall | 0.770 |
| F1 Score | 0.630 |
| ROC-AUC | 0.847 |

The model correctly identifies 288 out of 374 customers who churn, with 253 false positives and 86 false negatives.

## How to Run

1. Create a Python virtual environment.
2. Install dependencies using `pip install -r requirements.txt`.
3. Download the IBM Telco Customer Churn dataset and save it as `data/telco_churn.csv`.
4. Create the PostgreSQL database `customer_churn_db`.
5. Configure the `.env` file using `.env.example`.
6. Run the initial ingestion: `python -m src.ingest`.
7. Train the model: `python -m src.train`.
8. Generate a prediction: `python -m src.predict`.

The ingestion script is intended for initial loading into a database where the raw table does not yet exist.

## Key Features

- PostgreSQL data integration
- Automated and reusable preprocessing
- Data leakage prevention
- Reproducible model training
- Separation of training and inference
- Model persistence using Joblib

## Future Improvements

- FastAPI model deployment
- Docker containerization
- MLflow experiment tracking
- Data and model drift monitoring
- Automated ingestion and model retraining