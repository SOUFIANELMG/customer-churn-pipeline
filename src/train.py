import os
import joblib
import pandas as pd
import mlflow

from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, URL

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer
)
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

from src.features import prepare_features


ROOT = Path(__file__).resolve().parents[1]


def main():

    # 1. Database connection
    load_dotenv(ROOT / ".env")

    url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        database=os.getenv("DB_NAME")
    )

    engine = create_engine(url)

    # 2. SQL extraction
    df = pd.read_sql_query(
        'SELECT * FROM telco_customers_raw ORDER BY "customerID"',
        engine
    )

    # 3. Features and target
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 4. Feature groups
    numeric_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "service_count"
    ]

    binary_features = ["SeniorCitizen"]

    categorical_features = [
        col for col in X.columns
        if col not in numeric_features + binary_features
    ]

    # 5. Preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
        ("binary", "passthrough", binary_features)
    ])

    # 6. Complete pipeline
    pipeline = Pipeline([
        ("feature_engineering",
         FunctionTransformer(prepare_features)),

        ("preprocessor", preprocessor),

        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42
        ))
    ])

    # 7. Training
    pipeline.fit(X_train, y_train)

    # 8. Evaluation
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    y_train_pred = pipeline.predict(X_train)

    print("Train F1 binary:",
          f1_score(y_train, y_train_pred))

    print("Test F1 binary:",
          f1_score(y_test, y_pred))

    print("Test F1:", f1_score(y_test, y_pred))
    print("Test ROC AUC:", roc_auc_score(y_test, y_proba))

        # MLflow parameter logging
   

    # MLflow metrics logging
    mlflow.log_metrics({
        "train_f1_binary": f1_score(y_train, y_train_pred),
        "test_f1_binary": f1_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_proba)
    })

    # 9. Model persistence
    joblib.dump(
        pipeline,
        ROOT / "models" / "churn_pipeline.joblib"
    )


    model_info = mlflow.sklearn.log_model(
        sk_model=pipeline,
        name="churn_model",
        code_paths=[str(ROOT / "src")],
         skops_trusted_types=[
            "numpy.dtype",
            "sklearn.tree._tree.Tree",
            "src.features.prepare_features"
        ]
    )

    print("Model URI:", model_info.model_uri)



    print("Model saved successfully!")


if __name__ == "__main__":
    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    mlflow.set_experiment("customer-churn")

    mlflow.sklearn.autolog(log_models=False)

    with mlflow.start_run(run_name="random_forest_autolog"):
        main()