import mlflow
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():

    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    model_uri = "models:/CustomerChurnModel@champion"

    model = mlflow.sklearn.load_model(model_uri)

    new_customer = pd.DataFrame([{
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.50,
        "TotalCharges": "286.50"
    }])

    prediction = model.predict(new_customer)[0]

    probability = model.predict_proba(
        new_customer
    )[0, 1]

    print("Churn:", "Yes" if prediction == 1 else "No")
    print(f"Churn probability: {probability:.2%}")


if __name__ == "__main__":
    main()