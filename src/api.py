import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]

app = FastAPI(title="Customer Churn Prediction API")

model = joblib.load(
    ROOT / "models" / "churn_pipeline.joblib"
)

class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: str

@app.get("/")
def health_check():
    return {
        "status": "API is running",
        "version": "2.0"
    }

@app.post("/predict")
def predict(customer: Customer):

    df = pd.DataFrame([customer.model_dump()])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0, 1]

    return {
        "churn": "Yes" if prediction == 1 else "No",
        "probability": round(float(probability), 4)
    }