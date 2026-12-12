import pandas as pd

def prepare_features(X):
    X = X.copy()

    X["TotalCharges"] = pd.to_numeric(
        X["TotalCharges"],
        errors="coerce"
    ).astype(float)

    service_columns = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    X["service_count"] = (
        (X[service_columns] == "Yes").sum(axis=1)
        + X["InternetService"].isin(
            ["DSL", "Fiber optic"]
        ).astype(int)
    )

    return X