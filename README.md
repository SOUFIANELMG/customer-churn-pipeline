# Customer Churn Prediction Pipeline

This project predicts which telecom customers are likely to leave. It loads the IBM Telco Customer Churn dataset into PostgreSQL, trains a scikit-learn pipeline, tracks experiments in MLflow, and serves predictions through a Dockerized FastAPI application.

On the held-out test set, the Random Forest identified **288 of 374 customers who churned**. It also flagged 253 customers who stayed. A retention team would need to weigh the cost of contacting those customers against the cost of missing customers at risk.

## Architecture

```mermaid
flowchart TD
    A["Telco CSV"] --> B["PostgreSQL"]
    B --> C["Stratified train/test split"]
    C --> D["Fit pipeline on training data"]
    D --> E["Evaluate on test data"]
    E --> F["MLflow Tracking"]
    F --> G["Model Registry"]
    G --> H["Registry prediction script"]
    D --> I["Joblib pipeline"]
    I --> J["Local prediction script"]
    I --> K["FastAPI in Docker"]
    B --> L["MonthlyCharges drift simulation"]
```

The API uses the Joblib pipeline packaged in the Docker image. The registry prediction script loads the version assigned to the MLflow `champion` alias. Changing that alias leaves the running API unchanged.

## Dataset and training

The IBM Telco dataset contains 7,043 customers and 21 columns. The target, `Churn`, is positive for 1,869 customers (26.5%). The pipeline excludes `customerID` and the target from the input features.

1. Extract rows from `telco_customers_raw` in customer ID order.
2. Split the data into 5,634 training rows and 1,409 test rows, preserving the churn proportion with stratified sampling.
3. Convert `TotalCharges` to numeric values and derive `service_count` from subscribed services.
4. Impute numeric features with the training median and standardize them. Impute categorical features with the most frequent value and apply one-hot encoding. Pass `SeniorCitizen` through unchanged.
5. Compare models using five-fold cross-validation on the training set and tune hyperparameters with `GridSearchCV`.
6. Evaluate the selected pipeline on the held-out test set and save the fitted pipeline for inference.

The fitted preprocessor produces 46 features from 19 raw inputs. Keeping feature engineering and preprocessing inside the pipeline allows the API to accept raw customer records.

## Model selection

| Classifier | Mean validation F1 before tuning | Mean validation F1 after tuning |
|---|---:|---:|
| Logistic Regression | 0.605 | 0.629 |
| Random Forest | 0.530 | **0.637** |

The selected Random Forest uses `n_estimators=200`, `max_depth=10`, `min_samples_leaf=5`, `class_weight="balanced"`, and `random_state=42`.

## Test set performance

| Metric | Score |
|---|---:|
| Accuracy | 0.759 |
| Precision | 0.532 |
| Recall | 0.770 |
| F1 | 0.630 |
| ROC AUC | 0.847 |

Precision, recall, and F1 refer to the positive class (`Churn = Yes`).

| Actual outcome | Predicted No | Predicted Yes |
|---|---:|---:|
| Stayed | 782 | 253 |
| Churned | 86 | 288 |

## Technology stack

| Task | Tools |
|---|---|
| Ingestion and storage | Python, PostgreSQL, SQLAlchemy, psycopg2 |
| Exploration | pandas, NumPy, Matplotlib, Seaborn |
| Training and persistence | scikit-learn, Joblib |
| Experiment tracking and model versions | MLflow |
| API and deployment | FastAPI, Pydantic, Uvicorn, Docker |
| Drift detection | SciPy |
| Version control | Git, GitHub |

## Run the project

Run the following PowerShell commands from the repository root. Install Python and PostgreSQL first. Docker is optional for local inference.

### 1. Prepare the environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
if (!(Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force -Path data, models | Out-Null
```

Create the PostgreSQL database `customer_churn_db`. Set `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` in `.env`. Keep credentials out of Git.

### 2. Load the data

Save the [IBM Telco Customer Churn CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) as `data/telco_churn.csv`. Run the initial ingestion only when the raw table does not already exist.

```powershell
python -m src.ingest
```

### 3. Start MLflow in terminal 1

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Keep this terminal open. Visit the [MLflow dashboard](http://127.0.0.1:5000) to inspect runs in the `customer-churn` experiment.

### 4. Train and predict in terminal 2

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.train
python -m src.predict
```

Training logs parameters, metrics, and the fitted pipeline to MLflow. It also writes `models/churn_pipeline.joblib` for local predictions and the API. Once the file exists, the local prediction script can run without the tracking server.

## Predict using the MLflow Model Registry

In MLflow, open the logged `churn_model` for the selected run. Register it under `CustomerChurnModel` and assign the `champion` alias to the desired version. With the tracking server running, execute the following command.

```powershell
python -m src.predict_registry
```

The script resolves `models:/CustomerChurnModel@champion` when it loads the model. To roll back registry-based predictions, move the alias to a previously validated version and reload the model.

## Serve predictions with FastAPI

After training, choose one of the following options. Both use host port 8000.

### Option A — Local server

```powershell
python -m uvicorn src.api:app --reload
```

### Option B — Docker

Start Docker and confirm that `models/churn_pipeline.joblib` exists before building. The image uses `requirements-api.txt` for inference dependencies.

```powershell
docker build -t churn-api:2.0 .
docker run -d --name churn-api-container -p 127.0.0.1:8000:8000 churn-api:2.0
docker logs churn-api-container
```

Rebuild the image and recreate the container to serve an updated Joblib pipeline.

### Test the API

Open [Swagger UI](http://127.0.0.1:8000/docs), expand **POST /predict**, and select **Try it out**. Supply a customer record using the displayed schema. The response includes the churn prediction and estimated probability.

## Data drift simulation

```powershell
python -m src.monitor_drift
```

The script shuffles the historical data and compares two disjoint samples of 3,500 and 3,543 customers. It runs a two-sample Kolmogorov–Smirnov test on `MonthlyCharges`, then repeats the test after adding 20 dollars to every monthly charge in the second sample in memory. PostgreSQL remains unchanged.

| Scenario | KS statistic | p-value | Significant at 0.05? |
|---|---:|---:|---|
| Original samples | 0.016 | 0.751 | No |
| Simulated price increase | 0.273 | 4.67e-116 | Yes |

This exercise demonstrates a distribution shift in one feature. Measuring the effect on F1 requires observed churn outcomes.

## Retraining and release strategy

Retraining and promotion are manual. When monitoring flags a change, investigate data quality and review performance on recent labeled data. If retraining is warranted, train a challenger and compare it with the champion on the same recent validation set. Promote the challenger only if it meets the agreed acceptance criteria. Retain the previous version for rollback.

## Future improvements

- Orchestrate ingestion, validation, and training with Apache Airflow.
- Add automated tests and image builds with GitHub Actions.
- Monitor live feature distributions and delayed churn outcomes.
- Automate challenger evaluation and add a deployment approval step.
- Deploy the API to a cloud environment.
