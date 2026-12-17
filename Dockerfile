FROM python:3.13-slim

WORKDIR /app

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/__init__.py src/api.py src/features.py ./src/

COPY models/churn_pipeline.joblib ./models/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]