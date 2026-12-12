import os
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, URL

ROOT = Path(__file__).resolve().parents[1]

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

df = pd.read_csv(
    ROOT / "data" / "telco_churn.csv",
    dtype={"TotalCharges": "string"}
)

df.to_sql(
    "telco_customers_raw",
    engine,
    if_exists="fail",
    index=False
)

print(f"Ingestion successful: {len(df)} rows")