import os
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, URL
from scipy.stats import ks_2samp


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

df = pd.read_sql_query(
    'SELECT * FROM telco_customers_raw ORDER BY "customerID"',
    engine
)

# Mélanger les observations
df = df.sample(frac=1, random_state=42)

# Reference data
reference = df.iloc[:3500].copy()

# Current data
current = df.iloc[3500:].copy()

print("Reference:", reference.shape)
print("Current:", current.shape)

# KS Test
statistic, p_value = ks_2samp(
    reference["MonthlyCharges"],
    current["MonthlyCharges"]
)

print("KS Statistic:", statistic)
print("P-value:", p_value)

if p_value < 0.05:
    print("Data Drift detected")
else:
    print("No significant Data Drift detected")


# Simulate Data Drift
current["MonthlyCharges"] += 20

statistic, p_value = ks_2samp(
    reference["MonthlyCharges"],
    current["MonthlyCharges"]
)

print("\nAfter simulation")
print("KS Statistic:", statistic)
print("P-value:", p_value)

if p_value < 0.05:
    print("Data Drift detected")
else:
    print("No significant Data Drift detected")