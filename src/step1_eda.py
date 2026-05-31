"""
STEP 1: Exploratory Data Analysis (EDA)
"""
from pathlib import Path
import pandas as pd
import numpy as np

# PROJECT PATH
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

df = pd.read_csv(DATA_DIR / "customer_churn.csv")

print("=" * 60)
print("STEP 1: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

print("\n Dataset Shape (rows, columns):", df.shape)
print("\n Column Names & Data Types:")
print(df.dtypes)
print("\n First 5 Rows:")
print(df.head())
print("\n Last 5 Rows:")
print(df.tail())

print("\n" + "=" * 60)
print(" MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0]
print(missing_df)

print("\n" + "=" * 60)
print(" DUPLICATE ROWS")
print("=" * 60)
print(f"Total duplicate rows: {df.duplicated().sum()}")

print("\n" + "=" * 60)
print(" STATISTICAL SUMMARY (Numerical Columns)")
print("=" * 60)
print(df.describe())

print("\n" + "=" * 60)
print(" CATEGORICAL COLUMN VALUE COUNTS")
print("=" * 60)
cat_cols = ['Gender', 'PhoneService', 'InternetService', 'OnlineSecurity',
            'TechSupport', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn']
for col in cat_cols:
    print(f"\n🔹 {col}:")
    print(df[col].value_counts())

print("\n" + "=" * 60)
print(" TARGET VARIABLE: CHURN DISTRIBUTION")
print("=" * 60)
churn_counts = df['Churn'].value_counts()
churn_pct = df['Churn'].value_counts(normalize=True) * 100
print(f"  No  (Not Churned): {churn_counts['No']}  ({churn_pct['No']:.1f}%)")
print(f"  Yes (Churned)    : {churn_counts['Yes']} ({churn_pct['Yes']:.1f}%)")
print("\n EDA Complete!")
