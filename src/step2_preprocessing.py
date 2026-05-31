"""
STEP 2: Data Preprocessing
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# PROJECT PATH
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
CHARTS_DIR = BASE_DIR / "charts"
DATA_DIR.mkdir(exist_ok=True)
CHARTS_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("🧹 STEP 2: DATA PREPROCESSING")
print("=" * 60)

df = pd.read_csv(DATA_DIR / "customer_churn.csv")
print(f"\n Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

df.drop(columns=['CustomerID'], inplace=True)
print("\n Dropped 'CustomerID' column")

print("\n Before handling missing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

df['Tenure'] = df['Tenure'].fillna(df['Tenure'].median())
df['MonthlyCharges'] = df['MonthlyCharges'].fillna(df['MonthlyCharges'].median())

print("\n Missing values filled with MEDIAN")
print(f"   Remaining missing values: {df.isnull().sum().sum()}")

df['Churn'] = df['Churn'].map({'No': 0, 'Yes': 1})
print("\n Target encoded: Churn → No=0, Yes=1")

binary_cols = ['Gender', 'PhoneService', 'OnlineSecurity', 'TechSupport', 'PaperlessBilling']
le = LabelEncoder()
for col in binary_cols:
    df[col] = le.fit_transform(df[col])
    print(f"   {col} → Label Encoded")

multi_cols = ['InternetService', 'Contract', 'PaymentMethod']
df = pd.get_dummies(df, columns=multi_cols, drop_first=False)
print(f"   One-Hot Encoded: {multi_cols}")

X = df.drop(columns=['Churn'])
y = df['Churn']

num_cols = ['Age', 'Tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])
print("\n StandardScaler applied to numerical columns")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n Train-Test Split:")
print(f"   Training set : {X_train.shape[0]} samples")
print(f"   Test set     : {X_test.shape[0]} samples")
print(f"   Features     : {X_train.shape[1]} columns")

X_train.to_csv(DATA_DIR / "X_train.csv", index=False)
X_test.to_csv(DATA_DIR / "X_test.csv", index=False)
y_train.to_csv(DATA_DIR / "y_train.csv", index=False)
y_test.to_csv(DATA_DIR / "y_test.csv", index=False)

processed_df = X.copy()
processed_df['Churn'] = y
processed_df.to_csv(DATA_DIR / "processed.csv", index=False)

print("\n Saved: X_train, X_test, y_train, y_test, processed.csv")
print("\n Preprocessing Complete!")
