from pathlib import Path
import pandas as pd
import numpy as np

# PROJECT PATH
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

np.random.seed(42)
n = 1000

age = np.random.randint(18, 70, n)
gender = np.random.choice(['Male', 'Female'], n)
tenure = np.random.randint(1, 72, n)

monthly_charges = np.round(np.random.uniform(20, 120, n), 2)
total_charges = np.round(monthly_charges * tenure + np.random.uniform(-50, 50, n), 2)
total_charges = np.clip(total_charges, 0, None)

contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.5, 0.3, 0.2])
internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.4, 0.4, 0.2])
phone_service = np.random.choice(['Yes', 'No'], n, p=[0.9, 0.1])
online_security = np.random.choice(['Yes', 'No'], n, p=[0.4, 0.6])
tech_support = np.random.choice(['Yes', 'No'], n, p=[0.4, 0.6])
payment_method = np.random.choice(
    ['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n
)
paperless_billing = np.random.choice(['Yes', 'No'], n, p=[0.6, 0.4])

monthly_charges_missing = monthly_charges.copy().astype(object)
missing_idx = np.random.choice(n, int(0.05 * n), replace=False)
monthly_charges_missing[missing_idx] = np.nan

tenure_missing = tenure.copy().astype(object)
missing_idx2 = np.random.choice(n, int(0.04 * n), replace=False)
tenure_missing[missing_idx2] = np.nan

churn_prob = (
    0.05
    + 0.35 * (contract == 'Month-to-month')
    + 0.15 * (monthly_charges > 80)
    + 0.10 * (online_security == 'No')
    + 0.10 * (tech_support == 'No')
    + 0.08 * (internet_service == 'Fiber optic')
    - 0.10 * (tenure > 36)
    - 0.05 * (contract == 'Two year')
)
churn_prob = np.clip(churn_prob, 0, 1)
churn = np.where(np.random.rand(n) < churn_prob, 'Yes', 'No')

df = pd.DataFrame({
    'CustomerID': [f'CUST{str(i).zfill(4)}' for i in range(1, n+1)],
    'Age': age,
    'Gender': gender,
    'Tenure': tenure_missing,
    'PhoneService': phone_service,
    'InternetService': internet_service,
    'OnlineSecurity': online_security,
    'TechSupport': tech_support,
    'Contract': contract,
    'PaperlessBilling': paperless_billing,
    'PaymentMethod': payment_method,
    'MonthlyCharges': monthly_charges_missing,
    'TotalCharges': total_charges,
    'Churn': churn
})

df.to_csv(DATA_DIR / "customer_churn.csv", index=False)
print(f"Dataset saved! {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())
