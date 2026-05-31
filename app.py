"""
"""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False



# PAGE SETTINGS
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "customer_churn.csv"
CHARTS_DIR = BASE_DIR / "charts"

st.markdown(
    """
    <style>
    .main {background-color: #0f1117;}
    .stApp {background-color: #0f1117; color: white;}
    h1, h2, h3 {color: #ffffff;}
    .metric-card {
        background-color: #1a1d27;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #333;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# LOAD DATA
@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        st.error("customer_churn.csv not found. Keep it inside the data folder.")
        st.stop()

    df = pd.read_csv(DATA_FILE)
    return df


# PREPROCESSING SAME AS YOUR PROJECT
def preprocess_data(df):
    data = df.copy()

    if "CustomerID" in data.columns:
        data = data.drop(columns=["CustomerID"])

    # Fill missing values with median
    data["Tenure"] = data["Tenure"].fillna(data["Tenure"].median())
    data["MonthlyCharges"] = data["MonthlyCharges"].fillna(data["MonthlyCharges"].median())

    # Encode target
    data["Churn"] = data["Churn"].map({"No": 0, "Yes": 1})

    # Encode binary columns
    binary_maps = {
        "Gender": {"Female": 0, "Male": 1},
        "PhoneService": {"No": 0, "Yes": 1},
        "OnlineSecurity": {"No": 0, "Yes": 1},
        "TechSupport": {"No": 0, "Yes": 1},
        "PaperlessBilling": {"No": 0, "Yes": 1},
    }

    for col, mapping in binary_maps.items():
        data[col] = data[col].map(mapping)

    # One-hot encode multi-category columns
    multi_cols = ["InternetService", "Contract", "PaymentMethod"]
    data = pd.get_dummies(data, columns=multi_cols, drop_first=False)

    X = data.drop(columns=["Churn"])
    y = data["Churn"]

    # Scale numerical columns
    num_cols = ["Age", "Tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])

    return X, y, scaler, list(X.columns), num_cols


# -----------------------------
# TRAIN MODELS
# -----------------------------
@st.cache_resource
def train_models(df):
    X, y, scaler, feature_columns, num_cols = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=100,
            random_state=42,
            eval_metric="logloss",
            verbosity=0
        )

    results = []
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, pred)
        auc = roc_auc_score(y_test, prob)

        results.append({
            "Model": name,
            "Accuracy": round(acc * 100, 2),
            "AUC": round(auc, 4)
        })

        trained_models[name] = model

    # Best model by AUC
    results_df = pd.DataFrame(results).sort_values("AUC", ascending=False)
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    cm = confusion_matrix(y_test, best_model.predict(X_test))

    return trained_models, results_df, best_model_name, scaler, feature_columns, num_cols, cm


# -----------------------------
# PREPARE SINGLE USER INPUT
# -----------------------------
def prepare_single_input(user_input, scaler, feature_columns, num_cols):
    row = pd.DataFrame([user_input])

    binary_maps = {
        "Gender": {"Female": 0, "Male": 1},
        "PhoneService": {"No": 0, "Yes": 1},
        "OnlineSecurity": {"No": 0, "Yes": 1},
        "TechSupport": {"No": 0, "Yes": 1},
        "PaperlessBilling": {"No": 0, "Yes": 1},
    }

    for col, mapping in binary_maps.items():
        row[col] = row[col].map(mapping)

    row = pd.get_dummies(
        row,
        columns=["InternetService", "Contract", "PaymentMethod"],
        drop_first=False
    )

    # Add missing columns with 0
    for col in feature_columns:
        if col not in row.columns:
            row[col] = 0

    # Remove extra columns and set correct order
    row = row[feature_columns]

    # Scale numerical columns using same scaler
    row[num_cols] = scaler.transform(row[num_cols])

    return row


# -----------------------------
# MAIN APP
# -----------------------------
df = load_data()
trained_models, results_df, best_model_name, scaler, feature_columns, num_cols, cm = train_models(df)

st.sidebar.title("📌 Menu")
page = st.sidebar.radio(
    "Select Page",
    ["Project Overview", "Dataset & Charts", "Predict Churn", "Model Results"]
)

st.title("📊 Customer Churn Prediction System")

# -----------------------------
# PAGE 1: OVERVIEW
# -----------------------------
if page == "Project Overview":
    st.header("Project Overview")

    total_customers = len(df)
    churned = (df["Churn"] == "Yes").sum()
    not_churned = (df["Churn"] == "No").sum()
    churn_rate = churned / total_customers * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Customers", total_customers)
    col2.metric("Churned Customers", churned)
    col3.metric("Churn Rate", f"{churn_rate:.1f}%")

    st.subheader("What is this project?")
    st.write(
        """
        This project predicts whether a telecom customer will leave the company or stay.
        Leaving the company is called **churn**. The model uses customer information like
        contract type, monthly charges, tenure, internet service, online security, and tech support.
        """
    )

    st.subheader("Main Steps")
    st.write(
        """
        1. Load customer dataset  
        2. Check missing values and data quality  
        3. Convert text values into numbers  
        4. Create charts to understand churn patterns  
        5. Train machine learning models  
        6. Compare models using Accuracy and AUC  
        7. Use the best model for prediction in this GUI  
        """
    )

    st.success(f"Best model selected by AUC: {best_model_name}")


# -----------------------------
# PAGE 2: DATASET & CHARTS
# -----------------------------
elif page == "Dataset & Charts":
    st.header("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Dataset Information")
    col1, col2 = st.columns(2)
    col1.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    col2.write("Missing Values:")
    col2.dataframe(df.isnull().sum().reset_index().rename(columns={"index": "Column", 0: "Missing"}))

    st.header("Project Charts")

    chart_files = [
        "chart1_churn_distribution.png",
        "chart2_numerical_distributions.png",
        "chart3_categorical_vs_churn.png",
        "chart4_correlation_heatmap.png",
        "chart5_boxplots_charges.png",
        "chart6_tenure_churn.png",
        "chart7_model_comparison.png",
        "chart8_roc_curves.png",
        "chart9_confusion_matrix.png",
        "chart10_feature_importance.png",
    ]

    for chart in chart_files:
        path = CHARTS_DIR / chart
        if path.exists():
            st.image(str(path), caption=chart, use_container_width=True)
        else:
            st.warning(f"{chart} not found in project folder.")


# -----------------------------
# PAGE 3: PREDICT CHURN
# -----------------------------
elif page == "Predict Churn":
    st.header("Predict Customer Churn")

    st.write("Enter customer details below:")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=70, value=35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        tenure = st.number_input("Tenure (months)", min_value=1, max_value=72, value=12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])

    with col2:
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    with col3:
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
        )
        monthly_charges = st.number_input("Monthly Charges", min_value=20.0, max_value=120.0, value=80.0)
        total_charges = st.number_input("Total Charges", min_value=0.0, value=float(monthly_charges * tenure))

    model_choice = st.selectbox("Select Model", list(trained_models.keys()), index=list(trained_models.keys()).index(best_model_name))

    if st.button("Predict"):
        user_input = {
            "Age": age,
            "Gender": gender,
            "Tenure": tenure,
            "PhoneService": phone_service,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "TechSupport": tech_support,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        input_processed = prepare_single_input(user_input, scaler, feature_columns, num_cols)

        selected_model = trained_models[model_choice]
        prediction = selected_model.predict(input_processed)[0]
        probability = selected_model.predict_proba(input_processed)[0][1] * 100

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(f"Customer is likely to CHURN. Risk: {probability:.2f}%")
            st.write("Suggested action: Offer discount, better support, or long-term contract package.")
        else:
            st.success(f"Customer is likely to STAY. Churn Risk: {probability:.2f}%")
            st.write("Suggested action: Keep customer engaged with good service and support.")


# -----------------------------
# PAGE 4: MODEL RESULTS
# -----------------------------
elif page == "Model Results":
    st.header("Model Performance")

    st.dataframe(results_df, use_container_width=True)

    st.subheader(f"Best Model: {best_model_name}")
    st.write("The best model is selected using AUC score because AUC checks how well the model separates churned and non-churned customers.")

    st.subheader("Confusion Matrix of Best Model")
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Not Churned", "Actual Churned"],
        columns=["Predicted Not Churned", "Predicted Churned"]
    )
    st.dataframe(cm_df, use_container_width=True)

    st.info(
        """
        Confusion matrix meaning:
        - Top-left: correctly predicted Not Churned
        - Bottom-right: correctly predicted Churned
        - Top-right: wrongly predicted churn
        - Bottom-left: missed churn customers
        """
    )
