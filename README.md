# Customer Churn Prediction System

A machine learning and data science project that predicts whether a telecom customer is likely to leave the company. The project includes data generation, exploratory data analysis, preprocessing, model training, visualizations, and a Streamlit web app for prediction.

## Project Features

- Customer churn prediction using machine learning
- Synthetic telecom customer dataset with 1,000 records
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- 10 visualizations for churn patterns and model results
- Model comparison using Accuracy and AUC
- Streamlit web app for live customer churn prediction

## Technologies Used

- Python
- pandas, NumPy
- scikit-learn
- XGBoost
- Matplotlib, Seaborn
- Streamlit

## Machine Learning Models

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

The best model is selected using AUC score because AUC checks how well the model separates churned and non-churned customers.

## Project Structure

```text
customer-churn-prediction/
│── app.py
│── requirements.txt
│── README.md
│── .gitignore
│
├── data/
│   └── customer_churn.csv
│
├── charts/
│   ├── chart1_churn_distribution.png
│   ├── chart2_numerical_distributions.png
│   ├── chart3_categorical_vs_churn.png
│   ├── chart4_correlation_heatmap.png
│   ├── chart5_boxplots_charges.png
│   ├── chart6_tenure_churn.png
│   ├── chart7_model_comparison.png
│   ├── chart8_roc_curves.png
│   ├── chart9_confusion_matrix.png
│   └── chart10_feature_importance.png
│
├── src/
│   ├── generate_data.py
│   ├── step1_eda.py
│   ├── step2_preprocessing.py
│   ├── step3_visualization.py
│   └── step4_model.py
│
└── report/
    └── Customer_Churn_Project_Report.pdf
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/your-username/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate
```

### 3. Install requirements

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

## Run the Full Pipeline

Run these files in order if you want to regenerate the outputs:

```bash
python src/generate_data.py
python src/step1_eda.py
python src/step2_preprocessing.py
python src/step3_visualization.py
python src/step4_model.py
```

## Screenshots

### Churn Distribution

![Churn Distribution](charts/chart1_churn_distribution.png)

### Model Comparison

![Model Comparison](charts/chart7_model_comparison.png)

### ROC Curves

![ROC Curves](charts/chart8_roc_curves.png)

## Key Findings

- Month-to-month contract customers are more likely to churn.
- Customers with higher monthly charges show higher churn tendency.
- Long-tenure customers are more loyal.
- Logistic Regression performed strongly based on AUC score.

## Author

Abdul Hanan Shahid  
BS Computer Science  
Bahria University, Islamabad
