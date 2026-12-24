
# Real Estate Investment Advisor

## Project Overview
A machine learning-based application that analyzes Indian housing data to classify property investment opportunities and estimate property prices.

## Objectives
- Analyze housing market data.
- Identify potentially good investment properties.
- Predict property prices using machine learning.
- Calculate an illustrative five-year property value.
- Track model experiments using MLflow.

## Dataset
- Dataset: India Housing Prices
- Original records: 250,000
- Cleaned records: 247,466
- Engineered features: 29

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest
- Streamlit
- MLflow
- Matplotlib and Seaborn

## Machine Learning Models

### Classification – Random Forest
- Accuracy: 70.78%
- F1 Score: 70.56%

### Regression – Random Forest
- MAE: 121.45 Lakhs
- RMSE: 140.20 Lakhs
- R² Score: -0.0012

Note: Regression performance is weak. Price estimates should not be treated as reliable market valuations.

## Five-Year Price Calculation
An illustrative annual appreciation assumption of 8% is used for the five-year calculation. This is not a validated market forecast.

## Application Features
- Property dataset dashboard
- Investment classification
- Property price estimation
- Model performance dashboard
- MLflow experiment tracking

## Project Structure
```text
REAL_ESTATE_INVESTMENT_ADVISOR/
│
├── data/
├── notebooks/
├── models/
│   ├── classification_model.pkl
│   └── regression_model.pkl
├── outputs/
│   ├── eda/
│   ├── cleaned_housing_data.csv
│   └── engineered_housing_data.csv
├── app.py
├── data_cleaning.py
├── eda.py
├── feature_engineering.py
├── train_classification.py
├── train_regression.py
├── mlflow_tracking.py
├── requirements.txt
└── README.md
```

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the Streamlit application:

```bash
streamlit run app.py
```

3. Open the local URL displayed in the terminal.

## Experiment Tracking
MLflow is used to track classification and regression experiments, parameters, evaluation metrics, and model artifacts.

## Conclusion
This project demonstrates data cleaning, exploratory data analysis, feature engineering, machine learning classification and regression, experiment tracking, and interactive dashboard development.
