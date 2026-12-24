
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("outputs/engineered_housing_data.csv")

# Target: current property price
y = df["Price_in_Lakhs"]

# Remove target and price-derived columns to prevent leakage
drop_columns = [
    "ID",
    "Price_in_Lakhs",
    "Price_per_SqFt",
    "Price_per_SqFt_Rupees",
    "Good_Investment",
    "Future_Price_5Y"
]

X = df.drop(columns=drop_columns)

# Identify column types
categorical_cols = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numerical_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

# Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_cols),
    ("cat", categorical_transformer, categorical_cols)
])

# Regression model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=80,
        max_depth=18,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Regression Model...")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n========== REGRESSION RESULTS ==========")
print("MAE:", round(mae, 2), "Lakhs")
print("RMSE:", round(rmse, 2), "Lakhs")
print("R2 Score:", round(r2, 4))

# Example five-year projection
growth_rate = 0.08
future_predictions = y_pred * ((1 + growth_rate) ** 5)

print("\n========== 5-YEAR PRICE PROJECTION ==========")
for i in range(5):
    print(
        f"Predicted Current Price: ₹{y_pred[i]:.2f} Lakhs | "
        f"Estimated Future Price: ₹{future_predictions[i]:.2f} Lakhs"
    )

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/regression_model.pkl")

print("\nRegression model saved successfully!")
