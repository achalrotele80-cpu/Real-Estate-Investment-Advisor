
import pandas as pd
import os

# Load dataset
df = pd.read_csv("data/india_housing_prices.csv")

print("Original Shape:", df.shape)

# 1. Remove duplicate records
df = df.drop_duplicates()

# 2. Clean categorical columns
categorical_cols = df.select_dtypes(include=["object", "str"]).columns

for col in categorical_cols:
    df[col] = df[col].str.strip()

# 3. Convert numerical columns
numeric_cols = [
    "BHK", "Size_in_SqFt", "Price_in_Lakhs",
    "Price_per_SqFt", "Year_Built", "Floor_No",
    "Total_Floors", "Age_of_Property",
    "Nearby_Schools", "Nearby_Hospitals"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 4. Check missing values after conversion
print("\nMissing values after conversion:")
print(df.isnull().sum().sum())

# 5. Remove records with invalid essential values
df = df.dropna(subset=[
    "BHK", "Size_in_SqFt",
    "Price_in_Lakhs", "Price_per_SqFt"
])

df = df[
    (df["BHK"] > 0) &
    (df["Size_in_SqFt"] > 0) &
    (df["Price_in_Lakhs"] > 0) &
    (df["Price_per_SqFt"] > 0)
].copy()

# 6. Check unique IDs
print("\nDuplicate IDs:", df["ID"].duplicated().sum())

# 7. Save cleaned dataset
os.makedirs("outputs", exist_ok=True)

df.to_csv("outputs/cleaned_housing_data.csv", index=False)

# 8. Final report
print("\n========== CLEANING REPORT ==========")
print("Final Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

print("\nNumerical Ranges:")
print(df[numeric_cols].describe().round(2))

print("\nCategorical Values:")
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts().head(10))

print("\nCleaned dataset saved successfully!")

