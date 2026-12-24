
import pandas as pd
import numpy as np
import os

# Load cleaned dataset
df = pd.read_csv("outputs/cleaned_housing_data.csv")

print("Starting Feature Engineering...")
print("Original Shape:", df.shape)

# 1. Create price per sqft in rupees
df["Price_per_SqFt_Rupees"] = (
    df["Price_in_Lakhs"] * 100000 / df["Size_in_SqFt"]
)

# 2. Create Good Investment target
# Compare price per sqft with median in the same city
# and property type.

group_median = df.groupby(
    ["City", "Property_Type"]
)["Price_per_SqFt_Rupees"].transform("median")

df["Good_Investment"] = (
    df["Price_per_SqFt_Rupees"] <= group_median
).astype(int)

# 3. Create future price using 8% annual appreciation
annual_growth_rate = 0.08
years = 5

df["Future_Price_5Y"] = (
    df["Price_in_Lakhs"] *
    (1 + annual_growth_rate) ** years
)

# 4. Create additional features
df["Property_Age_Category"] = pd.cut(
    df["Age_of_Property"],
    bins=[-1, 5, 10, 20, 100],
    labels=["New", "Recent", "Moderate", "Old"]
)

df["Area_per_BHK"] = df["Size_in_SqFt"] / df["BHK"]

df["Amenities_Count"] = df["Amenities"].str.split(",").str.len()

# 5. Save engineered dataset
os.makedirs("outputs", exist_ok=True)

df.to_csv(
    "outputs/engineered_housing_data.csv",
    index=False
)

# 6. Display results
print("\n========== FEATURE ENGINEERING REPORT ==========")

print("Final Shape:", df.shape)

print("\nInvestment Classification:")
print(df["Good_Investment"].value_counts())

print("\nInvestment Distribution:")
print(
    df["Good_Investment"].value_counts(normalize=True).mul(100).round(2)
)

print("\nFuture Price Examples:")
print(
    df[["Price_in_Lakhs", "Future_Price_5Y"]].head()
)

print("\nNew Features:")
print([
    "Price_per_SqFt_Rupees",
    "Good_Investment",
    "Future_Price_5Y",
    "Property_Age_Category",
    "Area_per_BHK",
    "Amenities_Count"
])

print("\nEngineered dataset saved successfully!")
