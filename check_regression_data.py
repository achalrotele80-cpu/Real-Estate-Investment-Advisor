
import pandas as pd

df = pd.read_csv("outputs/engineered_housing_data.csv")

print("\n========== PRICE DISTRIBUTION ==========")
print(df["Price_in_Lakhs"].describe())

print("\n========== NUMERIC CORRELATIONS WITH PRICE ==========")
correlations = (
    df.corr(numeric_only=True)["Price_in_Lakhs"]
    .sort_values(ascending=False)
)
print(correlations)

print("\n========== AVERAGE PRICE BY PROPERTY TYPE ==========")
print(df.groupby("Property_Type")["Price_in_Lakhs"].agg(
    ["mean", "median", "std"]
))

print("\n========== AVERAGE PRICE BY CITY ==========")
print(df.groupby("City")["Price_in_Lakhs"].mean().sort_values(
    ascending=False
).head(10))

print("\n========== PRICE BY SIZE ==========")
print(df.groupby(pd.qcut(df["Size_in_SqFt"], 5, duplicates="drop"))[
    "Price_in_Lakhs"
].mean())

print("\n========== CHECK COMPLETED ==========")
