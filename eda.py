
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
df = pd.read_csv("outputs/cleaned_housing_data.csv")

# Create output folder
os.makedirs("outputs/eda", exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 55)
print("REAL ESTATE INVESTMENT ADVISOR - EDA")
print("=" * 55)

# Q1. Distribution of property prices
plt.figure(figsize=(8, 5))
sns.histplot(df["Price_in_Lakhs"], bins=50, kde=True)
plt.title("Distribution of Property Prices")
plt.savefig("outputs/eda/01_price_distribution.png")
plt.close()

# Q2. Distribution of property sizes
plt.figure(figsize=(8, 5))
sns.histplot(df["Size_in_SqFt"], bins=50, kde=True)
plt.title("Distribution of Property Sizes")
plt.savefig("outputs/eda/02_size_distribution.png")
plt.close()

# Q3. Price per sqft by property type
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Property_Type", y="Price_per_SqFt")
plt.title("Price per SqFt by Property Type")
plt.savefig("outputs/eda/03_price_by_property_type.png")
plt.close()

# Q4. Relationship between size and price
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Size_in_SqFt",
                y="Price_in_Lakhs", alpha=0.3)
plt.title("Property Size vs Price")
plt.savefig("outputs/eda/04_size_vs_price.png")
plt.close()

# Q5. Outlier detection
plt.figure(figsize=(9, 5))
sns.boxplot(data=df[["Price_per_SqFt", "Size_in_SqFt"]])
plt.title("Outlier Detection - Price and Size")
plt.savefig("outputs/eda/05_outliers.png")
plt.close()

# Q6. Average price per sqft by state
state_prices = df.groupby("State")["Price_per_SqFt"].mean().sort_values()

plt.figure(figsize=(10, 7))
state_prices.plot(kind="barh")
plt.title("Average Price per SqFt by State")
plt.tight_layout()
plt.savefig("outputs/eda/06_state_prices.png")
plt.close()

# Q7. Average property price by city
city_prices = df.groupby("City")["Price_in_Lakhs"].mean().sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 6))
city_prices.plot(kind="bar")
plt.title("Top 15 Cities by Average Property Price")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/eda/07_city_prices.png")
plt.close()

# Q8. Median age by locality
locality_age = df.groupby("Locality")["Age_of_Property"].median().sort_values(ascending=False).head(15)

plt.figure(figsize=(10, 6))
locality_age.plot(kind="bar")
plt.title("Top 15 Localities by Median Property Age")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/eda/08_locality_age.png")
plt.close()

# Q9. BHK distribution across top 10 cities
top_cities = df["City"].value_counts().head(10).index
bhk_city = df[df["City"].isin(top_cities)]

plt.figure(figsize=(12, 6))
sns.countplot(data=bhk_city, x="City", hue="BHK")
plt.title("BHK Distribution Across Top 10 Cities")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/eda/09_bhk_city.png")
plt.close()

# Q10. Price trends for top 5 expensive localities
top_localities = df.groupby("Locality")["Price_in_Lakhs"].mean().nlargest(5).index
locality_prices = df[df["Locality"].isin(top_localities)]

plt.figure(figsize=(10, 6))
sns.barplot(data=locality_prices, x="Locality",
            y="Price_in_Lakhs", estimator="mean")
plt.title("Average Price - Top 5 Expensive Localities")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("outputs/eda/10_top_localities.png")
plt.close()

# Q11. Numerical feature correlation
numeric_df = df.select_dtypes(include="number").drop(columns=["ID"], errors="ignore")

plt.figure(figsize=(12, 9))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig("outputs/eda/11_correlation.png")
plt.close()

# Q12. Nearby schools vs price per sqft
school_prices = df.groupby("Nearby_Schools")["Price_per_SqFt"].mean()

plt.figure(figsize=(8, 5))
school_prices.plot(marker="o")
plt.title("Nearby Schools vs Price per SqFt")
plt.savefig("outputs/eda/12_schools_price.png")
plt.close()

# Q13. Nearby hospitals vs price per sqft
hospital_prices = df.groupby("Nearby_Hospitals")["Price_per_SqFt"].mean()

plt.figure(figsize=(8, 5))
hospital_prices.plot(marker="o")
plt.title("Nearby Hospitals vs Price per SqFt")
plt.savefig("outputs/eda/13_hospitals_price.png")
plt.close()

# Q14. Price by furnished status
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Furnished_Status", y="Price_in_Lakhs")
plt.title("Property Price by Furnished Status")
plt.savefig("outputs/eda/14_furnished_price.png")
plt.close()

# Q15. Price per sqft by facing direction
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Facing", y="Price_per_SqFt")
plt.title("Price per SqFt by Facing Direction")
plt.savefig("outputs/eda/15_facing_price.png")
plt.close()

# Q16. Properties by owner type
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Owner_Type")
plt.title("Properties by Owner Type")
plt.savefig("outputs/eda/16_owner_type.png")
plt.close()

# Q17. Properties by availability status
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Availability_Status")
plt.title("Properties by Availability Status")
plt.savefig("outputs/eda/17_availability.png")
plt.close()

# Q18. Parking space vs property price
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Parking_Space", y="Price_in_Lakhs")
plt.title("Parking Space vs Property Price")
plt.savefig("outputs/eda/18_parking_price.png")
plt.close()

# Q19. Amenities vs price per sqft
amenities_df = df.assign(
    Amenity=df["Amenities"].str.split(",")
).explode("Amenity")

amenities_df["Amenity"] = amenities_df["Amenity"].str.strip()

amenity_prices = amenities_df.groupby("Amenity")["Price_per_SqFt"].mean().sort_values(ascending=False)

plt.figure(figsize=(9, 5))
amenity_prices.plot(kind="bar")
plt.title("Amenities vs Average Price per SqFt")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("outputs/eda/19_amenities_price.png")
plt.close()

# Q20. Public transport vs price per sqft
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Public_Transport_Accessibility",
            y="Price_per_SqFt",
            order=["Low", "Medium", "High"])
plt.title("Transport Accessibility vs Price per SqFt")
plt.savefig("outputs/eda/20_transport_price.png")
plt.close()

# Additional data validation
print("\nPRICE PER SQFT VALIDATION")
calculated_price = df["Price_in_Lakhs"] * 100000 / df["Size_in_SqFt"]
print("Correlation with calculated price per sqft:",
      round(df["Price_per_SqFt"].corr(calculated_price), 4))

print("\nEDA SUMMARY")
print("\nAverage Property Price:", round(df["Price_in_Lakhs"].mean(), 2))
print("Median Property Price:", round(df["Price_in_Lakhs"].median(), 2))
print("Average Property Size:", round(df["Size_in_SqFt"].mean(), 2))
print("Average Price per SqFt:", round(df["Price_per_SqFt"].mean(), 2))

print("\nTop 5 Expensive States:")
print(state_prices.nlargest(5))

print("\nTop 5 Expensive Cities:")
print(city_prices.head(5))

print("\nTop 5 Expensive Localities:")
print(df.groupby("Locality")["Price_in_Lakhs"].mean().nlargest(5))

print("\nAll 20 EDA charts generated successfully!")
