
import streamlit as st
import pandas as pd
import joblib
import os

# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------
st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏡",
    layout="wide"
)

st.title("🏡 Real Estate Investment Advisor")
st.caption("Property Investment Analysis | Classification | Price Prediction")

# -------------------------------------------------
# LOAD DATA AND MODELS
# -------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("outputs/engineered_housing_data.csv")

@st.cache_resource
def load_models():
    classification = joblib.load("models/classification_model.pkl")
    regression = joblib.load("models/regression_model.pkl")
    return classification, regression

try:
    df = load_data()
    classification_model, regression_model = load_models()
except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section",
    ["Dashboard", "Investment Prediction", "Price Prediction", "Model Performance"]
)

# -------------------------------------------------
# DASHBOARD
# -------------------------------------------------
if page == "Dashboard":

    st.header("Project Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Properties", f"{len(df):,}")
    c2.metric("Average Property Price", f"₹{df['Price_in_Lakhs'].mean():.2f} Lakhs")
    c3.metric("Good Investment Properties", f"{df['Good_Investment'].sum():,}")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Property Price Distribution")
    st.bar_chart(df.groupby("Property_Type")["Price_in_Lakhs"].mean())

    st.subheader("Properties by State")
    st.bar_chart(df["State"].value_counts().head(10))

    st.info(
        "This application uses machine learning to classify investment "
        "potential and estimate property prices."
    )

# -------------------------------------------------
# COMMON PROPERTY INPUTS
# -------------------------------------------------
elif page in ["Investment Prediction", "Price Prediction"]:

    st.header("Enter Property Details")

    with st.form("property_form"):

        col1, col2 = st.columns(2)

        with col1:
            state = st.selectbox("State", sorted(df["State"].dropna().unique()))
            city = st.selectbox("City", sorted(df["City"].dropna().unique()))
            locality = st.selectbox("Locality", sorted(df["Locality"].dropna().unique()))

            property_type = st.selectbox(
                "Property Type", sorted(df["Property_Type"].dropna().unique())
            )

            bhk = st.number_input("BHK", min_value=1, max_value=10, value=2)
            size = st.number_input("Size (Sq Ft)", min_value=100, value=1000)
            year_built = st.number_input(
                "Year Built", min_value=1900, max_value=2026, value=2020
            )

            furnished = st.selectbox(
                "Furnished Status",
                sorted(df["Furnished_Status"].dropna().unique())
            )

            property_age = st.number_input(
                "Age of Property", min_value=0, max_value=150, value=5
            )

        with col2:
            floor = st.number_input("Floor Number", min_value=0, value=1)
            total_floors = st.number_input("Total Floors", min_value=1, value=5)

            schools = st.number_input("Nearby Schools", min_value=0, value=2)
            hospitals = st.number_input("Nearby Hospitals", min_value=0, value=2)

            transport = st.selectbox(
                "Public Transport Accessibility",
                sorted(df["Public_Transport_Accessibility"].dropna().unique())
            )

            parking = st.selectbox(
                "Parking Space",
                sorted(df["Parking_Space"].dropna().unique())
            )

            security = st.selectbox(
                "Security",
                sorted(df["Security"].dropna().unique())
            )

            facing = st.selectbox(
                "Facing", sorted(df["Facing"].dropna().unique())
            )

            owner = st.selectbox(
                "Owner Type", sorted(df["Owner_Type"].dropna().unique())
            )

            availability = st.selectbox(
                "Availability Status",
                sorted(df["Availability_Status"].dropna().unique())
            )

        amenities = st.text_input(
            "Amenities (comma separated)", "Gym, Lift, Garden"
        )

        submitted = st.form_submit_button("Analyze Property")

    if submitted:

        amenities_count = len([
            item for item in amenities.split(",") if item.strip()
        ])

        area_per_bhk = size / bhk
        current_year = 2026

        age_category = (
            "New" if property_age <= 5
            else "Moderate" if property_age <= 15
            else "Old"
        )

        property_data = {
            "State": state,
            "City": city,
            "Locality": locality,
            "Property_Type": property_type,
            "BHK": bhk,
            "Size_in_SqFt": size,
            "Year_Built": year_built,
            "Furnished_Status": furnished,
            "Floor_No": floor,
            "Total_Floors": total_floors,
            "Age_of_Property": property_age,
            "Nearby_Schools": schools,
            "Nearby_Hospitals": hospitals,
            "Public_Transport_Accessibility": transport,
            "Parking_Space": parking,
            "Security": security,
            "Amenities": amenities,
            "Facing": facing,
            "Owner_Type": owner,
            "Availability_Status": availability,
            "Property_Age_Category": age_category,
            "Area_per_BHK": area_per_bhk,
            "Amenities_Count": amenities_count
        }

        # Investment classification
        if page == "Investment Prediction":

            input_df = pd.DataFrame([property_data])

            try:
                prediction = classification_model.predict(input_df)[0]

                st.subheader("Investment Analysis")

                if prediction == 1:
                    st.success("This property is classified as a Good Investment.")
                else:
                    st.warning("This property is classified as a Lower Investment Opportunity.")

                if hasattr(classification_model, "predict_proba"):
                    probability = classification_model.predict_proba(input_df)[0]
                    st.metric(
                        "Model Confidence",
                        f"{max(probability) * 100:.2f}%"
                    )

            except Exception as e:
                st.error(f"Prediction error: {e}")

        # Price prediction
        else:

            input_df = pd.DataFrame([property_data])

            try:
                predicted_price = regression_model.predict(input_df)[0]
                future_price = predicted_price * (1.08 ** 5)

                st.subheader("Property Price Estimate")

                st.metric(
                    "Estimated Current Price",
                    f"₹{predicted_price:.2f} Lakhs"
                )

                st.metric(
                    "Illustrative 5-Year Price",
                    f"₹{future_price:.2f} Lakhs"
                )

                st.caption(
                    "The 5-year figure assumes 8% annual appreciation. "
                    "It is an illustrative calculation, not a validated market forecast. "
                    "The regression model has weak predictive performance."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")

# -------------------------------------------------
# MODEL PERFORMANCE
# -------------------------------------------------
elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.subheader("Classification Model – Random Forest")

    c1, c2 = st.columns(2)
    c1.metric("Accuracy", "70.78%")
    c2.metric("F1 Score", "70.56%")

    st.subheader("Regression Model – Random Forest")

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", "121.45 Lakhs")
    c2.metric("RMSE", "140.20 Lakhs")
    c3.metric("R² Score", "-0.0012")

    st.warning(
        "The regression model currently has very weak predictive power. "
        "Its estimates should not be used for real investment decisions."
    )

    st.subheader("Project Information")

    st.write("Dataset: India Housing Prices")
    st.write(f"Records: {len(df):,}")
    st.write(f"Features: {df.shape[1]}")
    st.write("Experiment Tracking: MLflow")
    st.write("Models: Random Forest Classifier and Regressor")
