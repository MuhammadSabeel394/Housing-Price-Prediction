
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Housing Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Load trained model
if not os.path.exists("house_price_model.pkl"):
    st.error("Model not found. Run train_model.py first.")
    st.stop()

model = joblib.load("house_price_model.pkl")

# Application heading
st.title("🏠 Housing Price Prediction System")

st.write(
    "Enter housing information to predict "
    "the estimated property value."
)

st.divider()

st.subheader("House Information")

# Input fields
col1, col2 = st.columns(2)

with col1:
    income = st.number_input(
        "Median Income",
        min_value=0.1,
        max_value=20.0,
        value=5.0
    )

    house_age = st.number_input(
        "House Age (Years)",
        min_value=1.0,
        max_value=52.0,
        value=20.0
    )

    avg_rooms = st.number_input(
        "Average Rooms",
        min_value=1.0,
        max_value=20.0,
        value=5.0
    )

    avg_bedrooms = st.number_input(
        "Average Bedrooms",
        min_value=0.1,
        max_value=10.0,
        value=1.0
    )

with col2:
    population = st.number_input(
        "Population",
        min_value=1.0,
        max_value=40000.0,
        value=1000.0
    )

    avg_occupancy = st.number_input(
        "Average Occupancy",
        min_value=0.1,
        max_value=20.0,
        value=3.0
    )

    latitude = st.number_input(
        "Latitude",
        min_value=32.0,
        max_value=42.5,
        value=34.0
    )

    longitude = st.number_input(
        "Longitude",
        min_value=-125.0,
        max_value=-113.0,
        value=-118.0
    )

st.divider()

# Prediction button
if st.button("Predict House Price", use_container_width=True):

    input_data = pd.DataFrame(
        [[
            income,
            house_age,
            avg_rooms,
            avg_bedrooms,
            population,
            avg_occupancy,
            latitude,
            longitude
        ]],
        columns=[
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude"
        ]
    )

    prediction = model.predict(input_data)[0]

    predicted_price = prediction * 100000

    st.success("Prediction Completed!")

    st.subheader("Estimated House Price")

    st.metric(
        "Predicted Property Value",
        f"${predicted_price:,.2f}"
    )

    st.info(
        "This estimate is based on the California "
        "Housing dataset and Linear Regression."
    )

st.divider()

st.caption(
    "Housing Price Prediction | Machine Learning Project"
)

