import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Load model and scaler
model = load_model("artifacts/model/ann_house_price_model.h5")
scaler = joblib.load("artifacts/model/scaler.pkl")

st.title("🏠 House Price Prediction using ANN")

st.write("Enter house details to predict price")

# Input fields
CRIM = st.number_input("Crime Rate (CRIM)", 0.0)
ZN = st.number_input("Residential Land Zone (ZN)", 0.0)
INDUS = st.number_input("Industrial Area (INDUS)", 0.0)
CHAS = st.selectbox("Near River (CHAS)", [0, 1])
NOX = st.number_input("Nitric Oxide Concentration (NOX)", 0.0)
RM = st.number_input("Average Rooms (RM)", 0.0)
AGE = st.number_input("House Age (AGE)", 0.0)
DIS = st.number_input("Distance to Employment Centers (DIS)", 0.0)
RAD = st.number_input("Highway Accessibility (RAD)", 0)
TAX = st.number_input("Property Tax (TAX)", 0.0)
PTRATIO = st.number_input("Pupil-Teacher Ratio (PTRATIO)", 0.0)
B = st.number_input("Proportion of Black Population (B)", 0.0)
LSTAT = st.number_input("Lower Status Population (%) (LSTAT)", 0.0)

# Prediction
if st.button("Predict House Price"):
    input_data = np.array([[CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS,
                            RAD, TAX, PTRATIO, B, LSTAT]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    st.success(f"🏷 Predicted House Price: {prediction[0][0]:.2f}")