# hospital_los_app.py
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# ------------------------
# Load trained models
# ------------------------
rf = joblib.load("rf_model.pkl")
xgb_model = joblib.load("xgb_model.pkl")
train_columns = joblib.load("train_columns.pkl")   # save X.columns during training

# ------------------------
# Helper functions
# ------------------------
stay_midpoints = {
    "0-10": 5, "11-20": 15, "21-30": 25, "31-40": 35, "40+": 45
}
daily_rate = {
    "radiotherapy": {"Extreme": 9000, "Moderate": 6000, "Minor": 4000},
    "anesthesia": {"Extreme": 8500, "Moderate": 5500, "Minor": 3500},
    "gynecology": {"Extreme": 7500, "Moderate": 5000, "Minor": 3000},
}
default_rate = {"Extreme": 7000, "Moderate": 5000, "Minor": 3000}

def preprocess_input(user_dict):
    """Convert user input dict into dataframe aligned with training features"""
    df = pd.DataFrame([user_dict])

    # Convert Age bucket to numeric midpoint
    df["Age"] = df["Age"].map({
        "0-10": 5, "11-20": 15, "21-30": 25, "31-40": 35,
        "41-50": 45, "51-60": 55, "61-70": 65, "71-80": 75,
        "81-90": 85, "91-100": 95
    })

    # One-hot encode categorical vars
    df = pd.get_dummies(df, columns=["Department","Illness_Severity","Type_of_Admission"])

    # Align columns with training
    df = df.reindex(columns=train_columns, fill_value=0)

    return df

def predict_and_price(user_dict):
    """Predict Stay class and estimate cost"""
    X_input = preprocess_input(user_dict)

    # Predict with both models
    rf_pred = rf.predict(X_input)[0]
    xgb_pred = xgb_model.predict(X_input)[0]

    # Soft vote (average) – can also use only one model
    final_pred = rf_pred if rf_pred == xgb_pred else xgb_pred

    # Cost estimation
    dept = user_dict["Department"].lower()
    sev = user_dict["Illness_Severity"]
    days = stay_midpoints.get(final_pred, 10)
    rate = daily_rate.get(dept, default_rate).get(sev, 4000)
    cost = days * rate

    return final_pred, days, cost

# ------------------------
# Streamlit UI
# ------------------------
st.title("🏥 Hospital Stay Length Predictor")

st.markdown("### Enter patient details:")

age = st.selectbox("Age Group", ["0-10","11-20","21-30","31-40","41-50","51-60","61-70","71-80","81-90","91-100"])
dept = st.selectbox("Department", ["radiotherapy","anesthesia","gynecology"])
illness = st.selectbox("Illness Severity", ["Extreme","Moderate","Minor"])
admission = st.selectbox("Type of Admission", ["Emergency","Trauma","Elective"])

# Add optional hospital info
extra_rooms = st.number_input("Available Extra Rooms", min_value=0, max_value=20, value=2)

# When user clicks Predict
if st.button("Predict Stay & Cost"):
    user_input = {
        "Age": age,
        "Department": dept,
        "Illness_Severity": illness,
        "Type_of_Admission": admission,
        "Available_Extra_Rooms_in_Hospital": extra_rooms
    }

    stay_class, days, cost = predict_and_price(user_input)

    st.success(f"🛌 Predicted Stay Duration: **{stay_class}** ({days} days approx.)")
    st.info(f"💰 Estimated Cost: **INR {cost:,.0f}**")
