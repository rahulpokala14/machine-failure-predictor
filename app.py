import joblib
import pandas as pd
import streamlit as st

model = joblib.load("model.joblib")

st.title("Machine Failure Predictor")

values = {
    "Air temperature [K]": st.number_input("Air temperature [K]", 290.0, 310.0, 300.0),
    "Process temperature [K]": st.number_input("Process temperature [K]", 300.0, 320.0, 310.0),
    "Rotational speed [rpm]": st.number_input("Rotational speed [rpm]", 1000, 3000, 1500),
    "Torque [Nm]": st.number_input("Torque [Nm]", 0.0, 80.0, 40.0),
    "Tool wear [min]": st.number_input("Tool wear [min]", 0, 260, 100),
}

if st.button("Predict"):
    score = model.predict_proba(pd.DataFrame([values]))[0, 1]
    if score >= 0.5:
        st.error(f"Likely to fail (model score {score:.2f})")
    else:
        st.success(f"Not likely to fail (model score {score:.2f})")