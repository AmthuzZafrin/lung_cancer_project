# src/app_streamlit.py
import streamlit as st
import pandas as pd
import joblib
import os

MODEL_PATH = "models/rf_pipe.joblib"

st.title("Lung Cancer Survival Predictor — Demo")

if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run src/train_model.py first to create models/rf_pipe.joblib")
else:
    pipe = joblib.load(MODEL_PATH)

    age = st.number_input("Age", 0, 120, 65)
    gender = st.selectbox("Gender", ["male","female"])
    stage = st.selectbox("Cancer Stage", ["Stage I","Stage II","Stage III","Stage IV"])
    smoking = st.selectbox("Smoking status", ["never smoked","former smoker","current smoker","passive smoker"])
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    chol = st.number_input("Cholesterol level", 50, 400, 180)
    family = st.selectbox("Family history of cancer", ["yes","no"])
    treatment = st.selectbox("Treatment type", ["surgery","chemotherapy","radiation","combined"])
    followup_days = st.number_input("Follow-up days (if known)", 0, 10000, 365)

    if st.button("Predict survival probability"):
        stage_map = {"Stage I":1,"Stage II":2,"Stage III":3,"Stage IV":4}
        input_df = pd.DataFrame([{
            "age": age,
            "gender": gender,
            "stage_ord": stage_map[stage],
            "smoking_status": smoking,
            "bmi": bmi,
            "cholesterol_level": chol,
            "has_family_history": 1 if family=="yes" else 0,
            "treatment_type": treatment,
            "followup_days": followup_days,
            "is_smoker": 1 if smoking in ["current smoker","former smoker"] else 0,
            "country": "unknown"  # required for pipeline OHE; preprocessor handles unseen
        }])
        proba = pipe.predict_proba(input_df)[:,1][0]
        st.write(f"Predicted probability of survival: **{proba:.2f}**")
