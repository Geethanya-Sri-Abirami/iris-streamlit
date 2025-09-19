# app.py
import streamlit as st
import numpy as np
import joblib
import pandas as pd


st.set_page_config(page_title="Iris Flower Predictor", page_icon="🌸")


# Load model and target names
pipe = joblib.load("iris_pipeline.pkl")
target_names = joblib.load("target_names.pkl")


st.title("🌸 Iris Flower Species Predictor")
st.write("Enter the flower measurements below to predict its species.")


col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.1)
    petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.4)
with col2:
    sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
    petal_width = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)


if st.button("Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    pred_class_idx = pipe.predict(features)[0]
    pred_prob = pipe.predict_proba(features)[0]


    st.success(f"Predicted Species: **{target_names[pred_class_idx]}**")


    # Show probabilities as table + chart
    prob_df = pd.DataFrame({
        'Species': target_names,
        'Probability': pred_prob
    })
    st.bar_chart(prob_df.set_index('Species'))
    st.table(prob_df.style.format({"Probability": "{:.2%}"}))
