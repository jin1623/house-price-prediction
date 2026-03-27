import streamlit as st
import pickle
import numpy as np

st.title("🏠 House Price Prediction")

# Load model
try:
    model = pickle.load(open("models/best_model.pkl", "rb"))
    st.success("Model loaded successfully ✅")
except Exception as e:
    st.error(f"Model loading failed: {e}")

# Inputs
overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
gr_liv_area = st.number_input("Living Area (sq ft)", 500, 5000, 1500)

# Predict
if st.button("Predict Price"):
    try:
        input_data = np.zeros((1, model.n_features_in_))
        input_data[0][0] = overall_qual
        input_data[0][1] = gr_liv_area

        prediction = model.predict(input_data)
        st.success(f"Predicted Price: ₹ {np.exp(prediction[0]):,.2f}")

    except Exception as e:
        st.error(f"Prediction Error: {e}")