import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource          # load the model only once
def load_model():
    return joblib.load("model.joblib")

st.title("Titanic Survival Predictor")
st.write("Enter passenger details, then click Predict.")

try:
    model = load_model()
except Exception:
    st.error("Could not load the model. Check that model.joblib is uploaded.")
    st.stop()

pclass = st.selectbox("Ticket class", [1, 2, 3])
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare paid (pounds)", 0, 500, 30)

if st.button("Predict"):
    sex_number = 1 if sex == "female" else 0
    row = pd.DataFrame([[pclass, sex_number, age, fare]], columns=FEATURES)
    try:
        chance = model.predict_proba(row)[0][1]
        st.metric("Estimated chance of survival", f"{chance:.0%}")
    except Exception:
        st.error("Prediction failed. Please check your inputs.")

st.caption("Random Forest model trained on Titanic passenger data. "
           "An educational example, not advice.")
