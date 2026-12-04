
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load('loan_model.pkl')

# Application title
st.title("🏦 Loan Approval Prediction")

st.write(
    "Enter applicant details to predict "
    "the likely loan approval status."
)

st.divider()

# Input 1: Income
income = st.number_input(
    "Applicant Income",
    min_value=0,
    max_value=10000000,
    value=50000,
    step=5000
)

# Input 2: Credit Score
credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=650,
    step=10
)

# Input 3: Loan Amount
loan_amount = st.number_input(
    "Loan Amount",
    min_value=0,
    max_value=10000000,
    value=1000000,
    step=50000
)

st.divider()

# Prediction button
if st.button("Check Loan Approval", type="primary"):

    # Create input DataFrame
    input_data = pd.DataFrame({
        'Income': [income],
        'Credit_Score': [credit_score],
        'Loan_Amount': [loan_amount]
    })

    # Predict
    prediction = model.predict(input_data)[0]

    # Get probability
    probability = model.predict_proba(input_data)[0][1]

    # Display result
    if prediction == 1:
        st.success("Loan Approved (Predicted)")
    else:
        st.error("Loan Not Approved (Predicted)")

    st.metric(
        "Estimated Approval Probability",
        f"{probability * 100:.2f}%"
    )

    st.caption(
        "Educational prediction only. "
        "This is not an actual bank loan decision."
    )
