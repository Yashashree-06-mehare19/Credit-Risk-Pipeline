import streamlit as st
import pandas as pd
import joblib
import numpy as np

# 1. Load the trained model
model = joblib.load('models/credit_risk_model.pkl')

st.set_page_config(page_title="Credit Risk Analyzer", layout="wide")

st.title("🏦 Automated Credit Risk Pipeline")
st.write("This tool uses a Random Forest model (81% accuracy) to predict loan default risk.")

# 2. Sidebar for User Input
st.sidebar.header("Customer Profile")

def user_input_features():
    # We create inputs for the most impactful features
    status = st.sidebar.selectbox("Checking Account Status", [0, 1, 2, 3])
    duration = st.sidebar.slider("Duration (months)", 4, 72, 24)
    history = st.sidebar.selectbox("Credit History", [0, 1, 2, 3, 4])
    amount = st.sidebar.number_input("Credit Amount", value=5000)
    savings = st.sidebar.selectbox("Savings Account", [0, 1, 2, 3, 4])
    employment = st.sidebar.selectbox("Employment Duration", [0, 1, 2, 3, 4])
    age = st.sidebar.slider("Age", 18, 100, 35)
    
    # Store all 20 features in a list (matching the model's training)
    # Note: In a real production app, you'd map these to the actual column names
    features = [status, duration, history, 0, amount, savings, employment, 0, 0, 0, 
                0, 0, age, 0, 0, 0, 0, 0, 0, 0]
    return np.array(features).reshape(1, -1)

input_df = user_input_features()

# 3. Prediction Section
st.subheader("Risk Analysis")
if st.button("Generate Risk Report"):
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df) # Shows how confident the AI is
    
    col1, col2 = st.columns(2)
    
    with col1:
        if prediction[0] == 0:
            st.success("### ✅ Decision: LOW RISK")
            st.write("The system recommends **Approving** this loan application.")
        else:
            st.error("### ❌ Decision: HIGH RISK")
            st.write("The system recommends **Rejecting** this loan application.")
            
    with col2:
        st.write(f"**Confidence Level:** {np.max(probability)*100:.2f}%")
        st.progress(np.max(probability))

st.info("💡 Tip: Use the sidebar to adjust customer details and see how the risk changes in real-time.")