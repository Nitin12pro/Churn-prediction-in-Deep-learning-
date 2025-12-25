import streamlit as st
from tensorflow import keras
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

model=keras.models.load_model(r"C:\Users\hp\Downloads\churn (1).keras")
scaler=joblib.load(r"C:\Users\hp\Downloads\scaler.pkl")


st.title("Customer Churn Prediction")
st.sidebar.header("Customer Data")
tenure=st.sidebar.number_input("Tenure",min_value=0,max_value=100,value=1,step=1) 
st.sidebar.subheader("Categorical Features")    
credit_score = st.number_input("Credit Score", 300, 900)
age = st.number_input("Age", 18, 100)
tenure = st.number_input("Tenure (Years)", 0, 10)
balance = st.number_input("Balance")
salary = st.number_input("Estimated Salary")
num_products = st.sidebar.number_input("Number of Products", 1, 4)
HasCrCard = st.sidebar.selectbox("Has Credit Card", [0, 1])
IsActiveMember = st.sidebar.selectbox("Is Active Member", [0, 1])   
geo = st.sidebar.selectbox("Geography", ["Germany", "Spain", "France"])
geo_germany = 1 if geo == "Germany" else 0
geo_spain = 1 if geo == "Spain" else 0
geo_france = 1 if geo == "France" else 0   


# prediction
if st.button("Predict Churn"):
    data = np.array([[credit_score, age, tenure, balance, salary,num_products,HasCrCard,IsActiveMember,geo_germany,geo_spain,geo_france]])
    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0][0] > 0.5:

        st.error("Customer will CHURN ❌(leave!)")
    else:
        st.success("Customer will NOT churn ✅(stay loyal!)")

