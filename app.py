import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import time
from utils import detect_suspicious_ip

# Load models
model = pickle.load(open("models/model.pkl","rb"))
device_encoder = pickle.load(open("models/device_encoder.pkl","rb"))
location_encoder = pickle.load(open("models/location_encoder.pkl","rb"))

st.title("AI Based Ad Fraud Detection System")


# Manual Prediction


st.header("Check Single Ad")

device = st.selectbox("Device Type",["mobile","desktop"])

click_count = st.slider("Click Count",1,150)

time_click = st.slider("Time Between Clicks",1,300)

location = st.selectbox(
"Location",
["India","US","UK","Germany","Canada","Australia","Brazil"]
)

device_encoded = device_encoder.transform([device])[0]
location_encoded = location_encoder.transform([location])[0]

if st.button("Check Ad"):

    data = [[device_encoded,click_count,time_click,location_encoded]]

    prediction = model.predict(data)[0]

    prob = model.predict_proba(data)[0]

    if prediction == 0:
        st.error("⚠️ Fraudulent Ad Detected")
        st.write("Fraud Probability:",round(prob[0]*100,2),"%")
    else:
        st.success("✅ Genuine Ad Traffic")
        st.write("Genuine Probability:",round(prob[1]*100,2),"%")


# Batch CSV Detection


st.header("Batch Ad Fraud Detection")

uploaded = st.file_uploader("Upload CSV")

if uploaded:

    df = pd.read_csv(uploaded)

    df["device_type"] = device_encoder.transform(df["device_type"])
    df["location"] = location_encoder.transform(df["location"])

    X = df[["device_type","click_count","time_between_clicks","location"]]

    df["prediction"] = model.predict(X)

    st.write(df)


# Fraud Analytics


st.header("Fraud Analytics")

df = pd.read_csv("dataset/ad_fraud_dataset_balanced_100.csv")

fraud_counts = df["fraud"].value_counts()

fig, ax = plt.subplots()

ax.pie(fraud_counts,labels=["Fraud","Genuine"],autopct="%1.1f%%")

st.pyplot(fig)


# Suspicious IP Detection


st.header("Suspicious IP Detection")

suspicious = detect_suspicious_ip(df)

st.write(suspicious)


# Real Time Simulation


st.header("Real Time Fraud Monitoring")

if st.button("Start Monitoring"):

    for i in range(len(df)):

        row = df.iloc[i]

        st.write("Checking:",row["ip_address"])

        data = [[
            device_encoder.transform([row["device_type"]])[0],
            row["click_count"],
            row["time_between_clicks"],
            location_encoder.transform([row["location"]])[0]
        ]]

        pred = model.predict(data)[0]

        if pred == 0:
            st.error(f"Fraud detected from {row['ip_address']}")
        else:
            st.success(f"Genuine traffic from {row['ip_address']}")

        time.sleep(1)