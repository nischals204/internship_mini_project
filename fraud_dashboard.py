import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dataset/ad_fraud_dataset_balanced_100.csv")

st.title("Ad Fraud Analytics Dashboard")

# Fraud vs Genuine

fraud_counts = df["fraud"].value_counts()

fig, ax = plt.subplots()

ax.bar(["Fraud","Genuine"], fraud_counts)

st.pyplot(fig)

# Device distribution

device_counts = df["device_type"].value_counts()

fig2, ax2 = plt.subplots()

ax2.bar(device_counts.index, device_counts)

st.pyplot(fig2)

# Location distribution

location_counts = df["location"].value_counts()

fig3, ax3 = plt.subplots()

ax3.bar(location_counts.index, location_counts)

st.pyplot(fig3)