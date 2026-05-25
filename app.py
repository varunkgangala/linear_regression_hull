import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
BASE_DIR=os.path.dirname(os.path.abspath(__file__))
csv_path=os.path.join(BASE_DIR,"data","sp-historical.csv")
model_path=os.path.join(BASE_DIR,"models","linear_regression.pkl")
scaler_path=os.path.join(BASE_DIR,"models","scaler.pkl")
df=pd.read_csv(csv_path)
model=joblib.load(model_path)
scaler=joblib.load(scaler_path)
df["Date"]=pd.to_datetime(df["Date"])
df["MA5"]=df["Close"].rolling(5).mean()
df["MA20"]=df["Close"].rolling(20).mean()
st.set_page_config(
page_title="S&P500 Predictor",
layout="wide")
st.title("S&P500 Linear Regression Dashboard")
col1,col2,col3=st.columns(3)

with col1:
    st.metric(
    "Latest Close",
    round(df["Close"].iloc[-1],2))

with col2:
    st.metric(
    "Highest Close",
    round(df["Close"].max(),2))

with col3:
    st.metric(
    "Average Volume",
    f"{df['Volume'].mean():,.0f}")

tab1,tab2,tab3=st.tabs(
[
"Dashboard",
"Prediction",
"Dataset"
]
)

with tab1:
    st.subheader("Close Price Trend")
    fig,ax=plt.subplots(figsize=(12,5))
    ax.plot(
    df["Date"],
    df["Close"])
    ax.set_xlabel("Date")
    ax.set_ylabel("Close")
    st.pyplot(fig)
    st.subheader("Volume Trend")
    fig,ax=plt.subplots(figsize=(12,5))
    ax.plot(
    df["Date"],
    df["Volume"])
    ax.set_xlabel("Date")
    ax.set_ylabel("Volume")
    st.pyplot(fig)
    st.subheader("Moving Averages")
    fig,ax=plt.subplots(figsize=(12,5))
    ax.plot(
    df["Date"],
    df["Close"],
    label="Close")
    ax.plot(
    df["Date"],
    df["MA5"],
    label="MA5")
    ax.plot(
    df["Date"],
    df["MA20"],
    label="MA20")
    ax.legend()
    st.pyplot(fig)
    st.subheader("Close Price Distribution")
    fig,ax=plt.subplots(figsize=(10,5))
    ax.hist(
    df["Close"],
    bins=30)
    st.pyplot(fig)

with tab2:
    latest=df.iloc[-1]
    open_price=st.number_input(
    "Open Price",
    value=float(latest["Open"]))
    high_price=st.number_input(
    "High Price",
    value=float(latest["High"]))
    low_price=st.number_input(
    "Low Price",
    value=float(latest["Low"]))
    volume=st.number_input(
    "Volume",
    value=float(latest["Volume"]))
    year=st.number_input(
    "Year",
    value=int(latest["Date"].year))
    month=st.number_input(
    "Month",
    min_value=1,
    max_value=12,
    value=int(latest["Date"].month))
    day=st.number_input(
    "Day",
    min_value=1,
    max_value=31,
    value=int(latest["Date"].day))
    ma5=st.number_input(
    "MA5",
    value=float(df["MA5"].iloc[-1]))
    ma20=st.number_input(
    "MA20",
    value=float(df["MA20"].iloc[-1]))
    volatility=high_price-low_price
    if st.button("Predict"):
        data=np.array([[
        open_price,
        high_price,
        low_price,
        volume,
        volatility,
        year,
        month,
        day,
        ma5,
        ma20
        ]])
        data=scaler.transform(data)
        prediction=model.predict(data)
        st.success(f"Predicted Close Price:{prediction[0]:.2f}")
        fig,ax=plt.subplots()
        ax.bar(
        ["Predicted Close"],
        [prediction[0]])
        st.pyplot(fig)

with tab3:
    st.dataframe(df.tail(50))
    st.write("Rows:",df.shape[0])
    st.write("Columns:",df.shape[1])