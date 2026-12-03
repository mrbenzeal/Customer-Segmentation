"""Importing The Python tools For My 'streamlit_app' Script"""
import streamlit as st 
import pandas as pd 
import joblib 
from pathlib import Path 

#Loading Of The Trained Model & The Full Backend Of The streamlit_app
st.set_page_config(page_title="Customer Segments",page_icon="🧩") 
st.title("🧩 Mall customer segmentation") 
st.caption("Tech4Youth capstone • Obinna Ani (@mrbenzeal)") 
@st.cache_resource 

def bundle():return joblib.load(Path(__file__).parent/"artifacts/model.joblib") 

with st.form("segment"): 
    age=st.number_input("Age",min_value=18,max_value=100,value=30) 
    income=st.number_input("Annual income (thousands of USD)",min_value=0.0,value=60.0) 
    spend=st.slider("Spending score (1–100)",1,100,50) 
    submitted=st.form_submit_button("Find segment") 

if submitted: 
    item=pd.DataFrame([{"Age":age,"Annual Income (k$)":income,"Spending Score (1-100)":spend}]) 
    b=bundle();z=b["scaler"].transform(item[b["features"]]);k=int(b["kmeans"].predict(z)[0]);st.metric("Customer segment",b["segments"][str(k)]) 
    st.caption(f"Cluster ID: {k}. This is a similarity-based grouping, not a diagnostic or guaranteed consumer profile.") 
