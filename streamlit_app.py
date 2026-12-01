"""Importing The Python tools For My 'streamlit_app' Script"""
import streamlit as st # Streamlit is an open-source Python library that allows you to create interactive web applications for data science and machine learning projects with minimal effort. It provides a simple way to build user interfaces and visualize data.
import pandas as pd # Pandas is a popular Python library for data manipulation and analysis. It provides data structures like DataFrames that make it easy to work with structured data.
import joblib # Joblib is a library for efficiently serializing and deserializing Python objects, often used for saving and loading machine learning models.
from pathlib import Path # The pathlib module provides an object-oriented interface for working with file system paths. It allows you to manipulate and interact with file paths in a more intuitive way compared to traditional string-based methods.

"""Loading Of The Trained Model & The Full Backend Of The 'streamlit_app' """
st.set_page_config(page_title="Customer Segments",page_icon="🧩") # Set the page configuration for the Streamlit app
st.title("🧩 Mall customer segmentation") # Set the title of the Streamlit app
st.caption("Tech4Youth capstone • Obinna Ani (@mrbenzeal)") # Set a caption for the Streamlit app
@st.cache_resource # Cache the model loading function to improve performance by avoiding reloading the model on every interaction

def bundle():return joblib.load(Path(__file__).parent/"artifacts/model.joblib") # Load the machine learning model from a joblib file located in the "artifacts" directory relative to the current script's location

with st.form("segment"): # Create a form in the Streamlit app for user input
    age=st.number_input("Age",min_value=18,max_value=100,value=30) # Create a number input field for the user's age, with a minimum value of 18, a maximum value of 100, and a default value of 30
    income=st.number_input("Annual income (thousands of USD)",min_value=0.0,value=60.0) # Create a number input field for the user's annual income in thousands of USD, with a minimum value of 0.0 and a default value of 60.0
    spend=st.slider("Spending score (1–100)",1,100,50) # Create a slider input for the user's spending score, with a range from 1 to 100 and a default value of 50
    submitted=st.form_submit_button("Find segment") # Create a submit button for the form that triggers the customer segmentation when clicked

if submitted: # If the form is submitted, execute the following code block
    item=pd.DataFrame([{"Age":age,"Annual Income (k$)":income,"Spending Score (1-100)":spend}]) # Create a DataFrame with the user's input values for age, annual income, and spending score
    b=bundle();z=b["scaler"].transform(item[b["features"]]);k=int(b["kmeans"].predict(z)[0]);st.metric("Customer segment",b["segments"][str(k)]) # Use the loaded model to transform the input data using a scaler, predict the customer segment using a KMeans model, and display the corresponding segment name as a metric in the Streamlit app
    st.caption(f"Cluster ID: {k}. This is a similarity-based grouping, not a diagnostic or guaranteed consumer profile.") # Display a caption indicating the cluster ID and clarifying that the segmentation is based on similarity and not a diagnostic or guaranteed consumer profile.
