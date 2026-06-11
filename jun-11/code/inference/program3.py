# install streamlit
# pip install streamlit

# import required packages
import numpy as np
import streamlit as st
import pickle

# load the model from file
with open("./model.pkl", "rb") as file:
    model = pickle.load(file)

# set the title of the page
st.title("GPA prediction")

# get the SAT score input from user
sat_score = st.number_input("SAT Score")

# add a button to predict the GPA
button = st.button("Predict")

# check if button is pressed
if button:
    # inference the model to predict the GPA
    gpa = model.predict([[sat_score]])

    # render the output 
    st.write(f"Your GPA: {gpa[0]}")