#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 29 14:17:26 2024

@author: balogunishaq
"""

import numpy as np
import pickle
import streamlit as st

# loading the saved model
#/Users/balogunishaq/Desktop/Complete Machine Learning Course - Siddhardhan/Machine Learning/Diabetes Predictive System/trained_model.sav
loaded_model = pickle.load(open('/Users/balogunishaq/Desktop/Complete Machine Learning Course - Siddhardhan/Machine Learning/Diabetes Predictive System/trained_model.sav', 'rb'))                                

# creating a function for prediction
def diabetes_prediction (input_data):
   
    # input_data = (4,110,92,0,0,37.6,0.191,30) // non-diabetic
    # input_data = (5,166,72,19,175,25.8,0.587,51) # diabetic

    # changing the input data into a numpy array
    input_data_as_numpy_array = np.asarray(input_data)

    # reshape the array as we are predicting for one instance
    input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

    # standardized the input data
    # std_data = scaler.transform(input_data_reshaped)
    # print(std_data)

    prediction = loaded_model.predict(input_data_reshaped)
    print(prediction)
    
    if (prediction[0] == 0):
        return "The person is not diabetic"
    else:
        return "The person is diabetic"


# building streamlit interface
def main():
    
    # set the web app title
    st.title("Diabetes Prediction Web App")
    
    # getting the input data from the user
    
    Pregnancies = st.text_input("Number of Pregnancies")
    Glucose = st.text_input("Glucose Level")
    BloodPressure = st.text_input("Blood Pressure Value")
    SkinThickness = st.text_input("Skin Thickness Value")
    Insulin = st.text_input("Insulin Level")
    BMI = st.text_input("BMI value")
    DiabetesPedigreeFunction = st.text_input("Diabetes Pedigree Function Value")
    Age = st.text_input("Age of the person")
    
    # code for prediction
    diagnosis = ''
    
    
    # creating a button for prediction
    if st.button("Diabetes Test Result"):
        diagnosis = diabetes_prediction([Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age])
        
    st.success(diagnosis)
    
    
if __name__ == '__main__':
    main()
    

 

    
    
    
    
    
    