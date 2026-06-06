# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""

import numpy as np
import pickle

# loading the saved model
loaded_model = pickle.load(open('/Users/balogunishaq/Desktop/Complete Machine Learning Course - Siddhardhan/Machine Learning/Diabetes Predictive System/trained_model.sav', 'rb'))                                

input_data = (5,166,72,19,175,25.8,0.587,51) # non-diabetic
#input_data = (6,148,72,35,0,33.6,0.627,50) # diabetic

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
    print("The person is not diabetic")
else:
    print("The person is diabetic")