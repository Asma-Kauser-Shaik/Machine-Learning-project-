# Libraries
import joblib  # to use the model and scaler
import pandas as pd  # receive user input in dataframe format
import streamlit as st   # to build frontend
from pathlib import Path   # help to access the files in a folder

# BASE  = DS20_ML_Project
BASE = Path(__file__).parent   # to get the path of parent folder

# download the model using joblib
model = joblib.load(BASE/"artifacts"/"model.joblib")

# download the scaler_data = scaler & cols_to_scale
scaler_data = joblib.load(BASE/"artifacts"/"scaler.joblib")

scaler = scaler_data["scaler"]
scale_cols = scaler_data["cols_to_scale"]



categories = {
    "Insurance_Plan" : {'Bronze':0, 'Silver': 1, 'Gold' : 2},
    "Region" : {'Northwest': 1, 'Southeast': 2, 'Northeast' : 0, 'Southwest':3},
    "BMI_Category"  :  {'Normal':0, 'Obesity':1, 'Overweight':2, 'Underweight':3},
    'Medical History' : {
                'Diabetes' : 6,
                'High blood pressure' : 6,
                'Heart disease' : 8,
                'Thyroid' : 5,
                'No Disease' : 0,
                'Diabetes & High blood pressure' : 12,
                'High blood pressure & Heart disease' : 14,
                'Diabetes & Heart disease' : 14,
                'Diabetes & Thyroid' : 11
                    },
    "Gender" : {"Female" : 0, "Male":1},
    "Smoking_Status"  :  {'No Smoking' : (0,0), 'Regular' : (0,1), 'Occasional' : (1,0) },
    "Employment_Status"  :  {'Salaried':(1,0),  'Self-Employed':(0,1),  'Freelancer' : (0,0)}
}
# input -> convert the categorical values to numerical -> scale the values -> predict the output 
st.title("Premium Prediction for Life Insurance")
# receive the user data 
with st.form("input"):
    # Define input fields for each feature
    age = st.number_input("Age", min_value=18, max_value=100,value = 20)
    region = st.selectbox("Region", categories["Region"])
    dependents = st.number_input("Number of  Dependants", min_value=0, max_value=5,value = 0)
    bmi_category = st.selectbox("BMI Category", categories["BMI_Category"])
    income = st.number_input("Income in Lakhs", min_value=0, max_value=100,value = 10)
    medical_history = st.selectbox("Medical History", categories["Medical History"])
    insurance_plan = st.selectbox("Insurance Plan", categories["Insurance_Plan"])
    gender = st.selectbox("Gender", categories["Gender"])
    smoking_status = st.selectbox("Smoking Status", categories["Smoking_Status"])
    employment_status = st.selectbox("Employment Status", categories["Employment_Status"])
    submit_button = st.form_submit_button("Submit the details")
# convert the user input into  DataFrame such a way that ml model understand it 
if submit_button:
    data_df = pd.DataFrame([{
        "Age" : age ,
        "Region" : categories["Region"][region], # convert the categorical value to numerical
        "Number Of Dependants" : dependents,
        "BMI_Category" : categories["BMI_Category"][bmi_category],
        "Income_Lakhs" : income,
        "Medical History" : categories["Medical History"][medical_history],
        "Insurance_Plan" : categories["Insurance_Plan"][insurance_plan],
        "Gender_Male" : categories["Gender"][gender],
        "Smoking_Status_Occasional" : categories["Smoking_Status"][smoking_status][1],
        "Smoking_Status_Regular" : categories["Smoking_Status"][smoking_status][0],
        "Employment_Status_Salaried" : categories["Employment_Status"][employment_status][0],
        "Employment_Status_Self-Employed" : categories["Employment_Status"][employment_status][1]

    }])
    data_df[scale_cols] = scaler.transform(data_df[scale_cols])  # scale the data
    prediction = model.predict(data_df)  # predict the output
    st.success(f"Premium need to pay : {prediction}")
