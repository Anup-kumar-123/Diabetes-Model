import os
import pandas as pd
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(
    title = "Diabetes model API.",
    description= "A ml model api that predict diabetes based on the input parametres."
)

model = joblib.load("diabetes_model_new.pkl")

class DiabetesInput(BaseModel):
    pregnancies: int = Field(..., description="Number of pregnancies")
    glucose: float = Field(..., description="Plasma glucose concentration a 2 hours in an oral glucose tolerance test")
    blood_pressure: float = Field(..., description="Diastolic blood pressure (mm Hg)")
    skin_thickness: float = Field(..., description="Triceps skin fold thickness (mm)")
    insulin: float = Field(..., description="2-Hour serum insulin (mu U/ml)")
    bmi: float = Field(..., description="Body mass index (weight in kg/(height in m)^2)")
    diabetes_pedigree_function: float = Field(..., description="Diabetes pedigree function")
    age: int = Field(..., description="Age (years)")


class OutputClass(BaseModel):
    output : int
    result : str


@app.get("/healthz")
def API_health():
    return {"health" : "API is working fine."}

@app.post("/predict", response_model=OutputClass)
def predicton(data : DiabetesInput):
    # Taking the input from the user.
    input_df = pd.DataFrame([{
        "Pregnancies": data.pregnancies,
        "Glucose": data.glucose,
        "BloodPressure": data.blood_pressure,
        "SkinThickness": data.skin_thickness,
        "Insulin": data.insulin,
        "BMI": data.bmi,
        "DiabetesPedigreeFunction": data.diabetes_pedigree_function,
        "Age": data.age,
    }])

    prediction = int(model.predict(input_df)[0])

    return OutputClass(
        output = prediction,
        result = "Diabetes" if prediction >= 0.5 else "No Diabetes"
    )


