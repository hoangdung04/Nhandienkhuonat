from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("passenger_model.joblib")

class PassengerData(BaseModel):
    month: int
    weekday: int
    is_holiday: int
    weather: str

weather_to_number = {"sunny": 0, "cloudy": 1, "rainy": 2}

@app.get("/")
async def root():
    return {"message": "AI dự đoán khách"}

@app.post("/predict")
async def predict(data: PassengerData):
    data_dict = data.model_dump()
    data_dict["weather"] = weather_to_number[data_dict["weather"]]
    data_df = pd.DataFrame([data_dict])
    prediction = model.predict(data_df)
    return {"prediction": prediction[0]}

