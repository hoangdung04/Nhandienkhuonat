import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

def train_and_save_model():
    df = pd.read_csv("passenger_data.csv")

    df["weather"] = df["weather"].map({"sunny": 0, "cloudy": 1, "rainy": 2})

    x=df[["month","weekday","is_holiday","weather"]]
    y=df["passenger_count"]


    model = RandomForestRegressor(n_estimators=100,random_state=42)
    model.fit(x,y)

    joblib.dump(model,"passenger_model.joblib")

if __name__ == "__main__":
    train_and_save_model()