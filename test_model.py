import pandas as pd
import joblib

# Load model
model = joblib.load("models/flood_type_model.pkl")

# Load dataset
df = pd.read_csv("data/processed_flood_data.csv")

features = [
    "Peak Flood Level (m)",
    "Num Peak FL",
    "Peak Discharge Q (cumec)",
    "Flood Volume (cumec)",
    "Event Duration (days)",
    "Time to Peak (days)",
    "Recession Time (day)",
    "Start Date_month",
    "Start Date_year"
]

# Take one sample
sample = df[features].iloc[[0]]

# Predict flood type
prediction = model.predict(sample)

print("Predicted Flood Type:", prediction[0])
