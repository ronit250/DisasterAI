import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

# Load processed data
df = pd.read_csv("data/processed_flood_data.csv")

df = df.dropna(subset=["Flood Type"])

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

X = df[features]
y = df["Flood Type"].astype(str)

# Create model
model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
)

# Train model
model.fit(X, y)

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/flood_type_model.pkl")

print("Model training completed!")
print("Model saved successfully!")
