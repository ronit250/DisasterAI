
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load model
model = joblib.load("models/flood_type_model.pkl")

# Load dataset
df = pd.read_csv("data/processed_flood_data.csv")

# Features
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

# Remove rows without target labels
df = df.dropna(subset=["Flood Type"])

# Select test data
X = df[features]
y_actual = df["Flood Type"].astype(str)

# Predict
y_predicted = model.predict(X)

# Results
print("\nACTUAL VS PREDICTED FLOOD TYPES")

results = pd.DataFrame({
    "Actual": y_actual,
    "Predicted": y_predicted
})

print(results.head(20).to_string(index=False))

# Accuracy
accuracy = accuracy_score(y_actual, y_predicted)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_actual,
    y_predicted,
    zero_division=0
))

# Confusion matrix
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_actual, y_predicted))

# Prediction distribution
print("\nPREDICTED FLOOD TYPE DISTRIBUTION")
print(pd.Series(y_predicted).value_counts())
