import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

# Load dataset
df = pd.read_csv("data/processed_flood_data.csv")
df = df.dropna(subset=["Flood Type"])

features = [
    "Peak Flood Level (m)",
    "Num Peak FL",
    "Peak Discharge Q (cumec)",
    "Flood Volume (cumec)",
    "Event Duration (days)",
    "Time to Peak (days)",
    "Recession Time (day)"
]

X = df[features]
y = df["Flood Type"].astype(str)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model
model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
)

# Train and predict
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Print evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Create folder
os.makedirs("reports/figures", exist_ok=True)

# Confusion matrix
ConfusionMatrixDisplay.from_estimator(
    model, X_test, y_test,
    xticks_rotation="vertical"
)

plt.tight_layout()
plt.savefig("reports/figures/confusion_matrix.png")
plt.close()

# Feature importance
forest = model.named_steps["randomforestclassifier"]

importance = pd.Series(
    forest.feature_importances_,
    index=features
).sort_values()

importance.plot(kind="barh", figsize=(9, 5))
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("reports/figures/feature_importance.png")
plt.close()

print("\nEvaluation completed!")
