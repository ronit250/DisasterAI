import pandas as pd
import os

# Load dataset
df = pd.read_csv("data/raw/floodevents_indofloods.csv")

# Remove duplicate rows
df = df.drop_duplicates()

# Convert date column
df["Start Date"] = pd.to_datetime(
    df["Start Date"], errors="coerce"
)

# Extract month and year
df["Start Date_month"] = df["Start Date"].dt.month
df["Start Date_year"] = df["Start Date"].dt.year

# Save processed dataset
os.makedirs("data", exist_ok=True)

df.to_csv(
    "data/processed_flood_data.csv",
    index=False
)

print("Data preprocessing completed!")
print("Processed dataset shape:", df.shape)
