import pandas as pd
import matplotlib.pyplot as plt
import os

# Load processed data
df = pd.read_csv("data/processed_flood_data.csv")

print("Dataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nFlood Type Distribution:")
print(df["Flood Type"].value_counts())

# Create figures folder
os.makedirs("reports/figures", exist_ok=True)

# Flood type chart
df["Flood Type"].value_counts().plot(kind="bar")
plt.title("Flood Type Distribution")
plt.xlabel("Flood Type")
plt.ylabel("Number of Events")
plt.tight_layout()
plt.savefig("reports/figures/flood_distribution.png")
plt.close()

# Duration chart
df["Event Duration (days)"].hist()
plt.title("Flood Event Duration")
plt.xlabel("Duration (days)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("reports/figures/flood_duration.png")
plt.close()

print("\nEDA completed successfully!")
