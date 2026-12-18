import pandas as pd

# Load flood dataset
df = pd.read_csv("data/raw/floodevents_indofloods.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Information:")
print(df.info())
