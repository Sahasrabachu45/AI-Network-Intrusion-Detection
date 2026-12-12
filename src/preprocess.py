
import pandas as pd
import numpy as np

# Load combined dataset
df = pd.read_csv("dataset/combined_dataset.csv", low_memory=False)

print("Original Shape:", df.shape)

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Replace infinite values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum().sum())

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Remove rows containing missing values
df.dropna(inplace=True)

print("\nShape after cleaning:", df.shape)

# Display traffic labels
print("\nTraffic distribution:")
print(df["Label"].value_counts())

# Save cleaned dataset
df.to_csv("dataset/cleaned_dataset.csv", index=False)

print("\nCleaned dataset saved successfully!")
