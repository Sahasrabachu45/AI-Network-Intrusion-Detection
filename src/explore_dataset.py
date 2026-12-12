
import pandas as pd

# Load the dataset
file_path = "dataset/Monday-WorkingHours.pcap_ISCX.csv"

df = pd.read_csv(file_path)

# Display first 5 rows
print("First 5 rows:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Display traffic labels
print("\nTraffic Labels:")
print(df[" Label"].value_counts())
