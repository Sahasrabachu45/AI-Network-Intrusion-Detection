
import pandas as pd
import os

# Dataset folder
folder = "dataset"

# CSV file names
files = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv"
]

dataframes = []

# Load each dataset
for file in files:
    path = os.path.join(folder, file)

    print("Loading:", file)

    df = pd.read_csv(path, low_memory=False)

    # Remove extra spaces from column names
    df.columns = df.columns.str.strip()

    dataframes.append(df)

# Combine all datasets
combined_df = pd.concat(dataframes, ignore_index=True)

# Display dataset information
print("\nCombined Dataset Shape:")
print(combined_df.shape)

# Display traffic labels
print("\nTraffic Label Distribution:")
print(combined_df["Label"].value_counts())

# Save combined dataset
combined_df.to_csv(
    "dataset/combined_dataset.csv",
    index=False
)

print("\nCombined dataset saved successfully!")
