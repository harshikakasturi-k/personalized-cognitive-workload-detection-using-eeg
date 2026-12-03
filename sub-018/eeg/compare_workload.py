
import os
import numpy as np
import pandas as pd

BASE_DIR = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"
CSV_FILE = os.path.join(
    BASE_DIR, "sub-018_eeg_feature_matrix.csv"
)

df = pd.read_csv(CSV_FILE)

print("Original matrix shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

if "label" not in df.columns:
    raise ValueError("The CSV does not contain a 'label' column.")

print("\nTask label counts:")
print(df["label"].value_counts(dropna=False))

# Select only the two conditions for this comparison
comparison = df[
    df["label"].astype(str).isin(["nback_1", "nback_4"])
].copy()

if comparison.empty:
    raise ValueError(
        "No nback_1 or nback_4 labels found. "
        "Check the printed label counts."
    )

print("\n1-back and 4-back rows:", len(comparison))
print("\nSelected condition counts:")
print(comparison["label"].value_counts())

print("\nMissing values:", comparison.isna().sum().sum())

# Identify numeric EEG feature columns
excluded = {"epoch", "nback_level"}
feature_cols = [
    col for col in comparison.select_dtypes(include=np.number).columns
    if col not in excluded
]

print("\nNumeric feature columns:", len(feature_cols))
print("Example features:", feature_cols[:20])

# Save the comparison subset
subset_file = os.path.join(
    BASE_DIR, "nback1_vs_nback4_data.csv"
)
comparison.to_csv(subset_file, index=False)

print("\nComparison data saved to:")
print(subset_file)
