
import os
import pandas as pd

BASE_DIR = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"

normal = pd.read_csv(
    os.path.join(BASE_DIR, "sub-018_eeg_feature_matrix.csv")
)

wavelet = pd.read_csv(
    os.path.join(BASE_DIR, "sub-018_wavelet_feature_matrix.csv")
)

metadata = ["epoch", "label", "nback_level"]

# Verify both matrices refer to the same epochs
if not normal[metadata].equals(wavelet[metadata]):
    raise ValueError(
        "Epochs or labels do not match between feature matrices"
    )

# Keep metadata only once
normal_features = normal.drop(columns=metadata)
wavelet_features = wavelet.drop(columns=metadata)

combined = pd.concat(
    [normal[metadata], normal_features, wavelet_features],
    axis=1
)

output = os.path.join(
    BASE_DIR, "sub-018_combined_feature_matrix.csv"
)

combined.to_csv(output, index=False)

print("Combined feature matrix created")
print("Shape:", combined.shape)
print("Saved at:", output)
