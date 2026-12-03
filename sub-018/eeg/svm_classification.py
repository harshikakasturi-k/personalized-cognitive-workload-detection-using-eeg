
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Dataset folder
BASE_DIR = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"

NORMAL_FILE = os.path.join(
    BASE_DIR, "sub-018_eeg_feature_matrix.csv"
)

WAVELET_FILE = os.path.join(
    BASE_DIR, "sub-018_wavelet_feature_matrix.csv"
)

COMBINED_FILE = os.path.join(
    BASE_DIR, "sub-018_combined_feature_matrix.csv"
)

# 2. Select feature set
# Options: normal, wavelet, combined
FEATURE_SET = "wavelet"

if FEATURE_SET == "normal":
    FILE = NORMAL_FILE

elif FEATURE_SET == "wavelet":
    FILE = WAVELET_FILE

elif FEATURE_SET == "combined":
    FILE = COMBINED_FILE

else:
    raise ValueError("Invalid feature set")

# 3. Load feature matrix
if not os.path.isfile(FILE):
    raise FileNotFoundError(FILE)

df = pd.read_csv(FILE)

print("Dataset loaded:", df.shape)

# 4. Separate labels and features
metadata = ["epoch", "label", "nback_level"]

if "label" not in df.columns:
    raise ValueError("Label column is missing")

y = df["label"].astype(str)

X = df.drop(
    columns=metadata,
    errors="ignore"
)

# Keep only numerical feature columns
X = X.select_dtypes(include=[np.number])

# Replace invalid values
X = X.replace([np.inf, -np.inf], np.nan)

# Remove columns containing no valid values
X = X.dropna(axis=1, how="all")

# Remove constant features
X = X.loc[:, X.nunique(dropna=True) > 1]

if X.shape[1] == 0:
    raise ValueError("No usable feature columns")

print("Number of EEG features:", X.shape[1])
print("\nClass distribution:")
print(y.value_counts())

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 6. Build SVM pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced"
    ))
])

# 7. Train the model
model.fit(X_train, y_train)

print("\nSVM training completed")

# 8. Predict test labels
y_pred = model.predict(X_test)

# 9. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

print("\n========== SVM RESULTS ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# 10. Confusion matrix
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted workload")
plt.ylabel("Actual workload")
plt.title("SVM Confusion Matrix - " + FEATURE_SET)

plt.tight_layout()

OUTPUT_PLOT = os.path.join(
    BASE_DIR,
    "svm_confusion_matrix_" + FEATURE_SET + ".png"
)

plt.savefig(OUTPUT_PLOT, dpi=300)
plt.show()

print("\nConfusion matrix saved:", OUTPUT_PLOT)

# 11. Save evaluation results
results = pd.DataFrame({
    "actual": y_test.to_numpy(),
    "predicted": y_pred
})

PREDICTION_FILE = os.path.join(
    BASE_DIR,
    "svm_predictions_" + FEATURE_SET + ".csv"
)

results.to_csv(PREDICTION_FILE, index=False)

print("Predictions saved:", PREDICTION_FILE)
