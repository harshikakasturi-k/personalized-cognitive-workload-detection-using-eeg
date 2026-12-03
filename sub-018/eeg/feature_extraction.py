
import os
import numpy as np
import pandas as pd
import mne

from scipy.stats import skew, kurtosis
from scipy.signal import welch

# 1. Dataset folder
BASE_DIR = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"

EPOCH_FILE = os.path.join(BASE_DIR, "sub-018_nback-epo.fif")
OUTPUT_FILE = os.path.join(BASE_DIR, "sub-018_eeg_feature_matrix.csv")

# 2. Check that the epoch file exists
if not os.path.isfile(EPOCH_FILE):
    raise FileNotFoundError(
        f"Cannot find epoch file: {EPOCH_FILE}"
    )

# 3. Load epoched EEG
epochs = mne.read_epochs(EPOCH_FILE, preload=True)

print("Epochs loaded:", len(epochs))
print("Sampling frequency:", epochs.info["sfreq"])
print("Channels:", epochs.ch_names)

# 4. Extract EEG data
eeg_picks = mne.pick_types(
    epochs.info, eeg=True, exclude=[]
)

if len(eeg_picks) == 0:
    raise ValueError(
        "No EEG channels found. Check channel types."
    )

data = epochs.get_data()[:, eeg_picks, :]
channel_names = [
    epochs.ch_names[i] for i in eeg_picks
]

sfreq = epochs.info["sfreq"]

# 5. Define frequency bands
bands = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 40)
}

rows = []

# 6. Extract features for every epoch and channel
for epoch_idx in range(data.shape[0]):

    row = {"epoch": epoch_idx + 1}

    # Event code for this epoch
    event_code = int(epochs.events[epoch_idx, 2])

    # Convert event code into task label
    label = next(
        (
            name for name, code in epochs.event_id.items()
            if code == event_code
        ),
        "unknown"
    )

    row["label"] = label

    # N-back task level: nback_1 -> 1, etc.
    if label.startswith("nback_"):
        row["nback_level"] = int(label.split("_")[1])
    else:
        row["nback_level"] = np.nan

    for ch_idx, ch_name in enumerate(channel_names):

        signal = data[epoch_idx, ch_idx, :]

        # Convert volts to microvolts for time-domain features
        signal_uv = signal * 1e6

        prefix = f"{ch_name}_"

        # Time-domain features
        row[prefix + "mean"] = np.mean(signal_uv)
        row[prefix + "variance"] = np.var(signal_uv)
        row[prefix + "std"] = np.std(signal_uv)
        row[prefix + "rms"] = np.sqrt(
            np.mean(signal_uv ** 2)
        )
        row[prefix + "peak_to_peak"] = np.ptp(signal_uv)
        row[prefix + "skewness"] = skew(signal_uv)
        row[prefix + "kurtosis"] = kurtosis(signal_uv)

        # Hjorth activity
        activity = np.var(signal_uv)

        # First and second differences
        first_diff = np.diff(signal_uv)
        second_diff = np.diff(first_diff)

        var_first = np.var(first_diff)
        var_second = np.var(second_diff)

        mobility = np.sqrt(
            var_first / activity
        ) if activity > 0 else 0.0

        mobility_first = np.sqrt(
            var_second / var_first
        ) if var_first > 0 else 0.0

        complexity = (
            mobility_first / mobility
            if mobility > 0 else 0.0
        )

        row[prefix + "hjorth_activity"] = activity
        row[prefix + "hjorth_mobility"] = mobility
        row[prefix + "hjorth_complexity"] = complexity

        # Power spectral density using Welch's method
        freqs, psd = welch(
            signal,
            fs=sfreq,
            nperseg=min(len(signal), 256)
        )

        # Band powers
        band_powers = {}

        for band_name, (low, high) in bands.items():

            mask = (freqs >= low) & (freqs < high)

            if np.sum(mask) >= 2:
                power = np.trapezoid(
                    psd[mask], freqs[mask]
                )
            else:
                power = 0.0

            band_powers[band_name] = max(
                float(power), 0.0
            )

            row[prefix + band_name + "_power"] = (
                band_powers[band_name]
            )

        total_power = sum(band_powers.values())

        # Relative band powers
        for band_name, power in band_powers.items():
            row[
                prefix + band_name + "_relative_power"
            ] = (
                power / total_power
                if total_power > 0 else 0.0
            )

        # Common EEG band-power ratios
        theta = band_powers["theta"]
        beta = band_powers["beta"]
        alpha = band_powers["alpha"]

        row[prefix + "theta_beta_ratio"] = (
            theta / beta if beta > 0 else 0.0
        )

        row[prefix + "alpha_beta_ratio"] = (
            alpha / beta if beta > 0 else 0.0
        )

    rows.append(row)

# 7. Create feature matrix
feature_matrix = pd.DataFrame(rows)

# 8. Replace invalid numerical values, if any
feature_matrix.replace(
    [np.inf, -np.inf], np.nan, inplace=True
)

# 9. Save CSV in dataset_1
feature_matrix.to_csv(OUTPUT_FILE, index=False)

print("\nFEATURE EXTRACTION COMPLETE")
print("Feature matrix shape:", feature_matrix.shape)
print("Output saved at:", OUTPUT_FILE)
print("\nFirst five rows:")
print(feature_matrix.head())
print("\nLabels:")
print(feature_matrix["label"].value_counts())
