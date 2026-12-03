
import os
import numpy as np
import mne
import matplotlib.pyplot as plt

from scipy.signal import welch

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------
BASE_DIR = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"

EPOCH_FILE = os.path.join(
    BASE_DIR, "sub-018_nback-epo.fif"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR, "nback1_vs_nback4_topomaps.png"
)

# --------------------------------------------------
# 2. LOAD EPOCHS
# --------------------------------------------------
if not os.path.isfile(EPOCH_FILE):
    raise FileNotFoundError(
        f"Epoch file not found: {EPOCH_FILE}"
    )

epochs = mne.read_epochs(EPOCH_FILE, preload=True)

print("Total epochs:", len(epochs))
print("Channels:", epochs.ch_names)
print("Sampling frequency:", epochs.info["sfreq"])

# --------------------------------------------------
# 3. SELECT EEG CHANNELS AND SET MONTAGE
# --------------------------------------------------
# Standardise legacy 10-20 electrode names where needed.
rename_map = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

existing_renames = {
    old: new for old, new in rename_map.items()
    if old in epochs.ch_names and new not in epochs.ch_names
}

if existing_renames:
    epochs.rename_channels(existing_renames)

eeg_epochs = epochs.copy().pick("eeg")

montage = mne.channels.make_standard_montage("standard_1020")
eeg_epochs.set_montage(
    montage,
    on_missing="ignore"
)

# Exclude EEG channels without valid electrode coordinates.
valid_channels = []

for ch in eeg_epochs.ch_names:
    idx = eeg_epochs.ch_names.index(ch)
    position = eeg_epochs.info["chs"][idx]["loc"][:3]

    if np.all(np.isfinite(position)) and np.linalg.norm(position) > 0:
        valid_channels.append(ch)

if len(valid_channels) < 4:
    raise RuntimeError(
        "Too few EEG channels have valid electrode positions. "
        "Check the channel names and montage before plotting."
    )

eeg_epochs.pick(valid_channels)

print("Channels used for topomaps:", eeg_epochs.ch_names)

# --------------------------------------------------
# 4. GET 1-BACK AND 4-BACK EPOCHS
# --------------------------------------------------
event_id = eeg_epochs.event_id

if "nback_1" not in event_id or "nback_4" not in event_id:
    raise ValueError(
        f"Expected nback_1 and nback_4. Found: {event_id}"
    )

epochs_1 = eeg_epochs["nback_1"]
epochs_4 = eeg_epochs["nback_4"]

print("1-back epochs:", len(epochs_1))
print("4-back epochs:", len(epochs_4))

# --------------------------------------------------
# 5. CALCULATE AVERAGE BAND POWER PER CHANNEL
# --------------------------------------------------
sfreq = eeg_epochs.info["sfreq"]

bands = {
    "Theta (4–8 Hz)": (4, 8),
    "Alpha (8–13 Hz)": (8, 13),
}

def calculate_band_power(selected_epochs, low, high):
    """
    Returns average band power per channel in microvolt squared.
    Welch PSD is calculated per epoch and channel.
    """
    data = selected_epochs.get_data()
    channel_power = []

    for ch_idx in range(data.shape[1]):
        epoch_powers = []

        for epoch_idx in range(data.shape[0]):
            signal = data[epoch_idx, ch_idx, :]

            freqs, psd = welch(
                signal,
                fs=sfreq,
                nperseg=min(len(signal), 256)
            )

            mask = (freqs >= low) & (freqs < high)

            if mask.sum() >= 2:
                power = np.trapezoid(
                    psd[mask], freqs[mask]
                )
            else:
                power = 0.0

            epoch_powers.append(power)

        channel_power.append(np.mean(epoch_powers))

    # Convert V² to µV² for easier-to-read values.
    return np.asarray(channel_power) * 1e12


# --------------------------------------------------
# 6. CREATE COMPARISON TOPOMAPS
# --------------------------------------------------
info = eeg_epochs.info
fig, axes = plt.subplots(2, 2, figsize=(10, 8))

for row, (band_name, (low, high)) in enumerate(bands.items()):

    power_1 = calculate_band_power(epochs_1, low, high)
    power_4 = calculate_band_power(epochs_4, low, high)

    # Same colour scale for both conditions in each band.
    vmax = max(np.max(power_1), np.max(power_4))

    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    im1, _ = mne.viz.plot_topomap(
        power_1,
        info,
        ch_type="eeg",
        axes=axes[row, 0],
        show=False,
        cmap="Reds",
        vlim=(0, vmax),
        contours=4
    )

    im2, _ = mne.viz.plot_topomap(
        power_4,
        info,
        ch_type="eeg",
        axes=axes[row, 1],
        show=False,
        cmap="Reds",
        vlim=(0, vmax),
        contours=4
    )

    axes[row, 0].set_title(f"{band_name}\n1-back")
    axes[row, 1].set_title(f"{band_name}\n4-back")

    fig.colorbar(
        im2,
        ax=[axes[row, 0], axes[row, 1]],
        shrink=0.75,
        label="Band power (µV²)"
    )

fig.suptitle(
    "EEG Band-Power Topomaps: 1-back vs 4-back",
    fontsize=15
)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
plt.show()

print("\nTopomap figure saved at:")
print(OUTPUT_FILE)
