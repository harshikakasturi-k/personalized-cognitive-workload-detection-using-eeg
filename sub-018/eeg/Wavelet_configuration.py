
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

# 1. Dataset folder
BASE_DIR = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"

INPUT_FILE = os.path.join(
    BASE_DIR, "sub-018_wavelet_feature_matrix.csv"
)

# 2. Load wavelet feature matrix
df = pd.read_csv(INPUT_FILE)

print("Feature matrix loaded:", df.shape)

# 3. EEG channels
channels = [
    "Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz",
    "C3", "C4", "Cz", "P3", "P4", "P7", "P8",
    "Pz", "T7", "T8", "O1", "O2"
]

# 4. Wavelet components
components = ["A5", "D5", "D4", "D3", "D2", "D1"]

# 5. Select wavelet feature
feature = "energy"

# Other available features:
# feature = "relative_energy"
# feature = "entropy"
# feature = "mean_abs"
# feature = "std"

# 6. N-back workload levels
levels = [1, 2, 3, 4]

# 7. Create EEG information
info = mne.create_info(
    ch_names=channels,
    sfreq=250,
    ch_types="eeg"
)

# 8. Set standard EEG montage
montage = mne.channels.make_standard_montage(
    "standard_1020"
)

info.set_montage(montage)

# 9. Create figure
fig, axes = plt.subplots(
    len(components),
    len(levels),
    figsize=(16, 23)
)

fig.suptitle(
    "EEG Wavelet Feature Topomaps: N-back Workload Levels",
    fontsize=19,
    fontweight="bold",
    y=0.995
)

# 10. Generate topomaps
for i, component in enumerate(components):

    columns = [
        f"{ch}_{component}_{feature}"
        for ch in channels
    ]

    # Check columns
    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns for {component}: {missing}"
        )

    # Store average feature values for each workload
    level_data = []

    for level in levels:

        subset = df[
            df["nback_level"] == level
        ]

        if subset.empty:
            raise ValueError(
                f"No epochs found for {level}-back"
            )

        values = subset[columns].mean().values

        level_data.append(values)

    # Common color scale across all four workload levels
    vmin = min(np.min(x) for x in level_data)
    vmax = max(np.max(x) for x in level_data)

    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-10

    # Plot each workload condition
    for j, level in enumerate(levels):

        im, _ = mne.viz.plot_topomap(
            level_data[j],
            info,
            axes=axes[i, j],
            cmap="Reds",
            contours=4,
            vlim=(vmin, vmax),
            show=False
        )

        axes[i, j].set_title(
            f"{component} | {level}-back",
            fontsize=13,
            fontweight="bold"
        )

    # Shared colorbar for each wavelet component
    fig.colorbar(
        im,
        ax=axes[i, :].tolist(),
        shrink=0.75,
        label=f"Wavelet {feature} (µV²)"
    )

# 11. Adjust layout
plt.tight_layout(
    rect=[0, 0, 1, 0.98]
)

# 12. Save figure
OUTPUT_FILE = os.path.join(
    BASE_DIR,
    f"wavelet_{feature}_all_nback_topomaps.png"
)

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nWAVELET TOPOMAP VISUALIZATION COMPLETE")
print("Feature:", feature)
print("Components:", components)
print("Workload levels:", levels)
print("Saved at:", OUTPUT_FILE)
