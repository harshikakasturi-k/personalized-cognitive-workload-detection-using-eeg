
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

# 1. Dataset folder
BASE_DIR = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"

INPUT_FILE = os.path.join(
    BASE_DIR,
    "sub-018_wavelet_feature_matrix.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "wavelet_energy_topomaps_final.png"
)

# 2. Load wavelet feature matrix
if not os.path.isfile(INPUT_FILE):
    raise FileNotFoundError(
        f"Cannot find feature matrix: {INPUT_FILE}"
    )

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

# 5. Select feature
feature = "energy"

# Other available features:
# feature = "relative_energy"
# feature = "entropy"
# feature = "mean_abs"
# feature = "std"

# 6. Workload levels
levels = [1, 2, 3, 4]

# 7. Check decomposition columns
for component in components:
    for channel in channels:
        col = f"{channel}_{component}_{feature}"

        if col not in df.columns:
            raise ValueError(
                f"Missing feature column: {col}"
            )

# 8. Create EEG information
info = mne.create_info(
    ch_names=channels,
    sfreq=250,
    ch_types="eeg"
)

# 9. Set EEG montage
montage = mne.channels.make_standard_montage(
    "standard_1020"
)

info.set_montage(montage)

# 10. Create figure layout
fig = plt.figure(figsize=(16, 22))

gs = fig.add_gridspec(
    nrows=6,
    ncols=5,
    width_ratios=[1, 1, 1, 1, 0.06],
    hspace=0.48,
    wspace=0.22
)

fig.suptitle(
    "EEG Wavelet Energy Topomaps Across N-back Tasks",
    fontsize=20,
    fontweight="bold",
    y=0.985
)

# 11. Generate topomaps
for i, component in enumerate(components):

    columns = [
        f"{ch}_{component}_{feature}"
        for ch in channels
    ]

    # Store average feature values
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

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Invalid feature values in {component}, {level}-back"
            )

        level_data.append(values)

    # Common color scale for four workload conditions
    vmin = min(
        np.min(values) for values in level_data
    )

    vmax = max(
        np.max(values) for values in level_data
    )

    if np.isclose(vmin, vmax):
        vmax = vmin + 1e-10

    # Plot each workload condition
    for j, level in enumerate(levels):

        ax = fig.add_subplot(gs[i, j])

        im, _ = mne.viz.plot_topomap(
            level_data[j],
            info,
            axes=ax,
            cmap="Reds",
            contours=4,
            vlim=(vmin, vmax),
            show=False
        )

        ax.set_title(
            f"{level}-back",
            fontsize=12,
            fontweight="bold",
            pad=10
        )

        # Component name on left side
        if j == 0:

            ax.text(
                -0.22,
                0.5,
                component,
                transform=ax.transAxes,
                fontsize=14,
                fontweight="bold",
                rotation=90,
                ha="center",
                va="center"
            )

    # Separate colorbar for each component
    cax = fig.add_subplot(gs[i, 4])

    cbar = fig.colorbar(
        im,
        cax=cax
    )

    cbar.set_label(
        "Wavelet coefficient energy (µV²)",
        fontsize=9,
        labelpad=8
    )

    cbar.ax.tick_params(
        labelsize=8
    )

# 12. Adjust figure spacing
fig.subplots_adjust(
    left=0.07,
    right=0.96,
    top=0.95,
    bottom=0.025
)

# 13. Save figure
plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

# 14. Display figure
plt.show()

# 15. Completion message
print("\nWAVELET TOPOMAP VISUALIZATION COMPLETE")

print("Feature:", feature)
print("Components:", components)
print("Workload levels:", levels)

print("Output saved at:")
print(OUTPUT_FILE)
