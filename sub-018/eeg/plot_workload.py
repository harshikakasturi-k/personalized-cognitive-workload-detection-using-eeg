
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"
CSV_FILE = os.path.join(
    BASE_DIR, "sub-018_eeg_feature_matrix.csv"
)
PLOT_DIR = os.path.join(BASE_DIR, "workload_comparison_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

df = pd.read_csv(CSV_FILE)

# Keep only 1-back and 4-back
df = df[df["label"].isin(["nback_1", "nback_4"])].copy()

if df.empty:
    raise ValueError("Could not find nback_1 and nback_4 labels.")

# Numeric feature columns only
excluded = {"epoch", "nback_level"}
numeric_cols = [
    c for c in df.select_dtypes(include=np.number).columns
    if c not in excluded
]

# Identify channel-specific feature columns
relative_cols = [
    c for c in numeric_cols if c.endswith("_relative_power")
]

# ---------- PLOT 1: Relative band power ----------
# Average across available EEG channels within each epoch.
# Each epoch contributes one value per band.
bands = ["delta", "theta", "alpha", "beta", "gamma"]
band_results = []

for band in bands:
    cols = [
        c for c in relative_cols
        if c.endswith(f"_{band}_relative_power")
    ]

    if cols:
        temp = df[["label"]].copy()
        temp["band"] = band
        temp["value"] = df[cols].mean(axis=1)
        band_results.append(temp)

if band_results:
    band_df = pd.concat(band_results, ignore_index=True)

    summary = (
        band_df.groupby(["band", "label"])["value"]
        .mean().unstack("label")
    )

    summary = summary.reindex(bands).dropna(how="all")

    ax = summary.plot(
        kind="bar",
        figsize=(9, 5),
        width=0.8
    )
    ax.set_title("Relative EEG Band Power: 1-back vs 4-back")
    ax.set_xlabel("Frequency band")
    ax.set_ylabel("Mean relative power")
    ax.legend(["1-back", "4-back"], title="Task condition")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOT_DIR, "relative_band_power.png"),
        dpi=300
    )
    plt.close()

    summary.to_csv(
        os.path.join(PLOT_DIR, "relative_band_power_summary.csv")
    )
else:
    print("No relative band-power columns found.")

# ---------- PLOT 2: Feature distributions ----------
# Prefer these channels if they exist in the CSV.
preferred_channels = ["F3", "F4", "Cz", "Pz"]

candidate_features = [
    "theta_relative_power",
    "alpha_relative_power",
    "beta_relative_power",
    "theta_beta_ratio",
    "alpha_beta_ratio",
    "hjorth_activity",
    "hjorth_mobility",
]

selected_cols = []

for feature in candidate_features:
    matches = [
        f"{ch}_{feature}"
        for ch in preferred_channels
        if f"{ch}_{feature}" in df.columns
    ]
    selected_cols.extend(matches)

# If none of the preferred channel names exist, select
# available features with the requested suffixes.
if not selected_cols:
    for feature in candidate_features:
        selected_cols.extend([
            c for c in numeric_cols if c.endswith("_" + feature)
        ])

selected_cols = list(dict.fromkeys(selected_cols))[:8]

for col in selected_cols:
    group1 = df.loc[df["label"] == "nback_1", col].dropna()
    group4 = df.loc[df["label"] == "nback_4", col].dropna()

    if group1.empty or group4.empty:
        continue

    plt.figure(figsize=(6, 5))
    plt.boxplot(
        [group1, group4],
        tick_labels=["1-back", "4-back"],
        showfliers=False
    )
    plt.ylabel(col)
    plt.title(f"{col}: 1-back vs 4-back")
    plt.tight_layout()

    safe_name = col.replace("/", "_").replace(" ", "_")
    plt.savefig(
        os.path.join(PLOT_DIR, f"boxplot_{safe_name}.png"),
        dpi=300
    )
    plt.close()

# ---------- PLOT 3: Feature summary table ----------
summary_rows = []

for col in numeric_cols:
    for condition in ["nback_1", "nback_4"]:
        values = df.loc[df["label"] == condition, col].dropna()

        summary_rows.append({
            "feature": col,
            "condition": condition,
            "count": len(values),
            "mean": values.mean(),
            "std": values.std(),
            "median": values.median(),
            "q1": values.quantile(0.25),
            "q3": values.quantile(0.75),
        })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(
    os.path.join(PLOT_DIR, "feature_summary.csv"),
    index=False
)

print("Plots and summaries saved in:")
print(PLOT_DIR)
print("\nPlots created:", len([
    f for f in os.listdir(PLOT_DIR) if f.endswith(".png")
]))
print("Selected boxplot features:", selected_cols)
