
import mne
import matplotlib.pyplot as plt
import pandas as pd
import re
from pathlib import Path

# ============================================================
# STEP 1: LOAD EEG
# ============================================================

eeg_file = Path(
    r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"
    r"\sub-018\eeg\sub-018_task-nback_eeg.vhdr"
)

dataset_root = Path(
    r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"
)

output_dir = (
    dataset_root / "derivatives" / "manual_ica" / "sub-018"
)
output_dir.mkdir(parents=True, exist_ok=True)

if not eeg_file.exists():
    raise FileNotFoundError(f"EEG file not found: {eeg_file}")

raw = mne.io.read_raw_brainvision(
    str(eeg_file),
    preload=True
)

print(raw)
print(raw.ch_names)
print("Sampling frequency:", raw.info["sfreq"])

raw.plot(
    duration=5,
    start=0,
    n_channels=min(19, len(raw.ch_names)),
    scalings=dict(eeg=50e-6),
    block=True
)

# ============================================================
# STEP 2: INSPECT CHANNELS
# ============================================================

print("\nChannel names:")
print(raw.ch_names)

print("\nChannel types:")
for name, channel_type in zip(
    raw.ch_names, raw.get_channel_types()
):
    print(f"{name:8s} {channel_type}")

print("\nSampling frequency:", raw.info["sfreq"])
print("Number of channels:", len(raw.ch_names))

print("\nAnnotations:")
print(raw.annotations)

# ============================================================
# STEP 2B: NORMALIZE CHANNEL NAMES
# ============================================================

legacy_names = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

canonical_names = {
    "FP1": "Fp1",
    "FP2": "Fp2",
    "FPZ": "Fpz",
    "FZ": "Fz",
    "FCZ": "FCz",
    "CZ": "Cz",
    "CPZ": "CPz",
    "PZ": "Pz",
    "POZ": "POz",
    "OZ": "Oz",
}

rename_map = {}

for ch in raw.ch_names:
    upper = ch.upper()

    if upper in legacy_names:
        new_name = legacy_names[upper]
    elif upper in canonical_names:
        new_name = canonical_names[upper]
    else:
        new_name = ch[0].upper() + ch[1:].lower()

    if new_name != ch:
        rename_map[ch] = new_name

new_names = [
    rename_map.get(ch, ch) for ch in raw.ch_names
]

if len(new_names) != len(set(new_names)):
    raise ValueError(
        "Channel renaming would create duplicate names. "
        "Inspect raw.ch_names before proceeding."
    )

raw.rename_channels(rename_map)

print("\nNormalized channel names:")
print(raw.ch_names)

# Keep your original D1-D5 handling, but verify these are
# actually auxiliary channels in the dataset documentation.
auxiliary = [
    ch for ch in raw.ch_names
    if ch.upper() in {"D1", "D2", "D3", "D4", "D5"}
]

print("D1-D5 channels:", auxiliary)

if auxiliary:
    raw.set_channel_types({
        ch: "misc" for ch in auxiliary
    })

# Select channels typed as EEG.
eeg_names = [
    ch for ch, typ in zip(
        raw.ch_names, raw.get_channel_types()
    )
    if typ == "eeg"
]

print("EEG channels:", eeg_names)

# ============================================================
# STEP 2C: MONTAGE HANDLING — MODIFIED SECTION
# ============================================================

montage = mne.channels.make_standard_montage(
    "standard_1020"
)

montage_names = set(montage.ch_names)

unmatched = [
    ch for ch in eeg_names
    if ch not in montage_names
]

print("\nChannels not found in standard_1020:")
print(unmatched)

# Apply positions only to channel names recognized by the montage.
# Unknown channels remain without positions; no positions are guessed.
matched_eeg = [
    ch for ch in eeg_names
    if ch in montage_names
]

if matched_eeg:
    raw.set_montage(
        montage,
        match_case=True,
        on_missing="ignore"
    )
    print("Montage applied to recognized channel names.")
else:
    print(
        "WARNING: No EEG channel names matched the montage. "
        "Inspect channel names before using topomaps."
    )

if unmatched:
    print(
        "WARNING: These channels have no verified standard "
        "positions. Check their actual electrode labels."
    )

# Show sensor locations only if positions were assigned.
if matched_eeg:
    raw.plot_sensors(
        kind="topomap",
        ch_type="eeg",
        show_names=True
    )
    plt.show()

# ============================================================
# STEP 3: FILTER EEG
# ============================================================

raw_filtered = raw.copy()

raw_filtered.filter(
    l_freq=1.0,
    h_freq=40.0,
    picks=eeg_names,
    method="fir",
    phase="zero"
)

print("\nFiltering completed.")

raw_filtered.plot(
    picks=eeg_names,
    duration=5,
    start=0,
    n_channels=len(eeg_names),
    scalings=dict(eeg=50e-6),
    block=True
)

raw_filtered.compute_psd(
    picks=eeg_names,
    fmax=50
).plot()

plt.show()

# ============================================================
# STEP 4: FIT ICA
# ============================================================

from mne.preprocessing import ICA

ica = ICA(
    n_components=0.99,
    method="fastica",
    random_state=97,
    max_iter="auto"
)

ica.fit(
    raw_filtered,
    picks=eeg_names,
    reject_by_annotation=True
)

print("\nICA components:", ica.n_components_)

# Save the ICA model.
ica.save(
    str(output_dir / "sub-018_ica_before_exclusion.fif"),
    overwrite=True
)

# ============================================================
# STEP 4B: VIEW ICA TOPO MAPS
# ============================================================

ica.plot_components(
    inst=raw_filtered,
    ch_type="eeg"
)

plt.show()

# ============================================================
# STEP 4C: INSPECT ICA COMPONENT PROPERTIES
# ============================================================

ica.plot_sources(
    raw_filtered,
    block=True
)

ica.plot_properties(
    raw_filtered,
    picks=list(range(ica.n_components_)),
    psd_args={"fmax": 50}
)

plt.show()

# ============================================================
# STEP 5: MANUAL ICA EXCLUSION
# ============================================================

ICA_EXCLUDE = [2, 3, 7, 8, 9, 12]

invalid_components = [
    idx for idx in ICA_EXCLUDE
    if idx < 0 or idx >= ica.n_components_
]

if invalid_components:
    raise ValueError(
        f"Invalid ICA component indices: {invalid_components}. "
        f"Available indices are 0 to {ica.n_components_ - 1}."
    )

ica.exclude = ICA_EXCLUDE.copy()

raw_clean = raw_filtered.copy()
ica.apply(raw_clean)

print("Excluded ICA components:", ica.exclude)
print("Cleaned EEG:")
print(raw_clean)

# Save cleaned continuous EEG and ICA model.
raw_clean.save(
    str(output_dir / "sub-018_clean_raw.fif"),
    overwrite=True
)

ica.save(
    str(output_dir / "sub-018_ica.fif"),
    overwrite=True
)

print("Cleaned EEG and ICA model saved to:", output_dir)

# Compare before and after ICA cleaning.
raw_filtered.plot(
    picks=eeg_names,
    duration=5,
    n_channels=len(eeg_names),
    title="EEG Before ICA Exclusion",
    block=True
)

raw_clean.plot(
    picks=eeg_names,
    duration=5,
    n_channels=len(eeg_names),
    title="EEG After ICA Exclusion",
    block=True
)

# ============================================================
# STEP 6: INSPECT EVENTS / ANNOTATIONS
# ============================================================

print("\nAnnotation count:", len(raw_clean.annotations))
print("Annotation descriptions:")

for desc in raw_clean.annotations.description:
    print(repr(desc))

events = None
event_id = {}

try:
    events, event_id = mne.events_from_annotations(raw_clean)

    print("\nEvent ID mapping:")
    print(event_id)

    print("\nEvent counts:")
    for description, code in event_id.items():
        count = int((events[:, 2] == code).sum())
        print(f"{description}: {count}")

except Exception as exc:
    print("Could not extract events from annotations:")
    print(repr(exc))

# ============================================================
# STEP 7: FIND AND INSPECT BIDS EVENTS FILES
# ============================================================

events_files = list(dataset_root.rglob("*events.tsv"))

print("\nNumber of events.tsv files found:", len(events_files))

for events_file in events_files:
    print("\nEvents file:", events_file)

    try:
        df = pd.read_csv(events_file, sep="\t")

        print("Columns:", df.columns.tolist())
        print(df.head(10).to_string(index=False))

        if "trial_type" in df.columns:
            print("\nTrial type counts:")
            print(df["trial_type"].value_counts(dropna=False))

    except Exception as exc:
        print("Error reading events file:", repr(exc))

# ============================================================
# STEP 8: INSPECT BRAINVISION MARKER FILE
# ============================================================

marker_files = list(eeg_file.parent.glob("*.vmrk"))

for marker_file in marker_files:
    print("\nMarker file:", marker_file)

    with open(
        marker_file,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as f:
        for line in f:
            if line.strip().startswith("Mk"):
                print(line.strip())

# ============================================================
# STEP 9: EPOCHING
# ============================================================

# Use annotation-derived labels only if they really exist.
# Do not assume labels based on the task name.

if events is None or not event_id:
    print(
        "\nEpoching skipped: no usable annotation events were "
        "found. Cleaned continuous EEG is already saved. "
        "Inspect the marker and TSV output above."
    )

else:
    nback_event_id = {}

    for name, code in event_id.items():
        normalized = name.strip().lower()
        normalized = re.sub(r"[\s-]+", "_", normalized)

        if re.fullmatch(r"nback_[1-4]", normalized):
            nback_event_id[name] = code

    if not nback_event_id:
        print(
            "\nEpoching skipped: annotation events exist, but "
            "none match nback_1, nback_2, nback_3, or nback_4. "
            "Use the printed event labels and events.tsv to "
            "identify the correct task markers."
        )

    else:
        print("\nN-back event mapping:", nback_event_id)

        epochs = mne.Epochs(
            raw_clean,
            events,
            event_id=nback_event_id,
            tmin=0.0,
            tmax=1.7,
            baseline=None,
            picks=eeg_names,
            preload=True,
            reject_by_annotation=True,
            event_repeated="error"
        )

        print(epochs)
        print("Epoch data shape:", epochs.get_data().shape)

        epochs.plot(
            n_epochs=min(10, len(epochs)),
            n_channels=len(eeg_names),
            block=True
        )

        epochs.save(
            str(output_dir / "sub-018_epochs-epo.fif"),
            overwrite=True
        )

        print("Epochs saved to:", output_dir)
import pandas as pd
from pathlib import Path

events_file = Path(
    r"C:\Users\Harshika\OneDrive\Desktop\btp work"
    r"\dataset_1\sub-018\eeg\sub-018_task-nback_events.tsv"
)

events_df = pd.read_csv(events_file, sep="\t")

print("\nAll trial_type counts:")
print(events_df["trial_type"].value_counts(dropna=False))

print("\nN-back condition counts:")
nback = events_df[
    events_df["trial_type"].astype(str).str.startswith("nback_")
]
print(nback["trial_type"].value_counts().sort_index())

print("\nN-back rows with relevant columns:")
columns = [
    "onset", "duration", "trial_type", "marker",
    "nback_n", "difficulty_range", "response_accuracy",
    "matched", "istutorial"
]
print(nback[columns].head(15).to_string(index=False))

print("\nMissing values in N-back rows:")
print(nback[columns].isna().sum())
print("EEG sampling frequency:", raw.info["sfreq"])
print("EEG duration (seconds):", raw.times[-1])
print("First sample:", raw.first_samp)
print("First EEG time:", raw.times[0])

print("\nEvent onset range:")
print("Minimum:", events_df["onset"].min())
print("Maximum:", events_df["onset"].max())

print("\nLast EEG time:", raw.times[-1])


import numpy as np
import pandas as pd

# Keep only the N-back task events
nback = events_df[
    events_df["trial_type"].astype(str).str.match(r"^nback_[1-4]$")
].copy()

nback["onset"] = pd.to_numeric(nback["onset"], errors="coerce")
nback["nback_n"] = pd.to_numeric(nback["nback_n"], errors="coerce")
nback = nback.dropna(subset=["onset", "nback_n"])
nback = nback.sort_values("onset").reset_index(drop=True)

print("N-back event count:", len(nback))
print("\nCondition counts:")
print(nback["trial_type"].value_counts().sort_index())

print("\nCondition-label consistency:")
print(pd.crosstab(nback["trial_type"], nback["nback_n"]))

print("\nTime between consecutive N-back events (seconds):")
print(nback["onset"].diff().describe())

print("\nFirst 10 verified candidate events:")
print(nback[["onset", "trial_type", "nback_n"]].head(10))


import mne
import numpy as np

sfreq = raw.info["sfreq"]

event_id = {
    "nback_1": 1,
    "nback_2": 2,
    "nback_3": 3,
    "nback_4": 4,
}

# Convert onset times to sample indices.
# This assumes onset is relative to the start of raw.
sample_indices = np.rint(
    nback["onset"].to_numpy() * sfreq
).astype(int) + raw.first_samp

events = np.column_stack([
    sample_indices,
    np.zeros(len(sample_indices), dtype=int),
    nback["trial_type"].map(event_id).to_numpy()
])

print("Events array shape:", events.shape)
print("First 5 events:\n", events[:5])

# Confirm event samples are within the recording
valid = (
    (events[:, 0] >= raw.first_samp)
    & (events[:, 0] <= raw.last_samp)
)
print("Events within recording:", valid.sum(), "/", len(events))



import mne
import numpy as np

# Use the EEG AFTER applying your reviewed ICA exclusions.
# Rename raw_clean here if your cleaned EEG variable is named differently.

sfreq = raw_clean.info["sfreq"]

# Keep only verified N-back events
nback = events_df[
    events_df["trial_type"].astype(str).str.match(r"^nback_[1-4]$")
].copy()

nback = nback.sort_values("onset").reset_index(drop=True)

event_id = {
    "nback_1": 1,
    "nback_2": 2,
    "nback_3": 3,
    "nback_4": 4
}

# Convert event onset (seconds) to EEG sample indices
sample_indices = (
    np.rint(nback["onset"].to_numpy() * sfreq).astype(int)
    + raw_clean.first_samp
)

events = np.column_stack([
    sample_indices,
    np.zeros(len(sample_indices), dtype=int),
    nback["trial_type"].map(event_id).to_numpy()
])

# Create 1.5-second epochs after each event onset
epochs = mne.Epochs(
    raw_clean,
    events,
    event_id=event_id,
    tmin=0.0,
    tmax=1.5,
    baseline=None,
    picks="eeg",
    preload=True,
    reject_by_annotation=True,
    event_repeated="drop"
)

print("\nEpoch information:")
print(epochs)

print("\nEpoch counts by condition:")
print(epochs.event_id)
print(epochs["nback_1"].__len__())
print(epochs["nback_2"].__len__())
print(epochs["nback_3"].__len__())
print(epochs["nback_4"].__len__())

print("\nDropped epoch information:")
print(epochs.drop_log_stats())

# Save epochs for the next stage
epochs.save(
    r"C:\Users\Harshika\OneDrive\Desktop\btp work"
    r"\dataset_1\sub-018\eeg\sub-018_nback-epo.fif",
    overwrite=True
)

print("\nEpochs saved successfully.")

import os

BASE_DIR = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1"

epoch_path = os.path.join(
    BASE_DIR,
    "sub-018_nback-epo.fif"
)

epochs.save(epoch_path, overwrite=True)

print("Epochs saved successfully!")
print("Saved location:", epoch_path)
print("Total epochs:", len(epochs))
