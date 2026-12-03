import mne

eeg_file = r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1\sub-018\eeg\sub-018_task-nback_eeg.vhdr"

raw = mne.io.read_raw_brainvision(
    eeg_file,
    preload=True
)

print(raw)
print(raw.ch_names)
print(raw.info["sfreq"])

raw.plot(
    duration=5,
    start=0,
    n_channels=19,
    scalings=dict(eeg=50e-6),
    block=True
)

# STEP 2: INSPECT CHANNELS

print("Channel names:")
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

# STEP 2B: NORMALIZE CHANNEL NAMES AND SET MONTAGE

import mne

# Convert older temporal electrode names to modern equivalents.
legacy_names = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}

# Convert uppercase labels to standard MNE electrode spelling.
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
    raise ValueError("Channel renaming would create duplicates.")

raw.rename_channels(rename_map)

# D1-D5 are treated as auxiliary channels in this workflow.
# Verify their meaning in the dataset documentation.
auxiliary = [
    ch for ch in raw.ch_names
    if ch.upper() in {"D1", "D2", "D3", "D4", "D5"}
]

if auxiliary:
    raw.set_channel_types({
        ch: "misc" for ch in auxiliary
    })

# Assign positions to the scalp EEG electrodes.
eeg_names = [
    ch for ch in raw.ch_names if ch not in auxiliary
]

montage = mne.channels.make_standard_montage(
    "standard_1020"
)

raw.set_montage(
    montage,
    match_case=True,
    on_missing="raise"
)

print("Montage assigned successfully.")
print("EEG channels:", eeg_names)

raw.plot_sensors(
    kind="topomap",
    ch_type="eeg",
    show_names=True
)

# STEP 3: FILTER EEG

raw_filtered = raw.copy()

raw_filtered.filter(
    l_freq=1.0,
    h_freq=40.0,
    picks=eeg_names,
    method="fir",
    phase="zero"
)

print("Filtering completed.")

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

import matplotlib.pyplot as plt
plt.show()

# STEP 4: FIT ICA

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

print("ICA components:", ica.n_components_)

ica.save(
    "sub-018_ica.fif",
    overwrite=True
)

# STEP 4B: VIEW ICA TOPO MAPS

ica.plot_components(
    inst=raw_filtered,
    ch_type="eeg"
)

plt.show()

# STEP 4C: INSPECT ICA COMPONENT PROPERTIES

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

# STEP 5: MANUAL ICA EXCLUSION

# Example only. Replace [] after inspecting your own plots.
# Components identified for exclusion
ICA_EXCLUDE = [2, 3, 7, 8, 9, 12]

# Set the exclusion list
ica.exclude = ICA_EXCLUDE

# Apply ICA to a copy of the filtered EEG data
raw_clean = raw_filtered.copy()
ica.apply(raw_clean)

print("Excluded ICA components:", ica.exclude)
print("Cleaned EEG data:")
print(raw_clean)
from pathlib import Path

output_dir = (
    Path(r"C:\Users\Harshika\OneDrive\Desktop\btp work\dataset_1")
    / "derivatives"
    / "manual_ica"
    / "sub-018"
)

output_dir.mkdir(parents=True, exist_ok=True)

raw_clean.save(
    output_dir / "sub-018_clean_raw.fif",
    overwrite=True
)

ica.save(
    output_dir / "sub-018_ica.fif",
    overwrite=True
)

print("Cleaned EEG and ICA model saved to:", output_dir)

# Compare the signal before and after cleaning.
# Before ICA cleaning
raw_filtered.plot(
    duration=5,
    n_channels=19,
    title="EEG Before ICA Exclusion"
)

# After ICA cleaning
raw_clean.plot(
    duration=5,
    n_channels=19,
    title="EEG After ICA Exclusion"
)

raw_clean.save(
    "sub-018_clean_raw.fif",
    overwrite=True
)

# STEP 6: INSPECT EVENTS

print("Annotation descriptions:")
print(raw_clean.annotations.description)

events, event_id = mne.events_from_annotations(raw_clean)

print("\nEvent ID mapping:")
print(event_id)

print("\nEvent counts:")
for description, code in event_id.items():
    count = int((events[:, 2] == code).sum())
    print(f"{description}: {count}")

# STEP 7: EPOCHING
# Run only after confirming event timing and meaning.

nback_event_id = {
    name: code
    for name, code in event_id.items()
    if name.strip().lower() in {
        "nback_1", "nback_2", "nback_3", "nback_4"
    }
}

if not nback_event_id:
    raise ValueError(
        "No matching N-back events found. "
        "Inspect the event mapping first."
    )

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
print("Epoch array shape:", epochs.get_data().shape)

epochs.plot(
    n_epochs=10,
    n_channels=len(eeg_names),
    block=True
)

epochs.save(
    "sub-018_epochs-epo.fif",
    overwrite=True
)
