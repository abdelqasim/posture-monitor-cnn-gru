import os
import numpy as np
from tqdm import tqdm


DATA_DIR = "//data/collected_data"
OUTPUT_DIR = "//data"
SEQUENCE_LENGTH = 30
NUM_FEATURES = 99

LABELS = ['Good', 'Bad', 'Leaning']
label_map = {label: idx for idx, label in enumerate(LABELS)}

X = []
y = []
label_counts = {label: 0 for label in LABELS}

for label in LABELS:
    folder = os.path.join(DATA_DIR, label)
    if not os.path.isdir(folder):
        print(f"[WARNING] Folder not found: {folder}")
        continue

    for file in tqdm(os.listdir(folder), desc=f"Loading {label}"):
        if file.endswith(".npy"):
            path = os.path.join(folder, file)
            sequence = np.load(path)
            if sequence.shape == (SEQUENCE_LENGTH, NUM_FEATURES):
                X.append(sequence)
                y.append(label_map[label])
                label_counts[label] += 1
            else:
                print(f"[SKIPPED] Invalid shape in {path}: {sequence.shape}")

X = np.array(X)
y = np.array(y)

print(f"[INFO] Final dataset shape: X = {X.shape}, y = {y.shape}")
print("[INFO] Label distribution:")
for label in LABELS:
    print(f"  {label}: {label_counts[label]}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.save(os.path.join(OUTPUT_DIR, "X.npy"), X)
np.save(os.path.join(OUTPUT_DIR, "y.npy"), y)
print(f"[INFO] Saved to: {OUTPUT_DIR}/X.npy and y.npy")