from pathlib import Path
import csv
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "datasets" / "metadata.csv"
OUTPUT = ROOT / "experiments" / "custom_features.csv"

if not MANIFEST.exists():
    raise FileNotFoundError("Run prepare_dataset.py first.")

with open(MANIFEST, newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise RuntimeError("Dataset manifest is empty.")

feature_rows = []

for row in rows:

    audio, sr = librosa.load(
        row["filepath"],
        sr=16000,
        mono=True
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=20
    )

    features = {}

    for i in range(20):
        features[f"mfcc_mean_{i+1}"] = float(
            np.mean(mfcc[i])
        )
        features[f"mfcc_std_{i+1}"] = float(
            np.std(mfcc[i])
        )

    features["spectral_centroid"] = float(
        np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))
    )

    features["spectral_rolloff"] = float(
        np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr))
    )

    features["zero_crossing_rate"] = float(
        np.mean(librosa.feature.zero_crossing_rate(y=audio))
    )

    features["rms"] = float(
        np.mean(librosa.feature.rms(y=audio))
    )

    features["label"] = int(row["label"])
    features["class_name"] = row["class_name"]
    features["filepath"] = row["filepath"]

    feature_rows.append(features)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=feature_rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(feature_rows)

print("Feature extraction completed.")
print("Total samples:", len(feature_rows))
print("Saved:", OUTPUT)