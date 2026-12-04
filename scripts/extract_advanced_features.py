from pathlib import Path
import csv
import warnings

import numpy as np
import librosa
import soundfile as sf
from scipy.fftpack import dct
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "datasets" / "metadata.csv"
OUTPUT = ROOT / "experiments" / "features" / "advanced_features.csv"
SR = 16000
EPS = 1e-10

def summarize(name, values, output):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        output[f"{name}_mean"] = 0.0
        output[f"{name}_std"] = 0.0
    else:
        output[f"{name}_mean"] = float(np.mean(values))
        output[f"{name}_std"] = float(np.std(values))

def linear_filterbank(power, sr, n_fft, n_filters=40):
    low, high = 0.0, sr / 2
    hz_points = np.linspace(low, high, n_filters + 2)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    filters = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_filters + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center <= left:
            center = min(left + 1, n_fft // 2)
        if right <= center:
            right = min(center + 1, n_fft // 2 + 1)
        for k in range(left, center):
            filters[m - 1, k] = (k - left) / max(center - left, 1)
        for k in range(center, min(right, n_fft // 2 + 1)):
            filters[m - 1, k] = (right - k) / max(right - center, 1)
    return np.maximum(filters @ power, EPS)

def extract_one(path):
    y, sr = librosa.load(str(path), sr=SR, mono=True)
    if y.size == 0:
        raise ValueError(f"Empty audio: {path}")
    y = np.nan_to_num(y).astype(np.float32)
    out = {}

    # MFCC: 20 coefficients, mean and standard deviation.
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=512, hop_length=160)
    for i in range(20):
        summarize(f"mfcc_{i+1}", mfcc[i], out)

    # LFCC: linear-frequency filterbank log energies followed by DCT.
    n_fft, hop = 512, 160
    _, _, z = stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft-hop,
                   nfft=n_fft, boundary="zeros")
    power = np.abs(z) ** 2
    energies = linear_filterbank(power, sr, n_fft, n_filters=40)
    lfcc = dct(np.log(energies), type=2, axis=0, norm="ortho")[:20]
    for i in range(20):
        summarize(f"lfcc_{i+1}", lfcc[i], out)

    # CQT-based cepstral descriptors (CQCC-style approximation).
    # This is explicitly not claimed to be a standards-compliant CQCC implementation.
    try:
        cqt = librosa.cqt(y, sr=sr, hop_length=256, fmin=librosa.note_to_hz("C1"),
                          n_bins=84, bins_per_octave=12)
        log_cqt = np.log(np.maximum(np.abs(cqt), EPS))
        cqtcc = dct(log_cqt, type=2, axis=0, norm="ortho")[:20]
        for i in range(20):
            summarize(f"cqtcc_{i+1}", cqtcc[i], out)
    except Exception as exc:
        warnings.warn(f"CQT feature extraction failed for {path}: {exc}")
        for i in range(20):
            out[f"cqtcc_{i+1}_mean"] = 0.0
            out[f"cqtcc_{i+1}_std"] = 0.0

    # Pitch statistics; unvoiced frames are excluded.
    try:
        f0 = librosa.yin(y, fmin=60, fmax=400, sr=sr, frame_length=1024, hop_length=256)
        voiced = f0[np.isfinite(f0) & (f0 >= 60) & (f0 <= 400)]
        summarize("pitch_hz", voiced, out)
    except Exception:
        out["pitch_hz_mean"] = 0.0
        out["pitch_hz_std"] = 0.0

    summarize("spectral_centroid", librosa.feature.spectral_centroid(y=y, sr=sr)[0], out)
    summarize("spectral_rolloff", librosa.feature.spectral_rolloff(y=y, sr=sr)[0], out)
    summarize("zero_crossing_rate", librosa.feature.zero_crossing_rate(y)[0], out)
    summarize("rms", librosa.feature.rms(y=y)[0], out)
    out["duration_seconds"] = float(len(y) / sr)
    return out

def main():
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Missing {MANIFEST}. Run scripts/prepare_dataset.py first.")
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("datasets/metadata.csv is empty.")

    records = []
    for index, row in enumerate(rows, 1):
        audio_path = Path(row["filepath"])
        if not audio_path.is_absolute():
            audio_path = ROOT / audio_path
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")
        feats = extract_one(audio_path)
        feats.update({
            "label": int(row["label"]),
            "class_name": row.get("class_name", ""),
            "filepath": str(audio_path),
        })
        records.append(feats)
        print(f"[{index}/{len(rows)}] Extracted: {audio_path.name}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"\nAdvanced feature extraction complete: {len(records)} samples")
    print(f"Saved: {OUTPUT}")

if __name__ == "__main__":
    main()
