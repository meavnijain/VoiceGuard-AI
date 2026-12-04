from pathlib import Path
import csv
import subprocess
import tempfile
import numpy as np
import librosa
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "datasets" / "metadata.csv"
OUT_ROOT = ROOT / "experiments" / "conditions_v2"
OUT_MANIFEST = OUT_ROOT / "conditions_manifest.csv"
SR = 16000
RNG = np.random.default_rng(42)

def add_noise_at_snr(y, snr_db):
    signal_rms = np.sqrt(np.mean(np.square(y))) + 1e-12
    noise = RNG.normal(0, 1, size=len(y)).astype(np.float32)
    noise_rms = np.sqrt(np.mean(np.square(noise))) + 1e-12
    desired_noise_rms = signal_rms / (10 ** (snr_db / 20))
    return (y + noise * (desired_noise_rms / noise_rms)).astype(np.float32)

def mp3_roundtrip(y, out_wav, bitrate):
    ffmpeg = "ffmpeg"
    with tempfile.TemporaryDirectory() as td:
        temp_mp3 = Path(td) / "temp.mp3"
        temp_wav = Path(td) / "roundtrip.wav"
        raw = Path(td) / "input.wav"
        sf.write(raw, y, SR)
        encode = subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                                 "-i", str(raw), "-b:a", bitrate, str(temp_mp3)],
                                capture_output=True, text=True)
        if encode.returncode != 0:
            raise RuntimeError(encode.stderr.strip() or "FFmpeg MP3 encoding failed")
        decode = subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                                 "-i", str(temp_mp3), "-ar", str(SR), "-ac", "1", str(temp_wav)],
                                capture_output=True, text=True)
        if decode.returncode != 0:
            raise RuntimeError(decode.stderr.strip() or "FFmpeg MP3 decoding failed")
        compressed, _ = librosa.load(str(temp_wav), sr=SR, mono=True)
        sf.write(out_wav, compressed, SR)

def main():
    if not MANIFEST.exists():
        raise FileNotFoundError("Missing datasets/metadata.csv. Run dataset preparation first.")
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_rows = []
    ffmpeg_ok = subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode == 0
    if not ffmpeg_ok:
        print("WARNING: FFmpeg not found. MP3 compression conditions will be skipped.")

    for index, row in enumerate(rows, 1):
        source = Path(row["filepath"])
        if not source.is_absolute():
            source = ROOT / source
        if not source.exists():
            raise FileNotFoundError(source)
        y, _ = librosa.load(str(source), sr=SR, mono=True)
        y = np.nan_to_num(y).astype(np.float32)
        class_name = row.get("class_name", "unknown")
        label = int(row["label"])
        sample_id = source.stem
        class_dir = OUT_ROOT / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        # Clean reference condition, copied into the separate conditions_v2 tree.
        clean_target = class_dir / f"{sample_id}_clean.wav"
        sf.write(clean_target, y, SR)
        out_rows.append([str(clean_target), "clean", label, class_name, "", "original reference"])

        for seconds in (0.5, 1.0, 2.0):
            n = max(1, min(len(y), int(seconds * SR)))
            target = class_dir / f"{sample_id}_short_{seconds:g}s.wav"
            sf.write(target, y[:n], SR)
            out_rows.append([str(target), "short", label, class_name, seconds, ""])

        for snr in (20, 10):
            target = class_dir / f"{sample_id}_noise_{snr}dB.wav"
            sf.write(target, add_noise_at_snr(y, snr), SR)
            out_rows.append([str(target), "noise", label, class_name, "", snr])

        if ffmpeg_ok:
            for bitrate in ("64k", "32k"):
                target = class_dir / f"{sample_id}_mp3_{bitrate}.wav"
                try:
                    mp3_roundtrip(y, target, bitrate)
                    out_rows.append([str(target), "compression", label, class_name, "", bitrate])
                except Exception as exc:
                    print(f"Compression skipped for {source.name} at {bitrate}: {exc}")
        print(f"[{index}/{len(rows)}] Generated conditions for {source.name}")

    with OUT_MANIFEST.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "condition", "label", "class_name", "duration_target_seconds", "condition_value"])
        w.writerows(out_rows)
    print("\nGenerated condition files:", len(out_rows))
    print("Manifest:", OUT_MANIFEST)
    print("Note: short clips shorter than the requested duration remain shorter; predictor padding behavior must be documented.")

if __name__ == "__main__":
    main()
