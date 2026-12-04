from pathlib import Path
import csv
import librosa
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets" / "custom_dataset"
PROCESSED = ROOT / "datasets" / "processed"
MANIFEST = ROOT / "datasets" / "metadata.csv"

SAMPLE_RATE = 16000
SUPPORTED = {".wav", ".m4a", ".mp3", ".flac", ".ogg"}

CLASSES = {
    "bonafide": 1,
    "spoof": 0,
}

PROCESSED.mkdir(parents=True, exist_ok=True)

rows = []

for class_name, label in CLASSES.items():

    class_dir = DATASET / class_name

    if not class_dir.exists():
        print(f"Missing folder: {class_dir}")
        continue

    for audio_path in class_dir.rglob("*"):

        if not audio_path.is_file():
            continue

        if audio_path.suffix.lower() not in SUPPORTED:
            continue

        try:
            audio, sr = librosa.load(
                str(audio_path),
                sr=SAMPLE_RATE,
                mono=True
            )

            if len(audio) == 0:
                print(f"Skipping empty audio: {audio_path.name}")
                continue

            duration = len(audio) / SAMPLE_RATE

            if duration < 0.5:
                print(f"Skipping short audio: {audio_path.name}")
                continue

            relative_path = audio_path.relative_to(class_dir)

            output_dir = PROCESSED / class_name / relative_path.parent
            output_dir.mkdir(parents=True, exist_ok=True)

            output_path = output_dir / f"{audio_path.stem}.wav"

            sf.write(
                str(output_path),
                audio,
                SAMPLE_RATE,
                subtype="PCM_16"
            )

            speaker_group = relative_path.parts[0]

            rows.append({
                "filepath": str(output_path.resolve()),
                "label": label,
                "class_name": class_name,
                "source_group": speaker_group,
                "original_path": str(audio_path.resolve()),
                "duration_seconds": round(duration, 2)
            })

            print(f"Processed: {audio_path.name}")

        except Exception as error:
            print(f"FAILED: {audio_path}")
            print(f"Reason: {error}")

if not rows:
    raise RuntimeError(
        "No audio was processed. Check dataset folders and audio decoder."
    )

with open(MANIFEST, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nPreprocessing completed.")
print("Total recordings:", len(rows))
print("Genuine:", sum(r["label"] == 1 for r in rows))
print("Spoof:", sum(r["label"] == 0 for r in rows))
print("Manifest:", MANIFEST)