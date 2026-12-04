from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "datasets" / "processed"
OUTPUT = ROOT / "experiments" / "conditions"

OUTPUT.mkdir(parents=True, exist_ok=True)

folders = [
    SOURCE / "bonafide",
    SOURCE / "spoof"
]

for folder in folders:
    if not folder.exists():
        continue

    for wav in folder.rglob("*.wav"):
        relative = wav.relative_to(SOURCE)
        target_dir = OUTPUT / relative.parent
        target_dir.mkdir(parents=True, exist_ok=True)

        # Compressed version.
        compressed = target_dir / f"{wav.stem}_compressed.wav"

        subprocess.run([
            "ffmpeg", "-y",
            "-i", str(wav),
            "-b:a", "32k",
            str(compressed)
        ], check=True, capture_output=True)

        # Noisy version: add low-level white noise.
        noisy = target_dir / f"{wav.stem}_noisy.wav"

        subprocess.run([
            "ffmpeg", "-y",
            "-i", str(wav),
            "-filter_complex",
            "anoisesrc=color=white:amplitude=0.003,"
            "atrim=duration=3600[noise];"
            "[0:a][noise]amix=inputs=2:duration=first",
            "-c:a", "pcm_s16le",
            str(noisy)
        ], check=True, capture_output=True)

print("Research conditions generated.")