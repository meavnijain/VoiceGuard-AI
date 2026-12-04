from pathlib import Path
import sys

import librosa
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

AASIST_DIR = ROOT / "third_party" / "aasist"
WEIGHTS = AASIST_DIR / "models" / "weights" / "AASIST.pth"

sys.path.insert(0, str(AASIST_DIR))

from models.AASIST import Model


CONFIG = {
    "architecture": "AASIST",
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0]
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():

    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"AASIST checkpoint missing: {WEIGHTS}"
        )

    model = Model(CONFIG)

    checkpoint = torch.load(
        WEIGHTS,
        map_location="cpu",
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    model.load_state_dict(checkpoint, strict=True)

    model.to(DEVICE)
    model.eval()

    print("AASIST loaded successfully.")
    print("Device:", DEVICE)

    return model


def predict(model, audio_path):

    audio, sr = librosa.load(
        str(audio_path),
        sr=16000,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("Audio file is empty.")

    target_length = 64600

    if len(audio) < target_length:
        repeats = target_length // len(audio) + 1
        audio = np.tile(audio, repeats)[:target_length]
    else:
        audio = audio[:target_length]

    audio = audio.astype(np.float32)

    tensor = torch.from_numpy(audio).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        _, logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    # Original AASIST convention:
    # index 1 = bonafide
    # index 0 = spoof

    bona_fide_score = float(probabilities[1].item())
    spoof_score = float(probabilities[0].item())

    prediction = (
        "BONAFIDE"
        if bona_fide_score >= 0.5
        else "SPOOF"
    )

    return {
        "prediction": prediction,
        "bona_fide_score": bona_fide_score,
        "spoof_score": spoof_score
    }


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python scripts/predict_aasist.py audio.wav")
        raise SystemExit(1)

    model = load_model()

    result = predict(model, Path(sys.argv[1]))

    print("\nVOICEGUARD AI RESULT")
    print("--------------------")
    print("Classification:", result["prediction"])
    print("Bonafide score:", round(result["bona_fide_score"], 4))
    print("Spoof score:", round(result["spoof_score"], 4))