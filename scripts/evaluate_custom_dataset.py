from pathlib import Path
import sys
import csv

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from predict_aasist import load_model, predict

MANIFEST = ROOT / "datasets" / "metadata.csv"
OUTPUT = ROOT / "experiments" / "aasist_predictions.csv"

if not MANIFEST.exists():
    raise FileNotFoundError("Run Phase 2 preprocessing first.")

with open(MANIFEST, newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise RuntimeError("No dataset samples found.")

model = load_model()

results = []

for row in rows:

    result = predict(model, Path(row["filepath"]))

    actual = int(row["label"])
    predicted = 1 if result["prediction"] == "BONAFIDE" else 0

    results.append({
        "filepath": row["filepath"],
        "actual_label": actual,
        "predicted_label": predicted,
        "prediction": result["prediction"],
        "bonafide_score": result["bona_fide_score"],
        "spoof_score": result["spoof_score"]
    })

    print(
        Path(row["filepath"]).name,
        "Actual:", actual,
        "Predicted:", predicted
    )

y_true = [r["actual_label"] for r in results]
y_pred = [r["predicted_label"] for r in results]

print("\nPILOT EVALUATION")
print("----------------")
print("Accuracy:", accuracy_score(y_true, y_pred))
print(
    "Precision:",
    precision_score(y_true, y_pred, zero_division=0)
)
print(
    "Recall:",
    recall_score(y_true, y_pred, zero_division=0)
)
print(
    "F1 Score:",
    f1_score(y_true, y_pred, zero_division=0)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print("\nPredictions saved to:", OUTPUT)