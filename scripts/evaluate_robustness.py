from pathlib import Path
import csv
import re
import subprocess
import sys
import argparse
import time
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "conditions_v2" / "conditions_manifest.csv"
PREDICTOR = ROOT / "scripts" / "predict_aasist.py"
OUT = ROOT / "experiments" / "reports"
PLOTS = ROOT / "experiments" / "plots"

def parse_output(text):
    label_match = re.search(r"Classification:\s*(BONAFIDE|SPOOF)", text, re.I)
    bona_match = re.search(r"Bonafide score:\s*([0-9]*\.?[0-9]+)", text, re.I)
    spoof_match = re.search(r"Spoof score:\s*([0-9]*\.?[0-9]+)", text, re.I)
    if not label_match:
        raise ValueError("Could not parse Classification from predictor output:\n" + text[-1500:])
    return label_match.group(1).upper(), float(bona_match.group(1)) if bona_match else "", float(spoof_match.group(1)) if spoof_match else ""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-class", type=int, default=2,
                        help="Quick pilot: max files per class per exact condition value. Use 0 for all files.")
    args = parser.parse_args()
    if not MANIFEST.exists():
        raise FileNotFoundError("Run scripts/generate_robustness_conditions.py first.")
    if not PREDICTOR.exists():
        raise FileNotFoundError(PREDICTOR)
    with MANIFEST.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Deterministic balanced subset for quick validation, or all samples with --max-per-class 0.
    selected, counts = [], defaultdict(int)
    for row in rows:
        key = (row["condition"], row["condition_value"], row["class_name"])
        if args.max_per_class > 0 and counts[key] >= args.max_per_class:
            continue
        selected.append(row); counts[key] += 1

    OUT.mkdir(parents=True, exist_ok=True); PLOTS.mkdir(parents=True, exist_ok=True)
    results = []
    for i, row in enumerate(selected, 1):
        audio = Path(row["filepath"])
        cmd = [sys.executable, str(PREDICTOR), str(audio)]
        started = time.perf_counter()
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        elapsed = time.perf_counter() - started
        combined = (run.stdout or "") + "\n" + (run.stderr or "")
        if run.returncode != 0:
            print(f"[{i}/{len(selected)}] ERROR: {audio.name}\n{combined[-500:]}")
            results.append({**row, "predicted_class": "ERROR", "bonafide_score": "",
                            "spoof_score": "", "correct": "", "inference_wall_seconds": round(elapsed, 4),
                            "error": combined[-1000:]})
            continue
        try:
            predicted, bona, spoof = parse_output(combined)
            actual = "SPOOF" if "spoof" in row["class_name"].lower() or "fake" in row["class_name"].lower() else "BONAFIDE"
            results.append({**row, "predicted_class": predicted, "bonafide_score": bona,
                            "spoof_score": spoof, "correct": int(predicted == actual),
                            "inference_wall_seconds": round(elapsed, 4), "error": ""})
            print(f"[{i}/{len(selected)}] {row['condition']} | {audio.name}: {predicted}")
        except Exception as exc:
            results.append({**row, "predicted_class": "PARSE_ERROR", "bonafide_score": "",
                            "spoof_score": "", "correct": "", "inference_wall_seconds": round(elapsed, 4),
                            "error": str(exc)})

    output_csv = OUT / "robustness_predictions.csv"
    fields = list(results[0].keys()) if results else []
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(results)

    grouped = defaultdict(list)
    for r in results:
        if r["correct"] != "":
            grouped[(r["condition"], r["condition_value"])].append(int(r["correct"]))
    summary = []
    for (condition, condition_value), vals in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        times = [float(r["inference_wall_seconds"]) for r in results
                 if r["condition"] == condition and r["condition_value"] == condition_value
                 and r["inference_wall_seconds"] != ""]
        summary.append({"condition": condition, "condition_value": condition_value,
                        "evaluated": len(vals), "accuracy": float(np.mean(vals)),
                        "mean_wall_seconds": float(np.mean(times)) if times else ""})
    with (OUT / "robustness_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "condition_value", "evaluated", "accuracy", "mean_wall_seconds"])
        w.writeheader(); w.writerows(summary)

    if summary:
        labels = [f'{x["condition"]}:{x["condition_value"]}' for x in summary]
        fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.2), 4))
        ax.bar(labels, [x["accuracy"] for x in summary])
        ax.set_ylim(0, 1); ax.set_ylabel("Accuracy"); ax.set_title("AASIST robustness - exploratory subset")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout(); fig.savefig(PLOTS / "robustness_accuracy.png", dpi=150); plt.close(fig)
    print("\nSaved:", output_csv)
    print("Summary:", OUT / "robustness_summary.csv")
    print("IMPORTANT: Results are exploratory and depend on the custom pilot dataset and predictor's preprocessing.")

if __name__ == "__main__":
    main()
