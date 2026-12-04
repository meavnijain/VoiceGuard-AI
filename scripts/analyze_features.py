from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "features" / "advanced_features.csv"
PLOTS = ROOT / "experiments" / "plots"
REPORTS = ROOT / "experiments" / "reports"

def main():
    if not DATA.exists():
        raise FileNotFoundError("Run scripts/extract_advanced_features.py first.")
    with DATA.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    feature_names = [k for k in rows[0] if k not in {"label", "class_name", "filepath"}]
    labels = sorted(set(r["class_name"] for r in rows))
    PLOTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    # Distribution plots for representative descriptors.
    candidates = ["pitch_hz_mean", "spectral_centroid_mean", "spectral_rolloff_mean",
                  "zero_crossing_rate_mean", "rms_mean", "mfcc_1_mean",
                  "lfcc_1_mean", "cqtcc_1_mean"]
    for feature in candidates:
        if feature not in feature_names:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for label in labels:
            vals = [float(r[feature]) for r in rows if r["class_name"] == label]
            ax.hist(vals, bins=10, alpha=0.55, label=label)
        ax.set_title(f"Distribution: {feature}")
        ax.set_xlabel(feature); ax.set_ylabel("Sample count")
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS / f"distribution_{feature}.png", dpi=150)
        plt.close(fig)

    matrix = np.array([[float(r[k]) for k in feature_names] for r in rows], dtype=float)
    corr = np.corrcoef(matrix, rowvar=False)
    corr = np.nan_to_num(corr)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, vmin=-1, vmax=1, aspect="auto")
    ax.set_title("Feature correlation matrix")
    ax.set_xticks(range(len(feature_names))); ax.set_xticklabels(feature_names, rotation=90, fontsize=5)
    ax.set_yticks(range(len(feature_names))); ax.set_yticklabels(feature_names, fontsize=5)
    fig.colorbar(im, ax=ax, label="Correlation")
    fig.tight_layout()
    fig.savefig(PLOTS / "feature_correlation_heatmap.png", dpi=180)
    plt.close(fig)
    print("Feature plots and correlation heatmap saved in", PLOTS)

if __name__ == "__main__":
    main()
