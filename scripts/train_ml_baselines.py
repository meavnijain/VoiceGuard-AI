from pathlib import Path
import csv
import json
import warnings

import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments" / "features" / "advanced_features.csv"
OUT = ROOT / "experiments" / "reports"
MODELS = ROOT / "experiments" / "models"
PLOTS = ROOT / "experiments" / "plots"

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def main():
    if not DATA.exists():
        raise FileNotFoundError("Run scripts/extract_advanced_features.py first.")
    rows = read_csv(DATA)
    if len(rows) < 10:
        raise RuntimeError("At least 10 samples are required for this exploratory baseline.")
    feature_names = [k for k in rows[0] if k not in {"label", "class_name", "filepath"}]
    X = np.array([[float(r[k]) for k in feature_names] for r in rows], dtype=np.float64)
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    classes = sorted(np.unique(y).tolist())
    if len(classes) != 2:
        raise RuntimeError(f"Expected binary labels, found: {classes}")
    class_names = {int(c): c for c in classes}
    for r in rows:
        try:
            class_names[int(r["label"])] = r.get("class_name") or str(r["label"])
        except Exception:
            pass
    spoof_labels = [c for c, name in class_names.items() if "spoof" in str(name).lower() or "fake" in str(name).lower()]
    positive_label = spoof_labels[0] if spoof_labels else classes[-1]

    counts = {int(c): int(np.sum(y == c)) for c in classes}
    n_splits = min(5, min(counts.values()))
    if n_splits < 2:
        raise RuntimeError("Not enough examples per class for stratified cross-validation.")

    models = {
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=300, random_state=42,
                                             class_weight="balanced", min_samples_leaf=1))
        ]),
        "svm_rbf": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", SVC(C=1.0, kernel="rbf", probability=True,
                          class_weight="balanced", random_state=42))
        ])
    }

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    summary = {}
    prediction_rows = []

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for name, model in models.items():
        pred = cross_val_predict(model, X, y, cv=cv, method="predict")
        metrics = {
            "accuracy": float(accuracy_score(y, pred)),
            "precision_spoof": float(precision_score(y, pred, pos_label=positive_label, zero_division=0)),
            "recall_spoof": float(recall_score(y, pred, pos_label=positive_label, zero_division=0)),
            "f1_spoof": float(f1_score(y, pred, pos_label=positive_label, zero_division=0)),
            "n_samples": int(len(y)),
            "cv_folds": int(n_splits),
            "positive_label_spoof": int(positive_label)
        }
        summary[name] = metrics
        for i, r in enumerate(rows):
            prediction_rows.append({
                "model": name, "filepath": r["filepath"], "class_name": r.get("class_name", ""),
                "actual_label": int(y[i]), "predicted_label": int(pred[i]),
                "correct": int(y[i] == pred[i])
            })
        model.fit(X, y)
        joblib.dump({"pipeline": model, "feature_names": feature_names,
                     "positive_label_spoof": int(positive_label)},
                    MODELS / f"{name}.joblib")
        cm = confusion_matrix(y, pred, labels=classes)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm)
        ax.set_title(f"{name.replace('_', ' ').title()} - OOF confusion matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        ax.set_xticks(range(len(classes)), [str(c) for c in classes])
        ax.set_yticks(range(len(classes)), [str(c) for c in classes])
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(PLOTS / f"{name}_confusion_matrix.png", dpi=150)
        plt.close(fig)
        print(f"\n{name}:")
        print(classification_report(y, pred, zero_division=0))
        print("Confusion matrix:\n", cm)

    with (OUT / "ml_baseline_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (OUT / "ml_baseline_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=prediction_rows[0].keys())
        writer.writeheader()
        writer.writerows(prediction_rows)

    # Feature importance from a fitted RF model (exploratory, not causal).
    rf = joblib.load(MODELS / "random_forest.joblib")["pipeline"].named_steps["model"]
    importances = sorted(zip(feature_names, rf.feature_importances_), key=lambda x: x[1], reverse=True)[:20]
    with (OUT / "top_feature_importance.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["feature", "importance"]); w.writerows(importances)
    fig, ax = plt.subplots(figsize=(9, 6))
    names = [x[0] for x in importances][::-1]
    values = [x[1] for x in importances][::-1]
    ax.barh(names, values)
    ax.set_title("Top 20 Random Forest feature importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(PLOTS / "random_forest_feature_importance.png", dpi=150)
    plt.close(fig)

    print("\nSaved metrics:", OUT / "ml_baseline_metrics.json")
    print("Saved models:", MODELS)

if __name__ == "__main__":
    main()
