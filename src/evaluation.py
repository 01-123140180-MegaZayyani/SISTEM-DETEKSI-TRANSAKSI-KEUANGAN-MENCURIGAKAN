"""Ringkasan hasil analisis dan pembacaan hasil eksperimen notebook."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .prediction import LABEL_FRAUD, RISK_HIGH, RISK_LOW, RISK_MEDIUM


def load_model_comparison(results_dir) -> list[dict]:
    """Membaca results/model_comparison.csv (urut sesuai file, PR-AUC tertinggi di atas)."""
    path = Path(results_dir) / "model_comparison.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return df.replace({np.nan: None}).to_dict(orient="records")


def load_experiment_summary(results_dir) -> dict:
    path = Path(results_dir) / "experiment_summary.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_result_images(results_dir) -> dict:
    """Gambar kurva yang tersedia di folder results."""
    wanted = {
        "precision_recall_curve.png": "Precision-Recall Curve",
        "roc_curve.png": "ROC Curve",
    }
    base = Path(results_dir)
    return {fn: title for fn, title in wanted.items() if (base / fn).exists()}


def summarize_predictions(results: pd.DataFrame) -> dict:
    """Statistik ringkas dari DataFrame hasil prediksi."""
    total = int(len(results))
    fraud = int((results["prediction"] == LABEL_FRAUD).sum())
    risk_counts = results["risk_level"].value_counts()
    return {
        "total": total,
        "fraud_count": fraud,
        "normal_count": total - fraud,
        "fraud_rate": fraud / total if total else 0.0,
        "avg_probability": float(results["probability"].mean()) if total else 0.0,
        "max_probability": float(results["probability"].max()) if total else 0.0,
        "risk_distribution": {
            level: int(risk_counts.get(level, 0)) for level in (RISK_HIGH, RISK_MEDIUM, RISK_LOW)
        },
    }


def evaluate_predictions(y_true, y_pred, y_prob) -> dict:
    """Metrik evaluasi bila CSV unggahan memiliki label asli (kolom Class)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
        "pr_auc": None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    # ROC-AUC dan PR-AUC hanya bermakna bila kedua kelas ada pada data.
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    return metrics
