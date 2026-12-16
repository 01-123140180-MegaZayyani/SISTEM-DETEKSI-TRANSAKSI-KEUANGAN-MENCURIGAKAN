"""Pemuatan model dan prediksi fraud untuk SafePay."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .preprocessing import load_config, prepare_features

# key (nama file) -> nama tampilan; sama dengan penamaan di notebook.
MODEL_NAMES = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

LABEL_NORMAL = "Normal"
LABEL_FRAUD = "Fraud"
RISK_LOW, RISK_MEDIUM, RISK_HIGH = "Rendah", "Sedang", "Tinggi"
# Probabilitas di atas separuh threshold dianggap berisiko sedang.
MEDIUM_RISK_RATIO = 0.5


class ModelLoadError(RuntimeError):
    """Model tidak dapat dimuat/dipakai."""


def detect_training_versions(model_path) -> dict:
    """Membaca versi scikit-learn/XGBoost yang tercatat di dalam file joblib."""
    data = Path(model_path).read_bytes()
    found = {}
    m = re.search(rb"_sklearn_version\x94\x8c.(\d+\.\d+(?:\.\d+)?)", data, re.DOTALL)
    if m:
        found["scikit-learn"] = m.group(1).decode()
    # Model XGBoost (UBJSON) menyimpan versinya sebagai larik 3 angka.
    m = re.search(rb"version\[#L\x00{7}\x03i(.)i(.)i(.)", data, re.DOTALL)
    if m:
        found["xgboost"] = ".".join(str(b[0]) for b in m.groups())
    return found


def _check_versions(model_path: Path) -> None:
    """Hentikan lebih awal dengan pesan jelas bila versi library tidak sama dengan saat training."""
    if os.environ.get("SAFEPAY_SKIP_VERSION_CHECK") == "1":
        return
    trained = detect_training_versions(model_path)
    installed = {"scikit-learn": sklearn.__version__}
    if "xgboost" in trained:
        try:
            import xgboost
            installed["xgboost"] = xgboost.__version__
        except ImportError:
            installed["xgboost"] = "tidak terpasang"

    mismatch = {k: (v, installed.get(k)) for k, v in trained.items() if installed.get(k) != v}
    if mismatch:
        detail = "; ".join(f"{k}: model dibuat dengan {t}, terpasang {i}" for k, (t, i) in mismatch.items())
        fix = " ".join(f"{k}=={t}" for k, (t, _) in mismatch.items())
        raise ModelLoadError(
            f"Versi library tidak cocok dengan versi saat model dilatih ({detail}). "
            f"Jalankan: pip install {fix}"
        )


@dataclass(frozen=True)
class ModelBundle:
    key: str
    name: str
    threshold: float
    features: list
    pipeline: object


def key_from_name(name: str | None) -> str | None:
    """Mengubah nama model ('Random Forest') menjadi key ('random_forest')."""
    if not name:
        return None
    for key, label in MODEL_NAMES.items():
        if label.lower() == str(name).strip().lower():
            return key
    return None


def _config_path(models_dir, key) -> Path:
    return Path(models_dir) / f"{key}_config.json"


def _model_files(models_dir, key) -> list[Path]:
    """File model (selain config) yang dibutuhkan tiap model."""
    base = Path(models_dir)
    if key == "xgboost":
        # Format baru: imputer dan model disimpan terpisah.
        return [base / "xgboost_imputer.joblib", base / "xgboost_model.json"]
    return [base / f"{key}.joblib"]


def list_available_models(models_dir) -> list[dict]:
    """Model yang seluruh file dan config-nya tersedia."""
    available = []
    for key, name in MODEL_NAMES.items():
        config_path = _config_path(models_dir, key)
        if config_path.exists() and all(p.exists() for p in _model_files(models_dir, key)):
            config = load_config(config_path)
            available.append({"key": key, "name": name, "threshold": float(config["threshold"])})
    return available


def _load_pipeline(models_dir, key):
    files = _model_files(models_dir, key)
    # File joblib (pipeline DT/RF, atau imputer XGBoost) peka terhadap versi library.
    _check_versions(files[0])
    try:
        if key != "xgboost":
            return joblib.load(files[0])

        from sklearn.pipeline import Pipeline
        from xgboost import XGBClassifier

        imputer_path, booster_path = files
        classifier = XGBClassifier()
        classifier.load_model(str(booster_path))  # format JSON native XGBoost
        return Pipeline([("imputer", joblib.load(imputer_path)), ("model", classifier)])
    except Exception as exc:  # noqa: BLE001
        names = ", ".join(p.name for p in files)
        raise ModelLoadError(
            f"Model {MODEL_NAMES[key]} ({names}) gagal dimuat ({exc}). "
            "Samakan versi library dengan saat training atau salin ulang file model."
        ) from exc


@lru_cache(maxsize=8)
def _load_cached(models_dir: str, key: str, signature: tuple) -> ModelBundle:
    # signature hanya untuk membuang cache bila file model/config berubah.
    config = load_config(_config_path(models_dir, key))
    return ModelBundle(
        key=key,
        name=config.get("model_name", MODEL_NAMES[key]),
        threshold=float(config["threshold"]),
        features=list(config["features"]),
        pipeline=_load_pipeline(models_dir, key),
    )


def load_model(key: str, models_dir) -> ModelBundle:
    if key not in MODEL_NAMES:
        raise ValueError(f"Model tidak dikenal: {key}")
    paths = _model_files(models_dir, key) + [_config_path(models_dir, key)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"File berikut belum ada di folder models/: {', '.join(missing)}")
    signature = tuple((p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
    return _load_cached(str(Path(models_dir).resolve()), key, signature)


def classify_risk(probabilities, threshold: float) -> np.ndarray:
    """Tingkat risiko: Tinggi (>= threshold), Sedang (>= 50% threshold), selain itu Rendah."""
    p = np.asarray(probabilities, dtype=float)
    return np.select(
        [p >= threshold, p >= threshold * MEDIUM_RISK_RATIO],
        [RISK_HIGH, RISK_MEDIUM],
        default=RISK_LOW,
    )


def predict_dataframe(df: pd.DataFrame, model_key: str, models_dir) -> dict:
    """Memprediksi seluruh baris pada df.

    Mengembalikan dict berisi: results (DataFrame), model_name, threshold, warnings.
    Kolom hasil: row_no, probability, prediction, risk_level, lalu kolom asli CSV.
    """
    bundle = load_model(model_key, models_dir)
    X, warnings = prepare_features(df, bundle.features)

    probabilities = bundle.pipeline.predict_proba(X)[:, 1]
    is_fraud = probabilities >= bundle.threshold

    predicted = pd.DataFrame(
        {
            "row_no": np.arange(1, len(df) + 1),
            "probability": np.round(probabilities, 6),
            "prediction": np.where(is_fraud, LABEL_FRAUD, LABEL_NORMAL),
            "risk_level": classify_risk(probabilities, bundle.threshold),
        }
    )
    original = df.reset_index(drop=True).drop(columns=list(predicted.columns), errors="ignore")
    return {
        "results": pd.concat([predicted, original], axis=1),
        "model_name": bundle.name,
        "threshold": bundle.threshold,
        "warnings": warnings,
    }
