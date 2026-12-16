"""Preprocessing data transaksi yang diunggah ke SafePay.

Aturan di sini mengikuti notebook: fitur berupa Time, V1-V28, dan Amount.
Imputasi median dilakukan oleh pipeline model (SimpleImputer) sehingga nilai
kosong cukup dibiarkan sebagai NaN.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COLUMN = "Class"
DEFAULT_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]


class DataValidationError(ValueError):
    """Dilempar ketika file CSV tidak sesuai dengan format yang dibutuhkan model."""


def load_config(config_path) -> dict:
    """Membaca file *_config.json milik model (threshold dan daftar fitur)."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"File konfigurasi model tidak ditemukan: {path}")
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    if "threshold" not in config or "features" not in config:
        raise DataValidationError(
            f"Konfigurasi {path.name} harus memiliki kunci 'threshold' dan 'features'."
        )
    return config


def read_transactions_csv(source) -> pd.DataFrame:
    """Membaca CSV transaksi (path atau file-like) dan merapikan nama kolom."""
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("File CSV kosong.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"File CSV tidak dapat dibaca: {exc}") from exc

    if df.empty:
        raise DataValidationError("File CSV tidak berisi baris transaksi.")

    df.columns = [str(c).strip() for c in df.columns]
    # Samakan huruf besar/kecil nama kolom, mis. "time" -> "Time".
    canonical = {c.lower(): c for c in DEFAULT_FEATURES + [TARGET_COLUMN]}
    df = df.rename(columns={c: canonical[c.lower()] for c in df.columns if c.lower() in canonical})
    return df


def prepare_features(df: pd.DataFrame, features=None) -> tuple[pd.DataFrame, list[str]]:
    """Menyusun matriks fitur sesuai urutan saat training.

    Mengembalikan (X, warnings). Kolom tambahan diabaikan, kolom wajib yang
    hilang menimbulkan DataValidationError.
    """
    features = list(features or DEFAULT_FEATURES)
    missing = [c for c in features if c not in df.columns]
    if missing:
        shown = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
        raise DataValidationError(
            f"Kolom wajib tidak ditemukan ({len(missing)}): {shown}. "
            f"CSV harus memuat kolom: Time, V1-V28, Amount."
        )

    raw = df[features]
    X = raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    warnings: list[str] = []
    invalid = int(X.isna().sum().sum() - raw.isna().sum().sum())
    if invalid > 0:
        warnings.append(f"{invalid} sel non-numerik/tidak valid dianggap kosong.")
    empty = int(X.isna().sum().sum())
    if empty > 0:
        warnings.append(
            f"{empty} sel kosong diisi dengan nilai median dari data training (imputasi pipeline)."
        )
    return X, warnings


def extract_target(df: pd.DataFrame) -> tuple[pd.Series | None, str | None]:
    """Mengambil label asli (Class) bila tersedia dan valid (hanya 0/1)."""
    if TARGET_COLUMN not in df.columns:
        return None, None
    y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    if y.isna().any() or not set(y.unique()).issubset({0, 1}):
        return None, "Kolom Class diabaikan karena berisi nilai selain 0 dan 1."
    return y.astype(int), None


def template_csv_text(include_target: bool = False) -> str:
    """Header CSV kosong sebagai template unggahan."""
    cols = DEFAULT_FEATURES + ([TARGET_COLUMN] if include_target else [])
    return ",".join(cols) + "\n"
