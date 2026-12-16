import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import (  # noqa: E402
    DEFAULT_FEATURES, DataValidationError, extract_target, prepare_features,
    read_transactions_csv, template_csv_text,
)


def make_df(n=5, with_target=True):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(n, len(DEFAULT_FEATURES))), columns=DEFAULT_FEATURES)
    if with_target:
        df["Class"] = [0] * (n - 1) + [1]
    return df


def test_prepare_features_orders_columns_and_drops_target():
    df = make_df()
    shuffled = df[list(reversed(df.columns))]
    X, warnings = prepare_features(shuffled)
    assert list(X.columns) == DEFAULT_FEATURES
    assert "Class" not in X.columns
    assert warnings == []


def test_prepare_features_missing_column_raises():
    df = make_df().drop(columns=["V5", "Amount"])
    with pytest.raises(DataValidationError) as exc:
        prepare_features(df)
    assert "V5" in str(exc.value) and "Amount" in str(exc.value)


def test_prepare_features_coerces_invalid_values_with_warning():
    df = make_df()
    df["Amount"] = df["Amount"].astype(object)
    df.loc[0, "Amount"] = "abc"
    df.loc[1, "V1"] = np.nan
    X, warnings = prepare_features(df)
    assert X["Amount"].isna().sum() == 1
    assert any("tidak valid" in w for w in warnings)
    assert any("median" in w for w in warnings)


def test_read_transactions_csv_normalizes_column_case():
    df = make_df(with_target=False)
    df.columns = [c.lower() for c in df.columns]
    buffer = io.StringIO(df.to_csv(index=False))
    loaded = read_transactions_csv(buffer)
    assert set(DEFAULT_FEATURES).issubset(loaded.columns)


@pytest.mark.parametrize("content", ["", "Time,V1,Amount\n"])
def test_read_transactions_csv_rejects_empty(content):
    with pytest.raises(DataValidationError):
        read_transactions_csv(io.StringIO(content))


def test_extract_target_valid_and_invalid():
    y, warning = extract_target(make_df())
    assert list(y) == [0, 0, 0, 0, 1] and warning is None

    df = make_df()
    df["Class"] = [0, 1, 2, 0, 1]
    y, warning = extract_target(df)
    assert y is None and warning

    y, warning = extract_target(make_df(with_target=False))
    assert y is None and warning is None


def test_template_csv_text_header():
    header = template_csv_text().strip().split(",")
    assert header == DEFAULT_FEATURES
    assert template_csv_text(include_target=True).strip().endswith("Class")
