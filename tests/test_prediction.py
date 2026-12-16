import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app  # noqa: E402
from src.evaluation import evaluate_predictions, summarize_predictions  # noqa: E402
from src.prediction import (  # noqa: E402
    classify_risk, key_from_name, list_available_models, load_model, predict_dataframe,
)
from src.preprocessing import DEFAULT_FEATURES  # noqa: E402


def make_data(n=400, seed=1):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(DEFAULT_FEATURES))), columns=DEFAULT_FEATURES)
    y = (X["V1"] + X["V2"] > 2.0).astype(int)
    return X, y


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("models")
    X, y = make_data()
    estimators = {
        "decision_tree": DecisionTreeClassifier(max_depth=5, random_state=0),
        "random_forest": RandomForestClassifier(n_estimators=20, random_state=0),
    }
    for key, est in estimators.items():
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", est)])
        pipe.fit(X, y)
        joblib.dump(pipe, path / f"{key}.joblib")
        with open(path / f"{key}_config.json", "w") as f:
            json.dump({"model_name": key, "threshold": 0.5, "features": DEFAULT_FEATURES,
                       "target": "Class", "positive_class": 1}, f)
    return path


def test_list_and_load_models(models_dir):
    keys = [m["key"] for m in list_available_models(models_dir)]
    assert keys == ["decision_tree", "random_forest"]
    bundle = load_model("random_forest", models_dir)
    assert bundle.threshold == 0.5 and bundle.features == DEFAULT_FEATURES


def test_load_model_errors(models_dir):
    with pytest.raises(FileNotFoundError):
        load_model("xgboost", models_dir)
    with pytest.raises(ValueError):
        load_model("tidak_ada", models_dir)


def test_key_from_name():
    assert key_from_name("Random Forest") == "random_forest"
    assert key_from_name("XGBoost") == "xgboost"
    assert key_from_name("lain") is None and key_from_name(None) is None


def test_classify_risk_levels():
    levels = classify_risk([0.9, 0.5, 0.3, 0.1], threshold=0.5)
    assert list(levels) == ["Tinggi", "Tinggi", "Sedang", "Rendah"]


def test_predict_dataframe_output(models_dir):
    X, _ = make_data(60, seed=7)
    out = predict_dataframe(X, "random_forest", models_dir)
    res = out["results"]
    assert len(res) == 60
    assert list(res.columns[:4]) == ["row_no", "probability", "prediction", "risk_level"]
    assert res["probability"].between(0, 1).all()
    assert set(res["prediction"]).issubset({"Normal", "Fraud"})
    assert ((res["probability"] >= 0.5) == (res["prediction"] == "Fraud")).all()


def test_summary_and_evaluation(models_dir):
    X, y = make_data(300, seed=3)
    res = predict_dataframe(X, "decision_tree", models_dir)["results"]
    summary = summarize_predictions(res)
    assert summary["total"] == 300
    assert summary["fraud_count"] + summary["normal_count"] == 300
    assert sum(summary["risk_distribution"].values()) == 300

    pred = (res["prediction"] == "Fraud").astype(int)
    ev = evaluate_predictions(y, pred, res["probability"])
    cm = ev["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 300
    assert 0 <= ev["recall"] <= 1


def test_evaluation_single_class_has_no_auc():
    ev = evaluate_predictions([0, 0, 0], [0, 0, 1], [0.1, 0.2, 0.9])
    assert ev["roc_auc"] is None and ev["pr_auc"] is None


# ----------------------------------------------------------------- smoke test Flask
@pytest.fixture()
def client(models_dir, tmp_path):
    app = create_app({
        "TESTING": True,
        "MODELS_DIR": models_dir,
        "RESULTS_DIR": tmp_path / "results",
        "DATA_DIR": tmp_path / "data",
    })
    return app.test_client()


def test_pages_load(client):
    for url in ["/", "/upload", "/about", "/template.csv"]:
        assert client.get(url).status_code == 200


def test_upload_flow_and_history(client):
    X, y = make_data(120, seed=11)
    X["Class"] = y
    csv_bytes = X.to_csv(index=False).encode()

    resp = client.post(
        "/upload",
        data={"file": (io.BytesIO(csv_bytes), "contoh.csv"), "model": "random_forest"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 302
    result_url = resp.headers["Location"]

    page = client.get(result_url + "?filter=all")
    assert page.status_code == 200 and b"contoh.csv" in page.data
    assert b"Precision" in page.data  # evaluasi muncul karena ada kolom Class

    assert b"contoh.csv" in client.get("/").data  # tampil di riwayat
    assert client.get(result_url + "/download").status_code == 200

    analysis_id = result_url.rstrip("/").split("/")[-1]
    assert client.post(f"/result/{analysis_id}/delete").status_code == 302
    assert client.get(result_url).status_code == 404


def test_upload_rejects_bad_files(client):
    bad_ext = client.post("/upload", data={"file": (io.BytesIO(b"x"), "a.txt")},
                          content_type="multipart/form-data", follow_redirects=True)
    assert b"harus .csv" in bad_ext.data

    missing_cols = client.post("/upload", data={"file": (io.BytesIO(b"a,b\n1,2\n"), "a.csv")},
                               content_type="multipart/form-data", follow_redirects=True)
    assert b"Kolom wajib tidak ditemukan" in missing_cols.data
