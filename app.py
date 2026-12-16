"""SafePay - Sistem Deteksi Awal Transaksi Pembayaran Mencurigakan (Flask)."""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
from flask import (
    Flask, abort, flash, g, redirect, render_template, request,
    send_file, send_from_directory, url_for,
)

from src.evaluation import (
    evaluate_predictions, list_result_images, load_experiment_summary,
    load_model_comparison, summarize_predictions,
)
from src.prediction import (
    LABEL_FRAUD, ModelLoadError, key_from_name, list_available_models, predict_dataframe,
)
from src.preprocessing import (
    DataValidationError, extract_target, read_transactions_csv, template_csv_text,
)

BASE_DIR = Path(__file__).resolve().parent

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    model_key TEXT NOT NULL,
    model_name TEXT NOT NULL,
    threshold REAL NOT NULL,
    total INTEGER NOT NULL,
    fraud_count INTEGER NOT NULL,
    fraud_rate REAL NOT NULL,
    avg_probability REAL NOT NULL,
    max_probability REAL NOT NULL,
    summary_json TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""

# Kolom yang ditampilkan pada tabel hasil (CSV lengkap tetap bisa diunduh).
DISPLAY_COLUMNS = ["row_no", "Time", "Amount", "probability", "prediction", "risk_level", "Class"]


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY", "dev-safepay-ganti-di-produksi"),
        MODELS_DIR=BASE_DIR / "models",
        RESULTS_DIR=BASE_DIR / "results",
        DATA_DIR=BASE_DIR / "instance",
        MAX_CONTENT_LENGTH=int(os.environ.get("MAX_UPLOAD_MB", "200")) * 1024 * 1024,
        PAGE_SIZE=50,
    )
    if test_config:
        app.config.update(test_config)

    data_dir = Path(app.config["DATA_DIR"])
    analyses_dir = data_dir / "analyses"
    analyses_dir.mkdir(parents=True, exist_ok=True)
    app.config.setdefault("DATABASE", data_dir / "safepay.db")
    with sqlite3.connect(app.config["DATABASE"]) as conn:
        conn.execute(SCHEMA)

    # ------------------------------------------------------------------ helpers
    def get_db() -> sqlite3.Connection:
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DATABASE"])
            g.db.row_factory = sqlite3.Row
        return g.db

    @app.teardown_appcontext
    def close_db(_exc):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    def analysis_csv(analysis_id: str) -> Path:
        return analyses_dir / f"{analysis_id}.csv"

    def get_analysis_or_404(analysis_id: str) -> sqlite3.Row:
        row = get_db().execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if row is None:
            abort(404)
        return row

    def default_model_key(models: list[dict]) -> str | None:
        """Model terbaik menurut PR-AUC (dari notebook) bila tersedia."""
        summary = load_experiment_summary(app.config["RESULTS_DIR"])
        best = key_from_name(summary.get("best_model_by_pr_auc"))
        keys = [m["key"] for m in models]
        if best in keys:
            return best
        return keys[0] if keys else None

    # ------------------------------------------------------------------ filters
    @app.template_filter("pct")
    def pct(value, digits=2):
        return "-" if value is None else f"{float(value) * 100:.{digits}f}%"

    @app.template_filter("num")
    def num(value):
        return "-" if value is None else f"{int(value):,}".replace(",", ".")

    @app.template_filter("dec")
    def dec(value, digits=4):
        return "-" if value is None else f"{float(value):.{digits}f}"

    # ------------------------------------------------------------------ routes
    @app.route("/")
    def index():
        db = get_db()
        stats = db.execute(
            "SELECT COUNT(*) AS n, COALESCE(SUM(total),0) AS total, "
            "COALESCE(SUM(fraud_count),0) AS fraud FROM analyses"
        ).fetchone()
        history = db.execute(
            "SELECT * FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT 100"
        ).fetchall()
        overall_rate = (stats["fraud"] / stats["total"]) if stats["total"] else 0.0

        models = list_available_models(app.config["MODELS_DIR"])
        return render_template(
            "index.html",
            stats={"analyses": stats["n"], "transactions": stats["total"],
                   "fraud": stats["fraud"], "fraud_rate": overall_rate},
            history=history,
            comparison=load_model_comparison(app.config["RESULTS_DIR"]),
            summary=load_experiment_summary(app.config["RESULTS_DIR"]),
            images=list_result_images(app.config["RESULTS_DIR"]),
            models=models,
            active_key=default_model_key(models),
        )

    @app.route("/upload", methods=["GET", "POST"])
    def upload():
        models = list_available_models(app.config["MODELS_DIR"])
        default_key = default_model_key(models)

        if request.method == "GET":
            return render_template("upload.html", models=models, default_key=default_key)

        if not models:
            flash("Model belum tersedia di folder models/. Jalankan notebook dan salin hasilnya.", "error")
            return redirect(url_for("upload"))

        file = request.files.get("file")
        if file is None or not file.filename:
            flash("Pilih file CSV terlebih dahulu.", "error")
            return redirect(url_for("upload"))
        if not file.filename.lower().endswith(".csv"):
            flash("Format file harus .csv.", "error")
            return redirect(url_for("upload"))

        model_key = request.form.get("model") or default_key
        if model_key not in {m["key"] for m in models}:
            flash("Model yang dipilih tidak tersedia.", "error")
            return redirect(url_for("upload"))

        try:
            df = read_transactions_csv(file.stream)
            y_true, target_warning = extract_target(df)
            outcome = predict_dataframe(df, model_key, app.config["MODELS_DIR"])
        except (DataValidationError, ModelLoadError) as exc:
            flash(str(exc), "error")
            return redirect(url_for("upload"))
        except Exception as exc:  # noqa: BLE001 - tampilkan pesan ramah ke pengguna
            app.logger.exception("Gagal menganalisis file")
            flash(f"Terjadi kesalahan saat analisis: {exc}", "error")
            return redirect(url_for("upload"))

        results = outcome["results"]
        summary = summarize_predictions(results)
        summary["warnings"] = list(outcome["warnings"])
        if target_warning:
            summary["warnings"].append(target_warning)
        summary["evaluation"] = None
        if y_true is not None:
            y_pred = (results["prediction"] == LABEL_FRAUD).astype(int)
            summary["evaluation"] = evaluate_predictions(y_true, y_pred, results["probability"])

        analysis_id = uuid.uuid4().hex[:12]
        results.to_csv(analysis_csv(analysis_id), index=False)

        db = get_db()
        db.execute(
            "INSERT INTO analyses (id, filename, model_key, model_name, threshold, total, "
            "fraud_count, fraud_rate, avg_probability, max_probability, summary_json, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                analysis_id, os.path.basename(file.filename), model_key, outcome["model_name"],
                outcome["threshold"], summary["total"], summary["fraud_count"],
                summary["fraud_rate"], summary["avg_probability"], summary["max_probability"],
                json.dumps(summary), datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        db.commit()
        flash(f"Analisis selesai: {summary['fraud_count']} dari {summary['total']} transaksi ditandai fraud.", "success")
        return redirect(url_for("result", analysis_id=analysis_id))

    @app.route("/result/<analysis_id>")
    def result(analysis_id):
        row = get_analysis_or_404(analysis_id)
        csv_path = analysis_csv(analysis_id)
        if not csv_path.exists():
            flash("File hasil analisis sudah tidak tersedia.", "error")
            return redirect(url_for("index"))

        summary = json.loads(row["summary_json"])
        flt = request.args.get("filter")
        if flt not in {"all", "fraud", "medium"}:
            flt = "fraud" if row["fraud_count"] > 0 else "all"
        try:
            page = max(1, int(request.args.get("page", 1)))
        except ValueError:
            page = 1

        table = pd.read_csv(csv_path, usecols=lambda c: c in DISPLAY_COLUMNS)
        if flt == "fraud":
            table = table[table["prediction"] == LABEL_FRAUD]
        elif flt == "medium":
            table = table[table["risk_level"] == "Sedang"]
        table = table.sort_values("probability", ascending=False)

        page_size = app.config["PAGE_SIZE"]
        total_rows = len(table)
        pages = max(1, -(-total_rows // page_size))
        page = min(page, pages)
        rows = table.iloc[(page - 1) * page_size: page * page_size].to_dict(orient="records")

        return render_template(
            "result.html", analysis=row, summary=summary, rows=rows, flt=flt,
            page=page, pages=pages, total_rows=total_rows,
            has_target="Class" in table.columns,
        )

    @app.route("/result/<analysis_id>/download")
    def download(analysis_id):
        row = get_analysis_or_404(analysis_id)
        csv_path = analysis_csv(analysis_id)
        if not csv_path.exists():
            abort(404)
        stem = Path(row["filename"]).stem
        return send_file(csv_path, as_attachment=True, download_name=f"safepay_hasil_{stem}.csv",
                         mimetype="text/csv")

    @app.route("/result/<analysis_id>/delete", methods=["POST"])
    def delete(analysis_id):
        get_analysis_or_404(analysis_id)
        db = get_db()
        db.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        db.commit()
        analysis_csv(analysis_id).unlink(missing_ok=True)
        flash("Riwayat analisis dihapus.", "success")
        return redirect(url_for("index"))

    @app.route("/template.csv")
    def template_csv():
        return app.response_class(
            template_csv_text(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=template_transaksi_safepay.csv"},
        )

    @app.route("/results/<path:filename>")
    def result_file(filename):
        if not filename.lower().endswith(".png"):
            abort(404)
        return send_from_directory(app.config["RESULTS_DIR"], filename)

    @app.route("/about")
    def about():
        return render_template(
            "about.html",
            summary=load_experiment_summary(app.config["RESULTS_DIR"]),
            models=list_available_models(app.config["MODELS_DIR"]),
        )

    @app.errorhandler(413)
    def too_large(_err):
        limit = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        flash(f"Ukuran file melebihi batas {limit} MB.", "error")
        return redirect(url_for("upload"))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", host="127.0.0.1", port=5000)
