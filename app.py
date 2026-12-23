from __future__ import annotations

import io
import json
import os
import platform
from pathlib import Path

import pandas as pd
import sklearn
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException

from arabic_intelligence.dataset import load_dataset, DatasetValidationError
from arabic_intelligence.modeling import (
    load_model,
    predict_text,
    train_and_evaluate,
    save_artifacts,
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "arabic_nlp_model.joblib"
REPORT_DIR = BASE_DIR / "reports"
MODEL_METADATA_PATH = REPORT_DIR / "model_metadata.json"
DATA_PATH = BASE_DIR / "data" / "sample_arabic_sentiment.csv"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "local-development-key")


def _model_metadata_matches_runtime() -> bool:
    """Return True only when the saved model was created with this sklearn runtime."""
    try:
        metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        saved_sklearn = str(metadata.get("scikit_learn_version", ""))
        saved_python = str(metadata.get("python_major_minor", ""))
        current_python = ".".join(platform.python_version().split(".")[:2])
        return saved_sklearn == sklearn.__version__ and saved_python == current_python
    except (OSError, json.JSONDecodeError, AttributeError):
        # Older project bundles did not include a compatibility manifest.
        return False


def _rebuild_default_model():
    """Train a fresh model from the bundled demo data for the installed runtime."""
    frame = load_dataset(DATA_PATH)
    trained, metrics, matrix, labels = train_and_evaluate(
        frame,
        test_size=0.25,
        run_cross_validation=True,
    )
    save_artifacts(trained, metrics, matrix, labels, MODEL_PATH, REPORT_DIR)
    app.logger.info(
        "A compatible model was trained automatically with scikit-learn %s.",
        sklearn.__version__,
    )
    return trained


def get_model():
    # Never use a pickle created by a different scikit-learn/Python runtime.
    if MODEL_PATH.exists() and _model_metadata_matches_runtime():
        try:
            model = load_model(MODEL_PATH)
            # A small inference smoke test catches damaged or incomplete artifacts.
            model.predict_proba(["اختبار توافق النموذج"])
            return model
        except Exception:
            app.logger.exception("The saved model failed its compatibility check.")

    try:
        app.logger.warning(
            "No compatible model artifact found. Rebuilding from the bundled sample dataset."
        )
        return _rebuild_default_model()
    except Exception:
        app.logger.exception("Automatic model rebuild failed.")
        return None


def get_metrics():
    path = REPORT_DIR / "metrics.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def get_dataset_profile():
    try:
        frame = pd.read_csv(DATA_PATH)
        counts = frame["label"].value_counts().sort_index().to_dict()
        return {
            "rows": int(len(frame)),
            "classes": int(frame["label"].nunique()),
            "distribution": {str(k): int(v) for k, v in counts.items()},
        }
    except Exception:
        return {"rows": 0, "classes": 0, "distribution": {}}


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/overview")
def overview():
    model_ready = get_model() is not None
    metrics = get_metrics()
    profile = get_dataset_profile()
    return jsonify({
        "model_ready": model_ready,
        "model_name": metrics.get("model", "Word + Character TF-IDF / Logistic Regression"),
        "metrics": {
            "accuracy": metrics.get("accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "weighted_f1": metrics.get("weighted_f1"),
            "macro_precision": metrics.get("macro_precision"),
            "macro_recall": metrics.get("macro_recall"),
        },
        "dataset": profile,
        "class_distribution": metrics.get("class_distribution", profile["distribution"]),
        "cv_mean": metrics.get("cross_validation_mean_macro_f1"),
        "cv_folds": metrics.get("cross_validation_folds"),
        "evaluation_note": metrics.get(
            "evaluation_note",
            "Metrics are generated from the dataset supplied during training."
        ),
    })


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return jsonify({"error": "أدخلي نصاً عربياً قبل التحليل."}), 400
    model = get_model()
    if model is None:
        return jsonify({"error": "النموذج غير متوفر. درّبي النموذج أولاً."}), 503
    try:
        result = predict_text(model, text)
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction failed.")
        return jsonify({"error": "تعذر تحليل النص بسبب مشكلة في النموذج. أعيدي تشغيل الموقع وحاولي مجدداً."}), 500


@app.post("/api/batch")
def batch_predict():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "اختاري ملف CSV أولاً."}), 400
    if not uploaded.filename.lower().endswith(".csv"):
        return jsonify({"error": "صيغة الملف المطلوبة CSV."}), 400

    model = get_model()
    if model is None:
        return jsonify({"error": "النموذج غير متوفر. درّبي النموذج أولاً."}), 503

    try:
        frame = pd.read_csv(uploaded)
        if "text" not in frame.columns:
            return jsonify({"error": "يجب أن يحتوي الملف على عمود باسم text."}), 400
        frame["text"] = frame["text"].fillna("").astype(str)
        frame = frame[frame["text"].str.strip().ne("")].copy()
        if frame.empty:
            return jsonify({"error": "لم يتم العثور على نصوص صالحة للتحليل."}), 400

        predictions = model.predict(frame["text"])
        probabilities = model.predict_proba(frame["text"])
        frame["predicted_label"] = predictions
        frame["top_score_estimate"] = probabilities.max(axis=1).round(4)

        counts = frame["predicted_label"].value_counts().to_dict()
        preview = frame.head(100).to_dict(orient="records")
        return jsonify({
            "rows_processed": int(len(frame)),
            "distribution": {str(k): int(v) for k, v in counts.items()},
            "preview": preview,
            "records": frame.to_dict(orient="records"),
        })
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        return jsonify({"error": f"تعذر قراءة ملف CSV: {exc}"}), 400
    except Exception:
        app.logger.exception("Batch prediction failed.")
        return jsonify({"error": "حدث خطأ أثناء تحليل الملف. تحققي من وجود عمود text وأن الملف CSV صالح."}), 500


@app.post("/api/train")
def train():
    uploaded = request.files.get("file")
    test_size = request.form.get("test_size", "0.25")
    use_cv = request.form.get("cross_validation", "true").lower() == "true"

    try:
        test_size = float(test_size)
        if not 0.1 <= test_size <= 0.5:
            raise ValueError("يجب أن تكون نسبة الاختبار بين 10% و50%.")
        source = uploaded if uploaded and uploaded.filename else DATA_PATH
        frame = load_dataset(source)
        trained, metrics, matrix, labels = train_and_evaluate(
            frame,
            test_size=test_size,
            run_cross_validation=use_cv,
        )
        save_artifacts(trained, metrics, matrix, labels, MODEL_PATH, REPORT_DIR)
        return jsonify({
            "message": "اكتمل التدريب وحُفظ النموذج وتقارير التقييم.",
            "metrics": {
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
            },
            "rows": int(len(frame)),
            "classes": int(frame["label"].nunique()),
        })
    except (DatasetValidationError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("Training failed")
        return jsonify({"error": f"تعذر تدريب النموذج: {exc}"}), 500



@app.get("/api/metrics")
def metrics_api():
    metrics = get_metrics()
    matrix_path = REPORT_DIR / "confusion_matrix.csv"
    matrix = {"labels": [], "values": []}
    try:
        matrix_frame = pd.read_csv(matrix_path, index_col=0)
        matrix = {
            "labels": [str(x) for x in matrix_frame.columns.tolist()],
            "values": [[int(v) for v in row] for row in matrix_frame.values.tolist()],
        }
    except Exception:
        pass
    return jsonify({
        "classification_report": metrics.get("classification_report", {}),
        "confusion_matrix": matrix,
    })


@app.get("/teaching/<path:filename>")
def teaching_file(filename):
    allowed = {"lecture_outline.md", "lab_guide.md", "quiz.md", "assessment_rubric.md"}
    if filename not in allowed:
        return jsonify({"error": "File not found."}), 404
    path = BASE_DIR / "teaching" / filename
    if not path.exists():
        return jsonify({"error": "File not found."}), 404
    return send_file(path, as_attachment=True, download_name=filename)


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "model_ready": get_model() is not None})


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    # API clients always receive JSON, including for unexpected server errors.
    if isinstance(error, HTTPException):
        return error
    app.logger.exception("Unhandled application error: %s", error)
    if request.path.startswith("/api/"):
        return jsonify({"error": "حدث خطأ داخلي في الخادم. راجعي سجل التشغيل في PyCharm."}), 500
    return "حدث خطأ داخلي في التطبيق.", 500


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "حجم الملف يتجاوز الحد المسموح (12 MB)."}), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=os.environ.get("FLASK_DEBUG") == "1")
