"""Training and inference for an Arabic TF-IDF + Logistic Regression baseline."""

from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import platform
import sklearn
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .preprocessing import normalize_arabic


def build_pipeline(random_state: int = 42) -> Pipeline:
    """Build a reproducible word + character n-gram baseline.

    Character n-grams help with spelling variation and dialectal forms;
    word n-grams retain useful lexical context.
    """
    features = FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_arabic,
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=40000,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=normalize_arabic,
                    analyzer="char",
                    ngram_range=(2, 5),
                    min_df=1,
                    max_features=50000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        C=2.0,
        random_state=random_state,
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def train_and_evaluate(
    frame: pd.DataFrame,
    *,
    test_size: float = 0.25,
    random_state: int = 42,
    run_cross_validation: bool = True,
) -> tuple[Pipeline, dict, np.ndarray, list[str]]:
    """Train on a stratified split and return model, metrics, confusion matrix, labels."""
    X = frame["text"].astype(str)
    y = frame["label"].astype(str)

    class_counts = y.value_counts()
    if class_counts.min() < 2:
        raise ValueError("At least two examples per class are required for a stratified split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = build_pipeline(random_state=random_state)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    labels = sorted(y.unique().tolist())
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    metrics = {
        "task": "Arabic text classification / sentiment analysis",
        "model": "Word + character TF-IDF with Logistic Regression",
        "random_state": int(random_state),
        "test_size": float(test_size),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_test, predictions, labels=labels, output_dict=True, zero_division=0
        ),
        "cross_validation_macro_f1": None,
        "cross_validation_folds": None,
        "evaluation_note": (
            "Metrics are computed on a held-out stratified split. "
            "For research claims, use a larger, independently sourced dataset and document its license."
        ),
    }

    # Cross-validation is only attempted when every class has enough examples.
    if run_cross_validation and class_counts.min() >= 5:
        folds = min(5, int(class_counts.min()))
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring="f1_macro", n_jobs=None)
        metrics["cross_validation_macro_f1"] = [float(x) for x in cv_scores]
        metrics["cross_validation_mean_macro_f1"] = float(np.mean(cv_scores))
        metrics["cross_validation_std_macro_f1"] = float(np.std(cv_scores))
        metrics["cross_validation_folds"] = int(folds)

    return model, metrics, matrix, labels


def predict_text(model: Pipeline, text: str) -> dict:
    """Predict one Arabic text and return class scores.

    Logistic Regression scores are model probability estimates, not guaranteed
    calibrated confidence values.
    """
    cleaned = normalize_arabic(text)
    if not cleaned:
        raise ValueError("Please enter non-empty Arabic text.")

    predicted = str(model.predict([text])[0])
    classifier = model.named_steps["classifier"]
    scores = model.predict_proba([text])[0]
    score_map = {
        str(label): float(score)
        for label, score in zip(classifier.classes_, scores)
    }
    return {
        "text": text,
        "normalized_text": cleaned,
        "prediction": predicted,
        "class_scores": score_map,
        "score_note": "Scores are model probability estimates and may not be calibrated.",
    }


def save_artifacts(
    model: Pipeline,
    metrics: dict,
    matrix: np.ndarray,
    labels: list[str],
    model_path: str | Path = "models/arabic_nlp_model.joblib",
    report_dir: str | Path = "reports",
) -> None:
    """Save model, metrics, confusion matrix and a PNG visualization."""
    model_path = Path(model_path)
    report_dir = Path(report_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    metadata = {
        "scikit_learn_version": sklearn.__version__,
        "python_major_minor": ".".join(platform.python_version().split(".")[:2]),
        "model_format": "joblib",
        "model_name": "Word + character TF-IDF with Logistic Regression",
    }
    with (report_dir / "model_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    with (report_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        report_dir / "confusion_matrix.csv", encoding="utf-8-sig"
    )

    # Matplotlib is imported here to keep training imports lightweight.
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, interpolation="nearest")
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title="Arabic NLP – Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                format(matrix[row, col], "d"),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def load_model(path: str | Path = "models/arabic_nlp_model.joblib") -> Pipeline:
    """Load a trained model from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}. Train it first with: "
            "python scripts/train.py --data data/sample_arabic_sentiment.csv"
        )
    return joblib.load(path)
