"""Dataset loading and validation."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


class DatasetValidationError(ValueError):
    """Raised when an input dataset does not meet the expected schema."""


def load_dataset(
    path_or_buffer,
    text_col: str = "text",
    label_col: str = "label",
    min_samples_per_class: int = 2,
) -> pd.DataFrame:
    """Load a CSV and validate the minimum requirements for supervised learning."""
    try:
        frame = pd.read_csv(path_or_buffer)
    except Exception as exc:
        raise DatasetValidationError(f"Could not read CSV: {exc}") from exc

    missing = [column for column in (text_col, label_col) if column not in frame.columns]
    if missing:
        raise DatasetValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: '{text_col}' and '{label_col}'."
        )

    frame = frame[[text_col, label_col]].copy()
    frame = frame.dropna(subset=[text_col, label_col])
    frame[text_col] = frame[text_col].astype(str).str.strip()
    frame[label_col] = frame[label_col].astype(str).str.strip()
    frame = frame[(frame[text_col] != "") & (frame[label_col] != "")]
    frame = frame.drop_duplicates(subset=[text_col, label_col]).reset_index(drop=True)

    if frame.empty:
        raise DatasetValidationError("The dataset is empty after removing blank rows.")

    counts = frame[label_col].value_counts()
    too_small = counts[counts < min_samples_per_class]
    if not too_small.empty:
        details = ", ".join(f"{label}: {count}" for label, count in too_small.items())
        raise DatasetValidationError(
            f"Each class needs at least {min_samples_per_class} rows. "
            f"Insufficient class counts: {details}"
        )

    if frame[label_col].nunique() < 2:
        raise DatasetValidationError("At least two distinct labels are required.")

    frame = frame.rename(columns={text_col: "text", label_col: "label"})
    return frame


def dataset_summary(frame: pd.DataFrame) -> dict:
    """Return a compact, JSON-serializable dataset summary."""
    counts = frame["label"].value_counts().sort_index()
    return {
        "rows": int(len(frame)),
        "classes": int(frame["label"].nunique()),
        "class_distribution": {str(k): int(v) for k, v in counts.items()},
        "empty_text_rows": int(frame["text"].fillna("").astype(str).str.strip().eq("").sum()),
    }
