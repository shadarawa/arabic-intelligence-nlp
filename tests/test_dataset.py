import pandas as pd
import pytest
from arabic_intelligence.dataset import load_dataset, DatasetValidationError


def test_load_dataset_validates_and_cleans(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "text": ["ممتاز جدا", "سيئ للغاية", "أداء رائع", "أداء ضعيف"],
            "label": ["positive", "negative", "positive", "negative"],
        }
    ).to_csv(path, index=False)
    frame = load_dataset(path)
    assert list(frame.columns) == ["text", "label"]
    assert len(frame) == 4


def test_duplicates_are_removed_after_whitespace_cleanup(tmp_path):
    path = tmp_path / "duplicates.csv"
    pd.DataFrame(
        {
            "text": [" ممتاز ", "ممتاز", "أداء رائع", "سيئ", "سيئ جدا"],
            "label": ["positive", "positive", "positive", "negative", "negative"],
        }
    ).to_csv(path, index=False)
    frame = load_dataset(path)
    assert len(frame) == 4


def test_missing_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"sentence": ["نص"], "label": ["x"]}).to_csv(path, index=False)
    with pytest.raises(DatasetValidationError):
        load_dataset(path)
