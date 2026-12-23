# Changelog

## 1.0.0 — 2026-12-23
- Initial Arabic NLP workbench release.
- TF-IDF word/character baseline and Logistic Regression.
- CLI, Flask web dashboard, evaluation artifacts, optional transformer fine-tuning.
- Teaching package and tests.

## Windows compatibility update
- Pinned scikit-learn to 1.7.2 for the supplied Windows/Python 3.10 environment.
- Removed the incompatible prebuilt scikit-learn 1.8.0 model and stale evaluation outputs.
- Added automatic model compatibility checks and first-run retraining from the bundled demo dataset.
- Added JSON-safe API error responses and safer frontend response parsing.
- Added `RUN_ON_WINDOWS.bat` and a Windows/Python 3.10 setup guide.
