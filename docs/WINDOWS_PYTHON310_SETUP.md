# Windows + Python 3.10 Setup

This bundle is configured for the environment shown in the supplied PowerShell log:

- Windows
- Python 3.10
- scikit-learn 1.7.2
- Flask 3.1.3
- PyCharm / PowerShell

## Start

1. Extract the ZIP file.
2. Open the extracted `arabic_intelligence_nlp` folder in PyCharm.
3. Make sure PyCharm uses the same Python 3.10 interpreter shown by `python --version`.
4. Double-click `RUN_ON_WINDOWS.bat`, or run these commands in the PyCharm terminal:

```powershell
python -m pip install -r requirements.txt
python app.py
```

5. Open `http://127.0.0.1:5000`.

## Important model compatibility fix

The old bundled model was serialized with scikit-learn 1.8.0, while this computer has 1.7.2.
That artifact is intentionally not reused. On the first dashboard request, the application
automatically trains a fresh model from `data/sample_arabic_sentiment.csv` using the installed
scikit-learn version and saves a compatibility manifest in `reports/model_metadata.json`.

The application checks the saved model's Python and scikit-learn versions before loading it.
If they do not match, it rebuilds the demo model rather than returning an HTML error page.

## CSV formats

For batch prediction, upload a CSV containing a `text` column.

For model training, upload a labeled CSV containing `text` and `label` columns.

## Included batch test file

Use `data/sample_batch_texts.csv` in the Batch Processing page. It contains a `text` column only,
which is the correct format for prediction (it does not need sentiment labels).
