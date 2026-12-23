# Arabic Intelligence — Arabic NLP Workbench

A complete, interactive Arabic NLP web application for supervised text classification and sentiment analysis.
It combines conservative Arabic normalization, word/character TF-IDF features, Logistic
Regression, reproducible evaluation, an interactive Flask web application, and an optional
Hugging Face transformer fine-tuning workflow.

> **Important:** The included CSV is a small educational demo dataset. It exists to test
> the project end-to-end. Do not use its metrics as research results or claim that it
> represents Arabic speakers, dialects, or real-world sentiment.

## Web dashboard

The Flask web application includes:
- Arabic-first interface with a polished dashboard.
- Single-text sentiment classification.
- <img width="1573" height="752" alt="image" src="https://github.com/user-attachments/assets/5bc3065a-925e-4d8f-b2ca-7dd0fb663e69" />

- Batch CSV analysis with downloadable predictions.
<img width="1553" height="537" alt="image" src="https://github.com/user-attachments/assets/bcaa9179-74cf-4264-82f6-300898067f17" />
 
- Model training and evaluation pages.
  <img width="1562" height="717" alt="image" src="https://github.com/user-attachments/assets/7dbb6c97-d510-40b5-8698-1953f3df0db0" />

- Methodology and undergraduate teaching materials.

  <img width="1548" height="802" alt="image" src="https://github.com/user-attachments/assets/dc6d8405-98b5-4a64-b3fa-35182074dfb1" />
  


Run locally with `python app.py`. For public deployment, follow
[DEPLOYMENT.md](DEPLOYMENT.md). A public URL is created only after the repository is deployed to a Python web host.

## Features

- Arabic normalization (diacritics, tatweel, Alef/Yaa variants, URLs and mentions).
- Preserves negation and emoji by default.
- Word and character n-gram TF-IDF feature fusion.
- Logistic Regression baseline with balanced class weights.
- Stratified hold-out evaluation and optional cross-validation.
- Accuracy, macro/weighted F1, precision, recall, classification report, confusion matrix.
- CLI training and inference.
- Flask web dashboard for single-text and batch prediction.
- Optional AraBERT/MARBERT fine-tuning script.
- Teaching package: lecture outline, lab, quiz, and assessment rubric.

## Architecture

```text
CSV (text, label)
       |
       v
Dataset validation
       |
       v
Conservative Arabic normalization
       |
       +-------------------+
       |                   |
       v                   v
Word TF-IDF           Character TF-IDF
       |                   |
       +---------+---------+
                 |
                 v
       Logistic Regression
                 |
       +---------+------------------+
       |                            |
       v                            v
 Held-out evaluation          Prediction API
       |                            |
       v                            v
 Metrics + confusion matrix   Flask web application
```

## Run in Replit

1. Open https://replit.com/import and choose **ZIP**.
2. Upload the project ZIP.
3. Open the imported workspace and run `python app.py`.
4. Use the Webview preview to test the dashboard.
5. To share it publicly, use **Publish** / **Deploy** in Replit. Public deployment availability may depend on the account plan.

The Flask server listens on `0.0.0.0` and uses the `PORT` environment variable for hosted environments.

## Quick start

### Windows (Python 3.10)

This project pins scikit-learn to 1.7.2 for the Windows/Python 3.10 setup. After extracting the ZIP, double-click `RUN_ON_WINDOWS.bat`, or run `python -m pip install -r requirements.txt` followed by `python app.py` in the PyCharm terminal. Open `http://127.0.0.1:5000`.

The application checks the saved model's runtime metadata. If the model was created with a different scikit-learn or Python version, it automatically rebuilds the bundled demo model rather than trying to use an incompatible pickle.

### 1. Create an environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 2. Install

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Train the baseline

```bash
python scripts/train.py train --data data/sample_arabic_sentiment.csv
```

The command saves:
- `models/arabic_nlp_model.joblib`
- `reports/metrics.json`
- `reports/confusion_matrix.csv`
- `reports/confusion_matrix.png`

### 4. Predict from the command line

```bash
python scripts/train.py predict --text "الخدمة ممتازة والتجربة رائعة"
```

### 5. Launch the web application

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Use your own dataset

Provide a UTF-8 CSV with at least these columns:

```csv
text,label
"الخدمة ممتازة وسريعة",positive
"التجربة سيئة للغاية",negative
"وصل الطلب اليوم",neutral
```

Then run:

```bash
python scripts/train.py train \
  --data path/to/your_dataset.csv \
  --text-col text \
  --label-col label
```

Each class needs at least two examples to pass validation; in practice, use hundreds or
thousands of labeled examples per class where possible. Keep a fixed, untouched test set
for final reporting. Record dataset provenance and license in `docs/data_card.md`.

## Optional transformer fine-tuning

Install optional dependencies:

```bash
pip install -e ".[transformers]"
```

Example:

```bash
python scripts/train_transformer.py \
  --data path/to/your_dataset.csv \
  --model-name aubmindlab/bert-base-arabertv02-twitter \
  --output-dir models/arabert-sentiment
```

The first run downloads the pretrained checkpoint. Confirm its model card, license,
recommended preprocessing, and intended domain before using it. This optional path may
require a GPU and is not part of the default offline baseline.

## Evaluation protocol

- Stratified train/test split.
- Word and character TF-IDF are fit inside the training pipeline to avoid fitting
  vocabulary on the held-out test data.
- Macro F1 is reported so minority classes are not hidden by overall accuracy.
- Cross-validation runs only when every class has at least five examples.
- Use author/source/time-based splitting where possible for social-media datasets.
- Conduct error analysis by dialect, spelling variation, domain, and class.

## Repository structure

```text
arabic-intelligence-nlp/
├── app.py
├── RUN_ON_WINDOWS.bat
├── templates/
│   └── index.html
├── static/
│   ├── css/dashboard.css
│   └── js/dashboard.js
├── data/
│   └── sample_arabic_sentiment.csv
├── docs/
│   ├── data_card.md
│   ├── methodology.md
│   └── model_card.md
├── notebooks/
├── reports/
├── models/
├── scripts/
│   ├── train.py
│   └── train_transformer.py
├── src/arabic_intelligence/
│   ├── dataset.py
│   ├── modeling.py
│   ├── preprocessing.py
│   └── cli.py
├── teaching/
│   ├── lecture_outline.md
│   ├── lab_guide.md
│   ├── quiz.md
│   └── assessment_rubric.md
└── tests/
```

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for local setup and GitHub + Render deployment.

## Tests

```bash
pytest -q
```

## Limitations and responsible use

- The sample data is educational and not a benchmark.
- Arabic dialects and code-switching require representative data and dedicated evaluation.
- Sarcasm, context, and ambiguous labels are difficult for text classifiers.
- Logistic Regression probability estimates are not guaranteed to be calibrated.
- Do not use this model for high-impact decisions.
- Do not upload private or confidential text to third-party services.

## Roadmap

- Fine-tuned AraBERT/MARBERT benchmark on a licensed Arabic dataset.
- Named Entity Recognition with a documented Arabic NER checkpoint.
- Dialect-aware evaluation and robustness tests.
- Model calibration and explainability.
- More detailed error analysis and experiment tracking.

## Author
SHADA RAWASHDEH
**Project**  
Data Science & Artificial Intelligence | Computer Science MSc Student
