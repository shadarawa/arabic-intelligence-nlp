# Model Card — Arabic Intelligence NLP Baseline

## Model
Word + character TF-IDF features with Logistic Regression.

## Intended use
Educational demonstrations and baseline experiments for Arabic text classification.
The included sample dataset is illustrative only and is not suitable for deployment,
high-stakes decisions, or scientific performance claims.

## Input and output
- Input: one Arabic text string.
- Output: predicted class label and model probability estimates.
- The displayed scores are not guaranteed to be calibrated confidence.

## Evaluation
The training script uses a stratified hold-out split and optionally stratified
cross-validation. Metrics are generated from the dataset supplied at runtime.
Do not report sample-dataset scores as generalizable model performance.

## Limitations
- Small datasets can produce unstable estimates.
- Dialects, code-switching, sarcasm, spelling variation, and domain shift may reduce performance.
- Sentiment labels can be subjective and annotator-dependent.
- The baseline is not a substitute for a transformer model or expert review.

## Ethical considerations
Do not use this model for hiring, credit, medical diagnosis, legal decisions,
surveillance, or other high-impact decisions. Review errors across dialects and
demographic groups before any real-world use.
