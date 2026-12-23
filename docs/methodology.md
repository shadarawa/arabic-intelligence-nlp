# Methodology

## Task
Supervised Arabic text classification, demonstrated as sentiment analysis.

## Preprocessing
- Unicode normalization.
- Removal of Arabic diacritics and tatweel.
- Normalization of common Alef and Yaa variants.
- URL and mention removal.
- Preservation of negation words and emoji by default.

Normalization is conservative because aggressive stemming or stop-word removal
can erase sentiment-bearing information.

## Baseline features
Two TF-IDF feature spaces are combined:
- Word n-grams (unigrams and bigrams).
- Character n-grams (2–5 characters).

Character n-grams can help with spelling variation and informal writing.

## Classifier
Logistic Regression with balanced class weights.

## Evaluation
A stratified hold-out split is used. Macro F1 is reported alongside accuracy,
weighted F1, macro precision, macro recall, and a confusion matrix. Optional
stratified cross-validation is enabled when class counts permit.

## Extension
An optional Hugging Face fine-tuning script supports an Arabic pretrained
transformer checkpoint. Check the checkpoint's model card and recommended
preprocessing before use; compare it against the baseline on the same fixed split.
