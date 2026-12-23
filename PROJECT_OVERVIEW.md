# Project Overview — Arabic Intelligence

## One-line description
An interactive Arabic NLP workbench that classifies Arabic text, analyzes batches of text,
and explains the machine-learning workflow through evaluation reports and teaching materials.

## What a reviewer can try
1. Open the app homepage to understand the workflow.
2. Navigate to **تحليل نص** and test an Arabic sentence.
3. Navigate to **تحليل ملف** and upload a CSV with a `text` column.
4. Open **تقييم النموذج** to inspect the confusion matrix and metrics.
5. Open **المنهجية والتعليم** to review the model methodology and teaching package.

## Technical contribution
- Conservative Arabic normalization.
- Word and character TF-IDF feature fusion.
- Logistic Regression baseline.
- Stratified evaluation and class-wise metrics.
- Interactive inference and batch processing.
- Reproducible CLI, tests, and CI workflow.

## Honest scope statement
The shipped model is a demonstration baseline trained on a small, manually authored
educational dataset. It demonstrates the complete application workflow but does not
establish research-grade generalization. A research extension should benchmark an Arabic
transformer such as AraBERT on a larger, licensed, documented dataset.
