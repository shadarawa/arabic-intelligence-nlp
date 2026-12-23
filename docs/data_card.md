# Data Card

## Included data
`data/sample_arabic_sentiment.csv` is a small, manually authored educational
sample intended only to test installation, training, and application flow.

## Not a benchmark
It is not a representative sample of Arabic speakers, dialects, platforms, or
sentiment expression. Its metrics must not be presented as research findings.

## Expected external dataset schema
A CSV with:
- `text`: Arabic text.
- `label`: class label (for example `positive`, `negative`, `neutral`).

Each class must contain at least two rows; larger and balanced datasets are
strongly recommended. Keep a record of source, license, collection date,
annotation process, and any filtering steps.

## Recommended dataset workflow
1. Select a dataset with a clear license and documented collection method.
2. Preserve the original data and create a versioned cleaned copy.
3. Remove duplicates before splitting.
4. Split by author, source, or time where possible to reduce leakage.
5. Keep the test set untouched until final evaluation.
6. Document dialect, domain, class imbalance, and annotation uncertainty.
