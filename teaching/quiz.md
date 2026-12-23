# Quiz: Arabic NLP

1. What is the difference between a text and its vector representation?
2. Why can character n-grams help with informal Arabic spelling?
3. Why should negation words such as "ليس" be preserved?
4. What does macro F1 measure, and when is it more informative than accuracy?
5. What does a confusion matrix reveal?
6. Why is a small demo dataset not sufficient for a research claim?
7. What is data leakage, and how can duplicate text across splits cause it?
8. What additional checks are needed before deploying a sentiment model across dialects?

## Answer key
1. Text is the raw linguistic input; a vector is a numerical representation used by a model.
2. They capture subword patterns and some spelling variation.
3. Removing negation can reverse or distort sentiment meaning.
4. It averages class-wise F1 equally and is useful with class imbalance.
5. It shows correct and incorrect predictions by true and predicted class.
6. It may not represent real language variation and produces unstable estimates.
7. Leakage occurs when information from evaluation data influences training; duplicates
   can make test examples effectively known during training.
8. Dialect-stratified evaluation, error analysis, bias review, privacy review, and monitoring.
