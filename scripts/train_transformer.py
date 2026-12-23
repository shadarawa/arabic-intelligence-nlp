"""Optional AraBERT/MARBERT fine-tuning script.

Install optional dependencies first:
    pip install -e ".[transformers]"

Example:
    python scripts/train_transformer.py \
      --data data/your_arabic_dataset.csv \
      --model-name aubmindlab/bert-base-arabertv02-twitter \
      --output-dir models/arabert-sentiment

This script downloads the selected pretrained checkpoint on first run.
The checkpoint name is configurable; confirm its model card, license, and
recommended preprocessing before using it in research or deployment.
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

from arabic_intelligence.dataset import load_dataset
from arabic_intelligence.preprocessing import normalize_arabic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model-name", default="aubmindlab/bert-base-arabertv02-twitter")
    parser.add_argument("--output-dir", default="models/arabert-sentiment")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    frame = load_dataset(args.data)
    labels = sorted(frame["label"].unique().tolist())
    label2id = {label: index for index, label in enumerate(labels)}
    id2label = {index: label for label, index in label2id.items()}
    frame["label_id"] = frame["label"].map(label2id)

    train_df, test_df = train_test_split(
        frame, test_size=0.2, random_state=42, stratify=frame["label_id"]
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
    )

    def tokenize(batch):
        normalized = [normalize_arabic(text) for text in batch["text"]]
        return tokenizer(normalized, truncation=True, max_length=args.max_length)

    train_ds = Dataset.from_pandas(
        train_df[["text", "label_id"]].rename(columns={"label_id": "labels"}),
        preserve_index=False,
    ).map(tokenize, batched=True)
    test_ds = Dataset.from_pandas(
        test_df[["text", "label_id"]].rename(columns={"label_id": "labels"}),
        preserve_index=False,
    ).map(tokenize, batched=True)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def compute_metrics(eval_pred):
        logits, y_true = eval_pred
        y_pred = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1,
        }

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=20,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    print("Held-out evaluation:", trainer.evaluate())
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved fine-tuned model to {args.output_dir}")


if __name__ == "__main__":
    main()
