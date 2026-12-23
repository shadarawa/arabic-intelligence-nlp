"""Command-line interface for training and prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import load_dataset
from .modeling import train_and_evaluate, save_artifacts, load_model, predict_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Arabic Intelligence NLP Workbench")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and evaluate a baseline model")
    train_parser.add_argument("--data", default="data/sample_arabic_sentiment.csv")
    train_parser.add_argument("--text-col", default="text")
    train_parser.add_argument("--label-col", default="label")
    train_parser.add_argument("--model-out", default="models/arabic_nlp_model.joblib")
    train_parser.add_argument("--report-dir", default="reports")
    train_parser.add_argument("--test-size", type=float, default=0.25)
    train_parser.add_argument("--no-cv", action="store_true")

    predict_parser = subparsers.add_parser("predict", help="Predict a single Arabic text")
    predict_parser.add_argument("--text", required=True)
    predict_parser.add_argument("--model", default="models/arabic_nlp_model.joblib")

    args = parser.parse_args()

    if args.command == "train":
        frame = load_dataset(args.data, args.text_col, args.label_col)
        model, metrics, matrix, labels = train_and_evaluate(
            frame,
            test_size=args.test_size,
            run_cross_validation=not args.no_cv,
        )
        save_artifacts(model, metrics, matrix, labels, args.model_out, args.report_dir)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(f"\nModel saved to: {args.model_out}")
        print(f"Reports saved to: {args.report_dir}")

    elif args.command == "predict":
        model = load_model(args.model)
        result = predict_text(model, args.text)
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
