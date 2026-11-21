"""Simple, explainable baselines for FixFirst.

These are reference points, not the final system.  If a trained model cannot
improve on them, the model has not earned its complexity.

Run after `python -m src.data`:
    python -m src.baselines
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit

from src.data import CATEGORY_COLUMNS, CATEGORIES


# These words are written before validation and stay fixed.  They are a
# transparent heuristic, not learned from the official test labels.
KEYWORDS = {
    "food": {"food", "meal", "dish", "menu", "taste", "tasty", "pizza", "drink", "dessert"},
    "service": {"service", "staff", "waiter", "waitress", "server", "manager", "delivery"},
    "price": {"price", "prices", "cost", "expensive", "cheap", "value", "priced"},
    "ambience": {"ambience", "atmosphere", "decor", "music", "place", "room", "environment"},
    "anecdotes/miscellaneous": {"restaurant", "experience", "visit", "recommend", "back", "love"},
}


def keyword_predict(text: str, category: str) -> int:
    tokens = {token.strip(".,!?;:'\"()[]{}").lower() for token in text.split()}
    return int(bool(tokens & KEYWORDS[category]))


def aspect_metrics(y_true: pd.DataFrame, y_pred: pd.DataFrame) -> dict[str, object]:
    """Return the required micro/macro and category-level aspect F1 scores."""
    columns = list(CATEGORY_COLUMNS.values())
    per_precision, per_recall, per_f1, _ = precision_recall_fscore_support(
        y_true[columns], y_pred[columns], average=None, zero_division=0
    )
    return {
        "micro_f1": round(f1_score(y_true[columns], y_pred[columns], average="micro", zero_division=0), 4),
        "macro_f1": round(f1_score(y_true[columns], y_pred[columns], average="macro", zero_division=0), 4),
        "per_category": {
            category: {
                "precision": round(float(per_precision[i]), 4),
                "recall": round(float(per_recall[i]), 4),
                "f1": round(float(per_f1[i]), 4),
            }
            for i, category in enumerate(CATEGORIES)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fixed FixFirst baselines on a held-out validation set.")
    parser.add_argument("--aspect-data", type=Path, default=Path("data/processed/aspect_records.csv"))
    parser.add_argument("--sentiment-data", type=Path, default=Path("data/processed/sentiment_records.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/baseline_metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    aspect = pd.read_csv(args.aspect_data)
    sentiment = pd.read_csv(args.sentiment_data)
    # The official test split is intentionally excluded from this decision-making step.
    train = aspect.loc[aspect["split"] == "train"].reset_index(drop=True)
    # Group by exact text so duplicate sentences cannot cross the train/validation boundary.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    dev_indices, validation_indices = next(splitter.split(train, groups=train["text"]))
    dev_train = train.iloc[dev_indices].copy()
    validation = train.iloc[validation_indices].copy()
    target_columns = list(CATEGORY_COLUMNS.values())

    # Frequency baseline: independently predict each aspect's training-set majority class.
    prevalence = dev_train[target_columns].mean()
    frequency_predictions = pd.DataFrame(
        {column: int(prevalence[column] >= 0.5) for column in target_columns}, index=validation.index
    )

    keyword_predictions = pd.DataFrame(
        {
            column: validation["text"].map(lambda text, c=category: keyword_predict(text, c))
            for category, column in CATEGORY_COLUMNS.items()
        },
        index=validation.index,
    )

    # Sentiment baseline: for each category, predict its most common training polarity.
    # Learn the baseline only from development-training sentence IDs.  Using the
    # complete training split here would include validation labels and leak them.
    sentiment_train = sentiment.loc[
        (sentiment["split"] == "train") & sentiment["sentence_id"].isin(dev_train["sentence_id"])
    ]
    majority_sentiment = {
        category: Counter(sentiment_train.loc[sentiment_train["category"] == category, "polarity"]).most_common(1)[0][0]
        for category in CATEGORIES
    }
    sentiment_validation = sentiment.loc[
        (sentiment["split"] == "train") & sentiment["sentence_id"].isin(validation["sentence_id"])
    ].copy()
    sentiment_predictions = sentiment_validation["category"].map(majority_sentiment)

    results = {
        "split": {"seed": args.seed, "development_train_sentences": len(dev_train), "validation_sentences": len(validation)},
        "aspect_training_prevalence": {column: round(float(prevalence[column]), 4) for column in target_columns},
        "majority_sentiment_by_category": majority_sentiment,
        "frequency_aspect_baseline": aspect_metrics(validation, frequency_predictions),
        "keyword_aspect_baseline": aspect_metrics(validation, keyword_predictions),
        "majority_sentiment_baseline_macro_f1": round(
            f1_score(sentiment_validation["polarity"], sentiment_predictions, average="macro", zero_division=0), 4
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
