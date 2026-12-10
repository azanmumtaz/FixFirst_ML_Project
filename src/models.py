from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC

from src.data import CATEGORIES, CATEGORY_COLUMNS


class Stats(BaseEstimator, TransformerMixin):
    """Extract the five non-negative lexical/statistical features used by FixFirst."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = [
            [
                len(text.split()),
                len(text),
                len(re.findall(r"\b(not|no|never|without)\b", text.lower())),
                text.count("!"),
                text.count("?"),
            ]
            for text in X
        ]
        return sparse.csr_matrix(rows, dtype=float)


def feat():
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                max_features=25000,
            ),
        ),
        (
            "stats",
            Pipeline([
                ("extract", Stats()),
                ("scale", MaxAbsScaler()),
            ]),
        ),
    ])


def est(name: str):
    if name == "naive_bayes":
        return MultinomialNB(alpha=0.5)

    if name == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=5000,
            tol=1e-3,
            class_weight="balanced",
            random_state=42,
        )

    if name == "linear_svm":
        return LinearSVC(
            C=1.0,
            max_iter=10000,
            dual="auto",
            tol=1e-3,
            class_weight="balanced",
            random_state=42,
        )

    raise ValueError(f"Unknown model name: {name}")


def aspect(name: str):
    return Pipeline([
        ("features", feat()),
        ("model", OneVsRestClassifier(est(name))),
    ])


def sentiment(name: str):
    return Pipeline([
        ("features", feat()),
        ("model", est(name)),
    ])


def _rounded(value: float) -> float:
    return round(float(value), 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    aspect_data = pd.read_csv("data/processed/aspect_records.csv")
    sentiment_data = pd.read_csv("data/processed/sentiment_records.csv")

    train = aspect_data[aspect_data.split == "train"].copy()
    test = aspect_data[aspect_data.split == "test"].copy()

    overlap = set(train.text) & set(test.text)
    train = train[~train.text.isin(overlap)].copy()

    train_ids = set(train.sentence_id)
    train_sentiments = sentiment_data[
        (sentiment_data.split == "train")
        & sentiment_data.sentence_id.isin(train_ids)
    ]
    test_sentiments = sentiment_data[sentiment_data.split == "test"]

    target_columns = list(CATEGORY_COLUMNS.values())
    model_names = ["naive_bayes", "logistic_regression", "linear_svm"]
    folds = GroupKFold(n_splits=3)

    # Keep full precision for model selection. Round only for presentation.
    raw_scores = {}
    for name in model_names:
        aspect_fold_scores = []
        sentiment_fold_scores = []

        for train_indices, validation_indices in folds.split(
            train, groups=train.text
        ):
            fold_train = train.iloc[train_indices]
            fold_validation = train.iloc[validation_indices]

            aspect_model = aspect(name).fit(
                fold_train.text, fold_train[target_columns]
            )
            aspect_fold_scores.append(
                f1_score(
                    fold_validation[target_columns],
                    aspect_model.predict(fold_validation.text),
                    average="macro",
                    zero_division=0,
                )
            )

            fold_train_ids = set(fold_train.sentence_id)
            fold_validation_ids = set(fold_validation.sentence_id)

            for category in CATEGORIES:
                category_train = train_sentiments[
                    (train_sentiments.category == category)
                    & train_sentiments.sentence_id.isin(fold_train_ids)
                ]
                category_validation = train_sentiments[
                    (train_sentiments.category == category)
                    & train_sentiments.sentence_id.isin(fold_validation_ids)
                ]

                sentiment_model = sentiment(name).fit(
                    category_train.text, category_train.polarity
                )
                sentiment_fold_scores.append(
                    f1_score(
                        category_validation.polarity,
                        sentiment_model.predict(category_validation.text),
                        average="macro",
                        zero_division=0,
                    )
                )

        aspect_mean = float(np.mean(aspect_fold_scores))
        sentiment_mean = float(np.mean(sentiment_fold_scores))
        raw_scores[name] = {
            "aspect_macro_f1": aspect_mean,
            "sentiment_macro_f1": sentiment_mean,
            "mean": (aspect_mean + sentiment_mean) / 2,
            "aspect_fold_scores": [float(x) for x in aspect_fold_scores],
            "sentiment_fold_scores": [float(x) for x in sentiment_fold_scores],
        }

    selected_model = max(model_names, key=lambda name: raw_scores[name]["mean"])

    cross_validation_report = {}
    for name, values in raw_scores.items():
        cross_validation_report[name] = {
            "aspect_macro_f1": _rounded(values["aspect_macro_f1"]),
            "aspect_macro_f1_std": _rounded(
                np.std(values["aspect_fold_scores"], ddof=1)
            ),
            "aspect_fold_scores": [
                _rounded(value) for value in values["aspect_fold_scores"]
            ],
            "sentiment_macro_f1": _rounded(values["sentiment_macro_f1"]),
            "sentiment_macro_f1_std": _rounded(
                np.std(values["sentiment_fold_scores"], ddof=1)
            ),
            "sentiment_fold_scores": [
                _rounded(value) for value in values["sentiment_fold_scores"]
            ],
            "mean": _rounded(values["mean"]),
        }

    # Refit the selected model on all eligible training records.
    aspect_model = aspect(selected_model).fit(
        train.text, train[target_columns]
    )
    aspect_predictions = aspect_model.predict(test.text)

    _, _, category_f1, _ = precision_recall_fscore_support(
        test[target_columns],
        aspect_predictions,
        average=None,
        zero_division=0,
    )

    sentiment_models = {}
    sentiment_test_scores = {}
    for category in CATEGORIES:
        category_train = train_sentiments[
            train_sentiments.category == category
        ]
        category_test = test_sentiments[
            test_sentiments.category == category
        ]

        sentiment_model = sentiment(selected_model).fit(
            category_train.text, category_train.polarity
        )
        sentiment_models[category] = sentiment_model
        sentiment_test_scores[category] = _rounded(
            f1_score(
                category_test.polarity,
                sentiment_model.predict(category_test.text),
                average="macro",
                zero_division=0,
            )
        )

    result = {
        "overlap_training_records_removed": int(
            len(aspect_data[aspect_data.split == "train"]) - len(train)
        ),
        "cross_validation": cross_validation_report,
        "selected_model": selected_model,
        "test_aspect_micro_f1": _rounded(
            f1_score(
                test[target_columns],
                aspect_predictions,
                average="micro",
                zero_division=0,
            )
        ),
        "test_aspect_macro_f1": _rounded(
            f1_score(
                test[target_columns],
                aspect_predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "test_aspect_per_category_f1": {
            category: _rounded(category_f1[index])
            for index, category in enumerate(CATEGORIES)
        },
        "test_sentiment_macro_f1_by_category": sentiment_test_scores,
        "model_selection_note": (
            "The selected model is chosen using unrounded cross-validation "
            "means; displayed metrics are rounded to four decimal places."
        ),
    }

    joblib.dump(
        {
            "aspect_model": aspect_model,
            "sentiment_models": sentiment_models,
            "categories": CATEGORIES,
            "selected_model": selected_model,
        },
        args.output / "fixfirst_model.joblib",
    )
    (args.output / "final_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
