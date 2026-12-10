"""Evaluate the deployed FixFirst prediction pipeline on the reserved test set.

Run from the repository root:
    python -m src.evaluate_end_to_end

This evaluates the complete predict_text() path (including clause splitting,
rule-based sentiment handling, optional VADER, and the trained model fallback).
It is separate from the classifier-only metrics written by src.models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from src.data import CATEGORIES
from src.predict import load, predict_text


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate(
    bundle_path: str | Path = "artifacts/fixfirst_model.joblib",
    aspect_path: str | Path = "data/processed/aspect_records.csv",
    sentiment_path: str | Path = "data/processed/sentiment_records.csv",
    output_dir: str | Path = "artifacts",
) -> dict[str, Any]:
    """Run end-to-end pair evaluation and save metrics plus error examples."""
    bundle = load(str(bundle_path))
    aspect_df = pd.read_csv(aspect_path)
    sentiment_df = pd.read_csv(sentiment_path)

    test_aspects = aspect_df[aspect_df["split"] == "test"].copy()
    test_sentiments = sentiment_df[sentiment_df["split"] == "test"].copy()

    # Gold aspect-sentiment pairs are represented as (sentence_id, category, polarity).
    gold_pairs: set[tuple[str, str, str]] = set(
        test_sentiments[["sentence_id", "category", "polarity"]]
        .astype(str)
        .itertuples(index=False, name=None)
    )

    predicted_pairs: set[tuple[str, str, str]] = set()
    predicted_aspect_pairs: set[tuple[str, str]] = set()
    sentence_text = dict(
        test_aspects[["sentence_id", "text"]]
        .astype(str)
        .itertuples(index=False, name=None)
    )
    error_rows: list[dict[str, str]] = []

    for row in test_aspects.itertuples(index=False):
        sentence_id = str(row.sentence_id)
        text = str(row.text)
        predictions = predict_text(text, bundle)

        for prediction in predictions:
            category = prediction["category"]
            polarity = prediction["sentiment"]
            predicted_pairs.add((sentence_id, category, polarity))
            predicted_aspect_pairs.add((sentence_id, category))

    gold_aspect_pairs = {(sid, category) for sid, category, _ in gold_pairs}

    aspect_tp = len(gold_aspect_pairs & predicted_aspect_pairs)
    aspect_fp = len(predicted_aspect_pairs - gold_aspect_pairs)
    aspect_fn = len(gold_aspect_pairs - predicted_aspect_pairs)

    pair_tp = len(gold_pairs & predicted_pairs)
    pair_fp = len(predicted_pairs - gold_pairs)
    pair_fn = len(gold_pairs - predicted_pairs)

    aspect_metrics = _prf(aspect_tp, aspect_fp, aspect_fn)
    pair_metrics = _prf(pair_tp, pair_fp, pair_fn)

    # Class-wise sentiment pair scores: a true positive requires the correct
    # sentence, aspect, AND polarity. Missing/wrong polarities are penalized.
    sentiment_by_polarity: dict[str, dict[str, float | int]] = {}
    for polarity in ("positive", "negative", "neutral", "conflict"):
        gold_class = {item for item in gold_pairs if item[2] == polarity}
        pred_class = {item for item in predicted_pairs if item[2] == polarity}
        sentiment_by_polarity[polarity] = _prf(
            len(gold_class & pred_class),
            len(pred_class - gold_class),
            len(gold_class - pred_class),
        )

    # Explainable error records. A polarity mismatch can appear as one missing
    # gold pair and one extra predicted pair; retain both sides for inspection.
    for sid, category, polarity in sorted(gold_pairs - predicted_pairs):
        error_rows.append({
            "sentence_id": sid,
            "text": sentence_text.get(sid, ""),
            "category": category,
            "gold_polarity": polarity,
            "predicted_polarity": "",
            "error_type": (
                "aspect_not_detected"
                if not any(p_sid == sid and p_cat == category
                           for p_sid, p_cat, _ in predicted_pairs)
                else "sentiment_mismatch_or_missing_polarity"
            ),
        })

    for sid, category, polarity in sorted(predicted_pairs - gold_pairs):
        gold_for_pair = {
            gold_polarity
            for g_sid, g_category, gold_polarity in gold_pairs
            if g_sid == sid and g_category == category
        }
        error_rows.append({
            "sentence_id": sid,
            "text": sentence_text.get(sid, ""),
            "category": category,
            "gold_polarity": "|".join(sorted(gold_for_pair)),
            "predicted_polarity": polarity,
            "error_type": (
                "extra_aspect_prediction"
                if not gold_for_pair
                else "sentiment_mismatch_or_extra_polarity"
            ),
        })

    # Per-category pair metrics are useful for locating weak aspects.
    per_category: dict[str, dict[str, float | int]] = {}
    for category in CATEGORIES:
        gold_cat = {item for item in gold_pairs if item[1] == category}
        pred_cat = {item for item in predicted_pairs if item[1] == category}
        per_category[category] = _prf(
            len(gold_cat & pred_cat),
            len(pred_cat - gold_cat),
            len(gold_cat - pred_cat),
        )

    result: dict[str, Any] = {
        "evaluation": "end_to_end_sentence_aspect_sentiment_pairs",
        "test_sentence_count": int(len(test_aspects)),
        "gold_aspect_sentiment_pair_count": len(gold_pairs),
        "predicted_aspect_sentiment_pair_count": len(predicted_pairs),
        "aspect_detection_pair_metrics": aspect_metrics,
        "end_to_end_aspect_sentiment_pair_metrics": pair_metrics,
        "end_to_end_pair_f1_by_category": per_category,
        "end_to_end_pair_f1_by_polarity": sentiment_by_polarity,
        "interpretation": (
            "A true positive requires the correct test sentence, aspect "
            "category, and sentiment polarity. This evaluates the deployed "
            "predict_text() path and is not directly comparable to the "
            "classifier-only sentiment macro-F1 in final_metrics.json."
        ),
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "end_to_end_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    error_columns = [
        "sentence_id", "text", "category", "gold_polarity",
        "predicted_polarity", "error_type",
    ]
    pd.DataFrame(error_rows, columns=error_columns).to_csv(
        destination / "end_to_end_error_analysis.csv", index=False
    )
    print(json.dumps(result, indent=2))
    print(f"\nSaved: {destination / 'end_to_end_metrics.json'}")
    print(f"Saved: {destination / 'end_to_end_error_analysis.csv'}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the complete FixFirst prediction pipeline."
    )
    parser.add_argument(
        "--model", type=Path, default=Path("artifacts/fixfirst_model.joblib")
    )
    parser.add_argument(
        "--aspects", type=Path, default=Path("data/processed/aspect_records.csv")
    )
    parser.add_argument(
        "--sentiments", type=Path, default=Path("data/processed/sentiment_records.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    evaluate(args.model, args.aspects, args.sentiments, args.output)


if __name__ == "__main__":
    main()
