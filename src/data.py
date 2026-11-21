"""Parse and audit SemEval 2014 restaurant aspect-category XML data.

Run from the repository root:
    python -m src.data

The parser deliberately retains the original text, IDs, labels, and category
polarities in separate columns.  Only text will later be passed to a model.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any


CATEGORIES = ("food", "service", "price", "ambience", "anecdotes/miscellaneous")
CATEGORY_COLUMNS = {
    "food": "aspect_food",
    "service": "aspect_service",
    "price": "aspect_price",
    "ambience": "aspect_ambience",
    "anecdotes/miscellaneous": "aspect_miscellaneous",
}
POLARITIES = ("positive", "negative", "neutral", "conflict")


def normalise_whitespace(text: str) -> str:
    """Make spacing consistent without lowercasing or stripping punctuation."""
    return re.sub(r"\s+", " ", text).strip()


def parse_xml(xml_path: Path, split: str) -> list[dict[str, Any]]:
    """Return one structured record per XML sentence."""
    root = ET.parse(xml_path).getroot()
    records: list[dict[str, Any]] = []

    for sentence in root.findall("sentence"):
        text = normalise_whitespace(sentence.findtext("text", default=""))
        labels = []
        category_nodes = sentence.findall("./aspectCategories/aspectCategory")
        for node in category_nodes:
            category = node.get("category")
            polarity = node.get("polarity")
            if category not in CATEGORIES:
                raise ValueError(f"Unexpected category {category!r} in {xml_path}")
            if polarity not in POLARITIES:
                raise ValueError(f"Unexpected polarity {polarity!r} in {xml_path}")
            labels.append({"category": category, "polarity": polarity})

        records.append(
            {
                "sentence_id": sentence.get("id", ""),
                "text": text,
                "split": split,
                "labels": labels,
            }
        )
    return records


def make_aspect_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make one multi-label row per sentence for aspect identification."""
    rows = []
    for record in records:
        mentioned = {label["category"] for label in record["labels"]}
        row = {
            "sentence_id": record["sentence_id"],
            "text": record["text"],
            "split": record["split"],
        }
        row.update({column: int(category in mentioned) for category, column in CATEGORY_COLUMNS.items()})
        rows.append(row)
    return rows


def make_sentiment_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Make one row per annotated (sentence, category) pair for sentiment."""
    rows = []
    for record in records:
        for label in record["labels"]:
            rows.append(
                {
                    "sentence_id": record["sentence_id"],
                    "text": record["text"],
                    "split": record["split"],
                    "category": label["category"],
                    "polarity": label["polarity"],
                }
            )
    return rows


def find_exact_duplicates(records: list[dict[str, Any]]) -> dict[str, int]:
    """Report duplicates; do not remove any rows automatically."""
    nonempty_texts = [record["text"] for record in records if record["text"]]
    counts = Counter(nonempty_texts)
    return {
        "duplicate_text_groups": sum(count > 1 for count in counts.values()),
        "records_in_duplicate_text_groups": sum(count for count in counts.values() if count > 1),
    }


def cross_split_duplicate_audit(
    left_records: list[dict[str, Any]], right_records: list[dict[str, Any]]
) -> dict[str, int]:
    """Count exact non-empty text matches across two named splits."""
    left_texts = {record["text"] for record in left_records if record["text"]}
    right_texts = {record["text"] for record in right_records if record["text"]}
    return {"exact_text_matches": len(left_texts & right_texts)}


def audit(records: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [label for record in records for label in record["labels"]]
    categories = Counter(label["category"] for label in labels)
    polarities = Counter(label["polarity"] for label in labels)
    return {
        "sentence_count": len(records),
        "sentences_without_category_labels": sum(not record["labels"] for record in records),
        "empty_text_records": sum(not record["text"] for record in records),
        "category_label_count": len(labels),
        "category_counts": {category: categories[category] for category in CATEGORIES},
        "polarity_counts": {polarity: polarities[polarity] for polarity in POLARITIES},
        "duplicate_text_audit": find_exact_duplicates(records),
    }


def write_csv(rows: list[dict[str, Any]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {destination}")
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse SemEval restaurant XML into audit-ready CSV files.")
    parser.add_argument("--train", type=Path, default=Path("data/raw/Restaurants_Train_v2.xml"))
    parser.add_argument("--test", type=Path, default=Path("data/raw/Restaurants_Test_Gold.xml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    train_records = parse_xml(args.train, "train")
    test_records = parse_xml(args.test, "test")
    all_records = train_records + test_records

    write_csv(make_aspect_rows(all_records), args.output_dir / "aspect_records.csv")
    write_csv(make_sentiment_rows(all_records), args.output_dir / "sentiment_records.csv")
    report = {
        "train": audit(train_records),
        "test": audit(test_records),
        "train_test_duplicate_audit": cross_split_duplicate_audit(train_records, test_records),
    }
    (args.output_dir / "data_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
