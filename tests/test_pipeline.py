import unittest
import pandas as pd
import sklearn
from src.data import CATEGORIES, CATEGORY_COLUMNS, normalise_whitespace
from src.predict import load, predict_text, split_into_clauses
from src.analytics import build_review_level_summary


class AlwaysFoodAspectModel:
    def predict(self, texts):
        return [[1] for _ in texts]


class DummySentimentModel:
    def predict(self, texts):
        return ["positive" for _ in texts]


class TestFixFirstPipeline(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(len(CATEGORIES), 5)
        self.assertIn("food", CATEGORIES)
        self.assertIn("service", CATEGORIES)
        self.assertIn("price", CATEGORIES)
        self.assertIn("ambience", CATEGORIES)
        self.assertIn("anecdotes/miscellaneous", CATEGORIES)

    def test_whitespace_normalisation(self):
        raw = "   The   food    was   amazing!  \n\t "
        cleaned = normalise_whitespace(raw)
        self.assertEqual(cleaned, "The food was amazing!")

    def test_split_into_clauses(self):
        # Conjunction split
        c1 = split_into_clauses("Food was great but service was bad")
        self.assertEqual(len(c1), 2)
        # Comma split
        c2 = split_into_clauses("Food was great, service was bad")
        self.assertEqual(len(c2), 2)
        # Semicolon split
        c3 = split_into_clauses("Food was great; service was bad")
        self.assertEqual(len(c3), 2)
        # Em-dash split
        c4 = split_into_clauses("Food was great — service was bad")
        self.assertEqual(len(c4), 2)

    @unittest.skipUnless(
        sklearn.__version__ == "1.7.2",
        "The checked-in joblib artifact was created with scikit-learn 1.7.2; "
        "run this integration test in the pinned project environment.",
    )
    def test_end_to_end_predictions(self):
        bundle = load()
        
        # 1. Conjunction test
        res1 = predict_text("The food was extraordinary, but the service was painfully slow.", bundle)
        pairs1 = [(p["category"], p["sentiment"]) for p in res1]
        self.assertIn(("food", "positive"), pairs1)
        self.assertIn(("service", "negative"), pairs1)

        # 2. Comma-separated test
        res2 = predict_text("The risotto was heavenly, the waiter was completely inattentive.", bundle)
        pairs2 = [(p["category"], p["sentiment"]) for p in res2]
        self.assertIn(("food", "positive"), pairs2)
        self.assertIn(("service", "negative"), pairs2)

        # 3. Semicolon test
        res3 = predict_text("The pizza was great; the room was terribly dirty.", bundle)
        pairs3 = [(p["category"], p["sentiment"]) for p in res3]
        self.assertIn(("food", "positive"), pairs3)
        self.assertIn(("ambience", "negative"), pairs3)

        # 4. Em-dash test
        res4 = predict_text("Delicious burgers — awful music and noisy crowd.", bundle)
        pairs4 = [(p["category"], p["sentiment"]) for p in res4]
        self.assertIn(("food", "positive"), pairs4)
        self.assertIn(("ambience", "negative"), pairs4)

        # 5. User's exact test review
        res5 = predict_text("Burgers were delicious but ambience was bad", bundle)
        pairs5 = [(p["category"], p["sentiment"]) for p in res5]
        self.assertIn(("food", "positive"), pairs5)
        self.assertIn(("ambience", "negative"), pairs5)

    def test_preserves_repeated_supporting_clauses(self):
        bundle = {
            "aspect_model": AlwaysFoodAspectModel(),
            "sentiment_models": {"food": DummySentimentModel()},
            "categories": ["food"],
        }
        results = predict_text("Food was wonderful. Food was tasty.", bundle)
        self.assertEqual(len(results), 2)
        self.assertEqual([r["category"] for r in results], ["food", "food"])
        self.assertEqual([r["sentiment"] for r in results], ["positive", "positive"])

    def test_empty_review_returns_no_predictions(self):
        self.assertEqual(predict_text("   "), [])
        self.assertEqual(predict_text(None), [])

    def test_review_level_aggregation_deduplicates_clauses_and_external_ids(self):
        predictions = pd.DataFrame({
            "_review_row": [1, 1, 1, 2, 3, 3],
            "review_id": [77, 77, 77, 77, 77, 77],
            "category": ["food", "food", "food", "food", "service", "service"],
            "sentiment": ["positive", "negative", "positive", "positive", "negative", "positive"],
        })
        summary = build_review_level_summary(predictions)
        food = summary[summary["category"] == "food"].iloc[0]
        service = summary[summary["category"] == "service"].iloc[0]
        self.assertEqual(food["total_mentions"], 2)
        self.assertEqual(food["negative_mentions"], 1)
        self.assertEqual(service["total_mentions"], 1)
        self.assertEqual(service["negative_mentions"], 1)

    def test_empty_prediction_summary(self):
        empty = pd.DataFrame(columns=["_review_row", "category", "sentiment"])
        summary = build_review_level_summary(empty)
        self.assertTrue(summary.empty)
        self.assertIn("negative_rate", summary.columns)



    def test_review_level_summary_counts_conflict_as_complaint(self):
        predictions = pd.DataFrame({
            "_review_row": [10, 10, 11],
            "category": ["service", "service", "service"],
            "sentiment": ["positive", "conflict", "neutral"],
        })
        summary = build_review_level_summary(predictions)
        service = summary[summary["category"] == "service"].iloc[0]
        self.assertEqual(service["total_mentions"], 2)
        self.assertEqual(service["negative_mentions"], 1)
        self.assertAlmostEqual(service["negative_rate"], 0.5)

    def test_review_level_summary_rejects_missing_columns(self):
        predictions = pd.DataFrame({
            "_review_row": [1],
            "category": ["food"],
        })
        with self.assertRaises(ValueError):
            build_review_level_summary(predictions)

if __name__ == "__main__":
    unittest.main()
