import unittest
from src.data import CATEGORIES, CATEGORY_COLUMNS, normalise_whitespace
from src.predict import load, predict_text, split_into_clauses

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

if __name__ == "__main__":
    unittest.main()
