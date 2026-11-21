import unittest
from src.data import CATEGORIES, CATEGORY_COLUMNS, normalise_whitespace
from src.predict import load, predict_text, clear_clause_sentiment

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

    def test_clear_clause_sentiment(self):
        sentence = "The food was delicious, but the service was terrible."
        food_sent = clear_clause_sentiment(sentence, "food")
        service_sent = clear_clause_sentiment(sentence, "service")
        self.assertEqual(food_sent, "positive")
        self.assertEqual(service_sent, "negative")

    def test_end_to_end_prediction(self):
        bundle = load()
        test_review = "The pasta was delicious, but the waiter was rude and slow."
        preds = predict_text(test_review, bundle)
        
        self.assertGreaterEqual(len(preds), 2)
        cats = {p["category"]: p["sentiment"] for p in preds}
        self.assertIn("food", cats)
        self.assertEqual(cats["food"], "positive")
        self.assertIn("service", cats)
        self.assertEqual(cats["service"], "negative")

if __name__ == "__main__":
    unittest.main()
