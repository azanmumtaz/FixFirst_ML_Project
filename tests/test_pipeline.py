import unittest
from src.data import CATEGORIES, CATEGORY_COLUMNS, normalise_whitespace
from src.predict import load, predict_text, stem_word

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

    def test_stem_word_plurals(self):
        # -ies -> -y
        self.assertIn("pastry", stem_word("pastries"))
        self.assertIn("curry", stem_word("curries"))
        # -es -> base
        self.assertIn("sandwich", stem_word("sandwiches"))
        self.assertIn("dish", stem_word("dishes"))
        # -s -> base
        self.assertIn("burger", stem_word("burgers"))
        self.assertIn("steak", stem_word("steaks"))

    def test_end_to_end_contrast_and_plurals(self):
        bundle = load()
        
        # Test 1: Standard contrast review
        res1 = predict_text("The food was delicious, but the service was terrible.", bundle)
        cats1 = {p["category"]: p["sentiment"] for p in res1}
        self.assertEqual(cats1.get("food"), "positive")
        self.assertEqual(cats1.get("service"), "negative")

        # Test 2: Plural ending in -ies (pastries)
        res2 = predict_text("The pastries were heavenly, but the waiter was rude.", bundle)
        cats2 = {p["category"]: p["sentiment"] for p in res2}
        self.assertEqual(cats2.get("food"), "positive")
        self.assertEqual(cats2.get("service"), "negative")

        # Test 3: Plural ending in -es (sandwiches)
        res3 = predict_text("The sandwiches were fresh, but the ambience was bad.", bundle)
        cats3 = {p["category"]: p["sentiment"] for p in res3}
        self.assertEqual(cats3.get("food"), "positive")
        self.assertEqual(cats3.get("ambience"), "negative")

if __name__ == "__main__":
    unittest.main()
