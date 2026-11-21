import re, joblib, sys
from src.models import Stats
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER = SentimentIntensityAnalyzer()
except ModuleNotFoundError:
    VADER = None

ASPECT_WORDS = {
    'food': {
        'food', 'meal', 'dish', 'dishes', 'pizza', 'pasta', 'steak', 'burger', 'meat', 'chicken',
        'fish', 'seafood', 'salmon', 'soup', 'salad', 'bread', 'dessert', 'desserts', 'cake',
        'pastry', 'pastries', 'sandwich', 'sandwiches', 'curry', 'curries', 'drink', 'drinks',
        'wine', 'beer', 'beverage', 'coffee', 'tea', 'menu', 'taste', 'flavor', 'flavour',
        'portion', 'portions', 'sauce', 'cheese', 'rice', 'noodle', 'noodles', 'sushi'
    },
    'service': {
        'service', 'staff', 'waiter', 'waitress', 'server', 'servers', 'host', 'hostess',
        'bartender', 'manager', 'management', 'delivery', 'wait', 'waited', 'waiting'
    },
    'price': {
        'price', 'prices', 'cost', 'expensive', 'cheap', 'value', 'priced', 'pricing',
        'bill', 'charge', 'charges', 'money', 'dollar', 'dollars', 'overpriced', 'affordable'
    },
    'ambience': {
        'ambience', 'atmosphere', 'decor', 'music', 'room', 'place', 'environment',
        'lighting', 'noise', 'noisy', 'loud', 'vibe', 'seating', 'patio', 'space', 'view'
    },
    'anecdotes/miscellaneous': {'restaurant', 'experience', 'visit', 'spot', 'establishment'},
}

POSITIVE = {
    'excellent', 'great', 'good', 'amazing', 'delicious', 'friendly', 'fast', 'quick',
    'wonderful', 'perfect', 'best', 'love', 'pleasant', 'tasty', 'fresh', 'heavenly', 'nice'
}
NEGATIVE = {
    'slow', 'bad', 'poor', 'terrible', 'awful', 'rude', 'cold', 'expensive', 'cheap',
    'dirty', 'worst', 'disappointing', 'late', 'salty', 'overpriced', 'horrible', 'unpleasant'
}

def load(path='artifacts/fixfirst_model.joblib'):
    setattr(sys.modules['__main__'], 'Stats', Stats)
    return joblib.load(path)

def stem_word(w: str) -> set[str]:
    """Return common English base stems for singular/plural variations."""
    w = w.lower()
    stems = {w}
    if w.endswith('ies') and len(w) > 4:
        stems.add(w[:-3] + 'y')      # pastries -> pastry, berries -> berry
    if w.endswith('es') and len(w) > 3:
        stems.add(w[:-2])           # sandwiches -> sandwich, dishes -> dish
        stems.add(w[:-1])           # tastes -> taste, sauces -> sauce
    if w.endswith('s') and len(w) > 3:
        stems.add(w[:-1])           # burgers -> burger, steaks -> steak
    return stems

def match_aspect(words: set[str], category: str) -> bool:
    """Check if any token (or its stemmed root) belongs to the category lexicon."""
    target_words = ASPECT_WORDS.get(category, set())
    for w in words:
        if stem_word(w) & target_words:
            return True
    return False

def local_clause(sentence: str, category: str, bundle=None) -> str | None:
    """Isolate the specific contrast clause that discusses the category."""
    clauses = re.split(r'\b(?:but|however|although|though|yet|while)\b', sentence.lower())
    if len(clauses) > 1:
        # Check via stem-aware keyword matching
        for clause in clauses:
            words = set(re.findall(r'\b\w+\b', clause))
            if match_aspect(words, category):
                return clause.strip()
        # Fallback: check if the ML aspect model detects this category in the clause
        if bundle and 'aspect_model' in bundle:
            for clause in clauses:
                preds = [cat for cat, flag in zip(bundle['categories'], bundle['aspect_model'].predict([clause])[0]) if flag]
                if category in preds:
                    return clause.strip()
        return None
    return sentence

def general_sentiment(clause: str, category: str) -> str | None:
    """Predict high-confidence sentiment for a localized clause."""
    if not clause:
        return None
    words = set(re.findall(r'\b\w+\b', clause.lower()))
    
    # Check negation patterns
    if re.search(r'\b(?:not|no|never)\s+(?:very\s+)?(?:good|great|excellent|best|pleasant|delicious|tasty|fresh|heavenly)\b', clause.lower()):
        return 'negative'
    if words & NEGATIVE:
        return 'negative'
    if words & POSITIVE:
        return 'positive'
    
    # Use VADER on the localized clause
    if VADER:
        score = VADER.polarity_scores(clause)['compound']
        if score >= 0.20:
            return 'positive'
        if score <= -0.20:
            return 'negative'
    return None

def predict_text(text: str, bundle=None) -> list[dict[str, str]]:
    """Predict aspects and localized category sentiments for any input text."""
    b = bundle or load()
    out = []
    for s in [x.strip() for x in re.split(r'(?<=[.!?])\s+', text) if x.strip()]:
        clauses = [c.strip() for c in re.split(r'\b(?:but|however|although|though|yet|while)\b', s) if c.strip()]
        
        # When contrast conjunctions are present, evaluate clauses individually to avoid cross-aspect suppression
        if len(clauses) > 1:
            detected_pairs = []
            for clause in clauses:
                c_words = set(re.findall(r'\b\w+\b', clause.lower()))
                clause_aspects = set()
                for cat in b['categories']:
                    if match_aspect(c_words, cat):
                        clause_aspects.add(cat)
                for cat, flag in zip(b['categories'], b['aspect_model'].predict([clause])[0]):
                    if flag:
                        clause_aspects.add(cat)
                
                for cat in clause_aspects:
                    sent = general_sentiment(clause, cat) or b['sentiment_models'][cat].predict([clause])[0]
                    detected_pairs.append({'sentence': s, 'category': cat, 'sentiment': sent})
            
            if detected_pairs:
                out.extend(detected_pairs)
                continue
        
        # Standard sentence-level prediction
        for c, flag in zip(b['categories'], b['aspect_model'].predict([s])[0]):
            if flag:
                clause = local_clause(s, c, b)
                eval_text = clause if clause else s
                sentiment = general_sentiment(eval_text, c) or b['sentiment_models'][c].predict([eval_text])[0]
                out.append({'sentence': s, 'category': c, 'sentiment': sentiment})
    return out
