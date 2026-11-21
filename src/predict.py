import re,joblib,sys
from src.models import Stats
try:
 from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
 VADER=SentimentIntensityAnalyzer()
except ModuleNotFoundError:
 VADER=None
ASPECT_WORDS = {
    'food': {
        'food', 'meal', 'dish', 'dishes', 'pizza', 'pasta', 'steak', 'burger', 'meat', 'chicken',
        'fish', 'seafood', 'salmon', 'soup', 'salad', 'bread', 'dessert', 'desserts', 'cake',
        'drink', 'drinks', 'wine', 'beer', 'beverage', 'coffee', 'tea', 'menu', 'taste',
        'flavor', 'flavour', 'portion', 'portions', 'sauce', 'cheese'
    },
    'service': {
        'service', 'staff', 'waiter', 'waitress', 'server', 'servers', 'host', 'hostess',
        'bartender', 'manager', 'management', 'delivery', 'service'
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
POSITIVE = {'excellent', 'great', 'good', 'amazing', 'delicious', 'friendly', 'fast', 'quick', 'wonderful', 'perfect', 'best', 'love', 'pleasant', 'tasty', 'fresh'}
NEGATIVE = {'slow', 'bad', 'poor', 'terrible', 'awful', 'rude', 'cold', 'expensive', 'cheap', 'dirty', 'worst', 'disappointing', 'late', 'salty', 'overpriced', 'horrible'}

def load(path='artifacts/fixfirst_model.joblib'):
    setattr(sys.modules['__main__'], 'Stats', Stats)
    return joblib.load(path)

def clear_clause_sentiment(sentence, category):
    """Return a high-confidence local polarity, otherwise None."""
    clauses = re.split(r'\b(?:but|however|although|though|yet|while)\b', sentence.lower())
    for clause in clauses:
        words = set(re.findall(r'\b\w+\b', clause))
        if words & ASPECT_WORDS.get(category, set()):
            if re.search(r'\b(?:not|no|never)\s+(?:very\s+)?(?:good|great|excellent|best|pleasant|delicious|tasty)\b', clause):
                return 'negative'
            if words & NEGATIVE:
                return 'negative'
            if words & POSITIVE:
                return 'positive'
    return None

def local_clause(sentence, category):
    """Return the contrast clause that specifically names the category."""
    clauses = re.split(r'\b(?:but|however|although|though|yet|while)\b', sentence.lower())
    if len(clauses) > 1:
        for clause in clauses:
            if set(re.findall(r'\b\w+\b', clause)) & ASPECT_WORDS.get(category, set()):
                return clause
        # If sentence has contrast clauses but category is not explicitly in any one clause, return None
        return None
    return sentence

def general_sentiment(sentence, category):
    # First check explicit lexical rule with negation support
    rule_sentiment = clear_clause_sentiment(sentence, category)
    if rule_sentiment:
        return rule_sentiment
    
    clause = local_clause(sentence, category)
    if clause and VADER:
        score = VADER.polarity_scores(clause)['compound']
        if score >= 0.25:
            return 'positive'
        if score <= -0.25:
            return 'negative'
    return None
def predict_text(text,bundle=None):
 b=bundle or load();out=[]
 for s in [x.strip() for x in re.split(r'(?<=[.!?])\s+',text) if x.strip()]:
  for c,flag in zip(b['categories'],b['aspect_model'].predict([s])[0]):
   if flag:
    sentiment=general_sentiment(s,c) or b['sentiment_models'][c].predict([s])[0]
    out.append({'sentence':s,'category':c,'sentiment':sentiment})
 return out
