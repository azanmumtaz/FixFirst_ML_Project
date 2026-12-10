import re
import joblib
import sys
from src.models import Stats

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER = SentimentIntensityAnalyzer()
except ModuleNotFoundError:
    VADER = None

# General sentiment polarity vocabulary (domain-agnostic valence)
POSITIVE_WORDS = {
    'excellent', 'great', 'good', 'amazing', 'delicious', 'friendly', 'fast', 'quick',
    'wonderful', 'perfect', 'best', 'love', 'pleasant', 'tasty', 'fresh', 'heavenly',
    'nice', 'extraordinary', 'superb', 'exquisite', 'fabulous', 'attentive', 'polite',
    'clean', 'cozy', 'reasonable', 'affordable', 'worth', 'helpful', 'prompt'
}
NEGATIVE_WORDS = {
    'slow', 'bad', 'poor', 'terrible', 'awful', 'rude', 'cold', 'expensive', 'cheap',
    'dirty', 'worst', 'disappointing', 'late', 'salty', 'overpriced', 'horrible',
    'unpleasant', 'inattentive', 'ignored', 'disinterested', 'unhelpful', 'unresponsive',
    'loud', 'noisy', 'tiny', 'small', 'mediocre', 'tasteless', 'bland', 'tough', 'dry'
}

def load(path='artifacts/fixfirst_model.joblib'):
    setattr(sys.modules['__main__'], 'Stats', Stats)
    return joblib.load(path)

def split_into_clauses(text: str) -> list[str]:
    """
    Split text into granular thought units using:
    1. Sentence terminators (. ! ? ; \\n)
    2. Dashes, colons, parentheses (—, --, -, :, ())
    3. Contrastive conjunctions (but, however, although, though, yet, while, whereas, nevertheless)
    4. Commas (,) when separating multi-word phrases
    """
    raw_sentences = [s.strip() for s in re.split(r'[.!?;\n]+', text) if s.strip()]
    conjunction_pattern = r'\b(?:but|however|although|though|yet|while|whereas|nevertheless|nonetheless|despite|except)\b'
    dash_pattern = r'—|--| - |:|\(|\)'
    
    clauses = []
    for s in raw_sentences:
        sub_units = [u.strip(' ,-—:') for u in re.split(f'{conjunction_pattern}|{dash_pattern}', s, flags=re.IGNORECASE) if u.strip(' ,-—:')]
        for sub in sub_units:
            comma_parts = [p.strip(' ,-—:') for p in sub.split(',') if p.strip(' ,-—:')]
            if len(comma_parts) > 1 and all(len(p.split()) >= 2 for p in comma_parts):
                clauses.extend(comma_parts)
            else:
                clauses.append(sub)
    return [c for c in clauses if c]

def clause_sentiment(clause: str, category: str, bundle) -> str:
    """Predict sentiment polarity for a localized thought clause."""
    cl_lower = clause.lower()
    words = set(re.findall(r'\b\w+\b', cl_lower))
    
    # 1. Local negation detection
    if re.search(r'\b(?:not|no|never|hardly|barely)\s+(?:very\s+)?(?:good|great|excellent|best|pleasant|delicious|tasty|fresh|friendly|worth|clean|attentive)\b', cl_lower):
        return 'negative'
        
    # 2. General sentiment valence
    pos_matches = words & POSITIVE_WORDS
    neg_matches = words & NEGATIVE_WORDS
    if neg_matches and not pos_matches:
        return 'negative'
    if pos_matches and not neg_matches:
        return 'positive'
    if pos_matches and neg_matches:
        return 'conflict'
    
    # 3. VADER valence score
    if VADER:
        score = VADER.polarity_scores(clause)['compound']
        if score >= 0.15:
            return 'positive'
        if score <= -0.15:
            return 'negative'
            
    # 4. Machine learning model fallback on the localized clause
    return bundle['sentiment_models'][category].predict([clause])[0]

def predict_text(text: str, bundle=None) -> list[dict[str, str]]:
    """Predict aspect-sentiment pairs for every detected thought clause.

    Repeated category/sentiment pairs are intentionally preserved because
    each clause is useful evidence for the dashboard and complaint excerpts.
    """
    if text is None:
        return []
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return []

    b = bundle or load()
    clauses = split_into_clauses(text)
    out = []

    for clause in clauses:
        aspect_flags = b['aspect_model'].predict([clause])[0]
        detected = [
            cat for cat, flag in zip(b['categories'], aspect_flags) if flag
        ]

        for cat in detected:
            sent = clause_sentiment(clause, cat, b)
            out.append({
                'sentence': text,
                'clause': clause,
                'category': cat,
                'sentiment': sent
            })

    # If clause fragmentation produced no aspect predictions, retry each
    # original sentence as a whole to avoid losing longer-context signals.
    if not out:
        original_sentences = [
            part.strip()
            for part in re.split(r'[.!?\n]+', text)
            if part.strip()
        ]
        for sentence in original_sentences:
            aspect_flags = b['aspect_model'].predict([sentence])[0]
            for cat, flag in zip(b['categories'], aspect_flags):
                if flag:
                    sent = clause_sentiment(sentence, cat, b)
                    out.append({
                        'sentence': text,
                        'clause': sentence,
                        'category': cat,
                        'sentiment': sent
                    })

    return out
