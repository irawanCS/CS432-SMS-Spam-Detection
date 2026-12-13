import re
from sklearn.feature_extraction.text import TfidfVectorizer

def normalize_text(text):
    return re.sub(r"\s+", " ", str(text).lower()).strip()

def make_vectorizer():
    return TfidfVectorizer(preprocessor=normalize_text, token_pattern=r"(?u)\b\w+\b|[^\w\s]", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
