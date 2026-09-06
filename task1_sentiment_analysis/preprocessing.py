"""
preprocessing.py
----------------
Text cleaning and preprocessing utilities for the sentiment analysis task.

Pipeline:
    1. Lowercase
    2. Remove HTML tags / URLs
    3. Remove punctuation & digits
    4. Tokenize
    5. Remove stopwords
    6. (Optional) Lemmatize
"""

import re
import string
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def ensure_nltk_resources() -> None:
    """Download required NLTK resources if they are not already present."""
    resources = {
        "tokenizers/punkt": "punkt",
        "tokenizers/punkt_tab": "punkt_tab",
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for path, name in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]")


class TextCleaner:
    """Encapsulates the full text-cleaning pipeline as a reusable object."""

    def __init__(self, use_lemmatization: bool = True, language: str = "english"):
        ensure_nltk_resources()
        self.use_lemmatization = use_lemmatization
        self.stop_words = set(stopwords.words(language))
        self.lemmatizer = WordNetLemmatizer() if use_lemmatization else None

    def clean(self, text: str) -> str:
        """Run the full cleaning pipeline on a single string and return cleaned text."""
        text = text.lower()
        text = _URL_RE.sub(" ", text)
        text = _HTML_RE.sub(" ", text)
        text = _NON_ALPHA_RE.sub(" ", text)
        text = text.translate(str.maketrans("", "", string.punctuation))

        tokens = self._safe_tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]

        if self.use_lemmatization:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens)

    @staticmethod
    def _safe_tokenize(text: str) -> List[str]:
        try:
            return word_tokenize(text)
        except LookupError:
            # Fallback if punkt isn't available for some reason
            return text.split()

    def clean_batch(self, texts: List[str]) -> List[str]:
        return [self.clean(t) for t in texts]


if __name__ == "__main__":
    cleaner = TextCleaner()
    sample = "This PRODUCT is <b>absolutely</b> amazing!! Visit http://example.com for more info."
    print("Original:", sample)
    print("Cleaned :", cleaner.clean(sample))
