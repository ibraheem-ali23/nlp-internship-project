"""
preprocessing.py
----------------
Text cleaning and preprocessing utilities for the sentiment analysis task.

Pipeline:
    1. Lowercase, remove HTML tags / URLs
    2. Expand negated contractions ("didn't work" -> "did not work")
    3. Remove digits and punctuation (clause boundaries are kept until step 4)
    4. Attach each negation to the next content word ("not good" -> "NOT_good")
    5. Remove stopwords
    6. (Optional) Lemmatize

Why negation gets its own step: NLTK's English stopword list contains "not",
"no" and "nor", so plain stopword removal turns "not good" into "good" and
flips the sentiment of the phrase before the vectorizer ever sees it.
"""

import re
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

NEGATION_PREFIX = "NOT_"
NEGATION_WORDS = frozenset({"not", "no", "nor", "never", "neither", "without", "cannot"})


def ensure_nltk_resources() -> None:
    """Download required NLTK resources if they are not already present."""
    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet.zip": "wordnet",  # NLTK keeps this corpus zipped
    }
    for path, name in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>")
_APOSTROPHE_RE = re.compile(r"[\u2018\u2019\u02bc`]")
_NOT_ONLY_RE = re.compile(r"\bnot (?:only|just)\b")
_CLAUSE_END_RE = re.compile(r"[.,;:!?()\[\]\"]+")
_NON_ALPHA_RE = re.compile(r"[^a-z|\s]")

# "won't" and "can't" are irregular; every other "n't" contraction is stem + "not".
# The second pattern covers the common spellings without an apostrophe ("didnt").
_IRREGULAR_CONTRACTIONS = ((re.compile(r"\bwon't\b"), "will not"), (re.compile(r"\bcan't\b"), "can not"))
_CONTRACTION_RE = re.compile(r"n't\b")
_BARE_CONTRACTION_RE = re.compile(
    r"\b(do|does|did|is|are|was|were|has|have|had|could|would|should)nt\b"
)


def expand_negations(text: str) -> str:
    """Rewrite negated contractions in lower-cased text so the negation is a separate word."""
    text = _APOSTROPHE_RE.sub("'", text)
    for pattern, replacement in _IRREGULAR_CONTRACTIONS:
        text = pattern.sub(replacement, text)
    text = _CONTRACTION_RE.sub(" not", text)
    return _BARE_CONTRACTION_RE.sub(r"\1 not", text)


class TextCleaner:
    """Encapsulates the full text-cleaning pipeline as a reusable object."""

    def __init__(self, use_lemmatization: bool = True, language: str = "english"):
        ensure_nltk_resources()
        self.use_lemmatization = use_lemmatization
        self.stop_words = set(stopwords.words(language)) - NEGATION_WORDS
        self.lemmatizer = WordNetLemmatizer() if use_lemmatization else None

    def clean(self, text: str) -> str:
        """Run the full cleaning pipeline on a single string and return cleaned text."""
        text = text.lower()
        text = _URL_RE.sub(" ", text)
        text = _HTML_RE.sub(" | ", text)
        text = expand_negations(text)
        text = _NOT_ONLY_RE.sub(" ", text)  # "not only good" is not a negation of "good"
        text = _CLAUSE_END_RE.sub(" | ", text)
        text = _NON_ALPHA_RE.sub(" ", text)
        return " ".join(self._filter_tokens(text.split()))

    def _filter_tokens(self, tokens: List[str]) -> List[str]:
        """Drop stopwords, lemmatize, and mark the content word that follows a negation."""
        cleaned: List[str] = []
        negated = False
        for token in [*tokens, "|"]:
            if token == "|":  # a negation never crosses a clause boundary
                if negated:
                    cleaned.append("not")
                negated = False
            elif token in NEGATION_WORDS:
                negated = True
            elif token not in self.stop_words and len(token) > 1:
                word = self.lemmatizer.lemmatize(token) if self.use_lemmatization else token
                cleaned.append(NEGATION_PREFIX + word if negated else word)
                negated = False
        return cleaned

    def clean_batch(self, texts: List[str]) -> List[str]:
        return [self.clean(t) for t in texts]


if __name__ == "__main__":
    cleaner = TextCleaner()
    for sample in (
        "This PRODUCT is <b>absolutely</b> amazing!! Visit http://example.com for more info.",
        "It didn't work and the support was not good.",
    ):
        print("Original:", sample)
        print("Cleaned :", cleaner.clean(sample))
