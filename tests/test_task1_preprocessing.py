"""Task 1: the cleaner must keep the sentiment-critical negations."""

import pytest

from preprocessing import TextCleaner


@pytest.fixture(scope="module")
def cleaner():
    return TextCleaner()


@pytest.mark.parametrize(
    "positive, negative",
    [
        ("This is good", "This is not good"),
        ("The battery works", "The battery doesn't work"),
        ("The battery works", "The battery doesn\u2019t work"),
        ("The battery works", "The battery doesnt work"),
        ("I would recommend it", "I would never recommend it"),
        ("It has value", "It has no value"),
        ("I can use it", "I can't use it"),
        ("It is a very good phone", "It is not a very good phone"),
    ],
)
def test_opposite_reviews_stay_different(cleaner, positive, negative):
    assert cleaner.clean(positive) != cleaner.clean(negative)
    assert "NOT_" in cleaner.clean(negative)
    assert "NOT_" not in cleaner.clean(positive)


def test_negation_is_attached_to_the_next_content_word(cleaner):
    assert cleaner.clean("It is not a very good phone") == "NOT_good phone"


def test_negation_does_not_cross_a_clause_boundary(cleaner):
    assert cleaner.clean("Is it bad? It is not. Great phone") == "bad not great phone"


def test_not_only_is_not_a_negation(cleaner):
    assert cleaner.clean("Not only good but cheap") == "good cheap"


def test_html_urls_digits_and_stopwords_are_removed(cleaner):
    assert cleaner.clean("The <b>BEST</b> 10 phones! See https://example.com/x") == "best phone see"
