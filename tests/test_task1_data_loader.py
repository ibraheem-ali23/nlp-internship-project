"""Task 1: no review may cross the train/test boundary, and fallbacks must be explicit."""

import pandas as pd
import pytest

import data_loader


def _reviews(*rows):
    return pd.DataFrame(rows, columns=["review", "sentiment"])


def test_bundled_sample_has_no_train_test_overlap():
    train, test, info = data_loader.load_train_test(source="sample")
    data_loader.assert_no_overlap(train, test)
    assert info.source == "sample"
    assert info.rows_loaded == 220
    assert info.duplicates_removed == 35
    assert info.train_rows + info.test_rows == 185


def test_duplicates_ignore_case_and_whitespace_and_drop_conflicting_labels():
    df = _reviews(("Great phone", 1), ("great   PHONE", 1), ("Meh", 0), ("Meh", 1))
    assert data_loader.drop_duplicate_reviews(df)["review"].tolist() == ["Great phone"]


def test_imdb_reviews_shared_with_the_test_split_leave_training(monkeypatch):
    train = _reviews(("only in train", 1), ("in both", 0), ("another one", 0))
    test = _reviews(("In both", 0), ("only in test", 1))
    monkeypatch.setattr(data_loader, "load_imdb", lambda **_: (train, test))

    clean_train, clean_test, info = data_loader.load_train_test(source="imdb")

    assert clean_train["review"].tolist() == ["only in train", "another one"]
    assert len(clean_test) == 2
    assert info.duplicates_removed == 1


def test_overlap_check_raises():
    with pytest.raises(AssertionError):
        data_loader.assert_no_overlap(_reviews(("same", 1)), _reviews(("Same", 1)))


def test_missing_imdb_stops_the_run_unless_fallback_is_allowed(monkeypatch):
    def unavailable(**_):
        raise ConnectionError("offline")

    monkeypatch.setattr(data_loader, "load_imdb", unavailable)
    with pytest.raises(RuntimeError, match="IMDb"):
        data_loader.load_train_test(source="imdb")

    _, _, info = data_loader.load_train_test(source="imdb", allow_fallback=True)
    assert (info.requested_source, info.source) == ("imdb", "sample")
    assert "offline" in info.fallback_reason
