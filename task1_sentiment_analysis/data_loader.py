"""
data_loader.py
---------------
Loads review data for the sentiment analysis task and builds a leak-free split.

Two sources:
    * "imdb"   (default) - the real IMDb corpus with its official 25k/25k
                train/test split, via the HuggingFace `datasets` library.
    * "sample" - the bundled, template-generated `data/sample_reviews.csv`.
                It is a smoke-test fixture: it checks that the pipeline runs,
                its scores say nothing about real reviews.

Both sources go through the same de-duplication, so a review can never sit in
the training and the test set at the same time.
"""

import os
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_PATH = os.path.join(CURRENT_DIR, "data", "sample_reviews.csv")
IMDB_DATASET = "stanfordnlp/imdb"
SOURCES = ("imdb", "sample")


@dataclass
class DatasetInfo:
    """Where the data came from and what was removed; stored in every run record."""

    requested_source: str
    source: str
    rows_loaded: int
    duplicates_removed: int
    train_rows: int
    test_rows: int
    fallback_reason: Optional[str] = None

    def as_dict(self) -> Dict:
        return asdict(self)


def load_sample_dataset(path: str = SAMPLE_PATH) -> pd.DataFrame:
    """Load the small bundled CSV fixture (review, sentiment)."""
    df = pd.read_csv(path)
    df["sentiment"] = df["sentiment"].str.lower().map({"positive": 1, "negative": 0})
    return df


def load_imdb(sample_size: Optional[int] = None, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the official IMDb train and test splits, optionally sub-sampled to `sample_size` rows each."""
    from datasets import load_dataset

    parts = []
    for split in ("train", "test"):
        df = load_dataset(IMDB_DATASET, split=split).to_pandas()
        df = df[["text", "label"]].rename(columns={"text": "review", "label": "sentiment"})
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=seed)
        parts.append(df.reset_index(drop=True))
    return parts[0], parts[1]


def _review_key(reviews: pd.Series) -> pd.Series:
    """Comparison key for reviews: case and whitespace differences do not make a review new."""
    return reviews.astype(str).str.lower().str.split().str.join(" ")


def drop_duplicate_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one copy of each review; a text that appears with both labels is dropped entirely."""
    key = _review_key(df["review"])
    has_one_label = df.groupby(key)["sentiment"].transform("nunique") == 1
    return df[has_one_label & ~key.duplicated()].reset_index(drop=True)


def remove_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Return `train_df` without the reviews that also appear in `test_df`."""
    in_test = _review_key(train_df["review"]).isin(set(_review_key(test_df["review"])))
    return train_df[~in_test].reset_index(drop=True)


def assert_no_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    shared = set(_review_key(train_df["review"])) & set(_review_key(test_df["review"]))
    if shared:
        raise AssertionError(f"{len(shared)} review(s) appear in both the training and the test set.")


def train_test_split_df(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified shuffle-split a DataFrame into train/test partitions (keeps class balance)."""
    from sklearn.model_selection import train_test_split as sk_split

    train_df, test_df = sk_split(
        df, test_size=test_size, random_state=seed, stratify=df["sentiment"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def load_train_test(
    source: str = "imdb",
    sample_size: Optional[int] = None,
    test_size: float = 0.25,
    seed: int = 42,
    allow_fallback: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, DatasetInfo]:
    """
    Single entry point used by the rest of the pipeline.

    If IMDb cannot be loaded the run stops, because scores on the bundled sample
    are not a substitute for it. `allow_fallback=True` opts into the sample
    instead, and the reason is written to the returned `DatasetInfo`.
    """
    if source not in SOURCES:
        raise ValueError(f"Unknown source '{source}'. Choose one of {SOURCES}.")

    requested, fallback_reason = source, None
    if source == "imdb":
        try:
            raw_train, raw_test = load_imdb(sample_size=sample_size, seed=seed)
        except Exception as exc:
            if not allow_fallback:
                raise RuntimeError(
                    f"Could not load the IMDb dataset ({exc}). Check the internet connection and "
                    "`pip install datasets`, or use `--dataset sample` for a smoke test."
                ) from exc
            source, fallback_reason = "sample", f"{type(exc).__name__}: {exc}"

    if source == "imdb":
        rows_loaded = len(raw_train) + len(raw_test)
        test_df = drop_duplicate_reviews(raw_test)
        train_df = remove_overlap(drop_duplicate_reviews(raw_train), test_df)
    else:
        raw = load_sample_dataset()
        rows_loaded = len(raw)
        train_df, test_df = train_test_split_df(drop_duplicate_reviews(raw), test_size=test_size, seed=seed)

    assert_no_overlap(train_df, test_df)
    info = DatasetInfo(
        requested_source=requested,
        source=source,
        rows_loaded=rows_loaded,
        duplicates_removed=rows_loaded - len(train_df) - len(test_df),
        train_rows=len(train_df),
        test_rows=len(test_df),
        fallback_reason=fallback_reason,
    )
    return train_df, test_df, info


if __name__ == "__main__":
    train, test, dataset_info = load_train_test(source="sample")
    print(train.head())
    print(dataset_info.as_dict())
