"""
data_loader.py
---------------
Loads review data for the sentiment analysis task.

By default it loads the small, bundled `data/sample_reviews.csv` file so the
project runs immediately with zero external downloads. Pass
`use_full_dataset=True` to instead stream the real IMDb dataset via the
HuggingFace `datasets` library (requires internet + `pip install datasets`).
"""

import os
from typing import Tuple

import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_PATH = os.path.join(CURRENT_DIR, "data", "sample_reviews.csv")


def load_sample_dataset(path: str = SAMPLE_PATH) -> pd.DataFrame:
    """Load the small bundled CSV dataset (review, sentiment)."""
    df = pd.read_csv(path)
    df["sentiment"] = df["sentiment"].str.lower().map({"positive": 1, "negative": 0})
    return df


def load_full_imdb(sample_size: int = 5000) -> pd.DataFrame:
    """
    Load the real IMDb dataset via HuggingFace `datasets`.
    Falls back to the bundled sample if the library / internet is unavailable.
    """
    try:
        from datasets import load_dataset

        ds = load_dataset("imdb", split="train")
        df = ds.to_pandas()[["text", "label"]].rename(
            columns={"text": "review", "label": "sentiment"}
        )
        if sample_size:
            df = df.sample(n=min(sample_size, len(df)), random_state=42).reset_index(drop=True)
        return df
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"[data_loader] Could not load full IMDb dataset ({exc}). "
              f"Falling back to bundled sample dataset.")
        return load_sample_dataset()


def load_dataset_df(use_full_dataset: bool = False, sample_size: int = 5000) -> pd.DataFrame:
    """Single entry point used by the rest of the pipeline."""
    if use_full_dataset:
        return load_full_imdb(sample_size=sample_size)
    return load_sample_dataset()


def train_test_split_df(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified shuffle-split a DataFrame into train/test partitions (keeps class balance)."""
    from sklearn.model_selection import train_test_split as sk_split

    train_df, test_df = sk_split(
        df, test_size=test_size, random_state=seed, stratify=df["sentiment"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


if __name__ == "__main__":
    data = load_dataset_df()
    print(data.head())
    print("Class balance:\n", data["sentiment"].value_counts())
