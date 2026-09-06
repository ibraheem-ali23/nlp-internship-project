"""
visualize.py
------------
BONUS: Visualize the most frequent words in positive vs negative reviews.

Produces two horizontal bar charts (top-N words per class) saved to
`outputs/top_positive_words.png` and `outputs/top_negative_words.png`.
"""

import os
from collections import Counter
from typing import List

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
import pandas as pd

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def _top_words(texts: List[str], top_n: int = 15) -> List[tuple]:
    counter = Counter()
    for text in texts:
        counter.update(text.split())
    return counter.most_common(top_n)


def plot_top_words(cleaned_texts: List[str], sentiments: List[int], top_n: int = 15,
                    output_dir: str = OUTPUT_DIR) -> None:
    """
    Given cleaned (already preprocessed) texts and their binary sentiment labels,
    plot and save the top-N most frequent words for each class.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame({"text": cleaned_texts, "sentiment": sentiments})

    for label, name, color in [(1, "positive", "seagreen"), (0, "negative", "indianred")]:
        subset_texts = df.loc[df["sentiment"] == label, "text"].tolist()
        top = _top_words(subset_texts, top_n=top_n)
        if not top:
            continue
        words, counts = zip(*top)

        plt.figure(figsize=(8, 6))
        plt.barh(words[::-1], counts[::-1], color=color)
        plt.title(f"Top {top_n} Most Frequent Words — {name.capitalize()} Reviews")
        plt.xlabel("Frequency")
        plt.tight_layout()

        out_path = os.path.join(output_dir, f"top_{name}_words.png")
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"[visualize] Saved chart -> {out_path}")


if __name__ == "__main__":
    # Small smoke test
    demo_texts = ["great amazing love product", "terrible awful bad broken", "amazing great love"]
    demo_labels = [1, 0, 1]
    plot_top_words(demo_texts, demo_labels)
