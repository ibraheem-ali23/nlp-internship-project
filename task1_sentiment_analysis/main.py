"""
main.py — Task 1: Sentiment Analysis on Product Reviews (Level 1)
===================================================================
Pipeline:
    1. Load the dataset (real IMDb reviews by default) as a duplicate-free train/test split
    2. Clean text (lowercase, keep negations, remove punctuation/stopwords, lemmatize)
    3. Vectorize with TF-IDF (fitted on the training reviews only)
    4. Train Logistic Regression (primary model)
    5. BONUS: Train Naive Bayes and compare accuracy
    6. BONUS: Visualize most frequent positive/negative words
    7. Write a run record: data source, row counts and test metrics

Usage:
    python main.py                       # real IMDb corpus (downloaded once, ~85 MB)
    python main.py --sample-size 5000    # 5,000 training and 5,000 test reviews from IMDb
    python main.py --dataset sample      # offline smoke test on the bundled fixture
    python main.py --top-n 20            # change how many top words to visualize
"""

import argparse
import json
import os
from typing import Dict

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB

from data_loader import SOURCES, load_train_test
from preprocessing import TextCleaner
from visualize import plot_top_words

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(CURRENT_DIR, "models")
RESULTS_DIR = os.path.join(CURRENT_DIR, "results")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 1: Sentiment Analysis")
    parser.add_argument("--dataset", choices=SOURCES, default="imdb",
                        help="'imdb' for a real evaluation, 'sample' for an offline smoke test.")
    parser.add_argument("--sample-size", type=int, default=None,
                        help="Use only this many IMDb reviews per split (default: all 25,000).")
    parser.add_argument("--allow-fallback", action="store_true",
                        help="Use the bundled sample if IMDb cannot be loaded (recorded in the run record).")
    parser.add_argument("--top-n", type=int, default=15, help="Number of top words to visualize per class.")
    parser.add_argument("--test-size", type=float, default=0.25,
                        help="Test split fraction for the bundled sample (IMDb has an official split).")
    return parser.parse_args()


def evaluate(name: str, model, X_test, y_test) -> Dict[str, float]:
    preds = model.predict(X_test)
    print(f"       {name} accuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, target_names=["negative", "positive"]))
    return {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
    }


def main() -> None:
    args = parse_args()
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("[1/7] Loading dataset...")
    train_df, test_df, info = load_train_test(
        source=args.dataset, sample_size=args.sample_size,
        test_size=args.test_size, allow_fallback=args.allow_fallback,
    )
    print(f"       Source: {info.source} | train: {info.train_rows} | test: {info.test_rows} | "
          f"duplicates removed: {info.duplicates_removed}")
    if info.fallback_reason:
        print(f"       WARNING: IMDb was not available, using the bundled sample ({info.fallback_reason}).")
    if info.source == "sample":
        print("       NOTE: smoke test on template-generated reviews, not a performance estimate.")

    print("[2/7] Cleaning text...")
    cleaner = TextCleaner()
    for part in (train_df, test_df):
        part["clean_review"] = cleaner.clean_batch(part["review"].astype(str).tolist())

    print("[3/7] Vectorizing with TF-IDF...")
    # The cleaner already lower-cased the text; keeping case here preserves the NOT_ marker.
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), lowercase=False)
    X_train = vectorizer.fit_transform(train_df["clean_review"])
    X_test = vectorizer.transform(test_df["clean_review"])
    y_train, y_test = train_df["sentiment"], test_df["sentiment"]

    print("[4/7] Training Logistic Regression...")
    logreg = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    metrics = {"Logistic Regression": evaluate("Logistic Regression", logreg, X_test, y_test)}

    print("[5/7] BONUS: Training Naive Bayes for comparison...")
    nb = MultinomialNB().fit(X_train, y_train)
    metrics["Naive Bayes"] = evaluate("Naive Bayes", nb, X_test, y_test)

    print("\n===== Model Comparison =====")
    for name, scores in metrics.items():
        print(f"{name:<20}: accuracy {scores['accuracy']:.4f} | macro F1 {scores['macro_f1']:.4f}")
    print(f"Best model on this run: {max(metrics, key=lambda name: metrics[name]['accuracy'])}")

    print("[6/7] BONUS: Visualizing most frequent words per class...")
    plot_top_words(train_df["clean_review"].tolist(), y_train.tolist(), top_n=args.top_n)

    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump(logreg, os.path.join(MODEL_DIR, "logreg_model.joblib"))
    joblib.dump(nb, os.path.join(MODEL_DIR, "naive_bayes_model.joblib"))
    print(f"\nSaved models to: {MODEL_DIR}")

    print("[7/7] Writing the run record...")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    # A sub-sampled run gets its own file so it never replaces the full-corpus results.
    suffix = f"_{args.sample_size}" if info.source == "imdb" and args.sample_size else ""
    record_path = os.path.join(RESULTS_DIR, f"metrics_{info.source}{suffix}.json")
    record = {"dataset": info.as_dict(), "is_smoke_test": info.source == "sample", "test_metrics": metrics}
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(f"Saved run record to: {record_path}")
    print("Done.")


if __name__ == "__main__":
    main()
