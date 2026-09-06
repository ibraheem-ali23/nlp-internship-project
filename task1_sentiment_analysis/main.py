"""
main.py — Task 1: Sentiment Analysis on Product Reviews (Level 1)
===================================================================
Pipeline:
    1. Load dataset (bundled sample by default, or full IMDb with --full)
    2. Clean text (lowercase, remove punctuation/stopwords, lemmatize)
    3. Vectorize with TF-IDF
    4. Train Logistic Regression (primary model)
    5. BONUS: Train Naive Bayes and compare accuracy
    6. BONUS: Visualize most frequent positive/negative words

Usage:
    python main.py                # quick run on bundled sample data
    python main.py --full         # use the full IMDb dataset (needs `datasets` + internet)
    python main.py --top-n 20     # change how many top words to visualize
"""

import argparse
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import MultinomialNB

from data_loader import load_dataset_df, train_test_split_df
from preprocessing import TextCleaner
from visualize import plot_top_words

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 1: Sentiment Analysis")
    parser.add_argument("--full", action="store_true", help="Use the full IMDb dataset instead of the bundled sample.")
    parser.add_argument("--sample-size", type=int, default=5000, help="Rows to sample from full IMDb dataset.")
    parser.add_argument("--top-n", type=int, default=15, help="Number of top words to visualize per class.")
    parser.add_argument("--test-size", type=float, default=0.25, help="Test split fraction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("[1/6] Loading dataset...")
    df = load_dataset_df(use_full_dataset=args.full, sample_size=args.sample_size)
    print(f"       Loaded {len(df)} rows. Class balance:\n{df['sentiment'].value_counts()}")

    print("[2/6] Cleaning text...")
    cleaner = TextCleaner()
    df["clean_review"] = cleaner.clean_batch(df["review"].astype(str).tolist())

    train_df, test_df = train_test_split_df(df, test_size=args.test_size)

    print("[3/6] Vectorizing with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_df["clean_review"])
    X_test = vectorizer.transform(test_df["clean_review"])
    y_train, y_test = train_df["sentiment"], test_df["sentiment"]

    print("[4/6] Training Logistic Regression...")
    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(X_train, y_train)
    logreg_preds = logreg.predict(X_test)
    logreg_acc = accuracy_score(y_test, logreg_preds)
    print(f"       Logistic Regression accuracy: {logreg_acc:.4f}")
    print(classification_report(y_test, logreg_preds, target_names=["negative", "positive"]))

    print("[5/6] BONUS: Training Naive Bayes for comparison...")
    nb = MultinomialNB()
    nb.fit(X_train, y_train)
    nb_preds = nb.predict(X_test)
    nb_acc = accuracy_score(y_test, nb_preds)
    print(f"       Naive Bayes accuracy: {nb_acc:.4f}")
    print(classification_report(y_test, nb_preds, target_names=["negative", "positive"]))

    print("\n===== Model Comparison =====")
    winner = "Logistic Regression" if logreg_acc >= nb_acc else "Naive Bayes"
    print(f"Logistic Regression: {logreg_acc:.4f}")
    print(f"Naive Bayes        : {nb_acc:.4f}")
    print(f"Best model on this run: {winner}")

    print("[6/6] BONUS: Visualizing most frequent words per class...")
    plot_top_words(df["clean_review"].tolist(), df["sentiment"].tolist(), top_n=args.top_n)

    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump(logreg, os.path.join(MODEL_DIR, "logreg_model.joblib"))
    joblib.dump(nb, os.path.join(MODEL_DIR, "naive_bayes_model.joblib"))
    print(f"\nSaved models to: {MODEL_DIR}")
    print("Done.")


if __name__ == "__main__":
    main()
