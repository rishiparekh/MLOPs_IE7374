"""Train the ticket classifier and save it to model/ticket_model.pkl.

    cd src
    python train.py
"""
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline

from data import LABELS, load_tickets

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"


def main():
    train, test = load_tickets()

    # TF-IDF turns each ticket into a vector of word weights, logistic regression
    # then learns which words point at which queue. Putting both in one Pipeline
    # means the saved file takes raw text, so the API doesn't need any prep code.
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), lowercase=True),
        LogisticRegression(max_iter=1000, C=10, random_state=42),
    )
    model.fit(train["text"], train["label"])

    acc = accuracy_score(test["label"], model.predict(test["text"]))
    print(f"test accuracy on {len(test)} held-out tickets: {acc:.3f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "ticket_model.pkl")
    meta = {"labels": LABELS, "test_accuracy": round(acc, 3), "n_train": len(train)}
    (MODEL_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2))
    print("saved to", MODEL_DIR)


if __name__ == "__main__":
    main()
