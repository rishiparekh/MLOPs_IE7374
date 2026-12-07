"""Load the saved model and classify tickets."""
import json
from pathlib import Path

import joblib

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"

_model = None
_meta = None


def load():
    """Load the model from disk (only the first time it is called)."""
    global _model, _meta
    if _model is None:
        path = MODEL_DIR / "ticket_model.pkl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found, run `python train.py` first")
        _model = joblib.load(path)
        _meta = json.loads((MODEL_DIR / "model_meta.json").read_text())
    return _model


def predict_tickets(texts):
    """List of ticket texts in, list of {category, confidence, scores} out."""
    model = load()
    probs = model.predict_proba(texts)
    results = []
    for row in probs:
        scores = {label: round(float(p), 4) for label, p in zip(model.classes_, row)}
        best = max(scores, key=scores.get)
        results.append({"category": best, "confidence": scores[best], "scores": scores})
    return results


def predict_ticket(text):
    return predict_tickets([text])[0]


def model_info():
    load()
    return {
        "model": "tfidf + logistic regression",
        "labels": _meta["labels"],
        "test_accuracy": _meta["test_accuracy"],
        "n_train": _meta["n_train"],
    }


if __name__ == "__main__":
    print(predict_ticket("The VPN drops every ten minutes when I work from home"))
