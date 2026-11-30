"""Flask API in front of the Lab_04 LoRA ticket router.

    POST /predict   {"text": "..."}
                 -> {"category": ..., "confidence": ..., "scores": {...}}
    GET  /health -> liveness, does no model work
    GET  /info   -> what is actually loaded

Run it locally with:  python src/main.py
In the container gunicorn imports `app` from this module instead, so the
__main__ block at the bottom never runs there.
"""
import os

from flask import Flask, jsonify, request

import predict

app = Flask(__name__)

# Load the model at import time rather than on the first request. gunicorn
# imports this module while the container is still starting, so the model load
# happens during startup instead of inside somebody's first request.
predict.load()

MAX_CHARS = 2000


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/info", methods=["GET"])
def info():
    return jsonify(predict.model_info())


@app.route("/predict", methods=["POST"])
def predict_route():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "body must be a JSON object with a 'text' field"}), 400

    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "field 'text' must be a non-empty string"}), 400
    if len(text) > MAX_CHARS:
        # The ticket text goes straight into the prompt, so a huge body is a
        # slow request for everybody else sharing this instance.
        return jsonify({"error": f"field 'text' must be at most {MAX_CHARS} characters"}), 400

    return jsonify(predict.predict_ticket(text.strip()))


if __name__ == "__main__":
    # Development only. The upstream lab ships app.run(debug=True), which turns
    # on the interactive debugger -- handy on a laptop, a remote code execution
    # hole on a public URL. The container runs gunicorn instead of this.
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), debug=False)
