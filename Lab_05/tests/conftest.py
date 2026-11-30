"""Test setup: put src/ on the import path and stub the model by default.

main.py calls predict.load() at import time, which pulls in a 135M-parameter
model. That is far too slow for the tests that only check routing and input
validation, so the fixture below replaces load() and predict_ticket() with
stubs *before* main is imported. The one test that wants the real model asks
for it explicitly (see tests/test_predict.py).
"""
import sys
from pathlib import Path

import pytest

LAB_05 = Path(__file__).resolve().parent.parent
SRC = LAB_05 / "src"
sys.path.insert(0, str(SRC))

FAKE_RESULT = {
    "category": "email",
    "confidence": 0.91,
    "scores": {
        "account_access": 0.02,
        "network": 0.03,
        "hardware": 0.02,
        "software": 0.02,
        "email": 0.91,
    },
}


@pytest.fixture
def client(monkeypatch):
    """A Flask test client whose model is a stub."""
    import predict

    monkeypatch.setattr(predict, "load", lambda *a, **k: (None, None, None))
    monkeypatch.setattr(predict, "predict_ticket", lambda text: dict(FAKE_RESULT))
    monkeypatch.setattr(
        predict,
        "model_info",
        lambda: {"base_model": "stub", "adapter": "stub.pt", "adapter_mb": 0.0,
                 "rank": 8, "test_accuracy": 0.9, "labels": list(FAKE_RESULT["scores"])},
    )

    sys.modules.pop("main", None)  # re-import so the stubs are in place
    import main

    main.app.config["TESTING"] = True
    with main.app.test_client() as c:
        yield c
