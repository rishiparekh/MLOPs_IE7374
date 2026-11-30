"""The API's contract: status codes, shapes, and what a bad request gets back.

These run against a stubbed model (see conftest.py), so they are fast and they
test the Flask layer only -- routing, JSON parsing, validation, error codes.
Whether the model is any good is Lab_04's question, not this one's.
"""
import pytest

from conftest import FAKE_RESULT


def test_health_is_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json() == {"status": "ok"}


def test_info_reports_the_loaded_adapter(client):
    r = client.get("/info")
    assert r.status_code == 200
    body = r.get_json()
    assert "base_model" in body and "adapter" in body
    assert len(body["labels"]) == 5


def test_predict_returns_a_category_and_scores(client):
    r = client.post("/predict", json={"text": "my inbox stopped syncing"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["category"] == FAKE_RESULT["category"]
    assert set(body["scores"]) == set(FAKE_RESULT["scores"])
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_strips_whitespace_before_predicting(client, monkeypatch):
    seen = []

    import predict
    monkeypatch.setattr(predict, "predict_ticket",
                        lambda text: seen.append(text) or dict(FAKE_RESULT))

    client.post("/predict", json={"text": "  vpn keeps dropping  "})
    assert seen == ["vpn keeps dropping"]


@pytest.mark.parametrize("body", [
    {},                      # no text field
    {"text": ""},            # empty
    {"text": "   "},         # whitespace only
    {"text": 42},            # wrong type
    {"text": None},
])
def test_bad_bodies_give_400(client, body):
    r = client.post("/predict", json=body)
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_non_json_body_gives_400_not_500(client):
    r = client.post("/predict", data="sepal_length=5.1",
                    content_type="application/x-www-form-urlencoded")
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_overlong_text_gives_400(client):
    r = client.post("/predict", json={"text": "x" * 2001})
    assert r.status_code == 400


def test_get_on_predict_is_not_allowed(client):
    assert client.get("/predict").status_code == 405
