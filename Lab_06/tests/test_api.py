"""Tests for the API. The model is tiny so these use the real one, no mocking."""
import pytest

LABELS = {"account_access", "network", "hardware", "software", "email"}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_info(client):
    body = client.get("/info").json()
    assert set(body["labels"]) == LABELS
    assert body["test_accuracy"] > 0.5


def test_predict_shape(client):
    r = client.post("/predict", json={"text": "my outlook inbox is not receiving mail"})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] in LABELS
    assert set(body["scores"]) == LABELS
    assert 0 <= body["confidence"] <= 1
    assert abs(sum(body["scores"].values()) - 1) < 0.01


@pytest.mark.parametrize("text, expected", [
    ("I forgot my password and my account is locked", "account_access"),
    ("The wifi keeps disconnecting and the VPN will not connect", "network"),
    ("My laptop screen is cracked and the keyboard is broken", "hardware"),
    ("Excel crashes every time I open the file", "software"),
    ("I am not getting any emails in my inbox", "email"),
])
def test_predict_obvious_tickets(client, text, expected):
    r = client.post("/predict", json={"text": text})
    assert r.json()["category"] == expected


def test_predict_strips_whitespace(client):
    a = client.post("/predict", json={"text": "vpn keeps dropping"}).json()
    b = client.post("/predict", json={"text": "   vpn keeps dropping  "}).json()
    assert a == b


# FastAPI/pydantic gives 422 for a bad body (the Flask lab used 400)
@pytest.mark.parametrize("body", [
    {},
    {"text": ""},
    {"text": "   "},
    {"text": 42},
    {"text": None},
    {"text": "x" * 2001},
])
def test_bad_bodies_give_422(client, body):
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert "detail" in r.json()


def test_get_on_predict_not_allowed(client):
    assert client.get("/predict").status_code == 405


def test_batch(client):
    tickets = [{"text": "wifi is down"}, {"text": "forgot my password"}]
    r = client.post("/predict/batch", json={"tickets": tickets})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2
    assert preds[1]["category"] == "account_access"


def test_batch_matches_single(client):
    single = client.post("/predict", json={"text": "wifi is down"}).json()
    batch = client.post("/predict/batch", json={"tickets": [{"text": "wifi is down"}]}).json()
    assert batch["predictions"][0] == single


@pytest.mark.parametrize("body", [
    {"tickets": []},
    {"tickets": [{"text": ""}]},
    {"tickets": [{"text": "ok"}] * 51},
    {},
])
def test_bad_batches_give_422(client, body):
    assert client.post("/predict/batch", json=body).status_code == 422
