"""The real model, loaded once.

Slow (the base model has to be loaded and the adapter merged), so it is marked
`slow` and can be skipped with:

    python -m pytest tests -m "not slow"

What it is actually checking is that the serving path and the training path
agree. The adapter was trained on prompts from tickets.zero_shot_prompt with
r/alpha from adapter_meta.json; if predict.py rebuilt the layers differently,
or merge_lora changed the answers, these predictions would be noise.
"""
import pytest

pytestmark = pytest.mark.slow

# One obvious ticket per category. These are not from the test split -- they
# are written here so this file does not depend on Lab_04's CSV.
OBVIOUS = [
    ("My Outlook inbox is not receiving new messages since this morning", "email"),
    ("I am locked out after too many failed password attempts", "account_access"),
    ("The wifi drops whenever I walk to the far side of the office", "network"),
    ("The left hinge on my laptop screen has cracked", "hardware"),
    ("Excel crashes whenever I open the quarterly budget file", "software"),
]


@pytest.fixture(scope="module")
def loaded():
    import predict
    predict.load()
    return predict


def test_result_shape(loaded):
    out = loaded.predict_ticket("my laptop will not turn on")
    assert out["category"] in loaded.LABELS
    assert len(out["scores"]) == 5
    assert out["scores"][out["category"]] == out["confidence"]
    assert pytest.approx(sum(out["scores"].values()), abs=1e-3) == 1.0


def test_obvious_tickets_are_mostly_right(loaded):
    """Not all five: Lab_04 measured ~90% on held-out tickets, so demanding a
    perfect score here would be a test that fails for no good reason."""
    correct = sum(loaded.predict_ticket(t)["category"] == want for t, want in OBVIOUS)
    assert correct >= 4, f"only {correct}/5 obvious tickets routed correctly"


def test_prediction_is_deterministic(loaded):
    text = "the printer on the third floor jams on every job"
    first = loaded.predict_ticket(text)
    second = loaded.predict_ticket(text)
    assert first == second


def test_merging_left_no_lora_layers(loaded):
    """predict.load() merges the adapter, so nothing should still be wrapped."""
    import lora
    model, _, _ = loaded.load()
    assert lora.lora_layers(model) == []
