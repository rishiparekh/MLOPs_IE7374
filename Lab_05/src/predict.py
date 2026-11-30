"""Load the adapted model once and classify one ticket at a time.

Lab_04 compared five ways to adapt a model; the LoRA adapter won on what
matters for shipping -- it matched full fine-tuning's accuracy while being
3.8 MB instead of 425 MB. So that is what gets served here.

What happens on startup:

  1. load the frozen base model (SmolLM2-135M, ~540 MB in fp32)
  2. wrap the q/k/v/o projections in LoRALinear, exactly as training did
  3. load the 3.8 MB adapter into those wrappers
  4. merge_lora() folds (alpha/r) * B @ A into the base weights

Step 4 is worth doing. After merging there are no LoRA layers left, so every
request costs one plain forward pass instead of a forward pass plus two extra
matmuls at each of the 120 adapted projections. The adapter still lives as its
own small file on disk, which is the point of LoRA; it is only merged in memory.
"""
import json
import os
import time
from pathlib import Path

import torch

import lora
from model_utils import DEVICE, MODEL_NAME, label_logits, label_token_ids, load_model
from tickets import LABELS, zero_shot_prompt

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_DIR = Path(os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR))

_model = None
_tokenizer = None
_label_ids = None
_meta = None


def read_meta(model_dir=MODEL_DIR):
    path = Path(model_dir) / "adapter_meta.json"
    if not path.exists():
        raise FileNotFoundError(
            f"no adapter metadata at {path}. Run `python src/train.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load(model_dir=MODEL_DIR):
    """Build the served model. Called once, when main.py is imported."""
    global _model, _tokenizer, _label_ids, _meta
    if _model is not None:
        return _model, _tokenizer, _label_ids

    start = time.time()
    meta = read_meta(model_dir)
    adapter_path = Path(model_dir) / meta["adapter_file"]
    if not adapter_path.exists():
        raise FileNotFoundError(
            f"metadata points at {adapter_path}, which does not exist. "
            "Run `python src/train.py` first."
        )
    if meta["labels"] != LABELS:
        # Serving an adapter whose label order differs from tickets.LABELS would
        # rename every prediction, and nothing would crash to tell you.
        raise ValueError(f"adapter labels {meta['labels']} != code labels {LABELS}")

    model, tokenizer = load_model(meta.get("base_model", MODEL_NAME))
    for p in model.parameters():
        p.requires_grad = False
    lora.apply_lora(model, tuple(meta["targets"]), r=meta["rank"], alpha=meta["alpha"])
    lora.load_lora_state_dict(model, torch.load(adapter_path, map_location=DEVICE))
    lora.merge_lora(model)
    model.eval()

    _model, _tokenizer = model, tokenizer
    _label_ids = label_token_ids(tokenizer)
    _meta = meta
    print(
        f"loaded {meta['base_model']} + {meta['adapter_file']} "
        f"in {time.time() - start:.1f}s",
        flush=True,
    )
    return _model, _tokenizer, _label_ids


@torch.no_grad()
def predict_ticket(text):
    """One ticket in, a category and the five scores out."""
    model, tokenizer, label_ids = load()
    logits = label_logits(model, tokenizer, [zero_shot_prompt(text)], label_ids)[0]
    probs = torch.softmax(logits, dim=-1).tolist()
    best = int(logits.argmax())
    return {
        "category": LABELS[best],
        "confidence": round(probs[best], 4),
        "scores": {lab: round(p, 4) for lab, p in zip(LABELS, probs)},
    }


def model_info():
    load()
    return {
        "base_model": _meta["base_model"],
        "adapter": _meta["adapter_file"],
        "adapter_mb": _meta["adapter_mb"],
        "rank": _meta["rank"],
        "test_accuracy": _meta["test_accuracy"],
        "labels": LABELS,
    }


if __name__ == "__main__":
    # A quick check without the server:  python src/predict.py
    examples = [
        "My Outlook inbox is not receiving new messages since this morning",
        "The VPN disconnects every ten minutes when I work from home",
        "I am locked out after too many failed password attempts",
    ]
    for ticket in examples:
        out = predict_ticket(ticket)
        print(f"{out['category']:<16} ({out['confidence']:.2f})  {ticket}")
