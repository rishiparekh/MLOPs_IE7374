"""Loading the base model and reading out a category.

Trimmed copy of Lab_04/model_utils.py: the training, metric and perplexity
helpers are gone, only what inference needs is left. Two deliberate changes
from Lab_04:

  * no torch.set_num_threads(8) -- a Cloud Run container gets 1-2 vCPU, and
    asking for 8 threads on 1 vCPU makes it slower, not faster.
  * DEVICE is always CPU. Cloud Run has no GPU, and keeping it the same locally
    means what I test is what gets deployed.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tickets import LABELS

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEVICE = torch.device("cpu")


def load_model(name=MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    model.to(DEVICE)
    model.eval()
    return model, tokenizer


def label_token_ids(tokenizer):
    """First token of ' <label>' for each category."""
    ids = [tokenizer.encode(" " + lab)[0] for lab in LABELS]
    assert len(set(ids)) == len(ids), "label names share a first token"
    return ids


def label_logits(model, tokenizer, prompts, label_ids, batch_size=8):
    """(len(prompts), 5) tensor of scores, one per category.

    Same read-out as Lab_04: run the prompt, take the hidden state at the last
    real token, and dot it with the output-embedding row of each category name.
    """
    out = []
    head = model.lm_head.weight[label_ids]  # (5, hidden)
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        padding_side="right").to(DEVICE)
        hidden = model.model(input_ids=enc["input_ids"],
                            attention_mask=enc["attention_mask"]).last_hidden_state
        last = enc["attention_mask"].sum(dim=1) - 1  # index of last real token
        h = hidden[torch.arange(len(batch), device=DEVICE), last]
        out.append(h @ head.T)
    return torch.cat(out)
