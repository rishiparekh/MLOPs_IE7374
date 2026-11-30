"""Train the LoRA adapter this lab serves, and write it to model/.

This is the one piece of Lab_04 that had to be re-run rather than copied:
Lab_04 gitignored its artifacts/ folder, so no adapter file exists in the repo.
The settings below are the ones Lab_04's notebook 2 used for its headline LoRA
row (r=8, alpha=2r, 20 tickets per category, 5 epochs, lr=1e-3, seed 0), so the
accuracy printed at the end should land near Lab_04's 0.90.

    python src/train.py

It reads Lab_04's ticket CSV, because duplicating the dataset into Lab_05 would
mean two copies that can drift apart. Training is a local step -- the container
never runs this file, it only ships what this file writes.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import lora
from model_utils import DEVICE, MODEL_NAME, label_logits, label_token_ids, load_model
from tickets import LABELS, zero_shot_prompt

LAB_05 = Path(__file__).resolve().parent.parent
DEFAULT_DATA = LAB_05.parent / "Lab_04" / "data" / "tickets.csv"
MODEL_DIR = LAB_05 / "model"

# Same four attention projections Lab_04 adapted.
ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_per_class(train, n_per_class, seed):
    """Copied from Lab_04/tickets.py: pick n tickets from each category."""
    rng = random.Random(seed)
    rows = []
    for label in LABELS:
        idx = list(train.index[train["label"] == label])
        rows += rng.sample(idx, n_per_class)
    rng.shuffle(rows)
    return train.loc[rows].reset_index(drop=True)


def train(model, tokenizer, prompts, labels, label_ids, epochs, lr, batch_size, seed):
    """Cross-entropy over the 5 category scores (Lab_04's loop)."""
    set_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    y = torch.tensor([LABELS.index(l) for l in labels], device=DEVICE)

    history = []
    start = time.time()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(prompts)).tolist()
        epoch_loss = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            logits = label_logits(model, tokenizer, [prompts[j] for j in idx],
                                  label_ids, batch_size=len(idx))
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(idx)
        history.append(epoch_loss / len(order))
        print(f"  epoch {epoch + 1}/{epochs}  loss {history[-1]:.4f}"
              f"  ({time.time() - start:.0f}s)")
    model.eval()
    return history


@torch.no_grad()
def accuracy(model, tokenizer, prompts, true_labels, label_ids):
    preds = label_logits(model, tokenizer, prompts, label_ids).argmax(dim=1).tolist()
    y_true = [LABELS.index(l) for l in true_labels]
    return sum(p == t for p, t in zip(preds, y_true)) / len(y_true)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--n-per-class", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=MODEL_DIR / "lora_r8.pt")
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"no ticket CSV at {args.data}\n"
            "Lab_05 trains on Lab_04's data. Either keep Lab_04 next to Lab_05, "
            "or pass --data /path/to/tickets.csv (columns: text, label, split)."
        )

    df = pd.read_csv(args.data)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    print(f"{len(train_df)} train tickets, {len(test_df)} test tickets")

    set_seed(args.seed)
    model, tokenizer = load_model()
    for p in model.parameters():
        p.requires_grad = False
    wrapped = lora.apply_lora(model, ATTN_TARGETS, r=args.rank, alpha=2 * args.rank,
                              dropout=0.05)
    lora.freeze_all_but_lora(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"wrapped {wrapped} layers, {trainable:,} trainable of {total:,} "
          f"({100 * trainable / total:.2f}%)")

    label_ids = label_token_ids(tokenizer)
    shots = sample_per_class(train_df, args.n_per_class, args.seed)
    train_prompts = [zero_shot_prompt(t) for t in shots["text"]]
    test_prompts = [zero_shot_prompt(t) for t in test_df["text"]]

    print(f"training on {len(train_prompts)} tickets "
          f"({args.n_per_class} per category)")
    history = train(model, tokenizer, train_prompts, shots["label"].tolist(),
                    label_ids, args.epochs, args.lr, args.batch_size, args.seed)

    acc = accuracy(model, tokenizer, test_prompts, test_df["label"].tolist(), label_ids)
    print(f"test accuracy on {len(test_prompts)} held-out tickets: {acc:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(lora.lora_state_dict(model), args.out)
    size_mb = args.out.stat().st_size / 1e6
    print(f"saved adapter -> {args.out} ({size_mb:.1f} MB)")

    # The server reads this to rebuild the layers the same way. Writing the
    # numbers down beats hard-coding r=8 in two files and hoping they agree.
    meta = {
        "base_model": MODEL_NAME,
        "adapter_file": args.out.name,
        "targets": list(ATTN_TARGETS),
        "rank": args.rank,
        "alpha": 2 * args.rank,
        "labels": LABELS,
        "n_per_class": args.n_per_class,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "test_accuracy": round(acc, 4),
        "final_train_loss": round(history[-1], 4),
        "adapter_mb": round(size_mb, 2),
    }
    meta_path = args.out.parent / "adapter_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
