"""Loads the helpdesk tickets that Lab_04 made (200 rows, split into train/test)."""
from pathlib import Path

import pandas as pd

# I read Lab_04's csv directly instead of making a second copy of it.
DATA_PATH = Path(__file__).resolve().parents[2] / "Lab_04" / "data" / "tickets.csv"

LABELS = ["account_access", "network", "hardware", "software", "email"]


def load_tickets(path=DATA_PATH):
    df = pd.read_csv(path)
    train = df[df["split"] == "train"].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    return train, test
