"""Labels and the prompt, copied from Lab_04/tickets.py.

LABELS, INSTRUCTION and zero_shot_prompt are byte-for-byte what Lab_04 used.
They have to be: the adapter was trained on prompts built by this function, and
feeding the model a prompt that is even slightly different at serving time is
the classic train/serve skew bug -- it does not crash, the accuracy just quietly
drops. The data-loading and sampling helpers from Lab_04 live in train.py here,
because the server never needs them.
"""

LABELS = ["account_access", "network", "hardware", "software", "email"]

INSTRUCTION = (
    "You are an IT helpdesk assistant. Read the support ticket and answer with "
    "exactly one category.\n"
    "Categories: " + ", ".join(LABELS) + "\n\n"
)


def zero_shot_prompt(text):
    return INSTRUCTION + f"Ticket: {text}\nCategory:"
