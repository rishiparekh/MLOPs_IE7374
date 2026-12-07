"""Call a running server.

    uvicorn main:app      # one terminal (from src/)
    python try_api.py     # another
"""
import sys

import requests

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8000"

TICKETS = [
    "My Outlook inbox is not receiving new messages since this morning",
    "The VPN drops every ten minutes when I work from home",
    "I am locked out after too many failed password attempts",
    "The left hinge on my laptop screen has cracked",
    "Excel crashes whenever I open the quarterly budget file",
]

print("health:", requests.get(f"{BASE}/health").json())

# one at a time
for text in TICKETS:
    out = requests.post(f"{BASE}/predict", json={"text": text}).json()
    print(f"{out['category']:<16} ({out['confidence']:.2f})  {text}")

# all at once
r = requests.post(f"{BASE}/predict/batch", json={"tickets": [{"text": t} for t in TICKETS]})
print("batch:", [p["category"] for p in r.json()["predictions"]])

# bad input
bad = requests.post(f"{BASE}/predict", json={"text": ""})
print("empty text ->", bad.status_code, "(422 expected)")
