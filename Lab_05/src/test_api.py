"""Poke a running server. Not a unit test -- those are in tests/.

    python src/main.py          # one terminal
    python src/test_api.py      # another

Against the deployed service instead:
    python src/test_api.py https://ticket-triage-xxxx.us-east1.run.app
"""
import sys

import requests

TICKETS = [
    "My Outlook inbox is not receiving new messages since this morning",
    "The VPN drops every ten minutes when I work from home",
    "I am locked out after too many failed password attempts",
    "The left hinge on my laptop screen has cracked",
    "Excel crashes whenever I open the quarterly budget file",
]

# Long timeouts on purpose: a cold Cloud Run instance has to load the model
# before it can answer the first request.
TIMEOUT = 120


def main():
    base = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8080"

    health = requests.get(f"{base}/health", timeout=TIMEOUT)
    print(f"GET /health -> {health.status_code} {health.json()}")

    for text in TICKETS:
        r = requests.post(f"{base}/predict", json={"text": text}, timeout=TIMEOUT)
        if r.status_code != 200:
            print(f"  !! {r.status_code} {r.text}")
            continue
        out = r.json()
        print(f"  {out['category']:<16} ({out['confidence']:.2f})  {text}")

    bad = requests.post(f"{base}/predict", json={"text": ""}, timeout=TIMEOUT)
    print(f"empty text -> {bad.status_code} {bad.json()}   (400 expected)")


if __name__ == "__main__":
    main()
