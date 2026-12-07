# Lab 06 — Serving the ticket router with FastAPI

This is my version of the FastAPI lab from the course repo
([`Labs/API_Labs/FastAPI_Labs`](https://github.com/raminmohammadi/MLOps/tree/main/Labs/API_Labs/FastAPI_Labs)).
The upstream lab trains a Decision Tree on Iris and serves it with FastAPI + uvicorn.
Like Lab 05, I swapped Iris for the **IT helpdesk ticket task from Lab 04**, so the three
labs line up: Lab 04 builds the router, Lab 05 serves it with Flask, and this one serves a
ticket router with FastAPI so the two frameworks can be compared on the same job.

## What the lab covers

1. Train a model and save it to a file (`src/train.py`)
2. Serve it with FastAPI and uvicorn (`src/main.py`)
3. Use Pydantic models for request validation and the response shape
4. Look at the auto-generated docs at `/docs`

## The model

Lab 05 served the LoRA-tuned SmolLM2 from Lab 04. That needs torch and a 135M model, which
is a lot for a lab about FastAPI. So here I trained a small classic model on the same data
(Lab 04's `tickets.csv`, 100 train / 100 test): **TF-IDF + logistic regression** in one
scikit-learn `Pipeline`. It trains in under a second and the whole model is a small pickle.

| model | test accuracy (100 tickets) |
|---|---|
| TF-IDF + logistic regression (this lab) | 0.73 |
| LoRA on SmolLM2-135M (Lab 04 / 05) | 0.93 |

So the LLM is a lot better on this task, even with only 100 training tickets. The reason I
used the small model is that the lab is about the API. It also means the tests can use the real
model instead of a stub, since it loads instantly. The API does not care what is behind
`predict.py`, so the LoRA model could be swapped in later.

## Layout

```
Lab_06/
├── model/
│   ├── ticket_model.pkl
│   └── model_meta.json
├── src/
│   ├── data.py       # loads Lab_04's tickets.csv
│   ├── train.py      # trains + saves the model
│   ├── predict.py    # loads the model, classifies text
│   ├── main.py       # the FastAPI app
│   └── try_api.py    # calls a running server
├── tests/
├── pytest.ini
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
cd src
python train.py          # optional, the trained model is already committed
uvicorn main:app --reload
```

Then open <http://127.0.0.1:8000/docs>, pick an endpoint, click "Try it out".
Or from another terminal (still in `src/`):

```bash
python try_api.py
```

Tests (from `Lab_06/`):

```bash
python -m pytest -v
```

## Endpoints

| | |
|---|---|
| `GET /health` | `{"status": "ok"}` |
| `GET /info` | the model type, labels, accuracy |
| `POST /predict` | `{"text": "..."}` → category, confidence, scores |
| `POST /predict/batch` | `{"tickets": [{"text": "..."}, ...]}` → a list of predictions (up to 50) |

```
POST /predict   {"text": "The VPN drops every ten minutes when I work from home"}
{"category": "network", "confidence": 0.7908, "scores": {...}}
```

## What I changed from upstream

- **The run command.** Upstream's README says `uvicorn app:main --reload`, but the file is
  `main.py` and the app object is called `app`, so it has to be `uvicorn main:app --reload`
  (`module:variable`). The README itself explains this correctly a few lines later.
- **Startup.** The model is loaded in a `lifespan` function when the server starts, so the
  first request isn't slow. `@app.on_event("startup")` is the older way and is deprecated.
- **A response model.** Upstream returns a bare `{"response": 1}`. Here `response_model=Prediction`
  gives a category name, a confidence and all five scores, and `/docs` shows that shape.
- **Blank text.** `Field(min_length=1)` still lets `"   "` through, so the `Ticket` model has a
  small validator that strips the text and rejects it if nothing is left.
- **A batch endpoint.** Added `/predict/batch` to see nested Pydantic models
  (`TicketBatch` holds a list of `Ticket`).
- **Tests.** Upstream has none. `tests/` uses FastAPI's `TestClient`.
- **Pinned requirements** that install on Python 3.13 (upstream pins scikit-learn 1.5.1).

## Flask (Lab 05) vs FastAPI

The two APIs do the same job, so the differences are easy to see:

- **Validation.** In Flask I wrote the `isinstance` checks by hand. In FastAPI the `Ticket`
  class does it, and a bad body automatically gets a **422** with details about which field
  was wrong. Lab 05 returns 400 for the same inputs, so the tests expect 422 here.
- **Docs.** `/docs` comes for free from the type hints. In Flask there was nothing like it.
- **Server.** uvicorn (ASGI) instead of gunicorn (WSGI).
- **async.** `/health` and `/info` are `async def`. `/predict` is a plain `def` on purpose:
  prediction is CPU work, and FastAPI runs plain functions in a thread pool, while an
  `async def` that does CPU work would block the event loop for everyone else.

## Caveats

- 0.73 is from one train/test split of 100 tickets, so treat it as rough.
- I did not containerize or deploy this one. Upstream's FastAPI lab doesn't either, and
  Lab 05 already covers the Docker + Cloud Run part.
- The pickle only loads with the same scikit-learn version it was saved with (1.6.1, pinned
  in `requirements.txt`). Re-run `python train.py` if you use a different one.
