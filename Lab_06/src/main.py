"""FastAPI version of the ticket router.

    cd src
    uvicorn main:app --reload

then open http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

import predict

MAX_CHARS = 2000


@asynccontextmanager
async def lifespan(app):
    # load the model once when the server starts, not on the first request
    predict.load()
    yield


app = FastAPI(title="Ticket Triage API", lifespan=lifespan)


class Ticket(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS, examples=["My VPN keeps dropping"])

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        # min_length=1 would still let "   " through, so strip first
        v = v.strip()
        if not v:
            raise ValueError("text must not be empty")
        return v


class TicketBatch(BaseModel):
    tickets: List[Ticket] = Field(..., min_length=1, max_length=50)


class Prediction(BaseModel):
    category: str
    confidence: float
    scores: Dict[str, float]


class BatchPrediction(BaseModel):
    predictions: List[Prediction]


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/info")
async def info():
    return predict.model_info()


# plain `def` (not async) for these two: predicting is CPU work, and FastAPI runs
# plain functions in a thread pool so they don't block the event loop
@app.post("/predict", response_model=Prediction)
def predict_route(ticket: Ticket):
    return predict.predict_ticket(ticket.text)


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(batch: TicketBatch):
    texts = [t.text for t in batch.tickets]
    return {"predictions": predict.predict_tickets(texts)}
