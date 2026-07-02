"""
ml-service/app/main.py
-----------------------
Service 2: ML model serving.

Accepts raw text (forwarded by the api-gateway), runs it through the
PyTorch intent classifier, and returns the predicted intent, a confidence
score, per-intent probability breakdown, and a contextual template response.

This service is intentionally kept independent of the gateway — it has no
knowledge of HTTP-facing concerns like auth, rate limiting, or request
logging for end users. It only knows how to classify text. That separation
is the whole point of the microservice split described in the assignment.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .inference import engine

app = FastAPI(
    title="Edxso ML Model Service",
    description="Intent classification + contextual response generation",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw user utterance to classify")


class PredictResponse(BaseModel):
    intent: str
    confidence: float
    response: str
    scores: dict


@app.get("/health")
def health():
    return {"status": "ok", "service": "ml-service"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text must not be empty")

    result = engine.predict(text)
    return result
