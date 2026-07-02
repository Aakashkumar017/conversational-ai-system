"""
api-gateway/app/main.py
------------------------
Service 1: API gateway.

This is the single public entry point for conversational queries. It:
  - Validates and accepts incoming user messages over HTTP.
  - Maintains a trivial in-memory per-session conversation log (so the demo
    can show "contextual" behavior without needing a database).
  - Forwards the raw text to the ml-service over the internal Docker network.
  - Shapes the ml-service's response into the gateway's public API contract.
  - Handles the case where the ml-service is unreachable or slow, so a
    downstream ML failure degrades gracefully instead of crashing the gateway.

Kept deliberately free of any ML/PyTorch code — the gateway shouldn't need to
know anything about the model, only how to talk to the service that hosts it.
That's the seam that lets the two services scale, deploy, and fail independently.
"""

import os
import time
import uuid
from collections import defaultdict
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "http://ml-service:8001")
ML_SERVICE_TIMEOUT_SECONDS = float(os.getenv("ML_SERVICE_TIMEOUT_SECONDS", "5.0"))

app = FastAPI(
    title="Edxso API Gateway",
    description="Public entry point for conversational queries",
    version="1.0.0",
)

# Simple in-memory conversation history, keyed by session_id.
# In a real deployment this would be Redis/Postgres — kept in-memory here
# to keep the demo dependency-free.
conversation_log: dict[str, list[dict]] = defaultdict(list)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="The user's message")
    session_id: Optional[str] = Field(
        default=None, description="Optional session id to group turns of a conversation"
    )


class ChatResponse(BaseModel):
    session_id: str
    message: str
    intent: str
    confidence: float
    response: str
    turn_count: int


@app.get("/health")
def health():
    """Gateway liveness check. Also pings the ml-service so failures surface early."""
    ml_status = "unknown"
    try:
        with httpx.Client(timeout=2.0) as client:
            r = client.get(f"{ML_SERVICE_URL}/health")
            ml_status = "ok" if r.status_code == 200 else f"error:{r.status_code}"
    except httpx.HTTPError:
        ml_status = "unreachable"

    return {"status": "ok", "service": "api-gateway", "ml_service": ml_status}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    session_id = payload.session_id or str(uuid.uuid4())
    text = payload.message.strip()

    if not text:
        raise HTTPException(status_code=400, detail="message must not be empty")

    start = time.time()
    try:
        with httpx.Client(timeout=ML_SERVICE_TIMEOUT_SECONDS) as client:
            r = client.post(f"{ML_SERVICE_URL}/predict", json={"text": text})
            r.raise_for_status()
            ml_result = r.json()
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="ML service timed out")
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"ML service error: {exc}")

    latency_ms = round((time.time() - start) * 1000, 2)

    conversation_log[session_id].append(
        {
            "message": text,
            "intent": ml_result["intent"],
            "confidence": ml_result["confidence"],
            "latency_ms": latency_ms,
        }
    )

    return ChatResponse(
        session_id=session_id,
        message=text,
        intent=ml_result["intent"],
        confidence=ml_result["confidence"],
        response=ml_result["response"],
        turn_count=len(conversation_log[session_id]),
    )


@app.get("/history/{session_id}")
def history(session_id: str):
    if session_id not in conversation_log:
        raise HTTPException(status_code=404, detail="No conversation found for that session_id")
    return {"session_id": session_id, "turns": conversation_log[session_id]}
