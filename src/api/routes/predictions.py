import asyncio
import hashlib
import os
from typing import Literal

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src.api.deps import now
from src.api.schemas import PredictionPage
from src.logging.logger import logger

router = APIRouter(tags=["predict"])


@router.get("/predictions", response_model=PredictionPage)
async def list_predictions(
    request: Request,
    limit: int = Query(20, ge=1, le=200),
    skip: int = Query(0, ge=0),
):
    coll = request.app.state.predictions

    async def page() -> list[dict]:
        cursor = (
            coll.find({}, {"_id": 0, "features": 1, "prediction": 1, "created_at": 1})
            .sort("created_at", -1)
            .skip(skip)
            .limit(limit)
        )
        return await cursor.to_list(length=limit)

    try:
        total, items = await asyncio.gather(coll.count_documents({}), page())
    except Exception:
        logger.exception("Predictions query failed")
        raise HTTPException(503, "Database unavailable")
    return PredictionPage(total=total, items=items)


class Feedback(BaseModel):
    rating: float = Field(ge=1, le=10)
    consent: Literal[True]


@router.put("/predictions/{prediction_id}/feedback")
async def save_feedback(
    prediction_id: str, body: Feedback, request: Request, authorization: str = Header(default="")
):
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Feedback token required")
    result = await request.app.state.predictions.update_one(
        {
            "_id": prediction_id,
            "$or": [
                {"feedback_hash": hashlib.sha256(token.encode()).hexdigest()},
                {"email_hash": hashlib.sha256(token.encode()).hexdigest()},
            ],
            "feedback_until": {"$gt": now()},
        },
        {"$set": {"actual_rating": body.rating, "training_consent": True}},
    )
    if not result.matched_count:
        raise HTTPException(404, "Unknown or expired feedback link")
    return {"saved": True}


class Reminder(BaseModel):
    email: str = Field(max_length=254)


@router.post("/predictions/{prediction_id}/reminder", status_code=202)
async def request_reminder(
    prediction_id: str, body: Reminder, request: Request, authorization: str = Header(default="")
):
    allowed = os.getenv("DEMO_EMAIL", "").strip().lower()
    if not allowed or body.email.strip().lower() != allowed:
        raise HTTPException(422, "This demo can email only its verified test mailbox")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Feedback token required")
    record = await request.app.state.predictions.update_one(
        {
            "_id": prediction_id,
            "feedback_hash": hashlib.sha256(token.encode()).hexdigest(),
            "feedback_until": {"$gt": now()},
            "reminder": {"$exists": False},
        },
        {"$set": {"reminder": "queued"}},
    )
    if not record.matched_count:
        raise HTTPException(409, "This ticket is invalid, expired or already queued")
    return {"queued": True}
