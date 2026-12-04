import asyncio

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Request

from src.api.deps import now
from src.api.schemas import Prediction, PredictRequest, PredictResponse
from src.constants.training_pipeline import TARGET_MAX, TARGET_MIN
from src.logging.logger import logger
from src.pipeline.batch_pipeline import to_model_frame
from src.utils.ml_utils.estimator import FatigueModel, prediction_bounds

router = APIRouter(tags=["predict"])


async def _log_predictions(app: FastAPI, records: list[dict], preds: list[float]) -> None:
    created_at = now()
    docs = [
        {"features": r, "prediction": p, "created_at": created_at} for r, p in zip(records, preds)
    ]
    try:
        await app.state.predictions.insert_many(docs)
    except Exception:
        logger.exception("Failed to log predictions to MongoDB")


@router.post("/predict", response_model=PredictResponse)
async def predict(
    body: PredictRequest,
    request: Request,
    background: BackgroundTasks,
    log: bool = True,  # the UI sends what-if records with log=false so history stays clean
):
    model: FatigueModel | None = request.app.state.model
    if model is None:
        reason = getattr(request.app.state, "model_error", None)
        raise HTTPException(503, reason or "Model not loaded. Train first via POST /train.")

    ui_columns: list[str] = request.app.state.ui_columns
    expected = set(ui_columns)
    for i, record in enumerate(body.records):
        if set(record) != expected:
            diff = sorted(set(record) ^ expected)
            raise HTTPException(422, f"records[{i}] feature mismatch: {diff}")

    frame = to_model_frame(pd.DataFrame(body.records), request.app.state.feature_columns)
    raw = await asyncio.to_thread(model.predict, frame)
    preds = [round(min(TARGET_MAX, max(TARGET_MIN, float(p))), 2) for p in raw]

    if log:
        background.add_task(_log_predictions, request.app, body.records, preds)  # non-blocking
    bounds = prediction_bounds(preds, getattr(model, "interval_95", None))
    if bounds is None:
        return PredictResponse(predictions=[Prediction(next_day_fatigue_score=p) for p in preds])
    return PredictResponse(
        predictions=[
            Prediction(next_day_fatigue_score=p, low=round(float(lo), 2), high=round(float(hi), 2))
            for p, lo, hi in zip(preds, *bounds)
        ]
    )
