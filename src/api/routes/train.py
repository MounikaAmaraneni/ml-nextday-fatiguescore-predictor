import asyncio
import os

from fastapi import APIRouter, BackgroundTasks, FastAPI, HTTPException, Request

from src.api.deps import now, reload_model
from src.api.schemas import TrainingStatus
from src.logging.logger import logger

router = APIRouter(tags=["train"])


def _train_blocking():
    # Lazy import: the pipeline pulls in mlflow and sklearn, so keep API startup light.
    from src.pipeline.training_pipeline import TrainingPipeline

    return TrainingPipeline().run_pipeline()


async def _run_training(app: FastAPI) -> None:
    status: TrainingStatus = app.state.training
    try:
        artifact = await asyncio.to_thread(_train_blocking)
        await reload_model(app)
        status.test_r2_score = artifact.test_metric_artifact.r2_score
        status.status = "succeeded"
    except Exception as e:
        logger.exception("Training failed")
        status.status = "failed"
        status.error = str(e)
    finally:
        status.finished_at = now()


@router.post("/train", response_model=TrainingStatus, status_code=202)
async def train(request: Request, background: BackgroundTasks):
    if os.getenv("MODEL_RUN_ID"):
        raise HTTPException(403, "Use the authorized training operator")
    if request.app.state.training.status == "running":
        raise HTTPException(409, "Training already running")
    request.app.state.training = status = TrainingStatus(status="running", started_at=now())
    background.add_task(_run_training, request.app)
    return status


@router.get("/train/status", response_model=TrainingStatus)
async def train_status(request: Request):
    return request.app.state.training
