import asyncio
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI

from src.logging.logger import logger
from src.utils.main_utils.utils import load_object
from src.utils.ml_utils.estimator import FatigueModel

FINAL_MODEL_DIR = Path("final_models")


def now() -> datetime:
    return datetime.now(timezone.utc)


def _load_fatigue_model() -> FatigueModel | None:
    model_path = FINAL_MODEL_DIR / "model.pkl"
    preprocessor_path = FINAL_MODEL_DIR / "preprocessor.pkl"
    if not (model_path.exists() and preprocessor_path.exists()):
        return None

    return FatigueModel(preprocessor=load_object(preprocessor_path), model=load_object(model_path))


async def reload_model(app: FastAPI) -> None:
    """Load pickles off the event loop, then swap the model reference."""
    async with app.state.model_lock:  # This safely controls access to shared resource
        # state.model refers to ml model stored in app's state
        try:
            app.state.model = await asyncio.to_thread(_load_fatigue_model)
        except Exception:
            logger.exception("Model load failed; keeping previous model")
            return
    if app.state.model is None:
        logger.warning(f"No model found in {FINAL_MODEL_DIR}; /predict returns 503 until trained")
