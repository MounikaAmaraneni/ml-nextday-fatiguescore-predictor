import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI

from src.logging.logger import logger
from src.utils.main_utils.utils import load_object
from src.utils.ml_utils.estimator import FatigueModel

FINAL_MODEL_DIR = Path("final_models")


def now() -> datetime:
    return datetime.now(timezone.utc)


class ModelMismatchError(Exception):
    """The saved model was trained on different inputs than the current schema asks for."""


def _load_fatigue_model(expected_inputs: list[str] | None = None) -> FatigueModel | None:
    model_path = FINAL_MODEL_DIR / "model.pkl"
    preprocessor_path = FINAL_MODEL_DIR / "preprocessor.pkl"
    if not (model_path.exists() and preprocessor_path.exists()):
        return None

    metrics_path = FINAL_MODEL_DIR / "metrics.json"
    report = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    # The model file is not in git or the Docker image, so it can come from an older version
    # of the code. Refuse it if its inputs differ from the schema (older reports have no
    # `input_columns`; their `training_stats` keys are the inputs they were trained on).
    trained_on = report.get("input_columns") or list(report.get("training_stats", {}))
    if expected_inputs is not None and trained_on and sorted(trained_on) != sorted(expected_inputs):
        raise ModelMismatchError(
            f"The saved model was trained on {len(trained_on)} inputs {sorted(trained_on)}, "
            f"but this app sends {len(expected_inputs)} {sorted(expected_inputs)}. "
            "Retrain the model (POST /train or `python main.py`)."
        )
    # The likely-range offsets live in metrics.json; older reports have none (no interval).
    interval_95 = report.get("interval_95")
    return FatigueModel(
        preprocessor=load_object(preprocessor_path),
        model=load_object(model_path),
        interval_95=interval_95,
    )


async def reload_model(app: FastAPI) -> None:
    """Load pickles off the event loop, then swap the model reference."""
    async with app.state.model_lock:  # This safely controls access to shared resource
        # state.model refers to ml model stored in app's state
        try:
            app.state.model = await asyncio.to_thread(_load_fatigue_model, app.state.ui_columns)
            app.state.model_error = None
        except ModelMismatchError as e:
            app.state.model, app.state.model_error = None, str(e)
            logger.error(f"Refusing the saved model: {e}")
            return
        except Exception:
            logger.exception("Model load failed; keeping previous model")
            return
    if app.state.model is None:
        logger.warning(f"No model found in {FINAL_MODEL_DIR}; /predict returns 503 until trained")
