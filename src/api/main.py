import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from pymongo import AsyncMongoClient

from src.api.deps import reload_model
from src.api.routes import api_router
from src.api.schemas import TrainingStatus
from src.constants.training_pipeline import DATA_INGESTION_DATABASE_NAME
from src.core.config import get_settings
from src.logging.logger import logger
from src.utils.main_utils.utils import read_yaml_file

SCHEMA_PATH = Path("data_schema/schema.yaml")
PREDICTIONS_COLLECTION = "predictions"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.mongo = AsyncMongoClient(settings.mongodb_uri)
    app.state.predictions = app.state.mongo[DATA_INGESTION_DATABASE_NAME][PREDICTIONS_COLLECTION]

    schema = await asyncio.to_thread(read_yaml_file, SCHEMA_PATH)
    app.state.ui_columns = schema["ui_columns"]
    app.state.value_ranges = schema["value_ranges"]
    # the model is trained on the UI features only (see DataTransformation)
    app.state.feature_columns = app.state.ui_columns

    app.state.model = None
    app.state.model_error = None  # why the saved model was refused, if it was
    app.state.model_lock = asyncio.Lock()
    app.state.training = TrainingStatus()

    await reload_model(app)
    logger.info("API started")
    try:
        yield
    finally:
        await app.state.mongo.close()
        logger.info("API stopped")


app = FastAPI(title="Next-Day Fatigue Predictor API", version="0.1.0", lifespan=lifespan)
app.include_router(api_router)
