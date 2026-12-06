import asyncio
import json
import os

from fastapi import APIRouter, HTTPException, Request

import src.api.deps as deps
from src.api.schemas import ModelInfo

router = APIRouter(tags=["model"])


@router.get("/model/info", response_model=ModelInfo)
async def model_info(request: Request):
    # read per request, so a model trained via POST /train shows up without a restart
    path = deps.FINAL_MODEL_DIR / "metrics.json"
    if not path.exists():
        raise HTTPException(503, "No model report found. Train first via POST /train.")

    report = json.loads(await asyncio.to_thread(path.read_text))
    report["run_id"] = os.getenv("MODEL_RUN_ID")
    ui_columns = request.app.state.ui_columns
    return ModelInfo(
        **report,
        ui_columns=ui_columns,
        value_ranges={c: request.app.state.value_ranges[c] for c in ui_columns},
    )
