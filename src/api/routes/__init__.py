from fastapi import APIRouter

from src.api.routes import batch, health, model_info, predict, predictions, train

api_router = APIRouter()
for module in (health, predict, predictions, batch, model_info, train):
    api_router.include_router(module.router)
