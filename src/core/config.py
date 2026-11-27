from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # mongodb credentials
    mongodb_username: str = Field(default="")
    mongodb_password: str = Field(default="")
    # pymongo connects lazily, so the API still starts (health shows mongodb: false)
    mongodb_uri: str = Field(default="mongodb://localhost:27017")

    # optional MLflow server for the /health check; runs are logged locally to ./mlruns
    mlflow_uri: str = Field(default="")

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False, extra="ignore"
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Returns the Settings object"""
    return Settings()
