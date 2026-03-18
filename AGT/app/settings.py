#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
app/settings.py

AGT app settings
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # app
    APP_NAME: str = "AGT Gene Data API"
    VERSION: str = "0.2.0"
    ENV: str = Field(default="dev")
    DEBUG: bool = Field(default=True)

    # server
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # project
    PROJECT_ROOT: str = "/cluster/home/gw/Backend_project/AGT"

    # features
    ENABLE_NATURAL_ANSWER: bool = True
    SSE_ENABLED: bool = True

    # logging
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()