#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
app/main.py

FastAPI entrypoint.

Run with:
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

from fastapi import FastAPI

from app.api import api_router
from app.settings import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    debug=settings.DEBUG,
    description="Gene data API with JSON + SSE streaming support",
)

app.include_router(api_router)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.VERSION,
        "streaming": True,
        "env": settings.ENV,
    }