#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
app/api/gene_routes.py

FastAPI routes for gene query API:
1. normal JSON query endpoint
2. SSE streaming endpoint
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.gene_api_schema import GeneQueryRequest, GeneQueryResponse
from app.services.gene_query_service import query_gene_once, query_gene_sse


router = APIRouter(prefix="/api/gene", tags=["gene"])


@router.get("/health")
def gene_health() -> dict:
    return {
        "status": "ok",
        "service": "gene_data_api",
        "streaming": True,
    }


@router.post("/query", response_model=GeneQueryResponse)
def query_gene(request: GeneQueryRequest) -> GeneQueryResponse:
    try:
        result = query_gene_once(
            query=request.query,
            return_trace=request.return_trace,
            natural_answer=request.natural_answer,
        )
        return GeneQueryResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/query/stream")
def query_gene_stream(request: GeneQueryRequest) -> StreamingResponse:
    try:
        return StreamingResponse(
            query_gene_sse(
                query=request.query,
                return_trace=request.return_trace,
                natural_answer=request.natural_answer,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
