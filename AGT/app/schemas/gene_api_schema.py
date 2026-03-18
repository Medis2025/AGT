#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
app/schemas/gene_api_schema.py
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class GeneQueryRequest(BaseModel):
    query: str = Field(..., description="Natural-language gene query")
    return_trace: bool = Field(default=False)
    natural_answer: bool = Field(default=True)


class GeneQueryResponse(BaseModel):
    success: bool
    branch: str
    query: str
    answer: Optional[str] = None
    data: Dict[str, Any] = Field(default_factory=dict)
    runtime_meta: Dict[str, Any] = Field(default_factory=dict)
    errors: List[Any] = Field(default_factory=list)
    trace: Optional[List[Any]] = None
