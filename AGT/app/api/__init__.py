#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT app.api package

统一注册所有 FastAPI routers。

设计原则：
-----------
1. 所有 branch 的 router 在这里集中导出
2. main.py 只需要 include_router(api_router)
3. 支持后续多模块扩展（gene / disease / variant / system）
"""

from fastapi import APIRouter

# ----------------------------------------------------------------------
# Import sub-routers
# ----------------------------------------------------------------------
from .gene_routes import router as gene_router

# ----------------------------------------------------------------------
# Aggregate router
# ----------------------------------------------------------------------
api_router = APIRouter()

api_router.include_router(gene_router)

__all__ = [
    "api_router",
]