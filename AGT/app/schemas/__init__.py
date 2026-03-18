#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT app.schemas package

统一导出 API 层使用的 Pydantic schemas。

设计原则：
-----------
1. 所有对外 API schema 必须从这里导出
2. router / service 不直接 import 子文件路径
3. 为多 branch 扩展（gene / disease / variant）提供统一入口
"""

# ----------------------------------------------------------------------
# Gene API Schemas
# ----------------------------------------------------------------------
from .gene_api_schema import (
    GeneQueryRequest,
    GeneQueryResponse,
)

__all__ = [
    # gene
    "GeneQueryRequest",
    "GeneQueryResponse",
]