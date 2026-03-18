#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT app.services package

统一导出 service 层接口，供 router / external 使用。

设计原则：
-----------
1. 所有 service 必须从这里导出
2. 避免上层直接 import 具体文件路径
3. 为后续多 branch 扩展提供统一入口
"""

# ----------------------------------------------------------------------
# Gene Service
# ----------------------------------------------------------------------
from .gene_query_service import (
    query_gene_once,
    query_gene_sse,
)

__all__ = [
    # gene
    "query_gene_once",
    "query_gene_sse",
]