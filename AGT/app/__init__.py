#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT app package

应用层统一入口。

职责：
------
1. 暴露 FastAPI app 相关组件（router / settings）
2. 提供 bootstrap 容器访问接口
3. 作为上层调用的稳定入口（避免直接引用内部路径）
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict

# ----------------------------------------------------------------------
# Public API (router / settings)
# ----------------------------------------------------------------------
from .api import api_router
from .settings import get_settings

# ----------------------------------------------------------------------
# Bootstrap
# ----------------------------------------------------------------------
from .bootstrap import bootstrap


@lru_cache(maxsize=1)
def get_app_container() -> Dict[str, Any]:
    """
    全局单例 App Container（bootstrap 结果）

    Returns
    -------
    Dict[str, Any]
        {
            "config": ...,
            "llm_client": ...,
            "gene_api_client": ...,
            "runtime_context": ...,
            "runtime": ...
        }
    """
    return bootstrap()


__all__ = [
    # router
    "api_router",
    # settings
    "get_settings",
    # bootstrap
    "bootstrap",
    "get_app_container",
]