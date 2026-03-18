#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
error_codes.py

定义 AGT 系统统一错误码。

设计原则：
1. 每个错误必须有稳定 code
2. code 用于 API / log / trace
3. 不同模块可以共享这些 error codes
"""

from enum import Enum


class ErrorCode(str, Enum):

    # =========================
    # Generic
    # =========================
    UNKNOWN = "UNKNOWN"

    # =========================
    # Config / validation
    # =========================
    CONFIG_ERROR = "CONFIG_ERROR"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    MISSING_FIELD = "MISSING_FIELD"

    # =========================
    # HTTP / API
    # =========================
    HTTP_ERROR = "HTTP_ERROR"
    HTTP_TIMEOUT = "HTTP_TIMEOUT"
    HTTP_RETRY_EXHAUSTED = "HTTP_RETRY_EXHAUSTED"

    # =========================
    # LLM
    # =========================
    LLM_ERROR = "LLM_ERROR"
    LLM_TIMEOUT = "LLM_TIMEOUT"

    # =========================
    # Parsing
    # =========================
    PARSE_ERROR = "PARSE_ERROR"
    JSON_PARSE_ERROR = "JSON_PARSE_ERROR"

    # =========================
    # Tool execution
    # =========================
    TOOL_EXECUTION_ERROR = "TOOL_EXECUTION_ERROR"

    # =========================
    # Routing
    # =========================
    ROUTER_ERROR = "ROUTER_ERROR"

    # =========================
    # Data
    # =========================
    DATA_NOT_FOUND = "DATA_NOT_FOUND"
    DATA_INVALID = "DATA_INVALID"

    # =========================
    # Graph / DB
    # =========================
    GRAPH_QUERY_ERROR = "GRAPH_QUERY_ERROR"
    DATABASE_ERROR = "DATABASE_ERROR"

    @classmethod
    def list_values(cls) -> list[str]:
        """返回所有 error code"""
        return [item.value for item in cls]

    @classmethod
    def has_value(cls, value: str) -> bool:
        """判断 error code 是否存在"""
        return value in cls.list_values()


