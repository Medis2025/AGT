#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
exceptions.py

定义 AGT 系统统一异常类。

设计原则：
1. 所有自定义异常继承自 AGTError
2. 每个异常绑定统一 ErrorCode
3. 支持 details 字段，方便日志、trace、API 返回结构化信息
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from AGT.shared.errors.error_codes import ErrorCode


@dataclass
class AGTError(Exception):
    """
    AGT 所有自定义异常的基类
    """
    message: str
    code: ErrorCode = ErrorCode.UNKNOWN
    details: Optional[Dict[str, Any]] = None

    def __str__(self) -> str:
        if self.details:
            return f"[{self.code.value}] {self.message} | details={self.details}"
        return f"[{self.code.value}] {self.message}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": self.code.value,
            "message": self.message,
            "details": self.details or {},
        }


class ConfigError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.CONFIG_ERROR,
            details=details,
        )


class ValidationError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.VALIDATION_ERROR,
            details=details,
        )


class MissingFieldError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.MISSING_FIELD,
            details=details,
        )


class HTTPClientError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.HTTP_ERROR,
            details=details,
        )


class HTTPTimeoutError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.HTTP_TIMEOUT,
            details=details,
        )


class HTTPRetryExhaustedError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.HTTP_RETRY_EXHAUSTED,
            details=details,
        )


class LLMError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.LLM_ERROR,
            details=details,
        )


class LLMTimeoutError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.LLM_TIMEOUT,
            details=details,
        )


class ParseError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.PARSE_ERROR,
            details=details,
        )


class JSONParseError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.JSON_PARSE_ERROR,
            details=details,
        )


class ToolExecutionError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.TOOL_EXECUTION_ERROR,
            details=details,
        )


class RouterError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.ROUTER_ERROR,
            details=details,
        )


class DataNotFoundError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.DATA_NOT_FOUND,
            details=details,
        )


class DataInvalidError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.DATA_INVALID,
            details=details,
        )


class GraphQueryError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.GRAPH_QUERY_ERROR,
            details=details,
        )


class DatabaseError(AGTError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(
            message=message,
            code=ErrorCode.DATABASE_ERROR,
            details=details,
        )


if __name__ == "__main__":

    print("=== exceptions.py Demo ===")

    err1 = ConfigError("Missing config file", details={"path": "/tmp/settings.yaml"})
    print(str(err1))
    print(err1.to_dict())

    err2 = HTTPTimeoutError("Gene API timeout", details={"url": "http://example.com/api"})
    print(str(err2))
    print(err2.to_dict())

    err3 = DataNotFoundError("Gene not found", details={"gene": "TP53X"})
    print(str(err3))
    print(err3.to_dict())

    try:
        raise ValidationError("Invalid payload", details={"field": "gene_name"})
    except AGTError as e:
        print("\nCaught AGTError:")
        print(str(e))
        print(e.to_dict())