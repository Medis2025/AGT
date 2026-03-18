#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
shared.errors package exports
"""

from .error_codes import ErrorCode
from .exceptions import (
    AGTError,
    ConfigError,
    ValidationError,
    MissingFieldError,
    HTTPClientError,
    HTTPTimeoutError,
    HTTPRetryExhaustedError,
    LLMError,
    LLMTimeoutError,
    ParseError,
    JSONParseError,
    ToolExecutionError,
    RouterError,
    DataNotFoundError,
    DataInvalidError,
    GraphQueryError,
    DatabaseError,
)

__all__ = [
    "ErrorCode",
    "AGTError",
    "ConfigError",
    "ValidationError",
    "MissingFieldError",
    "HTTPClientError",
    "HTTPTimeoutError",
    "HTTPRetryExhaustedError",
    "LLMError",
    "LLMTimeoutError",
    "ParseError",
    "JSONParseError",
    "ToolExecutionError",
    "RouterError",
    "DataNotFoundError",
    "DataInvalidError",
    "GraphQueryError",
    "DatabaseError",
]


if __name__ == "__main__":
    print("=== shared.errors.__init__ Demo ===")
    print("Imported symbols:")
    for name in __all__:
        print(name)