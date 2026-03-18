#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
shared.logging package exports

统一导出 AGT logging 与 tracing 相关组件
"""

from .logger import setup_logging, get_logger
from .trace import (
    build_trace_id,
    build_span_id,
    build_trace_context,
)

__all__ = [
    "setup_logging",
    "get_logger",
    "build_trace_id",
    "build_span_id",
    "build_trace_context",
]


if __name__ == "__main__":
    print("=== shared.logging package ===")

    print("\nExported symbols:")
    for name in __all__:
        print("-", name)

    print("\nExample usage:")
    print("from AGT.shared.logging import get_logger")
    print("from AGT.shared.logging import build_trace_id")