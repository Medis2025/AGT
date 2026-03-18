#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
trace.py

AGT Trace 工具

用途：
1. 生成 trace_id
2. 生成 span_id
3. 为 workflow / router / tool 执行提供统一 tracing 信息
"""

from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path
from typing import Dict

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))


def build_trace_id(prefix: str = "agt") -> str:
    """
    生成 trace_id

    示例：
    agt-7fa9c8c5e12a
    """
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def build_span_id() -> str:
    """
    生成 span_id
    """
    return uuid.uuid4().hex[:8]


def build_trace_context(
    trace_id: str | None = None,
    span_name: str = "default",
) -> Dict[str, str]:
    """
    创建 trace context

    返回结构：
    {
        trace_id: ...
        span_id: ...
        span_name: ...
        start_ts: ...
    }
    """
    if trace_id is None:
        trace_id = build_trace_id()

    context = {
        "trace_id": trace_id,
        "span_id": build_span_id(),
        "span_name": span_name,
        "start_ts": str(int(time.time() * 1000)),
    }

    return context


if __name__ == "__main__":

    print("=== trace.py Demo ===")

    print("\n--- generate trace id ---")
    trace_id = build_trace_id()
    print(trace_id)

    print("\n--- generate span id ---")
    span_id = build_span_id()
    print(span_id)

    print("\n--- build trace context ---")
    ctx = build_trace_context(span_name="gene_search")
    print(ctx)

    print("\n--- build nested span ---")
    parent_trace = ctx["trace_id"]

    child_ctx = build_trace_context(
        trace_id=parent_trace,
        span_name="gene_api_call",
    )

    print(child_ctx)