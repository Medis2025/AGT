#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Runtime Context

runtime_context.py

RuntimeContext 用于在 runtime / nodes 之间共享上下文信息。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class RuntimeContext:
    """
    Runtime context shared across runtime and nodes.
    """

    request_id: Optional[str] = None
    user_id: Optional[str] = None

    trace_id: Optional[str] = None

    config: Dict[str, Any] = field(default_factory=dict)

    metadata: Dict[str, Any] = field(default_factory=dict)

    runtime_name: Optional[str] = None


if __name__ == "__main__":
    ctx = RuntimeContext(
        request_id="demo-request",
        user_id="test-user",
        trace_id="trace-123"
    )

    print("RuntimeContext demo:")
    print(ctx)