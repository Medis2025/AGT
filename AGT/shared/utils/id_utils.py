#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
id_utils.py

AGT ID 工具函数

用于生成系统中各种 ID，例如：
- entity_id
- edge_id
- evidence_id
- trace_id
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Optional

# 兼容单文件运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))


def generate_uuid() -> str:
    """
    生成标准 UUID
    """
    return uuid.uuid4().hex


def generate_short_id(length: int = 12) -> str:
    """
    生成短 ID
    """
    return uuid.uuid4().hex[:length]


def generate_prefixed_id(prefix: str, length: int = 12) -> str:
    """
    生成带 prefix 的 ID

    example:
    gene_1a2b3c4d5e6f
    """
    uid = generate_short_id(length)
    return f"{prefix}_{uid}"


def generate_entity_id(entity_type: str) -> str:
    """
    生成 entity id
    """
    return generate_prefixed_id(entity_type)


def generate_edge_id() -> str:
    """
    生成 edge id
    """
    return generate_prefixed_id("edge")


def generate_evidence_id() -> str:
    """
    生成 evidence id
    """
    return generate_prefixed_id("evidence")


if __name__ == "__main__":
    print("=== id_utils.py Demo ===")

    print("\n--- UUID ---")
    print(generate_uuid())

    print("\n--- short id ---")
    print(generate_short_id())

    print("\n--- prefixed id ---")
    print(generate_prefixed_id("gene"))

    print("\n--- entity id ---")
    print(generate_entity_id("gene"))

    print("\n--- edge id ---")
    print(generate_edge_id())

    print("\n--- evidence id ---")
    print(generate_evidence_id())