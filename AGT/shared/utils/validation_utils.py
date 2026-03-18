#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
validation_utils.py

AGT 数据校验工具

用途：
1. 检查字段是否为空
2. 类型检查
3. 字符串合法性
4. 列表/字典基本校验
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

# 兼容单文件运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))


def is_not_empty(value: Any) -> bool:
    """
    判断值是否非空
    """
    if value is None:
        return False

    if isinstance(value, str):
        return value.strip() != ""

    if isinstance(value, (list, dict, tuple, set)):
        return len(value) > 0

    return True


def require_fields(data: Dict[str, Any], required_fields: List[str]) -> None:
    """
    检查 dict 是否包含必须字段
    """
    missing = []

    for field in required_fields:
        if field not in data or not is_not_empty(data[field]):
            missing.append(field)

    if missing:
        raise ValueError(f"Missing required fields: {missing}")


def validate_type(value: Any, expected_type: Type) -> None:
    """
    检查类型
    """
    if not isinstance(value, expected_type):
        raise TypeError(
            f"Expected type {expected_type}, but got {type(value)}"
        )


def validate_optional_type(value: Any, expected_type: Type) -> None:
    """
    检查可选类型
    """
    if value is None:
        return

    validate_type(value, expected_type)


def validate_string_length(
    text: str,
    min_length: int = 0,
    max_length: Optional[int] = None,
) -> None:
    """
    校验字符串长度
    """
    if len(text) < min_length:
        raise ValueError(
            f"String length must be >= {min_length}"
        )

    if max_length is not None and len(text) > max_length:
        raise ValueError(
            f"String length must be <= {max_length}"
        )


def validate_in_choices(value: Any, choices: List[Any]) -> None:
    """
    校验值是否在允许集合中
    """
    if value not in choices:
        raise ValueError(
            f"Value {value} not in allowed choices: {choices}"
        )


if __name__ == "__main__":
    print("=== validation_utils.py Demo ===")

    data = {
        "gene": "TP53",
        "score": 0.91,
    }

    print("\n--- require_fields ---")
    require_fields(data, ["gene"])
    print("OK")

    print("\n--- validate_type ---")
    validate_type(data["gene"], str)
    print("OK")

    print("\n--- validate_optional_type ---")
    validate_optional_type(None, int)
    print("OK")

    print("\n--- validate_string_length ---")
    validate_string_length("TP53", min_length=2, max_length=10)
    print("OK")

    print("\n--- validate_in_choices ---")
    validate_in_choices("TP53", ["TP53", "BRCA1"])
    print("OK")

    print("\n--- is_not_empty ---")
    print(is_not_empty("hello"))
    print(is_not_empty(""))