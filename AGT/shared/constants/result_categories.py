#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
result_categories.py

定义 AGT 中通用的结果类别，用于统一各个 branch / tool / runtime 的输出状态。
"""

from enum import Enum


class ResultCategory(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"
    EMPTY = "empty"
    FAILED = "failed"
    RETRYABLE = "retryable"

    @classmethod
    def list_values(cls) -> list[str]:
        return [item.value for item in cls]

    @classmethod
    def has_value(cls, value: str) -> bool:
        return value in cls.list_values()


if __name__ == "__main__":
    print("=== ResultCategory Demo ===")
    print("All categories:", ResultCategory.list_values())
    print("Has 'success':", ResultCategory.has_value("success"))
    print("Has 'unknown':", ResultCategory.has_value("unknown"))

    print("\nIterating enum:")
    for item in ResultCategory:
        print(f"name={item.name}, value={item.value}")