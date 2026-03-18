#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
response_formatter.py

统一格式化 LLM 输出，便于：
1. branch / tool / router 统一返回结构
2. API 层直接复用
3. logging / tracing / debugging
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.shared.constants import ResultCategory


def format_llm_result(
    content: Any,
    category: ResultCategory = ResultCategory.SUCCESS,
    message: str = "ok",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    最基础的 LLM 结果格式
    """
    return {
        "category": category.value,
        "message": message,
        "content": content,
        "extra": extra or {},
    }


def format_llm_text_result(
    text: str,
    category: ResultCategory = ResultCategory.SUCCESS,
    message: str = "ok",
    model: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    文本结果格式
    """
    payload = {
        "type": "text",
        "text": text,
    }
    if model:
        payload["model"] = model

    merged_extra = dict(extra or {})
    return format_llm_result(
        content=payload,
        category=category,
        message=message,
        extra=merged_extra,
    )


def format_llm_json_result(
    data: Dict[str, Any],
    category: ResultCategory = ResultCategory.SUCCESS,
    message: str = "ok",
    model: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    JSON / dict 结果格式
    """
    payload: Dict[str, Any] = {
        "type": "json",
        "data": data,
    }
    if model:
        payload["model"] = model

    merged_extra = dict(extra or {})
    return format_llm_result(
        content=payload,
        category=category,
        message=message,
        extra=merged_extra,
    )


def format_llm_error_result(
    error_message: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    LLM 错误结果格式
    """
    return {
        "category": ResultCategory.FAILED.value,
        "message": error_message,
        "content": None,
        "extra": extra or {},
    }


if __name__ == "__main__":
    print("=== response_formatter.py Demo ===")

    print("\n--- format_llm_result ---")
    result1 = format_llm_result(
        content={"answer": "TP53 is a tumor suppressor gene."},
    )
    print(result1)

    print("\n--- format_llm_text_result ---")
    result2 = format_llm_text_result(
        text="BRCA1 is involved in DNA repair.",
        model="deepseek-chat",
        extra={"trace_id": "agt-001"},
    )
    print(result2)

    print("\n--- format_llm_json_result ---")
    result3 = format_llm_json_result(
        data={
            "gene": "EGFR",
            "category": "oncogene",
        },
        model="deepseek-chat",
        extra={"source": "llm"},
    )
    print(result3)

    print("\n--- format_llm_error_result ---")
    result4 = format_llm_error_result(
        error_message="LLM request failed",
        extra={"model": "deepseek-chat"},
    )
    print(result4)