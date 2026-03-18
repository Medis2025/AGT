#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
shared.llm package exports

统一导出 LLM 相关组件
"""

from .client import LLMClient, MessageContent
from .parser import (
    parse_json,
    parse_json_object,
    parse_json_array,
    extract_code_blocks,
    extract_first_code_block,
)
from .prompt_runner import PromptRunner
from .response_formatter import (
    format_llm_result,
    format_llm_text_result,
    format_llm_json_result,
    format_llm_error_result,
)

__all__ = [
    "LLMClient",
    "MessageContent",
    "PromptRunner",

    "parse_json",
    "parse_json_object",
    "parse_json_array",
    "extract_code_blocks",
    "extract_first_code_block",

    "format_llm_result",
    "format_llm_text_result",
    "format_llm_json_result",
    "format_llm_error_result",
]


if __name__ == "__main__":
    print("=== shared.llm package ===")

    print("\nExported symbols:")
    for name in __all__:
        print("-", name)

    print("\nExample import usage:")
    print("from AGT.shared.llm import LLMClient")
    print("from AGT.shared.llm import PromptRunner")
    print("from AGT.shared.llm import parse_json")