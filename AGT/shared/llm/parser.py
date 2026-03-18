#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
parser.py

用于解析 LLM 输出，支持：
1. 纯文本 JSON
2. ```json fenced block
3. ``` fenced block
4. 提取代码块
5. 提取文本中的第一个 JSON 对象 / 数组
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.shared.errors import JSONParseError, ParseError


def strip_code_fence(text: str) -> str:
    """
    去掉最外层 fenced code block
    支持:
    - ```json
    - ```
    """
    text = text.strip()

    pattern = r"^```(?:json|python|txt|text)?\s*(.*?)\s*```$"
    match = re.match(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    return text


def extract_code_blocks(text: str) -> List[Dict[str, str]]:
    """
    提取所有 fenced code block
    返回:
    [
        {"language": "json", "content": "..."},
        {"language": "python", "content": "..."},
    ]
    """
    pattern = r"```(\w+)?\s*(.*?)\s*```"
    matches = re.findall(pattern, text, flags=re.DOTALL)

    blocks: List[Dict[str, str]] = []
    for lang, content in matches:
        blocks.append(
            {
                "language": (lang or "").strip().lower(),
                "content": content.strip(),
            }
        )
    return blocks


def extract_first_code_block(text: str, language: Optional[str] = None) -> Optional[str]:
    """
    提取第一个代码块内容
    如果 language 指定，则优先返回对应语言
    """
    blocks = extract_code_blocks(text)

    if language is not None:
        language = language.strip().lower()
        for block in blocks:
            if block["language"] == language:
                return block["content"]

    if blocks:
        return blocks[0]["content"]

    return None


def _find_balanced_json_substring(text: str) -> Optional[str]:
    """
    从文本中寻找第一个平衡的 JSON 对象或数组
    支持:
    - {...}
    - [...]
    忽略字符串内部括号
    """
    start_positions = []
    for i, ch in enumerate(text):
        if ch in "{[":
            start_positions.append(i)

    for start in start_positions:
        opening = text[start]
        closing = "}" if opening == "{" else "]"

        stack = []
        in_string = False
        escape = False

        for i in range(start, len(text)):
            ch = text[i]

            if escape:
                escape = False
                continue

            if ch == "\\":
                escape = True
                continue

            if ch == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if ch == opening:
                stack.append(ch)
            elif ch == closing:
                if stack:
                    stack.pop()
                if not stack:
                    return text[start:i + 1]

    return None


def extract_first_json_text(text: str) -> Optional[str]:
    """
    提取文本中的第一个 JSON 字符串
    优先级:
    1. fenced json block
    2. fenced 任意 code block
    3. 平衡 JSON substring
    """
    text = text.strip()

    json_block = extract_first_code_block(text, language="json")
    if json_block:
        return json_block.strip()

    any_block = extract_first_code_block(text)
    if any_block:
        candidate = any_block.strip()
        if candidate.startswith("{") or candidate.startswith("["):
            return candidate

    balanced = _find_balanced_json_substring(text)
    if balanced:
        return balanced.strip()

    return None


def parse_json(text: str) -> Any:
    """
    解析 JSON。
    支持:
    - 纯 JSON
    - fenced json
    - 文本中嵌入 JSON
    """
    if not isinstance(text, str):
        raise JSONParseError(
            message="Input must be a string for JSON parsing",
            details={"input_type": str(type(text))},
        )

    candidate = strip_code_fence(text)

    try:
        return json.loads(candidate)
    except Exception:
        pass

    extracted = extract_first_json_text(text)
    if extracted is None:
        raise JSONParseError(
            message="No JSON content found in text",
            details={"preview": text[:500]},
        )

    try:
        return json.loads(extracted)
    except Exception as e:
        raise JSONParseError(
            message="Failed to parse extracted JSON",
            details={
                "preview": extracted[:500],
                "error": str(e),
            },
        ) from e


def parse_json_object(text: str) -> Dict[str, Any]:
    """
    解析 JSON，并要求结果必须是 dict
    """
    result = parse_json(text)

    if not isinstance(result, dict):
        raise ParseError(
            message="Parsed JSON is not an object",
            details={"parsed_type": str(type(result))},
        )

    return result


def parse_json_array(text: str) -> List[Any]:
    """
    解析 JSON，并要求结果必须是 list
    """
    result = parse_json(text)

    if not isinstance(result, list):
        raise ParseError(
            message="Parsed JSON is not an array",
            details={"parsed_type": str(type(result))},
        )

    return result


if __name__ == "__main__":
    print("=== parser.py Demo ===")

    case1 = '{"gene": "TP53", "type": "tumor_suppressor"}'
    print("\n--- Case 1: pure json ---")
    print(parse_json(case1))

    case2 = """
    ```json
    {
      "gene": "BRCA1",
      "function": "DNA repair"
    }
    ```
    """
    print("\n--- Case 2: fenced json ---")
    print(parse_json(case2))

    case3 = """
    Here is the result:
    {
      "gene": "EGFR",
      "category": "oncogene"
    }
    Thank you.
    """
    print("\n--- Case 3: embedded json ---")
    print(parse_json(case3))

    case4 = """
    ```python
    print("hello")
    ```
    ```json
    ["TP53", "BRCA1", "EGFR"]
    ```
    """
    print("\n--- Case 4: json array from fenced block ---")
    print(parse_json_array(case4))

    case5 = """
    ```python
    def f():
        return 1
    ```
    """
    print("\n--- Case 5: code block extraction ---")
    print(extract_code_blocks(case5))

    try:
        print("\n--- Case 6: invalid json ---")
        print(parse_json("hello world"))
    except Exception as e:
        print("Caught error:", e)