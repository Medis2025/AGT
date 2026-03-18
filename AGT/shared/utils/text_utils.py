#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
text_utils.py

AGT 文本处理工具

用途：
1. 基础文本清理
2. 文本截断
3. 规范化字符串
4. 简单关键词检测
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List

# 兼容单文件运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))


def normalize_text(text: str) -> str:
    """
    基础文本规范化
    - 去除多余空格
    - 去除首尾空格
    """
    if not text:
        return ""

    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def lowercase_text(text: str) -> str:
    """
    转小写
    """
    if not text:
        return ""
    return text.lower()


def truncate_text(text: str, max_length: int = 500) -> str:
    """
    截断文本
    """
    if not text:
        return ""

    if len(text) <= max_length:
        return text

    return text[:max_length] + "..."


def remove_special_characters(text: str) -> str:
    """
    移除特殊字符（保留字母数字和空格）
    """
    if not text:
        return ""

    return re.sub(r"[^a-zA-Z0-9\s]", "", text)


def contains_keyword(text: str, keywords: List[str]) -> bool:
    """
    检测文本是否包含任意关键词
    """
    text_lower = text.lower()

    for keyword in keywords:
        if keyword.lower() in text_lower:
            return True

    return False


def split_sentences(text: str) -> List[str]:
    """
    简单句子分割
    """
    if not text:
        return []

    sentences = re.split(r"[.!?]+", text)

    return [
        s.strip()
        for s in sentences
        if s.strip()
    ]


if __name__ == "__main__":
    print("=== text_utils.py Demo ===")

    sample = "  TP53   is a tumor suppressor gene. It prevents cancer!  "

    print("\n--- normalize_text ---")
    print(normalize_text(sample))

    print("\n--- lowercase_text ---")
    print(lowercase_text(sample))

    print("\n--- truncate_text ---")
    print(truncate_text(sample, 20))

    print("\n--- remove_special_characters ---")
    print(remove_special_characters(sample))

    print("\n--- contains_keyword ---")
    print(contains_keyword(sample, ["cancer", "dna"]))

    print("\n--- split_sentences ---")
    print(split_sentences(sample))