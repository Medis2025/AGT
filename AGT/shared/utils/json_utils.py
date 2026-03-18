#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
json_utils.py

AGT JSON 工具函数

用途：
1. 安全 JSON 读取
2. 安全 JSON 写入
3. JSON 序列化 / 反序列化
4. JSON pretty print
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

# 兼容单文件运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))


def load_json(file_path: str | Path) -> Any:
    """
    读取 JSON 文件
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(
    data: Any,
    file_path: str | Path,
    ensure_ascii: bool = False,
    indent: int = 2,
) -> None:
    """
    保存 JSON 文件
    """
    path = Path(file_path)

    if not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=ensure_ascii,
            indent=indent,
        )


def dumps_json(
    data: Any,
    ensure_ascii: bool = False,
    indent: int = 2,
) -> str:
    """
    将对象序列化为 JSON 字符串
    """
    return json.dumps(
        data,
        ensure_ascii=ensure_ascii,
        indent=indent,
    )


def loads_json(text: str) -> Dict[str, Any]:
    """
    将 JSON 字符串反序列化为 dict
    """
    return json.loads(text)


def pretty_print_json(data: Any) -> None:
    """
    方便调试打印 JSON
    """
    print(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    print("=== json_utils.py Demo ===")

    demo_data = {
        "gene": "TP53",
        "category": "tumor_suppressor",
        "score": 0.91,
    }

    print("\n--- dumps_json ---")
    json_text = dumps_json(demo_data)
    print(json_text)

    print("\n--- loads_json ---")
    obj = loads_json(json_text)
    print(obj)

    print("\n--- save_json ---")
    save_json(demo_data, "/tmp/agt_demo.json")
    print("Saved to /tmp/agt_demo.json")

    print("\n--- load_json ---")
    loaded = load_json("/tmp/agt_demo.json")
    print(loaded)

    print("\n--- pretty_print_json ---")
    pretty_print_json(demo_data)