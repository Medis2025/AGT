#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
base_schema.py

AGT 通用 schema 基类。

目标：
1. 所有 schema 统一继承这个基类
2. 提供 to_dict / to_json 基础能力
3. 后续 entity / edge / evidence / score / provenance 都可复用
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))


@dataclass
class BaseSchema:
    """
    所有 schema 的基础类
    """

    def to_dict(self) -> Dict[str, Any]:
        """
        将 dataclass 转为 dict
        """
        return asdict(self)

    def to_json(self, ensure_ascii: bool = False, indent: int = 2) -> str:
        """
        将 schema 转为 JSON 字符串
        """
        return json.dumps(
            self.to_dict(),
            ensure_ascii=ensure_ascii,
            indent=indent,
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaseSchema":
        """
        从 dict 构建 schema
        子类字段需和 dict key 对齐
        """
        return cls(**data)

    def pretty_print(self) -> None:
        """
        便于调试时直接打印
        """
        print(self.to_json())


if __name__ == "__main__":
    print("=== base_schema.py Demo ===")

    @dataclass
    class DemoSchema(BaseSchema):
        item_id: str
        name: str
        score: float

    demo = DemoSchema(
        item_id="demo_001",
        name="TP53",
        score=0.98,
    )

    print("\n--- to_dict ---")
    print(demo.to_dict())

    print("\n--- to_json ---")
    print(demo.to_json())

    print("\n--- from_dict ---")
    data = {
        "item_id": "demo_002",
        "name": "BRCA1",
        "score": 0.87,
    }
    demo2 = DemoSchema.from_dict(data)
    print(demo2)

    print("\n--- pretty_print ---")
    demo2.pretty_print()