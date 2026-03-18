#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Request Schema

request_schema.py

定义 gene_data branch 的输入请求结构。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional
import time
import uuid


@dataclass
class GeneDataRequest:
    """
    Input request for gene_data branch runtime.
    """

    # 原始查询文本
    query: str

    # 唯一请求ID
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    # 用户ID（可选）
    user_id: Optional[str] = None

    # 请求来源
    source: Optional[str] = None

    # 请求时间
    timestamp: float = field(default_factory=time.time)

    # 额外 metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert request to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GeneDataRequest":
        """
        Build request object from dict.
        """
        return cls(
            query=data.get("query", ""),
            request_id=data.get("request_id", str(uuid.uuid4())),
            user_id=data.get("user_id"),
            source=data.get("source"),
            timestamp=data.get("timestamp", time.time()),
            metadata=data.get("metadata", {}),
        )


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("GeneDataRequest Schema Test")
    print("=" * 60)

    # Create request
    req = GeneDataRequest(
        query="查 TP53 的别名和相关疾病",
        user_id="demo_user",
        source="local_test",
    )

    print("\nRequest Object:")
    print(req)

    # Convert to dict
    req_dict = req.to_dict()
    print("\nRequest Dict:")
    print(req_dict)

    # Restore from dict
    restored = GeneDataRequest.from_dict(req_dict)
    print("\nRestored Object:")
    print(restored)