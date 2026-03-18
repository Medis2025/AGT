#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
score_schema.py

AGT Score Schema

用于表示各种分数信息，例如：
- retrieval score
- rerank score
- confidence score
- evidence score
- llm score
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.shared.schemas.base_schema import BaseSchema


@dataclass
class ScoreSchema(BaseSchema):
    """
    通用分数结构
    """

    score_name: str
    value: float

    normalized_value: Optional[float] = None
    rationale: Optional[str] = None
    source: Optional[str] = None


if __name__ == "__main__":
    print("=== score_schema.py Demo ===")

    score1 = ScoreSchema(
        score_name="retrieval_score",
        value=12.78,
        normalized_value=0.91,
        rationale="Top-k dense retrieval similarity",
        source="biobert_retriever",
    )

    print("\n--- Score Object ---")
    print(score1)

    print("\n--- to_dict ---")
    print(score1.to_dict())

    print("\n--- to_json ---")
    print(score1.to_json())

    print("\n--- from_dict ---")
    data = {
        "score_name": "llm_confidence",
        "value": 0.84,
        "normalized_value": 0.84,
        "rationale": "Model self-reported confidence",
        "source": "deepseek-chat",
    }

    score2 = ScoreSchema.from_dict(data)
    print(score2)