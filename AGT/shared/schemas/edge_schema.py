#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
edge_schema.py

AGT Edge Schema

用于表示知识图谱中的关系（edge），例如：
- gene -> disease
- gene -> variant
- publication -> gene
- protein -> pathway
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.shared.schemas.base_schema import BaseSchema


@dataclass
class EdgeSchema(BaseSchema):
    """
    图谱关系结构
    """

    edge_id: str

    source_id: str
    target_id: str

    relation: str

    attributes: Dict[str, str] = field(default_factory=dict)

    weight: Optional[float] = None

    evidence_id: Optional[str] = None

    source: Optional[str] = None


if __name__ == "__main__":
    print("=== edge_schema.py Demo ===")

    edge = EdgeSchema(
        edge_id="edge_001",
        source_id="gene_TP53",
        target_id="disease_cancer",
        relation="associated_with",
        attributes={
            "evidence_level": "strong",
            "database": "OMIM"
        },
        weight=0.92,
        evidence_id="evidence_123",
        source="literature_mining"
    )

    print("\n--- Edge Object ---")
    print(edge)

    print("\n--- to_dict ---")
    print(edge.to_dict())

    print("\n--- to_json ---")
    print(edge.to_json())

    print("\n--- from_dict ---")

    data = {
        "edge_id": "edge_002",
        "source_id": "gene_BRCA1",
        "target_id": "disease_breast_cancer",
        "relation": "causes",
        "attributes": {
            "confidence": "high"
        },
        "weight": 0.95,
        "evidence_id": "evidence_456",
        "source": "clinvar"
    }

    edge2 = EdgeSchema.from_dict(data)

    print(edge2)