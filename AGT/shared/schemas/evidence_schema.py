#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
evidence_schema.py

AGT Evidence Schema

表示一条证据，例如：
- 文献证据
- 数据库证据
- LLM 抽取证据
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# 兼容单文件运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.shared.schemas.base_schema import BaseSchema


@dataclass
class EvidenceSchema(BaseSchema):
    """
    Evidence 表示支持某个关系或实体的证据
    """

    evidence_id: str

    evidence_type: str

    content: str

    source: Optional[str] = None

    source_id: Optional[str] = None

    entity_ids: List[str] = field(default_factory=list)

    edge_ids: List[str] = field(default_factory=list)

    attributes: Dict[str, str] = field(default_factory=dict)

    score: Optional[float] = None


if __name__ == "__main__":
    print("=== evidence_schema.py Demo ===")

    evidence = EvidenceSchema(
        evidence_id="ev_001",
        evidence_type="literature",
        content="TP53 mutations are commonly observed in human cancers.",
        source="PubMed",
        source_id="PMID:12345678",
        entity_ids=["gene_TP53", "disease_cancer"],
        edge_ids=["edge_TP53_cancer"],
        attributes={
            "journal": "Nature",
            "year": "2019"
        },
        score=0.93
    )

    print("\n--- Evidence Object ---")
    print(evidence)

    print("\n--- to_dict ---")
    print(evidence.to_dict())

    print("\n--- to_json ---")
    print(evidence.to_json())

    print("\n--- from_dict ---")

    data = {
        "evidence_id": "ev_002",
        "evidence_type": "database",
        "content": "BRCA1 variants increase breast cancer risk",
        "source": "ClinVar",
        "source_id": "CLN:000123",
        "entity_ids": ["gene_BRCA1"],
        "edge_ids": ["edge_BRCA1_breast_cancer"],
        "attributes": {
            "review_status": "reviewed"
        },
        "score": 0.97
    }

    ev2 = EvidenceSchema.from_dict(data)

    print(ev2)