#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
provenance_schema.py

AGT Provenance Schema

用于记录数据来源与追踪信息，例如：
- 来自哪个数据库
- 来自哪篇文献
- 来自哪个 API
- 何时获取
- 附加元信息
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
class ProvenanceSchema(BaseSchema):
    """
    通用来源追踪结构
    """

    source_name: str
    source_type: str

    source_id: Optional[str] = None
    url: Optional[str] = None
    retrieved_at: Optional[str] = None

    metadata: Dict[str, str] = field(default_factory=dict)


if __name__ == "__main__":
    print("=== provenance_schema.py Demo ===")

    prov1 = ProvenanceSchema(
        source_name="PubMed",
        source_type="literature_database",
        source_id="PMID:12345678",
        url="https://pubmed.ncbi.nlm.nih.gov/12345678/",
        retrieved_at="2026-03-12T10:30:00Z",
        metadata={
            "journal": "Nature",
            "year": "2019",
        },
    )

    print("\n--- Provenance Object ---")
    print(prov1)

    print("\n--- to_dict ---")
    print(prov1.to_dict())

    print("\n--- to_json ---")
    print(prov1.to_json())

    print("\n--- from_dict ---")
    data = {
        "source_name": "ClinVar",
        "source_type": "variant_database",
        "source_id": "VCV000012345",
        "url": "https://www.ncbi.nlm.nih.gov/clinvar/variation/12345/",
        "retrieved_at": "2026-03-12T11:00:00Z",
        "metadata": {
            "review_status": "reviewed",
            "clinical_significance": "pathogenic",
        },
    }

    prov2 = ProvenanceSchema.from_dict(data)
    print(prov2)