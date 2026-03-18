#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
entity_schema.py

AGT Entity Schema

用于表示系统中的实体，例如：
- Gene
- Variant
- Disease
- Protein
- Publication
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# 兼容单文件直接运行
if __name__ == "__main__" and __package__ is None:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from AGT.shared.schemas.base_schema import BaseSchema


@dataclass
class EntitySchema(BaseSchema):
    """
    通用实体结构
    """

    entity_id: str
    entity_type: str
    name: str

    aliases: List[str] = field(default_factory=list)

    normalized_name: Optional[str] = None

    attributes: Dict[str, str] = field(default_factory=dict)

    description: Optional[str] = None

    source: Optional[str] = None


if __name__ == "__main__":
    print("=== entity_schema.py Demo ===")

    gene_entity = EntitySchema(
        entity_id="gene_001",
        entity_type="gene",
        name="TP53",
        aliases=["p53", "tumor protein p53"],
        normalized_name="TP53",
        attributes={
            "chromosome": "17",
            "category": "tumor_suppressor"
        },
        description="Tumor suppressor gene involved in DNA repair",
        source="NCBI"
    )

    print("\n--- Entity Object ---")
    print(gene_entity)

    print("\n--- to_dict ---")
    print(gene_entity.to_dict())

    print("\n--- to_json ---")
    print(gene_entity.to_json())

    print("\n--- from_dict ---")
    data = {
        "entity_id": "gene_002",
        "entity_type": "gene",
        "name": "BRCA1",
        "aliases": ["BRCC1"],
        "normalized_name": "BRCA1",
        "attributes": {"chromosome": "17"},
        "description": "DNA repair associated gene",
        "source": "HGNC"
    }

    gene_entity2 = EntitySchema.from_dict(data)

    print(gene_entity2)