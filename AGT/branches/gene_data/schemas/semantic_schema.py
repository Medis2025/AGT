#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Semantic Schema

semantic_schema.py

定义 gene_data branch 在语义理解层使用的结构化对象。

用途：
1. 表示实体的语义类型与候选归一化结果
2. 表示 query 中的关系、约束、语义标签
3. 为 router / planner / slot filling 提供统一语义中间层
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class SemanticEntity:
    """
    Semantic entity extracted from query.

    例如：
    - "TP53" -> type=gene
    - "breast cancer" -> type=disease
    - "c.35delG" -> type=variant
    """

    text: str
    entity_type: str

    normalized_text: Optional[str] = None
    ontology_id: Optional[str] = None
    confidence: float = 1.0

    aliases: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert SemanticEntity to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticEntity":
        """
        Build SemanticEntity from dict.
        """
        return cls(
            text=data.get("text", ""),
            entity_type=data.get("entity_type", ""),
            normalized_text=data.get("normalized_text"),
            ontology_id=data.get("ontology_id"),
            confidence=float(data.get("confidence", 1.0)),
            aliases=data.get("aliases", []) or [],
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class SemanticRelation:
    """
    Semantic relation between entities or between entity and query intent.

    例如：
    - TP53 --associated_with--> breast cancer
    - BRCA1 --has_alias--> RNF53
    """

    source_text: str
    relation_type: str
    target_text: str

    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert SemanticRelation to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticRelation":
        """
        Build SemanticRelation from dict.
        """
        return cls(
            source_text=data.get("source_text", ""),
            relation_type=data.get("relation_type", ""),
            target_text=data.get("target_text", ""),
            confidence=float(data.get("confidence", 1.0)),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class SemanticConstraint:
    """
    Semantic constraint extracted from query.

    例如：
    - 重点看乳腺癌
    - 只查别名
    - 需要证据
    - 限制物种为 human
    """

    key: str
    value: Any

    operator: str = "eq"
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert SemanticConstraint to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticConstraint":
        """
        Build SemanticConstraint from dict.
        """
        return cls(
            key=data.get("key", ""),
            value=data.get("value"),
            operator=data.get("operator", "eq"),
            confidence=float(data.get("confidence", 1.0)),
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class SemanticFrame:
    """
    Whole semantic frame for one parsed query.

    这是比 ParsedQuery 更偏“语义层”的表示，
    用于给 router / planner / slot filling 提供中间表示。
    """

    raw_query: str

    entities: List[SemanticEntity] = field(default_factory=list)
    relations: List[SemanticRelation] = field(default_factory=list)
    constraints: List[SemanticConstraint] = field(default_factory=list)

    intents: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    domain: str = "gene_data"
    language: Optional[str] = None
    confidence: float = 1.0

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert SemanticFrame to dict.
        """
        return {
            "raw_query": self.raw_query,
            "entities": [item.to_dict() for item in self.entities],
            "relations": [item.to_dict() for item in self.relations],
            "constraints": [item.to_dict() for item in self.constraints],
            "intents": self.intents,
            "tags": self.tags,
            "domain": self.domain,
            "language": self.language,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticFrame":
        """
        Build SemanticFrame from dict.
        """
        return cls(
            raw_query=data.get("raw_query", ""),
            entities=[
                SemanticEntity.from_dict(item)
                for item in (data.get("entities", []) or [])
            ],
            relations=[
                SemanticRelation.from_dict(item)
                for item in (data.get("relations", []) or [])
            ],
            constraints=[
                SemanticConstraint.from_dict(item)
                for item in (data.get("constraints", []) or [])
            ],
            intents=data.get("intents", []) or [],
            tags=data.get("tags", []) or [],
            domain=data.get("domain", "gene_data"),
            language=data.get("language"),
            confidence=float(data.get("confidence", 1.0)),
            metadata=data.get("metadata", {}) or {},
        )


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("Semantic Schema Test")
    print("=" * 60)

    frame = SemanticFrame(
        raw_query="查 TP53 和 BRCA1 的别名及疾病关联，重点看乳腺癌",
        entities=[
            SemanticEntity(
                text="TP53",
                entity_type="gene",
                normalized_text="TP53",
                confidence=0.99,
            ),
            SemanticEntity(
                text="BRCA1",
                entity_type="gene",
                normalized_text="BRCA1",
                confidence=0.99,
            ),
            SemanticEntity(
                text="乳腺癌",
                entity_type="disease",
                normalized_text="breast cancer",
                confidence=0.96,
            ),
        ],
        relations=[
            SemanticRelation(
                source_text="TP53",
                relation_type="associated_with",
                target_text="乳腺癌",
                confidence=0.88,
            ),
            SemanticRelation(
                source_text="BRCA1",
                relation_type="associated_with",
                target_text="乳腺癌",
                confidence=0.92,
            ),
        ],
        constraints=[
            SemanticConstraint(
                key="focus_disease",
                value="breast cancer",
                operator="eq",
                confidence=0.95,
            ),
            SemanticConstraint(
                key="need_evidence",
                value=True,
                operator="eq",
                confidence=0.90,
            ),
        ],
        intents=["alias_search", "disease_association"],
        tags=["multi_entity", "multi_intent", "gene_query"],
        language="zh",
        confidence=0.94,
        metadata={"source": "local_test"},
    )

    print("\nSemanticFrame Object:")
    print(frame)

    frame_dict = frame.to_dict()
    print("\nSemanticFrame Dict:")
    print(frame_dict)

    restored = SemanticFrame.from_dict(frame_dict)
    print("\nRestored SemanticFrame:")
    print(restored)