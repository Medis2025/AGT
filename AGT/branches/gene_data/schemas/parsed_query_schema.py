#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Parsed Query Schema

parsed_query_schema.py

定义 gene_data branch 在 parse_query 阶段产生的结构化查询对象。
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class QueryUnit:
    """
    One atomic query unit parsed from the user request.

    例如：
    用户输入：
        "查 TP53 和 BRCA1 的别名和疾病关联"

    可拆为多个 QueryUnit：
        - entity=TP53, intent=alias_search
        - entity=TP53, intent=disease_association
        - entity=BRCA1, intent=alias_search
        - entity=BRCA1, intent=disease_association
    """

    entity_text: str
    intent: str

    entity_type: Optional[str] = None
    normalized_entity: Optional[str] = None

    constraints: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert QueryUnit to dict.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QueryUnit":
        """
        Build QueryUnit from dict.
        """
        return cls(
            entity_text=data.get("entity_text", ""),
            intent=data.get("intent", ""),
            entity_type=data.get("entity_type"),
            normalized_entity=data.get("normalized_entity"),
            constraints=data.get("constraints", {}) or {},
            metadata=data.get("metadata", {}) or {},
        )


@dataclass
class ParsedQuery:
    """
    Structured result produced by parse_query_node.

    用于承接：
    - 原始 query 的语义拆解
    - 实体提取
    - intent 提取
    - 多子查询拆分
    - planner 前置输入
    """

    raw_query: str

    # 提取出的实体文本列表，例如 ["TP53", "BRCA1"]
    entities: List[str] = field(default_factory=list)

    # 提取出的意图列表，例如 ["alias_search", "disease_association"]
    intents: List[str] = field(default_factory=list)

    # 拆解后的原子查询单元
    query_units: List[QueryUnit] = field(default_factory=list)

    # 全局约束，例如 {"disease": "breast cancer"}
    constraints: Dict[str, Any] = field(default_factory=dict)

    # 解析后的语言 / 模式 / tags 等
    semantic_tags: List[str] = field(default_factory=list)

    # 是否存在歧义
    needs_disambiguation: bool = False

    # 解析置信度
    confidence: float = 1.0

    # 额外元信息
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert ParsedQuery to dict.
        """
        data = asdict(self)
        data["query_units"] = [unit.to_dict() for unit in self.query_units]
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ParsedQuery":
        """
        Build ParsedQuery from dict.
        """
        raw_units = data.get("query_units", []) or []
        query_units = [QueryUnit.from_dict(item) for item in raw_units]

        return cls(
            raw_query=data.get("raw_query", ""),
            entities=data.get("entities", []) or [],
            intents=data.get("intents", []) or [],
            query_units=query_units,
            constraints=data.get("constraints", {}) or {},
            semantic_tags=data.get("semantic_tags", []) or [],
            needs_disambiguation=data.get("needs_disambiguation", False),
            confidence=float(data.get("confidence", 1.0)),
            metadata=data.get("metadata", {}) or {},
        )


# ----------------------------------------------------------------------
# Local test
# ----------------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("ParsedQuery Schema Test")
    print("=" * 60)

    parsed = ParsedQuery(
        raw_query="查 TP53 和 BRCA1 的别名及疾病关联，重点看乳腺癌",
        entities=["TP53", "BRCA1"],
        intents=["alias_search", "disease_association"],
        query_units=[
            QueryUnit(
                entity_text="TP53",
                intent="alias_search",
                entity_type="gene",
            ),
            QueryUnit(
                entity_text="TP53",
                intent="disease_association",
                entity_type="gene",
                constraints={"disease": "breast cancer"},
            ),
            QueryUnit(
                entity_text="BRCA1",
                intent="alias_search",
                entity_type="gene",
            ),
            QueryUnit(
                entity_text="BRCA1",
                intent="disease_association",
                entity_type="gene",
                constraints={"disease": "breast cancer"},
            ),
        ],
        constraints={"disease": "breast cancer"},
        semantic_tags=["multi_entity", "multi_intent", "gene_query"],
        needs_disambiguation=False,
        confidence=0.93,
        metadata={"source": "local_test"},
    )

    print("\nParsedQuery Object:")
    print(parsed)

    parsed_dict = parsed.to_dict()
    print("\nParsedQuery Dict:")
    print(parsed_dict)

    restored = ParsedQuery.from_dict(parsed_dict)
    print("\nRestored ParsedQuery:")
    print(restored)