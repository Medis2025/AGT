#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.schemas.evidence_index_schema

evidence_index_schema.py
========================

职责
----
1. 定义 gene_data branch 中 evidence index 的标准数据结构
2. 为 evidence_index_builder / build_evidence_index_node 提供统一 schema
3. 提供:
   - evidence item schema
   - evidence index schema
   - from_dict / to_dict
   - normalization
   - validation
   - fallback construction

设计目标
--------
- 轻量
- 无第三方依赖
- 适合 runtime / node / output builder / tests 复用
- 兼容不同 endpoint 返回的 raw results
- 便于后续 LLM compose answer 使用

核心概念
--------
1. EvidenceItem
   表示一条可引用证据

2. EvidenceIndex
   表示一个面向回答生成的证据集合

标准字段
--------
EvidenceItem:
- evidence_id: 全局或局部唯一证据 id
- endpoint: 来源 endpoint 名称
- title: 简短标题
- snippet: 原始摘要片段
- normalized_text: 供 LLM 使用的标准化文本
- source_field: 原始字段名
- citation_label: 展示用引用编号，如 [1]
- metadata: 额外信息，如 rank / gene / disease / score
- raw: 可选原始对象
- confidence: 证据置信度
- rank: 证据排序

EvidenceIndex:
- query: 原始用户 query
- intent: parse 后的主意图
- gene: 目标基因
- items: 证据列表
- endpoint_groups: 按 endpoint 分组的证据
- stats: 汇总统计
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class EvidenceIndexSchemaError(Exception):
    """Base exception for evidence index schema."""


class EvidenceIndexValidationError(EvidenceIndexSchemaError):
    """Raised when evidence index validation fails."""


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def normalize_text(value: Any) -> str:
    """Normalize arbitrary input to stripped string."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def normalize_float(value: Any, default: float = 0.0) -> float:
    """Normalize arbitrary input to float."""
    if value is None:
        return default
    try:
        return float(value)
    except Exception:
        return default


def normalize_int(value: Any, default: int = 0) -> int:
    """Normalize arbitrary input to int."""
    if value is None:
        return default
    try:
        return int(value)
    except Exception:
        return default


def normalize_metadata(value: Any) -> Dict[str, Any]:
    """Normalize metadata to dict."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return {"_raw_metadata": value}


def normalize_raw(value: Any) -> Any:
    """Raw field is preserved as-is."""
    return value


def make_citation_label(index_1based: int) -> str:
    """Build citation label."""
    return f"[{index_1based}]"


# ----------------------------------------------------------------------
# Evidence item
# ----------------------------------------------------------------------
@dataclass
class EvidenceItem:
    """
    Standard evidence item schema.
    """
    evidence_id: str = ""
    endpoint: str = ""
    title: str = ""
    snippet: str = ""
    normalized_text: str = ""
    source_field: str = ""
    citation_label: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw: Any = None
    confidence: float = 0.0
    rank: int = 0

    def normalize(self) -> "EvidenceItem":
        self.evidence_id = normalize_text(self.evidence_id)
        self.endpoint = normalize_text(self.endpoint)
        self.title = normalize_text(self.title)
        self.snippet = normalize_text(self.snippet)
        self.normalized_text = normalize_text(self.normalized_text)
        self.source_field = normalize_text(self.source_field)
        self.citation_label = normalize_text(self.citation_label)
        self.metadata = normalize_metadata(self.metadata)
        self.raw = normalize_raw(self.raw)
        self.confidence = normalize_float(self.confidence, default=0.0)
        self.rank = normalize_int(self.rank, default=0)

        # 若 normalized_text 为空，自动退化
        if not self.normalized_text:
            self.normalized_text = self.snippet or self.title

        return self

    def validate(self) -> "EvidenceItem":
        if not isinstance(self.evidence_id, str):
            raise EvidenceIndexValidationError("evidence_id must be a string")
        if not isinstance(self.endpoint, str):
            raise EvidenceIndexValidationError("endpoint must be a string")
        if not isinstance(self.title, str):
            raise EvidenceIndexValidationError("title must be a string")
        if not isinstance(self.snippet, str):
            raise EvidenceIndexValidationError("snippet must be a string")
        if not isinstance(self.normalized_text, str):
            raise EvidenceIndexValidationError("normalized_text must be a string")
        if not isinstance(self.source_field, str):
            raise EvidenceIndexValidationError("source_field must be a string")
        if not isinstance(self.citation_label, str):
            raise EvidenceIndexValidationError("citation_label must be a string")
        if not isinstance(self.metadata, dict):
            raise EvidenceIndexValidationError("metadata must be a dict")
        if not isinstance(self.confidence, (int, float)):
            raise EvidenceIndexValidationError("confidence must be numeric")
        if not isinstance(self.rank, int):
            raise EvidenceIndexValidationError("rank must be an int")

        if self.confidence < 0.0:
            self.confidence = 0.0
        if self.confidence > 1.0:
            self.confidence = 1.0

        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_pretty_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        normalize: bool = True,
        validate: bool = True,
    ) -> "EvidenceItem":
        if not isinstance(data, dict):
            raise EvidenceIndexValidationError(
                f"EvidenceItem.from_dict expects dict, got: {type(data).__name__}"
            )

        obj = cls(
            evidence_id=data.get("evidence_id", ""),
            endpoint=data.get("endpoint", ""),
            title=data.get("title", ""),
            snippet=data.get("snippet", ""),
            normalized_text=data.get("normalized_text", ""),
            source_field=data.get("source_field", ""),
            citation_label=data.get("citation_label", ""),
            metadata=data.get("metadata", {}),
            raw=data.get("raw"),
            confidence=data.get("confidence", 0.0),
            rank=data.get("rank", 0),
        )

        if normalize:
            obj.normalize()
        if validate:
            obj.validate()
        return obj

    @classmethod
    def minimal(
        cls,
        *,
        evidence_id: str,
        endpoint: str,
        text: str,
        source_field: str = "",
        citation_label: str = "",
        confidence: float = 0.0,
        rank: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
        raw: Any = None,
    ) -> "EvidenceItem":
        obj = cls(
            evidence_id=evidence_id,
            endpoint=endpoint,
            title=text,
            snippet=text,
            normalized_text=text,
            source_field=source_field,
            citation_label=citation_label,
            metadata=metadata or {},
            raw=raw,
            confidence=confidence,
            rank=rank,
        )
        obj.normalize().validate()
        return obj


# ----------------------------------------------------------------------
# Evidence index
# ----------------------------------------------------------------------
@dataclass
class EvidenceIndex:
    """
    Standard evidence index schema.
    """
    query: str = ""
    intent: str = ""
    gene: str = ""
    items: List[EvidenceItem] = field(default_factory=list)
    endpoint_groups: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    stats: Dict[str, Any] = field(default_factory=dict)

    def normalize(self) -> "EvidenceIndex":
        self.query = normalize_text(self.query)
        self.intent = normalize_text(self.intent)
        self.gene = normalize_text(self.gene).upper()

        normalized_items: List[EvidenceItem] = []
        for item in self.items:
            if isinstance(item, EvidenceItem):
                normalized_items.append(item.normalize())
            elif isinstance(item, dict):
                normalized_items.append(EvidenceItem.from_dict(item))
            else:
                raise EvidenceIndexValidationError(
                    f"Unsupported item type in items: {type(item).__name__}"
                )
        self.items = normalized_items

        # 若没有 citation_label，则按顺序补齐
        for idx, item in enumerate(self.items, start=1):
            if not item.citation_label:
                item.citation_label = make_citation_label(idx)

        # 若没有 rank，则按顺序补齐
        for idx, item in enumerate(self.items, start=1):
            if item.rank <= 0:
                item.rank = idx

        # endpoint_groups 若为空，自动从 items 生成
        if not self.endpoint_groups:
            self.endpoint_groups = build_endpoint_groups(self.items)
        else:
            self.endpoint_groups = normalize_endpoint_groups(self.endpoint_groups)

        # stats 若为空，自动生成
        if not self.stats:
            self.stats = build_evidence_stats(self.items)
        else:
            self.stats = normalize_metadata(self.stats)

        return self

    def validate(self) -> "EvidenceIndex":
        if not isinstance(self.query, str):
            raise EvidenceIndexValidationError("query must be a string")
        if not isinstance(self.intent, str):
            raise EvidenceIndexValidationError("intent must be a string")
        if not isinstance(self.gene, str):
            raise EvidenceIndexValidationError("gene must be a string")
        if not isinstance(self.items, list):
            raise EvidenceIndexValidationError("items must be a list")
        if not all(isinstance(x, EvidenceItem) for x in self.items):
            raise EvidenceIndexValidationError("all items must be EvidenceItem")
        if not isinstance(self.endpoint_groups, dict):
            raise EvidenceIndexValidationError("endpoint_groups must be a dict")
        if not isinstance(self.stats, dict):
            raise EvidenceIndexValidationError("stats must be a dict")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "intent": self.intent,
            "gene": self.gene,
            "items": [item.to_dict() for item in self.items],
            "endpoint_groups": self.endpoint_groups,
            "stats": self.stats,
        }

    def to_pretty_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        normalize: bool = True,
        validate: bool = True,
    ) -> "EvidenceIndex":
        if not isinstance(data, dict):
            raise EvidenceIndexValidationError(
                f"EvidenceIndex.from_dict expects dict, got: {type(data).__name__}"
            )

        obj = cls(
            query=data.get("query", ""),
            intent=data.get("intent", ""),
            gene=data.get("gene", ""),
            items=data.get("items", []),
            endpoint_groups=data.get("endpoint_groups", {}),
            stats=data.get("stats", {}),
        )

        if normalize:
            obj.normalize()
        if validate:
            obj.validate()
        return obj

    @classmethod
    def empty(
        cls,
        *,
        query: str = "",
        intent: str = "",
        gene: str = "",
    ) -> "EvidenceIndex":
        obj = cls(
            query=query,
            intent=intent,
            gene=gene,
            items=[],
            endpoint_groups={},
            stats={},
        )
        obj.normalize().validate()
        return obj

    @classmethod
    def from_items(
        cls,
        *,
        query: str,
        intent: str,
        gene: str,
        items: List[EvidenceItem],
    ) -> "EvidenceIndex":
        obj = cls(
            query=query,
            intent=intent,
            gene=gene,
            items=items,
            endpoint_groups={},
            stats={},
        )
        obj.normalize().validate()
        return obj


# ----------------------------------------------------------------------
# Builders / validators
# ----------------------------------------------------------------------
def build_endpoint_groups(items: List[EvidenceItem]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Group items by endpoint.
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        endpoint = item.endpoint or "unknown_endpoint"
        if endpoint not in groups:
            groups[endpoint] = []
        groups[endpoint].append(item.to_dict())
    return groups


def normalize_endpoint_groups(value: Any) -> Dict[str, List[Dict[str, Any]]]:
    """
    Normalize endpoint groups.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        return {"unknown_endpoint": []}

    normalized: Dict[str, List[Dict[str, Any]]] = {}
    for endpoint, group_items in value.items():
        endpoint_key = normalize_text(endpoint) or "unknown_endpoint"

        if not isinstance(group_items, list):
            normalized[endpoint_key] = []
            continue

        normalized_list: List[Dict[str, Any]] = []
        for item in group_items:
            if isinstance(item, EvidenceItem):
                normalized_list.append(item.to_dict())
            elif isinstance(item, dict):
                normalized_list.append(EvidenceItem.from_dict(item).to_dict())
        normalized[endpoint_key] = normalized_list

    return normalized


def build_evidence_stats(items: List[EvidenceItem]) -> Dict[str, Any]:
    """
    Build summary stats for evidence items.
    """
    endpoint_counts: Dict[str, int] = {}
    ranked = sorted(items, key=lambda x: (x.rank, x.evidence_id))

    for item in items:
        endpoint = item.endpoint or "unknown_endpoint"
        endpoint_counts[endpoint] = endpoint_counts.get(endpoint, 0) + 1

    return {
        "total_items": len(items),
        "endpoint_count": len(endpoint_counts),
        "endpoint_item_counts": endpoint_counts,
        "top_evidence_ids": [item.evidence_id for item in ranked[:5]],
    }


def validate_evidence_index_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and return normalized evidence index dict.
    """
    return EvidenceIndex.from_dict(data, normalize=True, validate=True).to_dict()


def make_empty_evidence_index(
    *,
    query: str = "",
    intent: str = "",
    gene: str = "",
) -> Dict[str, Any]:
    """
    Create empty evidence index dict.
    """
    return EvidenceIndex.empty(
        query=query,
        intent=intent,
        gene=gene,
    ).to_dict()


# ----------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------
def _demo_item_case() -> None:
    print("\n--- EvidenceItem demo ---")
    item = EvidenceItem.from_dict(
        {
            "evidence_id": "gene_summary_1",
            "endpoint": "gene_summary",
            "title": "TP53 summary",
            "snippet": "TP53 is a tumor suppressor gene.",
            "normalized_text": "",
            "source_field": "summary",
            "citation_label": "",
            "metadata": {"gene": "TP53"},
            "confidence": 0.96,
            "rank": 1,
        }
    )
    print(item.to_pretty_json())


def _demo_index_case() -> None:
    print("\n--- EvidenceIndex demo ---")
    items = [
        EvidenceItem.minimal(
            evidence_id="gene_summary_1",
            endpoint="gene_summary",
            text="TP53 is a tumor suppressor gene.",
            source_field="summary",
            confidence=0.96,
            rank=1,
            metadata={"gene": "TP53"},
        ),
        EvidenceItem.minimal(
            evidence_id="gene_disease_1",
            endpoint="gene_associated_diseases",
            text="TP53 is associated with Li-Fraumeni syndrome.",
            source_field="disease_name",
            confidence=0.93,
            rank=2,
            metadata={"gene": "TP53", "disease": "Li-Fraumeni syndrome"},
        ),
    ]

    index = EvidenceIndex.from_items(
        query="What diseases are associated with TP53?",
        intent="gene_associated_diseases",
        gene="TP53",
        items=items,
    )
    print(index.to_pretty_json())


def _demo_empty_case() -> None:
    print("\n--- Empty evidence index demo ---")
    data = make_empty_evidence_index(
        query="Tell me about EGFR",
        intent="gene_summary",
        gene="EGFR",
    )
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _demo_validation_case() -> None:
    print("\n--- Validation demo ---")
    raw = {
        "query": "Find literature about BRCA1",
        "intent": "gene_literature",
        "gene": "brca1",
        "items": [
            {
                "evidence_id": "lit_1",
                "endpoint": "gene_literature",
                "title": "BRCA1 literature item",
                "snippet": "A BRCA1-related paper.",
                "source_field": "title",
                "metadata": {"pmid": "123456"},
                "confidence": "0.88",
                "rank": "1",
            }
        ],
    }
    normalized = validate_evidence_index_dict(raw)
    print(json.dumps(normalized, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    print("=== evidence_index_schema.py Demo ===")
    _demo_item_case()
    _demo_index_case()
    _demo_empty_case()
    _demo_validation_case()