#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.output.citation_mapper

citation_mapper.py
==================

职责
----
1. 将 EvidenceIndex / evidence items 映射为稳定的 citations 列表
2. 生成：
   - citation records
   - evidence_id -> citation 映射
   - citation_id / label lookup
3. 为后续：
   - response_builder
   - assemble_output_node
   - validate_citation_node
   提供统一 citation contract

设计原则
--------
- mapper 只做 citation 层结构转换，不调用 LLM
- 尽量兼容 dict-style / dataclass-style evidence inputs
- 尽量容错，接受弱质量 evidence 数据
- 输出稳定、轻量、可追溯
- 保持对 legacy 调用方式兼容

兼容输入
--------
- EvidenceIndex dataclass/object
- dict-style evidence_index
- list[EvidenceItem]
- list[dict]
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ---------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------
class CitationMapperError(Exception):
    """
    Base error for citation mapper.
    """


# ---------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------
def _safe_as_dict(obj: Any) -> Dict[str, Any]:
    """
    Best-effort convert object/dataclass/dict into dict.
    """
    if obj is None:
        return {}

    if isinstance(obj, dict):
        return dict(obj)

    if is_dataclass(obj):
        try:
            return asdict(obj)
        except Exception:
            pass

    if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
        try:
            value = obj.to_dict()
            if isinstance(value, dict):
                return value
        except Exception:
            pass

    if hasattr(obj, "__dict__"):
        try:
            return dict(vars(obj))
        except Exception:
            pass

    return {}


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    """
    Safe get from dict/object/dataclass-like.
    """
    if obj is None:
        return default

    if isinstance(obj, dict):
        return obj.get(key, default)

    if hasattr(obj, key):
        try:
            return getattr(obj, key)
        except Exception:
            return default

    if is_dataclass(obj):
        try:
            return asdict(obj).get(key, default)
        except Exception:
            return default

    return default


def _clean_text(value: Any) -> Optional[str]:
    """
    Normalize text values into stripped strings.
    """
    if value is None:
        return None

    if isinstance(value, str):
        text = value.strip()
        return text or None

    try:
        text = str(value).strip()
        return text or None
    except Exception:
        return None


def _coerce_int(value: Any, default: int) -> int:
    """
    Best-effort int conversion.
    """
    try:
        if value is None:
            return default
        return int(value)
    except Exception:
        return default


def _pick_first_nonempty(*values: Any) -> Optional[str]:
    """
    Return the first non-empty cleaned string.
    """
    for value in values:
        cleaned = _clean_text(value)
        if cleaned:
            return cleaned
    return None


def _truncate_text(text: Optional[str], limit: int = 280) -> Optional[str]:
    """
    Trim long snippets for display.
    """
    if not text:
        return text
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _extract_items_from_evidence_index(evidence_index: Any) -> List[Any]:
    """
    Extract evidence items from different evidence_index styles.
    """
    if evidence_index is None:
        return []

    if isinstance(evidence_index, list):
        return list(evidence_index)

    if isinstance(evidence_index, dict):
        items = evidence_index.get("items")
        if isinstance(items, list):
            return items
        evidence_items = evidence_index.get("evidence_items")
        if isinstance(evidence_items, list):
            return evidence_items
        return []

    items = _safe_get(evidence_index, "items", None)
    if isinstance(items, list):
        return items

    evidence_items = _safe_get(evidence_index, "evidence_items", None)
    if isinstance(evidence_items, list):
        return evidence_items

    return []


def _normalize_evidence_item(item: Any, fallback_rank: int = 999999) -> Dict[str, Any]:
    """
    Convert evidence item into a normalized dict for citation construction.
    """
    data = _safe_as_dict(item)

    evidence_id = _pick_first_nonempty(
        data.get("evidence_id"),
        data.get("id"),
        data.get("item_id"),
    )

    evidence_type = _pick_first_nonempty(
        data.get("evidence_type"),
        data.get("type"),
        data.get("kind"),
        "evidence",
    )

    title = _pick_first_nonempty(
        data.get("title"),
        data.get("label"),
        data.get("name"),
        data.get("gene_name"),
        data.get("disease_name"),
        data.get("phenotype_name"),
        data.get("drug_name"),
        data.get("chromosome"),
    )

    snippet = _pick_first_nonempty(
        data.get("snippet"),
        data.get("summary"),
        data.get("description"),
        data.get("text"),
        data.get("content"),
        data.get("abstract"),
    )

    source_type = _pick_first_nonempty(
        data.get("source_type"),
        data.get("source"),
        "api",
    )

    endpoint_name = _pick_first_nonempty(
        data.get("endpoint_name"),
        data.get("endpoint"),
        data.get("source_name"),
    )

    tool_name = _pick_first_nonempty(
        data.get("tool_name"),
        data.get("executor_name"),
    )

    service_name = _pick_first_nonempty(
        data.get("service_name"),
    )

    url = _pick_first_nonempty(
        data.get("url"),
        data.get("link"),
        data.get("pmc_url"),
        data.get("pubmed_url"),
    )

    alias = None
    aliases = data.get("aliases")
    if isinstance(aliases, list) and aliases:
        alias = _pick_first_nonempty(*aliases)
    if alias is None:
        alias = _pick_first_nonempty(data.get("alias"))

    rank = _coerce_int(data.get("rank"), fallback_rank)

    provenance = data.get("provenance")
    if provenance is None or not isinstance(provenance, dict):
        provenance = {
            "tool_name": tool_name,
            "endpoint_name": endpoint_name,
            "service_name": service_name,
            "source_type": source_type,
        }
    else:
        provenance = dict(provenance)
        provenance.setdefault("tool_name", tool_name)
        provenance.setdefault("endpoint_name", endpoint_name)
        provenance.setdefault("service_name", service_name)
        provenance.setdefault("source_type", source_type)

    raw = data.get("raw")
    if raw is None:
        raw = data

    return {
        "evidence_id": evidence_id,
        "evidence_type": evidence_type or "evidence",
        "title": title,
        "snippet": snippet,
        "source_type": source_type or "api",
        "endpoint_name": endpoint_name,
        "tool_name": tool_name,
        "service_name": service_name,
        "url": url,
        "alias": alias,
        "rank": rank,
        "provenance": provenance,
        "raw": raw,
    }


def _evidence_type_priority(evidence_type: Optional[str]) -> int:
    """
    Stable priority for citation ordering.
    """
    key = (evidence_type or "").strip().lower()

    priorities = {
        "summary": 10,
        "gene_summary": 10,
        "alias": 20,
        "gene_alias": 20,
        "disease_association": 30,
        "associated_disease": 30,
        "phenotype_association": 40,
        "related_phenotype": 40,
        "drug_connection": 50,
        "drug_association": 50,
        "literature": 60,
        "evidence": 60,
        "paper": 60,
        "position": 70,
        "gene_position": 70,
        "lof_score": 80,
        "loss_of_function_score": 80,
    }
    return priorities.get(key, 999)


def _build_citation_record(item: Dict[str, Any], index: int) -> Dict[str, Any]:
    """
    Build one citation record from normalized evidence item.
    """
    citation_id = f"cit_{index:03d}"
    label = f"[C{index}]"

    evidence_id = _pick_first_nonempty(item.get("evidence_id"), f"ev_{index:03d}")

    title = _pick_first_nonempty(
        item.get("title"),
        item.get("alias"),
        item.get("endpoint_name"),
        "Untitled evidence",
    )

    snippet = _pick_first_nonempty(
        item.get("snippet"),
        item.get("title"),
    )
    snippet = _truncate_text(snippet, limit=320)

    return {
        "citation_id": citation_id,
        "label": label,
        "evidence_id": evidence_id,
        "title": title,
        "snippet": snippet,
        "evidence_type": item.get("evidence_type") or "evidence",
        "source_type": item.get("source_type") or "api",
        "endpoint_name": item.get("endpoint_name"),
        "tool_name": item.get("tool_name"),
        "service_name": item.get("service_name"),
        "url": item.get("url"),
        "rank": _coerce_int(item.get("rank"), index),
        "provenance": item.get("provenance") if isinstance(item.get("provenance"), dict) else {},
        "meta": {
            "alias": item.get("alias"),
        },
    }


def _dedup_key_for_item(item: Dict[str, Any]) -> Tuple[Any, ...]:
    """
    Key used for citation deduplication.
    """
    return (
        (item.get("evidence_id") or "").strip().lower(),
        (item.get("title") or "").strip().lower(),
        (item.get("endpoint_name") or "").strip().lower(),
        (item.get("snippet") or "").strip().lower(),
    )


# ---------------------------------------------------------------------
# Public mapper
# ---------------------------------------------------------------------
class CitationMapper:
    """
    Citation mapper for gene_data output layer.
    """

    def __init__(self, *, deduplicate: bool = True) -> None:
        self.deduplicate = deduplicate

    def build(self, evidence_index: Any = None, evidence_items: Optional[Iterable[Any]] = None) -> Dict[str, Any]:
        """
        Main entry.

        Parameters
        ----------
        evidence_index:
            EvidenceIndex object / dict / list
        evidence_items:
            Explicit evidence items iterable. If provided, it has priority.

        Returns
        -------
        dict
            {
              "citations": [...],
              "citation_map": {...},
              "citation_lookup": {...},
              "count": int,
              "summary": str
            }
        """
        if evidence_items is not None:
            raw_items = list(evidence_items)
        else:
            raw_items = _extract_items_from_evidence_index(evidence_index)

        normalized_items: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_items, start=1):
            normalized_items.append(_normalize_evidence_item(item, fallback_rank=idx))

        normalized_items.sort(
            key=lambda x: (
                _coerce_int(x.get("rank"), 999999),
                _evidence_type_priority(x.get("evidence_type")),
                (x.get("evidence_id") or ""),
                (x.get("title") or ""),
            )
        )

        if self.deduplicate:
            deduped: List[Dict[str, Any]] = []
            seen = set()
            for item in normalized_items:
                key = _dedup_key_for_item(item)
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(item)
            normalized_items = deduped

        citations: List[Dict[str, Any]] = []
        for idx, item in enumerate(normalized_items, start=1):
            citations.append(_build_citation_record(item, index=idx))

        citation_map = self._build_citation_map(citations)
        citation_lookup = self._build_citation_lookup(citations)

        return {
            "citations": citations,
            "citation_map": citation_map,
            "citation_lookup": citation_lookup,
            "count": len(citations),
            "summary": f"Built {len(citations)} citations.",
        }

    def build_from_evidence_index(self, evidence_index: Any) -> Dict[str, Any]:
        """
        Explicit EvidenceIndex entrypoint.
        """
        return self.build(evidence_index=evidence_index)

    def build_from_items(self, items: Iterable[Any]) -> Dict[str, Any]:
        """
        Explicit item-list entrypoint.
        """
        return self.build(evidence_items=items)

    @staticmethod
    def _build_citation_map(citations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Build simple cross-reference map.
        """
        by_citation_id: Dict[str, Dict[str, Any]] = {}
        by_label: Dict[str, Dict[str, Any]] = {}
        by_evidence_id: Dict[str, Dict[str, Any]] = {}

        for citation in citations:
            citation_id = citation.get("citation_id")
            label = citation.get("label")
            evidence_id = citation.get("evidence_id")

            if citation_id:
                by_citation_id[citation_id] = citation
            if label:
                by_label[label] = citation
            if evidence_id and evidence_id not in by_evidence_id:
                by_evidence_id[evidence_id] = citation

        return {
            "by_citation_id": by_citation_id,
            "by_label": by_label,
            "by_evidence_id": by_evidence_id,
        }

    @staticmethod
    def _build_citation_lookup(citations: List[Dict[str, Any]]) -> Dict[str, str]:
        """
        Build lightweight lookup strings.
        """
        lookup: Dict[str, str] = {}
        for citation in citations:
            citation_id = citation.get("citation_id")
            label = citation.get("label")
            evidence_id = citation.get("evidence_id")

            if citation_id and label:
                lookup[citation_id] = label
            if evidence_id and label and evidence_id not in lookup:
                lookup[evidence_id] = label
        return lookup


# ---------------------------------------------------------------------
# Functional wrappers (legacy-friendly)
# ---------------------------------------------------------------------
def build_citation_map(evidence_index: Any = None, evidence_items: Optional[Iterable[Any]] = None) -> Dict[str, Any]:
    """
    Functional wrapper for CitationMapper.build().
    """
    mapper = CitationMapper()
    return mapper.build(evidence_index=evidence_index, evidence_items=evidence_items)


def build_citations_from_evidence_index(evidence_index: Any) -> List[Dict[str, Any]]:
    """
    Build citations list only from evidence_index.
    """
    mapper = CitationMapper()
    result = mapper.build_from_evidence_index(evidence_index)
    return result.get("citations", [])


def build_citation_lookup(evidence_index: Any = None, evidence_items: Optional[Iterable[Any]] = None) -> Dict[str, str]:
    """
    Build citation lookup only.
    """
    mapper = CitationMapper()
    result = mapper.build(evidence_index=evidence_index, evidence_items=evidence_items)
    return result.get("citation_lookup", {})


# ---------------------------------------------------------------------
# Debug / local smoke test
# ---------------------------------------------------------------------
if __name__ == "__main__":
    demo_evidence_index = {
        "items": [
            {
                "evidence_id": "ev_summary_001",
                "evidence_type": "summary",
                "title": "TP53",
                "summary": "TP53 is a tumor suppressor gene involved in cell cycle regulation.",
                "source_type": "api",
                "endpoint_name": "gene_summary",
                "rank": 1,
                "provenance": {
                    "tool_name": "gene_summary_tool",
                    "service_name": "gene_data_tools",
                    "endpoint_name": "gene_summary",
                    "source_type": "api",
                },
            },
            {
                "evidence_id": "ev_disease_001",
                "evidence_type": "disease_association",
                "disease_name": "Li-Fraumeni syndrome",
                "snippet": "TP53 variants are strongly associated with Li-Fraumeni syndrome.",
                "source_type": "api",
                "endpoint_name": "gene_associated_diseases",
                "rank": 2,
            },
            {
                "evidence_id": "ev_lit_001",
                "evidence_type": "literature",
                "title": "TP53 mutation patterns in human cancers",
                "snippet": "A broad review of TP53 alterations across human malignancies.",
                "source_type": "api",
                "endpoint_name": "gene_literature",
                "rank": 3,
                "url": "https://example.org/paper/tp53-review",
            },
            {
                # duplicated title/snippet/evidence-ish info for dedup smoke test
                "evidence_id": "ev_lit_001",
                "evidence_type": "literature",
                "title": "TP53 mutation patterns in human cancers",
                "snippet": "A broad review of TP53 alterations across human malignancies.",
                "source_type": "api",
                "endpoint_name": "gene_literature",
                "rank": 3,
            },
        ]
    }

    mapper = CitationMapper()
    result = mapper.build_from_evidence_index(demo_evidence_index)

    print("=" * 80)
    print("CitationMapper local smoke test")
    print("=" * 80)
    print(json.dumps(result, indent=2, ensure_ascii=False))