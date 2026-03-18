#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT.branches.gene_data.output.evidence_index_builder

evidence_index_builder.py
=========================

职责
----
1. 将 gene_data branch 的结果转换为标准化 EvidenceIndex
2. 为后续:
   - build_evidence_index_node
   - llm_compose_answer_node
   - citation validation
   提供统一证据输入
3. 同时兼容两类输入：
   - legacy raw_results: dict(endpoint -> payload)
   - current normalized_results: list[dict]

设计原则
--------
- builder 只做数据整理，不调用 LLM
- 尽量保留 provenance / raw
- 输出稳定、轻量、可追溯
- 不强依赖某个固定 API 响应格式
- 优先消费新版 normalize_results_node 输出：
    {
      "endpoint": "...",
      "category": "...",
      "shape": "...",
      "success": True,
      "query_gene": "...",
      "count": 0,
      "items": [],
      "groups": {},
      "stats": {},
      "highlights": [],
      "summary": "...",
      "source": {...},
      "error": {...},
      "metadata": {...},
    }
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from AGT.branches.gene_data.schemas.evidence_index_schema import (
    EvidenceIndex,
    EvidenceItem,
    make_citation_label,
)


SUPPORTED_ENDPOINTS: List[str] = [
    "gene_summary",
    "gene_alias_search",
    "gene_obscure_search",
    "gene_position",
    "gene_associated_diseases",
    "gene_related_phenotypes",
    "gene_drug_connection",
    "gene_literature",
    "gene_lof_score",
]


CATEGORY_TO_ENDPOINT: Dict[str, str] = {
    "summary": "gene_summary",
    "gene_summary": "gene_summary",
    "alias_candidate": "gene_alias_search",
    "gene_alias": "gene_alias_search",
    "alias": "gene_alias_search",
    "search_hit": "gene_obscure_search",
    "obscure_search": "gene_obscure_search",
    "genomic_position": "gene_position",
    "gene_position": "gene_position",
    "position": "gene_position",
    "disease_association": "gene_associated_diseases",
    "phenotype_association": "gene_related_phenotypes",
    "pharmacogenomics": "gene_drug_connection",
    "drug_connection": "gene_drug_connection",
    "literature": "gene_literature",
    "evidence": "gene_literature",
    "constraint_score": "gene_lof_score",
    "lof_score": "gene_lof_score",
    "generic": "unknown_endpoint",
}


class EvidenceIndexBuilderError(Exception):
    """Base exception for evidence index builder."""


class EvidenceIndexBuilder:
    """
    Build EvidenceIndex from gene_data results.

    支持三条主路径
    --------------
    1. legacy:
        build(query=..., intent=..., gene=..., raw_results={...})

    2. current runtime:
        build_from_normalized_results(
            normalized_results=[...],
            query=...,
            intent=...,
            gene=...,
        )

    3. runtime state:
        build_from_state(state)

    注意
    ----
    - 新版 runtime 应优先走 normalized_results
    - builder 现在优先读取新版 standardized fields:
        endpoint / category / items / groups / stats / highlights / summary
    """

    def __init__(
        self,
        *,
        debug: bool = False,
        max_items: int = 100,
        max_text_len: int = 1600,
        max_alias_items_per_result: int = 12,
        max_disease_items_per_result: int = 25,
        max_phenotype_items_per_result: int = 25,
        max_drug_items_per_result: int = 20,
        max_literature_items_per_result: int = 20,
    ) -> None:
        self.debug = debug
        self.max_items = max_items
        self.max_text_len = max_text_len
        self.max_alias_items_per_result = max_alias_items_per_result
        self.max_disease_items_per_result = max_disease_items_per_result
        self.max_phenotype_items_per_result = max_phenotype_items_per_result
        self.max_drug_items_per_result = max_drug_items_per_result
        self.max_literature_items_per_result = max_literature_items_per_result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build(
        self,
        *,
        query: str,
        intent: str,
        gene: str,
        raw_results: Dict[str, Any],
    ) -> EvidenceIndex:
        """
        Legacy builder entry: raw_results must be dict(endpoint -> payload).
        """
        if not isinstance(raw_results, dict):
            raise EvidenceIndexBuilderError(
                f"raw_results must be dict, got: {type(raw_results).__name__}"
            )

        items: List[EvidenceItem] = []

        for endpoint, payload in raw_results.items():
            endpoint_items = self._build_items_for_endpoint(
                endpoint=endpoint,
                payload=payload,
                gene=gene,
                query=query,
                intent=intent,
            )
            items.extend(endpoint_items)

        return self._finalize_index(
            query=query,
            intent=intent,
            gene=gene,
            items=items,
        )

    def build_from_normalized_results(
        self,
        *,
        normalized_results: List[Dict[str, Any]],
        query: str = "",
        intent: str = "",
        gene: str = "",
    ) -> EvidenceIndex:
        """
        Current runtime-first builder entry.
        """
        if not isinstance(normalized_results, list):
            raise EvidenceIndexBuilderError(
                f"normalized_results must be list, got: {type(normalized_results).__name__}"
            )

        items: List[EvidenceItem] = []
        inferred_gene = gene or self._extract_gene_from_payload(normalized_results)

        for result in normalized_results:
            result = self._to_dict(result) or {}
            if not isinstance(result, dict):
                continue

            if not result.get("success", True):
                continue

            result_items = self._build_items_from_normalized_result(
                result=result,
                gene=inferred_gene,
                query=query,
                intent=intent,
            )
            items.extend(result_items)

        return self._finalize_index(
            query=query,
            intent=intent,
            gene=inferred_gene,
            items=items,
        )

    def build_from_state(self, state: Union[Dict[str, Any], Any]) -> EvidenceIndex:
        """
        Convenience helper for runtime state.
        """
        parsed_query = self._to_dict(self._state_get(state, "parsed_query", {})) or {}
        query = self._extract_query_from_state(state, parsed_query)
        intent = self._extract_intent_from_parsed_query(parsed_query)
        gene = self._extract_gene_from_parsed_query(parsed_query)

        normalized_results = self._state_get(state, "normalized_results")
        normalized_results = self._to_dict(normalized_results)

        if isinstance(normalized_results, list) and normalized_results:
            return self.build_from_normalized_results(
                normalized_results=normalized_results,
                query=query,
                intent=intent,
                gene=gene,
            )

        raw_results = self._state_get(state, "raw_results")
        raw_results = self._to_dict(raw_results)
        if isinstance(raw_results, dict) and raw_results:
            return self.build(
                query=query,
                intent=intent,
                gene=gene,
                raw_results=raw_results,
            )

        tool_results = self._state_get(state, "tool_results")
        tool_results = self._to_dict(tool_results)
        if isinstance(tool_results, dict) and tool_results:
            return self.build(
                query=query,
                intent=intent,
                gene=gene,
                raw_results=tool_results,
            )

        return EvidenceIndex.from_items(
            query=query,
            intent=intent,
            gene=gene,
            items=[],
        )

    # ------------------------------------------------------------------
    # Normalized-result dispatch
    # ------------------------------------------------------------------
    def _build_items_from_normalized_result(
        self,
        *,
        result: Dict[str, Any],
        gene: str,
        query: str,
        intent: str,
    ) -> List[EvidenceItem]:
        category = self._clean_text(result.get("category"))
        endpoint = self._resolve_endpoint_from_normalized_result(result, category)

        if endpoint == "gene_summary":
            return self._build_items_from_normalized_gene_summary(
                endpoint=endpoint,
                result=result,
                gene=gene,
            )

        if endpoint in ("gene_alias_search", "gene_obscure_search"):
            return self._build_items_from_normalized_alias_or_search_hit(
                endpoint=endpoint,
                result=result,
                gene=gene,
            )

        if endpoint == "gene_associated_diseases":
            return self._build_items_from_normalized_disease(
                endpoint=endpoint,
                result=result,
                gene=gene,
            )

        if endpoint == "gene_related_phenotypes":
            return self._build_items_from_normalized_phenotype(
                endpoint=endpoint,
                result=result,
                gene=gene,
            )

        if endpoint == "gene_drug_connection":
            return self._build_items_from_normalized_drug(
                endpoint=endpoint,
                result=result,
                gene=gene,
            )

        if endpoint == "gene_literature":
            return self._build_items_from_normalized_literature(
                endpoint=endpoint,
                result=result,
                gene=gene,
            )

        if endpoint == "gene_position":
            return self._build_items_from_normalized_position(
                endpoint=endpoint,
                result=result,
                gene=gene,
            )

        if endpoint == "gene_lof_score":
            return self._build_items_from_normalized_lof(
                endpoint=endpoint,
                result=result,
                gene=gene,
            )

        return self._build_items_from_unknown_normalized_result(
            endpoint=endpoint,
            result=result,
            gene=gene,
            query=query,
            intent=intent,
        )

    def _build_items_from_normalized_gene_summary(
        self,
        *,
        endpoint: str,
        result: Dict[str, Any],
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        local_gene = (
            self._pick_first_nonempty(
                result,
                ["query_gene", "gene_symbol", "gene_name", "gene", "symbol"],
                default=gene,
            )
            or gene
        )

        rows = self._safe_list(result.get("items"))
        for row in rows[:3]:
            row = self._to_dict(row) or {}
            summary_text = self._pick_first_nonempty(row, ["summary", "summary_text", "text", "description"])
            row_gene = self._pick_first_nonempty(row, ["gene", "name", "symbol"], default=local_gene)
            omim_id = self._pick_first_nonempty(row, ["omim_id", "omimid"])

            if summary_text:
                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="items.summary",
                        title=f"{row_gene or local_gene or 'Gene'} summary",
                        snippet=summary_text,
                        normalized_text=f"{row_gene or local_gene or 'Gene'} summary: {summary_text}",
                        raw=row,
                        confidence=0.99,
                        metadata=self._base_metadata_from_normalized_result(
                            result=result,
                            gene=row_gene or local_gene,
                            extra={
                                "evidence_type": "gene_summary",
                                "omim_id": omim_id,
                            },
                        ),
                    )
                )

        for highlight in self._ensure_string_list(result.get("highlights"))[:5]:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="highlights",
                    title=f"{local_gene or 'Gene'} summary highlight",
                    snippet=highlight,
                    normalized_text=highlight,
                    raw=result,
                    confidence=0.92,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "gene_summary_highlight",
                            "is_auxiliary": True,
                        },
                    ),
                )
            )

        summary_text = self._pick_first_nonempty(result, ["summary"])
        if summary_text and not items:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="summary",
                    title=f"{local_gene or 'Gene'} summary",
                    snippet=summary_text,
                    normalized_text=summary_text,
                    raw=result,
                    confidence=0.95,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={"evidence_type": "gene_summary"},
                    ),
                )
            )

        return items

    def _build_items_from_normalized_alias_or_search_hit(
        self,
        *,
        endpoint: str,
        result: Dict[str, Any],
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        local_gene = (
            self._pick_first_nonempty(
                result,
                ["query_gene", "gene_symbol", "gene_name", "gene", "symbol"],
                default=gene,
            )
            or gene
        )

        summary_text = self._pick_first_nonempty(result, ["summary"])
        if summary_text:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="summary",
                    title=f"{local_gene or 'Gene'} search summary",
                    snippet=summary_text,
                    normalized_text=summary_text,
                    raw=result,
                    confidence=0.90,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "alias_summary"
                            if endpoint == "gene_alias_search"
                            else "search_hit_summary"
                        },
                    ),
                )
            )

        rows = self._safe_list(result.get("items"))
        limit = self.max_alias_items_per_result if endpoint == "gene_alias_search" else 10

        for row in rows[:limit]:
            row = self._to_dict(row) or {}

            if endpoint == "gene_alias_search":
                gene_name = self._pick_first_nonempty(row, ["gene", "name", "gene_id"])
                matched_symbol = self._pick_first_nonempty(row, ["matched_symbol", "symbol", "symbols"])
                snippet = self._pick_first_nonempty(row, ["summary"])
                text = None

                if gene_name and matched_symbol:
                    text = f"Alias candidate hit for {local_gene or 'gene'}: matched symbol {matched_symbol} maps to gene {gene_name}"
                elif matched_symbol:
                    text = f"Alias candidate for {local_gene or 'gene'}: {matched_symbol}"
                elif gene_name:
                    text = f"Alias candidate hit for {local_gene or 'gene'}: gene {gene_name}"
                else:
                    text = self._dict_to_sentence(row)

                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="items.matched_symbol",
                        title=f"{local_gene or 'Gene'} alias candidate",
                        snippet=snippet or matched_symbol or gene_name or text,
                        normalized_text=text or snippet or matched_symbol or gene_name or "Alias candidate",
                        raw=row,
                        confidence=0.82,
                        metadata=self._base_metadata_from_normalized_result(
                            result=result,
                            gene=local_gene,
                            extra={
                                "evidence_type": "alias_candidate",
                                "matched_symbol": matched_symbol,
                                "candidate_gene": gene_name,
                                "gene_id": row.get("gene_id"),
                                "gene_cname": row.get("gene_cname"),
                                "is_partial": not bool(matched_symbol or gene_name),
                            },
                        ),
                    )
                )

            else:
                hit_gene = self._pick_first_nonempty(row, ["gene", "name", "gene_id"], default=local_gene)
                snippet = self._pick_first_nonempty(row, ["summary"])
                text = f"Search hit for queried gene: {hit_gene}" if hit_gene else self._dict_to_sentence(row)

                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="items.gene",
                        title=f"{local_gene or 'Gene'} search hit",
                        snippet=snippet or hit_gene or text,
                        normalized_text=text or snippet or hit_gene or "Search hit",
                        raw=row,
                        confidence=0.80,
                        metadata=self._base_metadata_from_normalized_result(
                            result=result,
                            gene=local_gene,
                            extra={
                                "evidence_type": "search_hit",
                                "hit_gene": hit_gene,
                                "gene_id": row.get("gene_id"),
                                "gene_cname": row.get("gene_cname"),
                                "is_partial": not bool(hit_gene),
                            },
                        ),
                    )
                )

        return items

    def _build_items_from_normalized_disease(
        self,
        *,
        endpoint: str,
        result: Dict[str, Any],
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        local_gene = (
            self._pick_first_nonempty(
                result,
                ["query_gene", "gene_symbol", "gene_name", "gene", "symbol"],
                default=gene,
            )
            or gene
        )

        summary_text = self._pick_first_nonempty(result, ["summary"])
        if summary_text:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="summary",
                    title=f"{local_gene or 'Gene'} disease association summary",
                    snippet=summary_text,
                    normalized_text=summary_text,
                    raw=result,
                    confidence=0.93,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={"evidence_type": "disease_summary"},
                    ),
                )
            )

        rows = self._safe_list(result.get("items"))
        for row in rows[: self.max_disease_items_per_result]:
            row = self._to_dict(row) or {}

            disease = self._pick_first_nonempty(
                row,
                ["disease_name", "disease", "name", "condition", "phenotype"],
            )
            source_name = self._pick_first_nonempty(row, ["source_name"])
            source_id = self._pick_first_nonempty(row, ["source_id"])
            curie = self._pick_first_nonempty(row, ["curie", "disease_curie", "disease_original_curie"])
            inheritance = self._pick_first_nonempty(row, ["inheritance"])
            evidence_level = self._pick_first_nonempty(row, ["evidence_level"])
            panel_name = self._pick_first_nonempty(row, ["panel_name"])
            association_score = row.get("association_score")

            parts: List[str] = []
            if disease:
                parts.append(f"{local_gene or 'Gene'} is associated with {disease}")
            else:
                parts.append(f"{local_gene or 'Gene'} has a disease association record")

            if source_name:
                parts.append(f"source: {source_name}")
            if evidence_level:
                parts.append(f"evidence level: {evidence_level}")
            if inheritance:
                parts.append(f"inheritance: {inheritance}")
            if panel_name:
                parts.append(f"panel: {panel_name}")
            if curie:
                parts.append(f"curie: {curie}")
            elif source_id:
                parts.append(f"source id: {source_id}")

            text = ". ".join([x for x in parts if x]).strip()
            if not text:
                text = self._dict_to_sentence(row)
            if not text:
                text = f"{local_gene or 'Gene'} has an associated disease record with incomplete fields."

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="items.disease_name" if disease else "items.raw",
                    title=f"{local_gene or 'Gene'} associated disease",
                    snippet=disease or text,
                    normalized_text=text,
                    raw=row,
                    confidence=self._safe_float(association_score, default=0.86),
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "disease_association",
                            "disease": disease,
                            "source_name": source_name,
                            "source_id": source_id,
                            "curie": curie,
                            "inheritance": inheritance,
                            "evidence_level": evidence_level,
                            "panel_name": panel_name,
                            "association_score": association_score,
                            "is_partial": not bool(disease),
                        },
                    ),
                )
            )

        groups = self._to_dict(result.get("groups")) or {}
        for source_name, source_rows in groups.items():
            if not isinstance(source_rows, list):
                continue
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field=f"groups.{source_name}",
                    title=f"{local_gene or 'Gene'} disease source group",
                    snippet=f"{source_name} group contains {len(source_rows)} record(s)",
                    normalized_text=f"Disease association source group {source_name} contains {len(source_rows)} record(s) for {local_gene or 'the queried gene'}.",
                    raw=source_rows[:3],
                    confidence=0.70,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "disease_group",
                            "source_name": source_name,
                            "group_count": len(source_rows),
                            "is_auxiliary": True,
                        },
                    ),
                )
            )

        for highlight in self._ensure_string_list(result.get("highlights"))[:5]:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="highlights",
                    title=f"{local_gene or 'Gene'} disease highlight",
                    snippet=highlight,
                    normalized_text=highlight,
                    raw=result,
                    confidence=0.78,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "disease_highlight",
                            "is_auxiliary": True,
                        },
                    ),
                )
            )

        stats = self._to_dict(result.get("stats")) or {}
        source_counts = self._to_dict(stats.get("source_counts")) or {}
        if source_counts:
            text = self._dict_to_sentence(source_counts)
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="stats.source_counts",
                    title=f"{local_gene or 'Gene'} disease source counts",
                    snippet=text,
                    normalized_text=f"Disease association source counts for {local_gene or 'the queried gene'}: {text}",
                    raw=source_counts,
                    confidence=0.72,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "disease_source_counts",
                            "is_auxiliary": True,
                        },
                    ),
                )
            )

        return items

    def _build_items_from_normalized_phenotype(
        self,
        *,
        endpoint: str,
        result: Dict[str, Any],
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        local_gene = (
            self._pick_first_nonempty(
                result,
                ["query_gene", "gene_symbol", "gene_name", "gene", "symbol"],
                default=gene,
            )
            or gene
        )

        summary_text = self._pick_first_nonempty(result, ["summary"])
        if summary_text:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="summary",
                    title=f"{local_gene or 'Gene'} phenotype summary",
                    snippet=summary_text,
                    normalized_text=summary_text,
                    raw=result,
                    confidence=0.90,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={"evidence_type": "phenotype_summary"},
                    ),
                )
            )

        rows = self._safe_list(result.get("items"))
        for row in rows[: self.max_phenotype_items_per_result]:
            row = self._to_dict(row) or {}

            phenotype = self._pick_first_nonempty(row, ["name", "phenotype_name", "phenotype", "cname"])
            hpo_id = self._pick_first_nonempty(row, ["hpo_id", "id"])
            group_name = self._pick_first_nonempty(row, ["group_name"])
            disease_count = row.get("disease_count")

            parts: List[str] = []
            if phenotype:
                parts.append(f"{local_gene or 'Gene'} is related to phenotype {phenotype}")
            else:
                parts.append(f"{local_gene or 'Gene'} has a phenotype association record")
            if hpo_id:
                parts.append(f"HPO id: {hpo_id}")
            if group_name:
                parts.append(f"group: {group_name}")
            if disease_count is not None:
                parts.append(f"disease count: {disease_count}")

            text = ". ".join([x for x in parts if x]).strip()
            if not text:
                text = self._dict_to_sentence(row)
            if not text:
                text = f"{local_gene or 'Gene'} has a phenotype record with incomplete fields."

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="items.hpo_id" if hpo_id else "items.name",
                    title=f"{local_gene or 'Gene'} related phenotype",
                    snippet=phenotype or text,
                    normalized_text=text,
                    raw=row,
                    confidence=0.84,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "phenotype_association",
                            "phenotype": phenotype,
                            "hpo_id": hpo_id,
                            "group_name": group_name,
                            "group_id": row.get("group_id"),
                            "disease_count": disease_count,
                            "is_partial": not bool(phenotype or hpo_id),
                        },
                    ),
                )
            )

        groups = self._to_dict(result.get("groups")) or {}
        phenotype_groups = self._safe_list(groups.get("phenotype_groups"))
        for row in phenotype_groups[:10]:
            row = self._to_dict(row) or {}
            group_name = self._pick_first_nonempty(row, ["group_name", "group_cname"])
            group_id = self._pick_first_nonempty(row, ["group_id"])
            children_count = row.get("children_count")

            text_parts = []
            if group_name:
                text_parts.append(f"Phenotype group: {group_name}")
            if group_id:
                text_parts.append(f"group id: {group_id}")
            if children_count is not None:
                text_parts.append(f"children count: {children_count}")
            text = ". ".join(text_parts) if text_parts else self._dict_to_sentence(row)

            if text:
                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="groups.phenotype_groups",
                        title=f"{local_gene or 'Gene'} phenotype group",
                        snippet=group_name or text,
                        normalized_text=text,
                        raw=row,
                        confidence=0.72,
                        metadata=self._base_metadata_from_normalized_result(
                            result=result,
                            gene=local_gene,
                            extra={
                                "evidence_type": "phenotype_group",
                                "group_id": group_id,
                                "group_name": group_name,
                                "children_count": children_count,
                                "is_auxiliary": True,
                            },
                        ),
                    )
                )

        stats = self._to_dict(result.get("stats")) or {}
        if stats:
            stats_text = self._dict_to_sentence(stats)
            if stats_text:
                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="stats",
                        title=f"{local_gene or 'Gene'} phenotype stats",
                        snippet=stats_text,
                        normalized_text=f"Phenotype stats for {local_gene or 'the queried gene'}: {stats_text}",
                        raw=stats,
                        confidence=0.70,
                        metadata=self._base_metadata_from_normalized_result(
                            result=result,
                            gene=local_gene,
                            extra={
                                "evidence_type": "phenotype_stats",
                                "is_auxiliary": True,
                            },
                        ),
                    )
                )

        return items

    def _build_items_from_normalized_drug(
        self,
        *,
        endpoint: str,
        result: Dict[str, Any],
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        local_gene = (
            self._pick_first_nonempty(
                result,
                ["query_gene", "gene_symbol", "gene_name", "gene", "symbol"],
                default=gene,
            )
            or gene
        )

        summary_text = self._pick_first_nonempty(result, ["summary"])
        if summary_text:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="summary",
                    title=f"{local_gene or 'Gene'} drug connection summary",
                    snippet=summary_text,
                    normalized_text=summary_text,
                    raw=result,
                    confidence=0.89,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={"evidence_type": "drug_summary"},
                    ),
                )
            )

        rows = self._safe_list(result.get("items"))
        for row in rows[: self.max_drug_items_per_result]:
            row = self._to_dict(row) or {}
            drug = self._pick_first_nonempty(row, ["drug_name", "drug", "name"])
            drug_cname = self._pick_first_nonempty(row, ["drug_cname", "cname"])
            connection_count = row.get("connection_count")

            text_parts = []
            if drug:
                text_parts.append(f"{local_gene or 'Gene'} has a pharmacogenomic drug connection with {drug}")
            else:
                text_parts.append(f"{local_gene or 'Gene'} has a pharmacogenomic drug record")
            if drug_cname:
                text_parts.append(f"Chinese name: {drug_cname}")
            if connection_count is not None:
                text_parts.append(f"connection count: {connection_count}")
            text = ". ".join(text_parts).strip()
            if not text:
                text = self._dict_to_sentence(row)

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="items.drug_name",
                    title=f"{local_gene or 'Gene'} drug connection",
                    snippet=drug or drug_cname or text,
                    normalized_text=text or drug or drug_cname or "Drug connection",
                    raw=row,
                    confidence=0.82,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "drug_connection",
                            "drug": drug,
                            "drug_cname": drug_cname,
                            "connection_count": connection_count,
                            "is_partial": not bool(drug or drug_cname),
                        },
                    ),
                )
            )

        groups = self._to_dict(result.get("groups")) or {}
        connections = self._safe_list(groups.get("connections"))
        for row in connections[: self.max_drug_items_per_result]:
            row = self._to_dict(row) or {}
            drug = self._pick_first_nonempty(row, ["drug_name"])
            phenotype = self._pick_first_nonempty(row, ["phenotype"])
            evidence_level = self._pick_first_nonempty(row, ["evidence_level"])
            variant = self._pick_first_nonempty(row, ["variant_haplotypes"])
            url = self._pick_first_nonempty(row, ["url"])

            parts = []
            if drug:
                parts.append(f"{local_gene or 'Gene'} pharmacogenomic connection with {drug}")
            if phenotype:
                parts.append(f"phenotype: {phenotype}")
            if evidence_level:
                parts.append(f"evidence level: {evidence_level}")
            if variant:
                parts.append(f"variant: {variant}")
            if url:
                parts.append(f"url: {url}")

            text = ". ".join(parts).strip() or self._dict_to_sentence(row)
            if not text:
                continue

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="groups.connections",
                    title=f"{local_gene or 'Gene'} pharmacogenomic evidence",
                    snippet=drug or phenotype or text,
                    normalized_text=text,
                    raw=row,
                    confidence=0.86,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "drug_connection_detail",
                            "drug": drug,
                            "phenotype": phenotype,
                            "evidence_level": evidence_level,
                            "variant_haplotypes": variant,
                            "url": url,
                        },
                    ),
                )
            )

        return items

    def _build_items_from_normalized_literature(
        self,
        *,
        endpoint: str,
        result: Dict[str, Any],
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        local_gene = (
            self._pick_first_nonempty(
                result,
                ["query_gene", "gene_symbol", "gene_name", "gene", "symbol"],
                default=gene,
            )
            or gene
        )

        summary_text = self._pick_first_nonempty(result, ["summary"])
        if summary_text:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="summary",
                    title=f"{local_gene or 'Gene'} literature summary",
                    snippet=summary_text,
                    normalized_text=summary_text,
                    raw=result,
                    confidence=0.88,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={"evidence_type": "literature_summary"},
                    ),
                )
            )

        rows = self._safe_list(result.get("items"))
        for row in rows[: self.max_literature_items_per_result]:
            row = self._to_dict(row) or {}
            title = self._pick_first_nonempty(row, ["title", "paper_title", "article_title"])
            snippet = self._pick_first_nonempty(row, ["abstract", "snippet", "summary", "text", "content"])
            pmid = self._pick_first_nonempty(row, ["pmid"])
            journal = self._pick_first_nonempty(row, ["journal"])
            year = self._pick_first_nonempty(row, ["pub_year", "year"])
            pub_date = self._pick_first_nonempty(row, ["pub_date"])
            rank = row.get("rank")

            if title and snippet:
                normalized_text = f"Literature about {local_gene or 'gene'}: {title}. {snippet}"
            elif title:
                normalized_text = f"Literature about {local_gene or 'gene'}: {title}"
            elif snippet:
                normalized_text = snippet
            else:
                normalized_text = self._dict_to_sentence(row)

            if not normalized_text:
                normalized_text = f"{local_gene or 'Gene'} has a literature evidence record with incomplete fields."

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="items.title" if title else ("items.abstract" if snippet else "items.raw"),
                    title=title or f"{local_gene or 'Gene'} literature",
                    snippet=snippet or title or normalized_text,
                    normalized_text=normalized_text,
                    raw=row,
                    confidence=0.84,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "literature",
                            "title": title,
                            "pmid": pmid,
                            "journal": journal,
                            "year": year,
                            "pub_date": pub_date,
                            "rank": rank,
                            "is_partial": not bool(title or snippet),
                        },
                    ),
                )
            )

        groups = self._to_dict(result.get("groups")) or {}
        facets = self._to_dict(groups.get("facets")) or {}

        top_diseases = self._safe_list(facets.get("top_diseases"))
        for row in top_diseases[:5]:
            row = self._to_dict(row) or {}
            disease_name = self._pick_first_nonempty(row, ["cname", "name"])
            count = row.get("count")
            text = f"Top literature-linked disease facet: {disease_name}" if disease_name else self._dict_to_sentence(row)
            if count is not None and text:
                text += f". Count: {count}"

            if text:
                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="groups.facets.top_diseases",
                        title=f"{local_gene or 'Gene'} literature disease facet",
                        snippet=disease_name or text,
                        normalized_text=text,
                        raw=row,
                        confidence=0.72,
                        metadata=self._base_metadata_from_normalized_result(
                            result=result,
                            gene=local_gene,
                            extra={
                                "evidence_type": "literature_facet_disease",
                                "disease": disease_name,
                                "count": count,
                                "is_auxiliary": True,
                            },
                        ),
                    )
                )

        activity_timeline = self._safe_list(facets.get("activity_timeline"))
        if activity_timeline:
            preview = activity_timeline[:5]
            text = self._dict_to_sentence({"activity_timeline_preview": preview})
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="groups.facets.activity_timeline",
                    title=f"{local_gene or 'Gene'} literature timeline",
                    snippet=text,
                    normalized_text=f"Literature activity timeline preview for {local_gene or 'the queried gene'}: {text}",
                    raw=preview,
                    confidence=0.68,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "literature_timeline",
                            "is_auxiliary": True,
                        },
                    ),
                )
            )

        stats = self._to_dict(result.get("stats")) or {}
        if stats.get("total_count") is not None:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="stats.total_count",
                    title=f"{local_gene or 'Gene'} literature total count",
                    snippet=str(stats.get("total_count")),
                    normalized_text=f"Total literature count for {local_gene or 'the queried gene'}: {stats.get('total_count')}",
                    raw=stats,
                    confidence=0.74,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "literature_total_count",
                            "total_count": stats.get("total_count"),
                            "is_auxiliary": True,
                        },
                    ),
                )
            )

        return items

    def _build_items_from_normalized_position(
        self,
        *,
        endpoint: str,
        result: Dict[str, Any],
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        local_gene = (
            self._pick_first_nonempty(
                result,
                ["query_gene", "gene_symbol", "gene_name", "gene", "symbol"],
                default=gene,
            )
            or gene
        )

        summary_text = self._pick_first_nonempty(result, ["summary"])
        if summary_text:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="summary",
                    title=f"{local_gene or 'Gene'} position summary",
                    snippet=summary_text,
                    normalized_text=summary_text,
                    raw=result,
                    confidence=0.93,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={"evidence_type": "position_summary"},
                    ),
                )
            )

        rows = self._safe_list(result.get("items"))
        for row in rows[:10]:
            row = self._to_dict(row) or {}

            assembly = self._pick_first_nonempty(row, ["assembly"])
            location = self._pick_first_nonempty(row, ["location"])
            chromosome = self._pick_first_nonempty(row, ["chromosome", "chr"])
            start = self._pick_first_nonempty(row, ["start"])
            end = self._pick_first_nonempty(row, ["end"])
            cytoband = self._pick_first_nonempty(row, ["cytoband", "band"])
            strand = self._pick_first_nonempty(row, ["strand"])

            parts = []
            if assembly:
                parts.append(f"assembly {assembly}")
            if location:
                parts.append(f"location {location}")
            if chromosome:
                parts.append(f"chromosome {chromosome}")
            if start and end:
                parts.append(f"position {start}-{end}")
            elif start:
                parts.append(f"start {start}")
            if cytoband:
                parts.append(f"cytoband {cytoband}")
            if strand:
                parts.append(f"strand {strand}")

            text = f"{local_gene or 'Gene'} position: {', '.join(parts)}" if parts else self._dict_to_sentence(row)
            if not text:
                continue

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="items.location",
                    title=f"{local_gene or 'Gene'} position",
                    snippet=location or text,
                    normalized_text=text,
                    raw=row,
                    confidence=0.92,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "position",
                            "assembly": assembly,
                            "location": location,
                            "chromosome": chromosome,
                            "start": start,
                            "end": end,
                            "cytoband": cytoband,
                            "strand": strand,
                        },
                    ),
                )
            )

        return items

    def _build_items_from_normalized_lof(
        self,
        *,
        endpoint: str,
        result: Dict[str, Any],
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        local_gene = (
            self._pick_first_nonempty(
                result,
                ["query_gene", "gene_symbol", "gene_name", "gene", "symbol"],
                default=gene,
            )
            or gene
        )

        summary_text = self._pick_first_nonempty(result, ["summary"])
        if summary_text:
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="summary",
                    title=f"{local_gene or 'Gene'} loss-of-function summary",
                    snippet=summary_text,
                    normalized_text=summary_text,
                    raw=result,
                    confidence=0.92,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={"evidence_type": "lof_summary"},
                    ),
                )
            )

        stats = self._to_dict(result.get("stats")) or {}
        if isinstance(stats, dict) and stats:
            score_text = self._dict_to_sentence(stats)
            if score_text:
                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="stats",
                        title=f"{local_gene or 'Gene'} loss-of-function scores",
                        snippet=score_text,
                        normalized_text=f"{local_gene or 'Gene'} loss-of-function / constraint scores: {score_text}",
                        raw=stats,
                        confidence=0.91,
                        metadata=self._base_metadata_from_normalized_result(
                            result=result,
                            gene=local_gene,
                            extra={
                                "evidence_type": "lof_scores",
                                "scores": stats,
                            },
                        ),
                    )
                )

        groups = self._to_dict(result.get("groups")) or {}
        for group_name, rows in groups.items():
            rows = self._safe_list(rows)
            if not rows:
                continue
            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field=f"groups.{group_name}",
                    title=f"{local_gene or 'Gene'} LOF group",
                    snippet=f"{group_name} contains {len(rows)} record(s)",
                    normalized_text=f"Constraint-score source group {group_name} contains {len(rows)} record(s) for {local_gene or 'the queried gene'}.",
                    raw=rows[:3],
                    confidence=0.72,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=local_gene,
                        extra={
                            "evidence_type": "lof_group",
                            "source_name": group_name,
                            "group_count": len(rows),
                            "is_auxiliary": True,
                        },
                    ),
                )
            )

        return items

    def _build_items_from_unknown_normalized_result(
        self,
        *,
        endpoint: str,
        result: Dict[str, Any],
        gene: str,
        query: str,
        intent: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        preferred_texts: List[str] = []

        for key in ["summary"]:
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                preferred_texts.append(value.strip())

        for highlight in self._ensure_string_list(result.get("highlights"))[:5]:
            preferred_texts.append(highlight)

        if not preferred_texts:
            items_list = self._safe_list(result.get("items"))
            if items_list:
                text = self._dict_to_sentence(self._to_dict(items_list[0]) or {})
                if text:
                    preferred_texts.append(text)

        if not preferred_texts:
            text = self._dict_to_sentence(result)
            if text:
                preferred_texts.append(text)

        for text in preferred_texts[:5]:
            items.append(
                self._make_item(
                    endpoint=endpoint or intent or "unknown_endpoint",
                    source_field="raw",
                    title=f"{gene or 'Gene'} evidence",
                    snippet=text,
                    normalized_text=text,
                    raw=result,
                    confidence=0.55,
                    metadata=self._base_metadata_from_normalized_result(
                        result=result,
                        gene=gene,
                        extra={
                            "query": query,
                            "intent": intent,
                            "evidence_type": "generic",
                        },
                    ),
                )
            )

        return items

    # ------------------------------------------------------------------
    # Endpoint dispatch (legacy raw_results path)
    # ------------------------------------------------------------------
    def _build_items_for_endpoint(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
        query: str,
        intent: str,
    ) -> List[EvidenceItem]:
        endpoint = self._normalize_endpoint(endpoint)
        unwrapped = self._unwrap_payload(payload)

        if endpoint == "gene_summary":
            return self._build_gene_summary_items(
                endpoint=endpoint,
                payload=unwrapped,
                gene=gene,
            )

        if endpoint in ("gene_alias_search", "gene_obscure_search"):
            return self._build_alias_items(
                endpoint=endpoint,
                payload=unwrapped,
                gene=gene,
            )

        if endpoint == "gene_position":
            return self._build_position_items(
                endpoint=endpoint,
                payload=unwrapped,
                gene=gene,
            )

        if endpoint == "gene_associated_diseases":
            return self._build_disease_items(
                endpoint=endpoint,
                payload=unwrapped,
                gene=gene,
            )

        if endpoint == "gene_related_phenotypes":
            return self._build_phenotype_items(
                endpoint=endpoint,
                payload=unwrapped,
                gene=gene,
            )

        if endpoint == "gene_drug_connection":
            return self._build_drug_items(
                endpoint=endpoint,
                payload=unwrapped,
                gene=gene,
            )

        if endpoint == "gene_literature":
            return self._build_literature_items(
                endpoint=endpoint,
                payload=unwrapped,
                gene=gene,
            )

        if endpoint == "gene_lof_score":
            return self._build_lof_items(
                endpoint=endpoint,
                payload=unwrapped,
                gene=gene,
            )

        return self._build_generic_items(
            endpoint=endpoint,
            payload=unwrapped,
            gene=gene,
            query=query,
            intent=intent,
        )

    # ------------------------------------------------------------------
    # Endpoint-specific builders (legacy raw_results path)
    # ------------------------------------------------------------------
    def _build_gene_summary_items(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        if isinstance(payload, dict):
            summary = self._pick_first_nonempty(
                payload,
                ["summary", "summary_text", "gene_summary", "description", "desc", "text"],
            )
            name = self._pick_first_nonempty(payload, ["name", "gene", "symbol"], default=gene)
            title = f"{name or gene or 'Gene'} summary".strip()

            if summary:
                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="summary",
                        title=title,
                        snippet=summary,
                        normalized_text=f"{name or gene}: {summary}",
                        raw=payload,
                        confidence=0.98,
                        metadata={"gene": name or gene, "evidence_type": "gene_summary"},
                    )
                )

        elif isinstance(payload, list):
            for row in payload:
                items.extend(
                    self._build_gene_summary_items(
                        endpoint=endpoint,
                        payload=row,
                        gene=gene,
                    )
                )

        return items

    def _build_alias_items(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []
        rows = self._coerce_to_rows(payload)

        for row in rows[: self.max_alias_items_per_result]:
            row = self._to_dict(row) or {}
            alias_values = self._extract_candidate_values(
                row,
                preferred_keys=["alias", "aliases", "symbol", "name", "value", "matched", "candidate", "symbols"],
            )

            if not alias_values and isinstance(row, dict):
                alias_values = self._flatten_scalar_values(row)

            for alias in alias_values[:10]:
                text = f"Alias for {gene or 'gene'}: {alias}" if gene else f"Gene alias: {alias}"
                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="alias",
                        title=f"{gene or 'Gene'} alias",
                        snippet=alias,
                        normalized_text=text,
                        raw=row,
                        confidence=0.85 if endpoint == "gene_alias_search" else 0.75,
                        metadata={"gene": gene, "alias": alias, "evidence_type": "alias"},
                    )
                )

        return items

    def _build_position_items(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []
        rows = self._coerce_to_rows(payload)

        for row in rows:
            row = self._to_dict(row) or {}
            if not isinstance(row, dict):
                continue

            location37 = self._pick_first_nonempty(row, ["location37"])
            location38 = self._pick_first_nonempty(row, ["location38"])

            if location37:
                text = f"{gene or 'Gene'} position in GRCh37: {location37}"
                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="location37",
                        title=f"{gene or 'Gene'} position",
                        snippet=text,
                        normalized_text=text,
                        raw=row,
                        confidence=0.95,
                        metadata={
                            "gene": gene,
                            "assembly": "GRCh37",
                            "location": location37,
                            "evidence_type": "position",
                        },
                    )
                )

            if location38:
                text = f"{gene or 'Gene'} position in GRCh38: {location38}"
                items.append(
                    self._make_item(
                        endpoint=endpoint,
                        source_field="location38",
                        title=f"{gene or 'Gene'} position",
                        snippet=text,
                        normalized_text=text,
                        raw=row,
                        confidence=0.95,
                        metadata={
                            "gene": gene,
                            "assembly": "GRCh38",
                            "location": location38,
                            "evidence_type": "position",
                        },
                    )
                )

            if not location37 and not location38:
                chrom = self._pick_first_nonempty(row, ["chromosome", "chr", "chrom", "seqname"])
                start = self._pick_first_nonempty(row, ["start", "start_pos", "begin"])
                end = self._pick_first_nonempty(row, ["end", "end_pos", "stop"])
                strand = self._pick_first_nonempty(row, ["strand"])
                cytoband = self._pick_first_nonempty(row, ["cytoband", "band"])

                parts = []
                if chrom:
                    parts.append(f"chromosome {chrom}")
                if start and end:
                    parts.append(f"position {start}-{end}")
                elif start:
                    parts.append(f"start {start}")
                if cytoband:
                    parts.append(f"cytoband {cytoband}")
                if strand:
                    parts.append(f"strand {strand}")

                text = f"{gene or 'Gene'} is located at " + ", ".join(parts) if parts else ""
                if not text:
                    text = self._dict_to_sentence(row)

                if text:
                    items.append(
                        self._make_item(
                            endpoint=endpoint,
                            source_field="position",
                            title=f"{gene or 'Gene'} position",
                            snippet=text,
                            normalized_text=text,
                            raw=row,
                            confidence=0.95,
                            metadata={
                                "gene": gene,
                                "chromosome": chrom,
                                "start": start,
                                "end": end,
                                "cytoband": cytoband,
                                "strand": strand,
                                "evidence_type": "position",
                            },
                        )
                    )

        return items

    def _build_disease_items(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []

        if isinstance(payload, dict) and self._looks_like_multisource_disease_payload(payload):
            rows = self._normalize_multisource_disease_payload(payload)
        else:
            rows = self._coerce_to_rows(payload)

        for row in rows[: self.max_disease_items_per_result]:
            row = self._to_dict(row) or {}

            disease = self._pick_first_nonempty(
                row,
                ["disease_name", "disease", "name", "phenotype", "condition", "associated_disease"],
            )
            desc = self._pick_first_nonempty(row, ["description", "summary", "evidence", "text"])
            source_name = self._pick_first_nonempty(row, ["source_name"])
            source_id = self._pick_first_nonempty(row, ["source_id"])
            curie = self._pick_first_nonempty(row, ["curie"])
            inheritance = self._pick_first_nonempty(row, ["inheritance"])
            evidence_level = self._pick_first_nonempty(row, ["evidence_level"])
            panel_name = self._pick_first_nonempty(row, ["panel_name"])
            score = self._pick_first_nonempty(row, ["association_score", "score", "confidence", "weight"])

            if disease:
                text = f"{gene or 'Gene'} is associated with {disease}"
                if source_name:
                    text += f". Source: {source_name}"
                if evidence_level:
                    text += f". Evidence level: {evidence_level}"
                if inheritance:
                    text += f". Inheritance: {inheritance}"
                if desc:
                    text += f". {desc}"
            else:
                text = self._dict_to_sentence(row)

            if not text:
                text = f"{gene or 'Gene'} has an associated disease record with incomplete fields."

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="disease_name" if disease else "raw",
                    title=f"{gene or 'Gene'} associated disease",
                    snippet=disease or text,
                    normalized_text=text,
                    raw=row,
                    confidence=self._safe_float(score, default=0.90),
                    metadata={
                        "gene": gene,
                        "disease": disease,
                        "source_name": source_name,
                        "source_id": source_id,
                        "curie": curie,
                        "inheritance": inheritance,
                        "evidence_level": evidence_level,
                        "panel_name": panel_name,
                        "score": score,
                        "is_partial": not bool(disease),
                        "evidence_type": "disease_association",
                    },
                )
            )

        return items

    def _build_phenotype_items(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []
        rows = self._coerce_to_rows(payload)

        for row in rows[: self.max_phenotype_items_per_result]:
            row = self._to_dict(row) or {}

            phenotype = self._pick_first_nonempty(
                row,
                ["phenotype", "phenotype_name", "name", "hpo_name", "term", "feature"],
            )
            hpo_id = self._pick_first_nonempty(row, ["hpo_id", "id", "term_id"])
            desc = self._pick_first_nonempty(row, ["description", "summary", "text"])

            if phenotype:
                text = f"{gene or 'Gene'} is related to phenotype {phenotype}"
                if hpo_id:
                    text += f" ({hpo_id})"
                if desc:
                    text += f". {desc}"
            else:
                text = self._dict_to_sentence(row)

            if not text:
                text = f"{gene or 'Gene'} has a phenotype record with incomplete fields."

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="phenotype_name" if phenotype else "raw",
                    title=f"{gene or 'Gene'} related phenotype",
                    snippet=phenotype or text,
                    normalized_text=text,
                    raw=row,
                    confidence=0.88,
                    metadata={
                        "gene": gene,
                        "phenotype": phenotype,
                        "hpo_id": hpo_id,
                        "is_partial": not bool(phenotype),
                        "evidence_type": "phenotype_association",
                    },
                )
            )

        return items

    def _build_drug_items(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []
        rows = self._coerce_to_rows(payload)

        for row in rows[: self.max_drug_items_per_result]:
            row = self._to_dict(row) or {}

            drug = self._pick_first_nonempty(
                row,
                ["drug", "drug_name", "name", "compound", "medication"],
            )
            relation = self._pick_first_nonempty(
                row,
                ["relation", "effect", "association", "mechanism", "description", "text"],
            )

            if drug:
                text = f"{gene or 'Gene'} has a drug connection with {drug}"
                if relation:
                    text += f". {relation}"
            else:
                text = self._dict_to_sentence(row)

            if not text:
                text = f"{gene or 'Gene'} has a drug-connection record with incomplete fields."

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="drug_name" if drug else "raw",
                    title=f"{gene or 'Gene'} drug connection",
                    snippet=drug or text,
                    normalized_text=text,
                    raw=row,
                    confidence=0.85,
                    metadata={
                        "gene": gene,
                        "drug": drug,
                        "relation": relation,
                        "is_partial": not bool(drug),
                        "evidence_type": "drug_connection",
                    },
                )
            )

        return items

    def _build_literature_items(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []
        rows = self._coerce_to_rows(payload)

        for row in rows[: self.max_literature_items_per_result]:
            row = self._to_dict(row) or {}

            title = self._pick_first_nonempty(row, ["title", "paper_title", "article_title"])
            abstract = self._pick_first_nonempty(row, ["abstract", "summary", "snippet", "text", "content"])
            pmid = self._pick_first_nonempty(row, ["pmid", "pubmed_id"])
            journal = self._pick_first_nonempty(row, ["journal"])
            year = self._pick_first_nonempty(row, ["year", "pub_year"])
            score = self._pick_first_nonempty(row, ["score", "confidence"])

            if title and abstract:
                text = f"Literature about {gene or 'gene'}: {title}. {abstract}"
            elif title:
                text = f"Literature about {gene or 'gene'}: {title}"
            elif abstract:
                text = abstract
            else:
                text = self._dict_to_sentence(row)

            if not text:
                text = f"{gene or 'Gene'} has a literature evidence record with incomplete fields."

            snippet = abstract or title or text
            metadata = {
                "gene": gene,
                "pmid": pmid,
                "journal": journal,
                "year": year,
                "score": score,
                "is_partial": not bool(title or abstract),
                "evidence_type": "literature",
            }

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="title" if title else "raw",
                    title=title or f"{gene or 'Gene'} literature",
                    snippet=snippet,
                    normalized_text=text,
                    raw=row,
                    confidence=self._safe_float(score, default=0.82),
                    metadata=metadata,
                )
            )

        return items

    def _build_lof_items(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []
        rows = self._coerce_to_rows(payload)

        for row in rows:
            row = self._to_dict(row) or {}

            score = self._pick_first_nonempty(
                row,
                ["lof_score", "score", "pLI", "pli", "oe_lof", "lof", "constraint_score"],
            )
            desc = self._pick_first_nonempty(
                row, ["description", "summary", "interpretation", "text"]
            )

            if score not in (None, ""):
                text = f"{gene or 'Gene'} loss-of-function score is {score}"
                if desc:
                    text += f". {desc}"
            else:
                text = self._dict_to_sentence(row)

            if not text:
                text = f"{gene or 'Gene'} has a loss-of-function record with incomplete fields."

            items.append(
                self._make_item(
                    endpoint=endpoint,
                    source_field="lof_score" if score not in (None, "") else "raw",
                    title=f"{gene or 'Gene'} loss-of-function score",
                    snippet=str(score) if score not in (None, "") else text,
                    normalized_text=text,
                    raw=row,
                    confidence=0.92,
                    metadata={
                        "gene": gene,
                        "lof_score": score,
                        "is_partial": score in (None, ""),
                        "evidence_type": "lof_score",
                    },
                )
            )

        return items

    def _build_generic_items(
        self,
        *,
        endpoint: str,
        payload: Any,
        gene: str,
        query: str,
        intent: str,
    ) -> List[EvidenceItem]:
        items: List[EvidenceItem] = []
        rows = self._coerce_to_rows(payload)

        for row in rows:
            row = self._to_dict(row)
            if isinstance(row, dict):
                text = self._dict_to_sentence(row)
            else:
                text = self._truncate_text(str(row), self.max_text_len)

            if not text:
                continue

            items.append(
                self._make_item(
                    endpoint=endpoint or intent or "unknown_endpoint",
                    source_field="raw",
                    title=f"{gene or 'Gene'} evidence",
                    snippet=text,
                    normalized_text=text,
                    raw=row,
                    confidence=0.60,
                    metadata={
                        "gene": gene,
                        "query": query,
                        "intent": intent,
                        "evidence_type": "generic",
                    },
                )
            )

        return items

    # ------------------------------------------------------------------
    # Core item construction
    # ------------------------------------------------------------------
    def _make_item(
        self,
        *,
        endpoint: str,
        source_field: str,
        title: str,
        snippet: str,
        normalized_text: str,
        raw: Any,
        confidence: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> EvidenceItem:
        title = self._truncate_text(title, 300)
        snippet = self._truncate_text(self._clean_text(snippet), self.max_text_len)
        normalized_text = self._truncate_text(
            self._clean_text(normalized_text), self.max_text_len
        )

        evidence_id = self._make_evidence_id(
            endpoint=endpoint,
            title=title,
            normalized_text=normalized_text,
        )

        item = EvidenceItem(
            evidence_id=evidence_id,
            endpoint=endpoint,
            title=title,
            snippet=snippet,
            normalized_text=normalized_text or snippet or title,
            source_field=source_field,
            citation_label="",
            metadata=metadata or {},
            raw=raw,
            confidence=self._clip_confidence(confidence),
            rank=0,
        )
        item.normalize().validate()
        return item

    # ------------------------------------------------------------------
    # Finalization
    # ------------------------------------------------------------------
    def _finalize_index(
        self,
        *,
        query: str,
        intent: str,
        gene: str,
        items: List[EvidenceItem],
    ) -> EvidenceIndex:
        items = self._deduplicate_items(items)
        items = self._sort_items(items)
        items = items[: self.max_items]
        items = self._assign_citations_and_ranks(items)

        return EvidenceIndex.from_items(
            query=query,
            intent=intent,
            gene=gene,
            items=items,
        )

    # ------------------------------------------------------------------
    # Payload normalization
    # ------------------------------------------------------------------
    def _unwrap_payload(self, payload: Any) -> Any:
        current = payload

        for _ in range(4):
            if not isinstance(current, dict):
                break

            preferred_keys = ["response", "result", "data", "content", "payload"]
            chosen = None
            for key in preferred_keys:
                if key in current and current[key] not in (None, "", [], {}):
                    chosen = current[key]
                    break

            if chosen is None:
                break

            current = chosen

        return current

    def _coerce_to_rows(self, payload: Any) -> List[Any]:
        if payload is None:
            return []

        if isinstance(payload, list):
            return payload

        if isinstance(payload, tuple):
            return list(payload)

        if isinstance(payload, dict):
            if self._looks_like_multisource_disease_payload(payload):
                return self._normalize_multisource_disease_payload(payload)

            for key in ("items", "results", "records", "rows", "list"):
                value = payload.get(key)
                if isinstance(value, list):
                    return value

            if self._looks_like_single_record(payload):
                return [payload]

            return [payload]

        return [payload]

    def _looks_like_single_record(self, d: Dict[str, Any]) -> bool:
        scalar_count = 0
        for v in d.values():
            if isinstance(v, (str, int, float, bool)) or v is None:
                scalar_count += 1
        return scalar_count >= 1

    # ------------------------------------------------------------------
    # Disease multi-source legacy payload helpers
    # ------------------------------------------------------------------
    def _looks_like_multisource_disease_payload(self, payload: Dict[str, Any]) -> bool:
        if not isinstance(payload, dict):
            return False
        known_keys = {"omim", "panel", "G2P", "clingen", "gencc"}
        return len(known_keys.intersection(set(payload.keys()))) >= 1

    def _normalize_multisource_disease_payload(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        associations: List[Dict[str, Any]] = []

        for item in self._safe_list(payload.get("omim")):
            item = self._to_dict(item) or {}
            disease_name = self._safe_str(item.get("disease"))
            if not disease_name:
                continue
            associations.append(
                {
                    "disease_name": disease_name,
                    "source_name": "omim",
                    "source_id": item.get("id"),
                    "association_score": item.get("score"),
                    "inheritance": item.get("inher"),
                    "evidence_level": None,
                    "panel_name": None,
                    "curie": item.get("id"),
                    "description": None,
                }
            )

        for item in self._safe_list(payload.get("panel")):
            item = self._to_dict(item) or {}
            phenotypes = self._safe_list(item.get("phenotypes"))
            for pheno in phenotypes:
                pheno_text = self._safe_str(pheno)
                if not pheno_text:
                    continue
                associations.append(
                    {
                        "disease_name": pheno_text,
                        "source_name": "panel",
                        "source_id": None,
                        "association_score": None,
                        "inheritance": item.get("mode_of_inheritance"),
                        "evidence_level": item.get("evidence_color"),
                        "panel_name": item.get("panel_name"),
                        "curie": None,
                        "description": None,
                    }
                )

        for item in self._safe_list(payload.get("G2P")):
            item = self._to_dict(item) or {}
            disease_name = self._safe_str(item.get("disease_name"))
            if not disease_name:
                continue
            source_id = f"OMIM:{item.get('disease_mim')}" if item.get("disease_mim") else None
            associations.append(
                {
                    "disease_name": disease_name,
                    "source_name": "G2P",
                    "source_id": source_id,
                    "association_score": None,
                    "inheritance": item.get("allelic_requirement"),
                    "evidence_level": item.get("confidence"),
                    "panel_name": item.get("panel"),
                    "curie": source_id,
                    "description": item.get("molecular_mechanism"),
                }
            )

        for item in self._safe_list(payload.get("clingen")):
            item = self._to_dict(item) or {}
            disease_name = self._safe_str(item.get("disease_name"))
            if not disease_name:
                continue
            associations.append(
                {
                    "disease_name": disease_name,
                    "source_name": "clingen",
                    "source_id": item.get("disease_curie"),
                    "association_score": None,
                    "inheritance": item.get("inheritance_models"),
                    "evidence_level": item.get("evidence"),
                    "panel_name": None,
                    "curie": item.get("disease_curie"),
                    "description": None,
                }
            )

        for item in self._safe_list(payload.get("gencc")):
            item = self._to_dict(item) or {}
            disease_name = self._safe_str(item.get("disease_name"))
            if not disease_name:
                continue
            associations.append(
                {
                    "disease_name": disease_name,
                    "source_name": "gencc",
                    "source_id": item.get("disease_original_curie") or item.get("disease_curie"),
                    "association_score": None,
                    "inheritance": item.get("inheritance_models_name") or item.get("inheritance_models_code"),
                    "evidence_level": self._extract_best_gencc_evidence(item),
                    "panel_name": None,
                    "curie": item.get("disease_curie"),
                    "description": item.get("submitted_as_notes"),
                }
            )

        return associations

    def _extract_best_gencc_evidence(self, item: Dict[str, Any]) -> Optional[str]:
        evidence = self._safe_str(item.get("evidence"))
        if evidence:
            return evidence

        nested = item.get("data")
        if isinstance(nested, list):
            for row in nested:
                row = self._to_dict(row) or {}
                ev = self._safe_str(row.get("evidence"))
                if ev:
                    return ev
        return None

    # ------------------------------------------------------------------
    # Dedup / sort / citation
    # ------------------------------------------------------------------
    def _deduplicate_items(self, items: List[EvidenceItem]) -> List[EvidenceItem]:
        seen: Dict[str, EvidenceItem] = {}

        for item in items:
            sig = self._dedup_signature(item)
            old = seen.get(sig)

            if old is None:
                seen[sig] = item
                continue

            choose_new = False
            if item.confidence > old.confidence:
                choose_new = True
            elif item.confidence == old.confidence:
                if len(item.normalized_text) > len(old.normalized_text):
                    choose_new = True

            if choose_new:
                seen[sig] = item

        return list(seen.values())

    def _sort_items(self, items: List[EvidenceItem]) -> List[EvidenceItem]:
        def endpoint_priority(endpoint: str) -> int:
            priority = {
                "gene_summary": 1,
                "gene_position": 2,
                "gene_associated_diseases": 3,
                "gene_related_phenotypes": 4,
                "gene_drug_connection": 5,
                "gene_lof_score": 6,
                "gene_literature": 7,
                "gene_alias_search": 8,
                "gene_obscure_search": 9,
                "unknown_endpoint": 99,
            }
            return priority.get(endpoint, 99)

        def evidence_type_priority(item: EvidenceItem) -> int:
            metadata = self._to_dict(getattr(item, "metadata", None)) or {}
            evidence_type = metadata.get("evidence_type")
            order = {
                "gene_summary": 1,
                "gene_summary_highlight": 2,
                "position_summary": 3,
                "position": 4,
                "disease_summary": 5,
                "disease_association": 6,
                "disease_group": 7,
                "disease_source_counts": 8,
                "phenotype_summary": 9,
                "phenotype_association": 10,
                "phenotype_group": 11,
                "phenotype_stats": 12,
                "drug_summary": 13,
                "drug_connection": 14,
                "drug_connection_detail": 15,
                "lof_summary": 16,
                "lof_scores": 17,
                "lof_group": 18,
                "literature_summary": 19,
                "literature": 20,
                "literature_facet_disease": 21,
                "literature_timeline": 22,
                "literature_total_count": 23,
                "alias_summary": 24,
                "alias_candidate": 25,
                "search_hit_summary": 26,
                "search_hit": 27,
                "generic": 99,
            }
            return order.get(evidence_type, 50)

        return sorted(
            items,
            key=lambda x: (
                endpoint_priority(x.endpoint),
                evidence_type_priority(x),
                -x.confidence,
                -len(x.normalized_text or ""),
                x.evidence_id,
            ),
        )

    def _assign_citations_and_ranks(self, items: List[EvidenceItem]) -> List[EvidenceItem]:
        for idx, item in enumerate(items, start=1):
            item.rank = idx
            item.citation_label = make_citation_label(idx)
        return items

    # ------------------------------------------------------------------
    # Normalized-result helpers
    # ------------------------------------------------------------------
    def _resolve_endpoint_from_normalized_result(
        self,
        result: Dict[str, Any],
        category: str,
    ) -> str:
        endpoint = result.get("endpoint")
        if isinstance(endpoint, str) and endpoint.strip():
            return self._normalize_endpoint(endpoint)

        source = self._to_dict(result.get("source")) or {}
        for key in ["endpoint_name", "resolved_endpoint_name", "requested_endpoint_name"]:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return self._normalize_endpoint(value)

        result_type = result.get("result_type")
        if isinstance(result_type, str) and result_type.strip():
            mapped = self._map_result_type_to_endpoint(result_type)
            if mapped:
                return mapped

        metadata = self._to_dict(result.get("metadata")) or {}
        for key in ["resolved_endpoint_name", "requested_endpoint_name"]:
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return self._normalize_endpoint(value)

        if category in CATEGORY_TO_ENDPOINT:
            return CATEGORY_TO_ENDPOINT[category]

        return "unknown_endpoint"

    def _map_result_type_to_endpoint(self, result_type: str) -> str:
        value = self._clean_text(result_type)
        mapping = {
            "gene_alias_search": "gene_alias_search",
            "gene_disease_association_search": "gene_associated_diseases",
            "gene_evidence_search": "gene_literature",
            "gene_literature": "gene_literature",
            "gene_summary_search": "gene_summary",
            "gene_summary": "gene_summary",
            "gene_position_search": "gene_position",
            "gene_position": "gene_position",
            "gene_phenotype_search": "gene_related_phenotypes",
            "gene_related_phenotypes": "gene_related_phenotypes",
            "gene_drug_search": "gene_drug_connection",
            "gene_drug_connection": "gene_drug_connection",
            "gene_lof_score_search": "gene_lof_score",
            "gene_lof_score": "gene_lof_score",
            "gene_obscure_search": "gene_obscure_search",
        }
        return mapping.get(value, value if value in SUPPORTED_ENDPOINTS else "")

    def _base_metadata_from_normalized_result(
        self,
        *,
        result: Dict[str, Any],
        gene: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        metadata = {
            "gene": gene,
            "endpoint": result.get("endpoint"),
            "category": result.get("category"),
            "shape": result.get("shape"),
            "count": result.get("count"),
            "task_id": result.get("task_id"),
            "task_name": result.get("task_name"),
            "result_id": result.get("result_id"),
            "result_type": result.get("result_type"),
            "source": self._to_dict(result.get("source")) or {},
            "llm_enhanced": bool(result.get("llm_enhanced", False)),
            "llm_confidence": result.get("llm_confidence"),
        }
        if extra:
            metadata.update(extra)
        return metadata

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _state_get(self, state: Union[Dict[str, Any], Any], name: str, default: Any = None) -> Any:
        if isinstance(state, dict):
            return state.get(name, default)
        return getattr(state, name, default)

    def _extract_query_from_state(
        self,
        state: Union[Dict[str, Any], Any],
        parsed_query: Dict[str, Any],
    ) -> str:
        if isinstance(parsed_query, dict):
            raw_query = parsed_query.get("raw_query")
            if isinstance(raw_query, str) and raw_query.strip():
                return raw_query.strip()

            query = parsed_query.get("query")
            if isinstance(query, str) and query.strip():
                return query.strip()

        request = self._to_dict(self._state_get(state, "request", {})) or {}
        if isinstance(request, dict):
            for key in ("query", "user_query", "text", "input"):
                v = request.get(key)
                if isinstance(v, str) and v.strip():
                    return v.strip()

        for key in ("query", "raw_query", "user_query", "input_text"):
            v = self._state_get(state, key)
            if isinstance(v, str) and v.strip():
                return v.strip()

        return ""

    def _extract_intent_from_parsed_query(self, parsed_query: Dict[str, Any]) -> str:
        intents = parsed_query.get("intents")
        if isinstance(intents, list) and intents:
            first = intents[0]
            if isinstance(first, str) and first.strip():
                return first.strip()

        intent = parsed_query.get("intent")
        if isinstance(intent, str) and intent.strip():
            return intent.strip()

        return ""

    def _extract_gene_from_parsed_query(self, parsed_query: Dict[str, Any]) -> str:
        for key in ("gene", "gene_symbol", "symbol", "genename", "gene_name"):
            value = parsed_query.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        entities = parsed_query.get("entities")
        if isinstance(entities, list):
            for x in entities:
                if isinstance(x, str) and x.strip():
                    return x.strip()

        return ""

    # ------------------------------------------------------------------
    # Generic conversion / field utilities
    # ------------------------------------------------------------------
    def _to_dict(self, obj: Any) -> Any:
        if obj is None:
            return None

        if isinstance(obj, dict):
            return {k: self._to_dict(v) for k, v in obj.items()}

        if isinstance(obj, (list, tuple)):
            return [self._to_dict(x) for x in obj]

        if is_dataclass(obj):
            return asdict(obj)

        if hasattr(obj, "model_dump") and callable(getattr(obj, "model_dump")):
            try:
                return obj.model_dump()
            except Exception:
                pass

        if hasattr(obj, "dict") and callable(getattr(obj, "dict")):
            try:
                return obj.dict()
            except Exception:
                pass

        if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
            try:
                return obj.to_dict()
            except Exception:
                pass

        if hasattr(obj, "__dict__"):
            try:
                return {
                    k: self._to_dict(v)
                    for k, v in vars(obj).items()
                    if not k.startswith("_")
                }
            except Exception:
                pass

        return obj

    def _safe_list(self, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]

    def _safe_str(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _ensure_string_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        out: List[str] = []
        seen = set()
        for item in value:
            if item is None:
                continue
            s = self._clean_text(item)
            if not s:
                continue
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    def _pick_first_nonempty(
        self,
        row: Dict[str, Any],
        keys: Sequence[str],
        default: str = "",
    ) -> str:
        for key in keys:
            if key in row:
                value = row[key]
                if value is None:
                    continue
                if isinstance(value, (list, tuple)):
                    if value:
                        return self._clean_text(", ".join(self._to_scalar_list(value)))
                cleaned = self._clean_text(str(value))
                if cleaned:
                    return cleaned
        return default

    def _extract_candidate_values(
        self,
        row: Dict[str, Any],
        *,
        preferred_keys: Sequence[str],
    ) -> List[str]:
        values: List[str] = []

        for key in preferred_keys:
            if key not in row:
                continue

            value = row[key]
            if value is None:
                continue

            if isinstance(value, list):
                for x in value:
                    s = self._clean_text(str(x))
                    if s:
                        values.append(s)
            else:
                s = self._clean_text(str(value))
                if s:
                    values.append(s)

        out: List[str] = []
        seen = set()
        for v in values:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    def _flatten_scalar_values(self, row: Dict[str, Any]) -> List[str]:
        out: List[str] = []
        for value in row.values():
            if isinstance(value, (str, int, float, bool)):
                s = self._clean_text(str(value))
                if s:
                    out.append(s)
            elif isinstance(value, list):
                for x in value:
                    if isinstance(x, (str, int, float, bool)):
                        s = self._clean_text(str(x))
                        if s:
                            out.append(s)
        return out

    def _dict_to_sentence(self, row: Dict[str, Any]) -> str:
        pairs: List[str] = []
        for key, value in row.items():
            if value is None:
                continue

            if isinstance(value, (str, int, float, bool)):
                v = self._clean_text(str(value))
                if v:
                    pairs.append(f"{key}: {v}")
            elif isinstance(value, list):
                scalars = self._to_scalar_list(value)
                if scalars:
                    pairs.append(f"{key}: {', '.join(scalars)}")
            elif isinstance(value, dict):
                inner = self._dict_to_sentence(value)
                if inner:
                    pairs.append(f"{key}: {inner}")

        text = "; ".join(pairs)
        return self._truncate_text(text, self.max_text_len)

    def _to_scalar_list(self, values: Iterable[Any]) -> List[str]:
        out: List[str] = []
        for x in values:
            if isinstance(x, (str, int, float, bool)):
                s = self._clean_text(str(x))
                if s:
                    out.append(s)
        return out

    def _clean_text(self, text: Any) -> str:
        if text is None:
            return ""
        s = str(text)
        s = s.replace("\r\n", "\n").replace("\r", "\n")
        s = " ".join(s.split())
        return s.strip()

    def _truncate_text(self, text: str, limit: int) -> str:
        text = self._clean_text(text)
        if len(text) <= limit:
            return text
        return text[: max(0, limit - 3)].rstrip() + "..."

    def _extract_gene_from_payload(self, payload: Any) -> str:
        payload = self._to_dict(payload)

        if isinstance(payload, list):
            for item in payload:
                item = self._to_dict(item) or {}
                for key in ("query_gene", "gene", "gene_symbol", "symbol", "genename", "gene_name"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()

        if isinstance(payload, dict):
            for key in ("query_gene", "gene", "gene_symbol", "symbol", "genename", "gene_name"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

            for list_key in ("items", "results", "records", "rows"):
                value = payload.get(list_key)
                if isinstance(value, list):
                    gene = self._extract_gene_from_payload(value)
                    if gene:
                        return gene

        return ""

    def _make_evidence_id(self, *, endpoint: str, title: str, normalized_text: str) -> str:
        payload = f"{endpoint}||{title}||{normalized_text[:200]}"
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
        return f"{endpoint}_{digest}"

    def _dedup_signature(self, item: EvidenceItem) -> str:
        metadata = self._to_dict(getattr(item, "metadata", None)) or {}
        evidence_type = metadata.get("evidence_type", "")
        source_name = metadata.get("source_name", "")
        curie = metadata.get("curie", "")
        disease = metadata.get("disease", "")
        phenotype = metadata.get("phenotype", "")
        drug = metadata.get("drug", "")
        pmid = metadata.get("pmid", "")
        title = metadata.get("title", "")

        base = (
            f"{item.endpoint}||{evidence_type}||{source_name}||{curie}||{pmid}||{title}||"
            f"{disease}||{phenotype}||{drug}||{(item.normalized_text or item.snippet or '').lower()}"
        )
        return hashlib.sha1(base.encode("utf-8")).hexdigest()

    def _normalize_endpoint(self, endpoint: Any) -> str:
        endpoint = self._clean_text(endpoint)
        return endpoint or "unknown_endpoint"

    def _clip_confidence(self, value: Any) -> float:
        v = self._safe_float(value, default=0.0)
        if v < 0.0:
            return 0.0
        if v > 1.0:
            return 1.0
        return v

    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        if value is None or value == "":
            return default
        try:
            return float(value)
        except Exception:
            return default

    # ------------------------------------------------------------------
    # Static convenience APIs
    # ------------------------------------------------------------------
    @classmethod
    def build_index(
        cls,
        *,
        query: str,
        intent: str,
        gene: str,
        raw_results: Dict[str, Any],
        debug: bool = False,
        max_items: int = 80,
    ) -> EvidenceIndex:
        builder = cls(debug=debug, max_items=max_items)
        return builder.build(
            query=query,
            intent=intent,
            gene=gene,
            raw_results=raw_results,
        )

    @classmethod
    def build_index_from_state(
        cls,
        state: Union[Dict[str, Any], Any],
        *,
        debug: bool = False,
        max_items: int = 80,
    ) -> EvidenceIndex:
        builder = cls(debug=debug, max_items=max_items)
        return builder.build_from_state(state)


# ----------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------
def _demo_gene_summary() -> None:
    raw_results = {
        "gene_summary": {
            "name": "TP53",
            "summary": "TP53 is a tumor suppressor gene involved in cell cycle regulation and apoptosis."
        }
    }

    index = EvidenceIndexBuilder.build_index(
        query="What does TP53 do?",
        intent="gene_summary",
        gene="TP53",
        raw_results=raw_results,
        debug=True,
    )

    print("=" * 80)
    print("Demo 1: gene_summary")
    print("=" * 80)
    print(index.to_pretty_json())


def _demo_multi_endpoint() -> None:
    raw_results = {
        "gene_summary": {
            "name": "TP53",
            "summary": "TP53 is a tumor suppressor gene."
        },
        "gene_associated_diseases": {
            "clingen": [
                {
                    "disease_name": "Li-Fraumeni syndrome",
                    "disease_curie": "MONDO:0018875",
                    "evidence": "Definitive",
                    "inheritance_models": "AD",
                }
            ],
            "panel": [
                {
                    "phenotypes": ["Breast cancer"],
                    "panel_name": "Breast cancer panel",
                    "evidence_color": "Expert Review Green",
                    "mode_of_inheritance": "MONOALLELIC",
                }
            ],
        },
        "gene_literature": [
            {
                "title": "TP53 and human cancer",
                "abstract": "This paper reviews TP53 function and cancer association.",
                "pmid": "12345678",
                "journal": "Nature Reviews Cancer",
                "year": "2021",
            }
        ],
    }

    index = EvidenceIndexBuilder.build_index(
        query="What diseases are associated with TP53?",
        intent="gene_associated_diseases",
        gene="TP53",
        raw_results=raw_results,
        debug=True,
    )

    print("\n" + "=" * 80)
    print("Demo 2: multi-endpoint")
    print("=" * 80)
    print(index.to_pretty_json())


def _demo_wrapped_payload() -> None:
    raw_results = {
        "gene_position": {
            "success": True,
            "response": {
                "chromosome": "17",
                "start": 7661779,
                "end": 7687550,
                "strand": "-",
            }
        }
    }

    index = EvidenceIndexBuilder.build_index(
        query="Where is TP53 located?",
        intent="gene_position",
        gene="TP53",
        raw_results=raw_results,
        debug=True,
    )

    print("\n" + "=" * 80)
    print("Demo 3: wrapped payload")
    print("=" * 80)
    print(index.to_pretty_json())


def _demo_normalized_results() -> None:
    normalized_results = [
        {
            "endpoint": "gene_associated_diseases",
            "category": "disease_association",
            "shape": "grouped_buckets",
            "query_gene": "TP53",
            "summary": "TP53 is associated with diseases such as Li-Fraumeni syndrome.",
            "items": [
                {
                    "source_name": "panel",
                    "disease_name": "Breast cancer",
                    "evidence_level": "Expert Review Green",
                },
                {
                    "source_name": "clingen",
                    "disease_name": "Li-Fraumeni syndrome",
                    "curie": "MONDO:0018875",
                    "evidence_level": "Definitive",
                    "inheritance": "AD",
                }
            ],
            "groups": {
                "panel": [{"panel_name": "Breast cancer panel"}],
                "clingen": [{"disease_name": "Li-Fraumeni syndrome"}],
            },
            "stats": {
                "source_counts": {"panel": 1, "clingen": 1},
            },
            "highlights": ["Breast cancer", "Li-Fraumeni syndrome"],
            "source": {
                "endpoint_name": "gene_associated_diseases",
            },
        },
        {
            "endpoint": "gene_literature",
            "category": "literature",
            "shape": "grouped_buckets",
            "query_gene": "TP53",
            "summary": "Found 1 literature record for TP53.",
            "items": [
                {
                    "title": "TP53 and breast cancer",
                    "abstract": "TP53 mutations are common in breast cancer.",
                    "pub_year": 2024,
                    "pmid": "12345678",
                    "rank": 1,
                }
            ],
            "groups": {
                "facets": {
                    "top_diseases": [{"cname": "乳腺癌", "count": 100}],
                }
            },
            "stats": {
                "total_count": 1,
            },
            "source": {
                "endpoint_name": "gene_literature",
            },
        },
    ]

    index = EvidenceIndexBuilder(debug=True).build_from_normalized_results(
        normalized_results=normalized_results,
        query="帮我查 TP53 的相关疾病和证据，聚焦乳腺癌",
        intent="disease_association",
        gene="TP53",
    )

    print("\n" + "=" * 80)
    print("Demo 4: normalized_results")
    print("=" * 80)
    print(index.to_pretty_json())


if __name__ == "__main__":
    print("=== evidence_index_builder.py Demo ===")
    _demo_gene_summary()
    _demo_multi_endpoint()
    _demo_wrapped_payload()
    _demo_normalized_results()