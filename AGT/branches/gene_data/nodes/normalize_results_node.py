#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AGT Gene Data Normalize Results Node

normalize_results_node.py

职责：
1. 读取 state.raw_results / state.raw_result_bundle
2. 对原始结果进行标准化
3. 输出统一 normalized_results 到 state
4. 为 assemble_output_node / build_evidence_index_node 提供稳定输入

设计原则：
- endpoint-aware normalization 为主，shape-aware fallback 为辅
- 规则层负责结构稳定，LLM 层负责增强摘要
- 尽量统一输出：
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
      "raw_payload": {...}   # debug时保留
    }

支持 normalize_mode:
- rule
- llm
- hybrid
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from AGT.branches.gene_data.schemas.state_schema import GeneDataState
from AGT.branches.gene_data.schemas.raw_result_schema import RawResult


class NormalizeResultsNode:
    DEFAULT_NORMALIZE_MODE = "hybrid"

    CATEGORY_MAP = {
        "gene_summary": "summary",
        "gene_position": "genomic_position",
        "gene_obscure_search": "search_hit",
        "gene_alias_search": "alias_candidate",
        "gene_associated_diseases": "disease_association",
        "gene_related_phenotypes": "phenotype_association",
        "gene_lof_score": "constraint_score",
        "gene_drug_connection": "pharmacogenomics",
        "gene_literature": "literature",
    }

    SHAPE_MAP = {
        "gene_summary": "single_object",
        "gene_position": "single_object",
        "gene_obscure_search": "flat_list",
        "gene_alias_search": "flat_list",
        "gene_associated_diseases": "grouped_buckets",
        "gene_related_phenotypes": "hierarchical_tree",
        "gene_lof_score": "grouped_buckets",
        "gene_drug_connection": "nested_list",
        "gene_literature": "grouped_buckets",
    }

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        llm_client: Optional[Any] = None,
        prompt_runner: Optional[Any] = None,
    ) -> None:
        self.config = config or {}
        self.llm_client = llm_client
        self.prompt_runner = prompt_runner

        self.debug = bool(self.config.get("debug", False))
        self.normalize_mode = str(
            self.config.get("normalize_mode", self.DEFAULT_NORMALIZE_MODE)
        ).strip().lower()

        if self.normalize_mode not in {"rule", "llm", "hybrid"}:
            self.normalize_mode = self.DEFAULT_NORMALIZE_MODE

        self.enable_llm_item_enhancement = bool(
            self.config.get("enable_llm_item_enhancement", True)
        )
        self.enable_llm_global_summary = bool(
            self.config.get("enable_llm_global_summary", True)
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, state: GeneDataState) -> GeneDataState:
        self._validate_state(state)

        normalized_results: List[Dict[str, Any]] = []
        llm_trace: List[Dict[str, Any]] = []

        for raw_result in state.raw_results:
            rule_item = self._normalize_one_raw_result(raw_result)

            if self.normalize_mode == "rule":
                normalized_results.append(rule_item)
                continue

            if self.normalize_mode in {"llm", "hybrid"} and self.enable_llm_item_enhancement:
                try:
                    llm_item = self._llm_enhance_one_normalized_item(
                        raw_result=raw_result,
                        rule_item=rule_item,
                    )
                    if llm_item:
                        llm_trace.append(
                            {
                                "result_id": getattr(raw_result, "result_id", None),
                                "endpoint": rule_item.get("endpoint"),
                                "type": "item_enhancement",
                                "success": True,
                            }
                        )

                        normalized_results.append(
                            self._merge_rule_and_llm_item(
                                rule_item=rule_item,
                                llm_item=llm_item,
                                prefer_llm=(self.normalize_mode == "llm"),
                            )
                        )
                        continue

                except Exception as exc:
                    llm_trace.append(
                        {
                            "result_id": getattr(raw_result, "result_id", None),
                            "endpoint": rule_item.get("endpoint"),
                            "type": "item_enhancement",
                            "success": False,
                            "error": f"{type(exc).__name__}: {str(exc)}",
                        }
                    )

            normalized_results.append(rule_item)

        merged_view = self._build_merged_view(normalized_results)

        if (
            self.normalize_mode in {"llm", "hybrid"}
            and self.enable_llm_global_summary
            and self._llm_available()
        ):
            try:
                llm_global = self._llm_build_global_summary(
                    normalized_results=normalized_results,
                    merged_view=merged_view,
                    state=state,
                )
                if llm_global:
                    merged_view = self._merge_global_summary(
                        merged_view=merged_view,
                        llm_global=llm_global,
                    )
                    llm_trace.append({"type": "global_summary", "success": True})
            except Exception as exc:
                llm_trace.append(
                    {
                        "type": "global_summary",
                        "success": False,
                        "error": f"{type(exc).__name__}: {str(exc)}",
                    }
                )

        state.normalized_results = normalized_results
        state.status = "results_normalized"

        if state.meta is None:
            state.meta = {}

        state.meta["normalize_results_node"] = {
            "node": "normalize_results_node",
            "normalize_mode": self.normalize_mode,
            "raw_result_count": len(state.raw_results),
            "normalized_result_count": len(normalized_results),
            "llm_available": self._llm_available(),
        }
        state.meta["normalize_results_node_llm_trace"] = llm_trace
        state.meta["normalized_merged_view"] = merged_view

        return state

    def invoke(self, state: GeneDataState) -> GeneDataState:
        return self.run(state)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_state(self, state: Any) -> None:
        if state is None:
            raise ValueError("NormalizeResultsNode received empty state.")
        if not isinstance(state, GeneDataState):
            raise TypeError(
                f"NormalizeResultsNode expects GeneDataState, got {type(state).__name__}."
            )
        if state.raw_results is None:
            raise ValueError("GeneDataState.raw_results cannot be None.")

    # ------------------------------------------------------------------
    # Core normalization
    # ------------------------------------------------------------------

    def _normalize_one_raw_result(self, raw_result: RawResult) -> Dict[str, Any]:
        endpoint = self._extract_endpoint_name(raw_result) or (raw_result.result_type or "generic")
        query_gene = self._extract_gene_symbol(raw_result)
        source = self._build_source_block(raw_result)
        error = self._build_error_block(raw_result)
        metadata = raw_result.metadata or {}
        raw_payload = raw_result.raw_payload if self.debug else None

        base = {
            "endpoint": endpoint,
            "category": self.CATEGORY_MAP.get(endpoint, self._infer_category(raw_result)),
            "shape": self.SHAPE_MAP.get(endpoint, self._infer_shape(raw_result.raw_payload)),
            "result_type": raw_result.result_type,
            "task_id": raw_result.task_id,
            "result_id": raw_result.result_id,
            "success": bool(raw_result.success),
            "query_gene": query_gene,
            "count": 0,
            "items": [],
            "groups": {},
            "stats": {},
            "highlights": [],
            "summary": None,
            "source": source,
            "error": error,
            "metadata": metadata,
            "raw_payload": raw_payload,
        }

        if not raw_result.success:
            base["summary"] = "Execution failed or returned no usable result."
            return base

        handler_map = {
            "gene_summary": self._normalize_endpoint_gene_summary,
            "gene_position": self._normalize_endpoint_gene_position,
            "gene_obscure_search": self._normalize_endpoint_gene_obscure_search,
            "gene_alias_search": self._normalize_endpoint_gene_alias_search,
            "gene_associated_diseases": self._normalize_endpoint_gene_associated_diseases,
            "gene_related_phenotypes": self._normalize_endpoint_gene_related_phenotypes,
            "gene_lof_score": self._normalize_endpoint_gene_lof_score,
            "gene_drug_connection": self._normalize_endpoint_gene_drug_connection,
            "gene_literature": self._normalize_endpoint_gene_literature,
        }

        handler = handler_map.get(endpoint, self._normalize_generic_result)
        normalized = handler(raw_result=raw_result, base=base)

        normalized["count"] = self._infer_count_from_normalized(normalized)
        normalized["highlights"] = self._dedupe_str_list(normalized.get("highlights", []))
        if not normalized.get("summary"):
            normalized["summary"] = self._build_summary_from_normalized(normalized)

        return normalized

    # ------------------------------------------------------------------
    # Endpoint-aware normalizers
    # ------------------------------------------------------------------

    def _normalize_endpoint_gene_summary(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload or {}
        gene = None
        summary_text = None
        omim_id = None

        if isinstance(payload, dict):
            gene = payload.get("name") or payload.get("symbol") or base.get("query_gene")
            summary_text = payload.get("summary") or payload.get("description")
            omim_id = payload.get("omimid") or payload.get("omim_id")

        if summary_text is None and raw_result.records:
            first_payload = raw_result.records[0].payload or {}
            if isinstance(first_payload, dict):
                gene = gene or first_payload.get("name") or first_payload.get("symbol")
                summary_text = first_payload.get("summary") or first_payload.get("description")
                omim_id = omim_id or first_payload.get("omimid") or first_payload.get("omim_id")

        item = {
            "gene": gene or base.get("query_gene"),
            "summary": summary_text,
            "omim_id": omim_id,
        }

        base["items"] = [item] if any(v is not None for v in item.values()) else []
        base["highlights"] = [summary_text[:160]] if summary_text else []
        return base

    def _normalize_endpoint_gene_position(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload or {}
        items: List[Dict[str, Any]] = []

        if isinstance(payload, dict):
            location37 = payload.get("location37")
            location38 = payload.get("location38")

            if location37:
                items.append({"assembly": "GRCh37", "location": location37})
            if location38:
                items.append({"assembly": "GRCh38", "location": location38})

            if not items:
                candidate = {
                    "assembly": payload.get("assembly"),
                    "chromosome": payload.get("chromosome") or payload.get("chr"),
                    "start": payload.get("start"),
                    "end": payload.get("end"),
                    "cytoband": payload.get("cytoband") or payload.get("band"),
                    "strand": payload.get("strand"),
                }
                if any(v is not None for v in candidate.values()):
                    items.append(candidate)

        base["items"] = items
        base["highlights"] = [
            f"{x.get('assembly')}: {x.get('location')}"
            for x in items
            if x.get("assembly") and x.get("location")
        ]
        return base

    def _normalize_endpoint_gene_obscure_search(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload
        rows = self._ensure_list(payload if isinstance(payload, list) else None)

        if not rows and raw_result.records:
            rows = [r.payload for r in raw_result.records if isinstance(r.payload, dict)]

        items: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            items.append(
                {
                    "gene_id": row.get("id"),
                    "gene": row.get("name"),
                    "gene_cname": row.get("cname"),
                    "summary": row.get("summary"),
                }
            )

        base["items"] = items
        if items:
            first = items[0]
            if first.get("gene"):
                base["highlights"].append(f"Top hit: {first['gene']}")
        return base

    def _normalize_endpoint_gene_alias_search(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload
        rows = self._ensure_list(payload if isinstance(payload, list) else None)

        if not rows and raw_result.records:
            rows = [r.payload for r in raw_result.records if isinstance(r.payload, dict)]

        items: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            items.append(
                {
                    "gene_id": row.get("id"),
                    "gene": row.get("name"),
                    "gene_cname": row.get("cname"),
                    "matched_symbol": row.get("symbols"),
                    "summary": row.get("summary"),
                }
            )

        base["items"] = items
        base["highlights"] = [
            f"Matched symbol: {x.get('matched_symbol')}"
            for x in items[:5]
            if x.get("matched_symbol")
        ]
        return base

    def _normalize_endpoint_gene_associated_diseases(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload or {}
        groups: Dict[str, List[Dict[str, Any]]] = {
            "omim": [],
            "panel": [],
            "G2P": [],
            "clingen": [],
            "gencc": [],
        }
        flattened_items: List[Dict[str, Any]] = []

        if isinstance(payload, dict):
            for item in self._ensure_list(payload.get("omim")):
                if not isinstance(item, dict):
                    continue
                row = {
                    "source_name": "omim",
                    "disease_name": item.get("disease"),
                    "source_id": item.get("id"),
                    "inheritance": item.get("inher"),
                    "association_score": item.get("score"),
                }
                groups["omim"].append(row)
                flattened_items.append(row)

            for item in self._ensure_list(payload.get("panel")):
                if not isinstance(item, dict):
                    continue
                row = {
                    "source_name": "panel",
                    "panel_name": item.get("panel_name"),
                    "panel_version": item.get("panel_version"),
                    "panel_created": item.get("panel_created"),
                    "entity_name": item.get("entity_name"),
                    "evidence_level": item.get("evidence_color"),
                    "inheritance": item.get("mode_of_inheritance"),
                    "phenotypes": self._ensure_list(item.get("phenotypes")),
                }
                groups["panel"].append(row)
                for ph in self._ensure_list(item.get("phenotypes")):
                    if self._safe_str(ph):
                        flattened_items.append(
                            {
                                "source_name": "panel",
                                "disease_name": ph,
                                "panel_name": item.get("panel_name"),
                                "panel_version": item.get("panel_version"),
                                "panel_created": item.get("panel_created"),
                                "evidence_level": item.get("evidence_color"),
                                "inheritance": item.get("mode_of_inheritance"),
                            }
                        )

            for item in self._ensure_list(payload.get("G2P")):
                if not isinstance(item, dict):
                    continue
                row = {
                    "source_name": "G2P",
                    "g2p_id": item.get("g2p_id"),
                    "gene_symbol": item.get("gene_symbol"),
                    "disease_name": item.get("disease_name"),
                    "disease_mim": item.get("disease_mim"),
                    "inheritance": item.get("allelic_requirement"),
                    "evidence_level": item.get("confidence"),
                    "molecular_mechanism": item.get("molecular_mechanism"),
                    "panel_name": item.get("panel"),
                }
                groups["G2P"].append(row)
                flattened_items.append(row)

            for item in self._ensure_list(payload.get("clingen")):
                if not isinstance(item, dict):
                    continue
                row = {
                    "source_name": "clingen",
                    "disease_name": item.get("disease_name"),
                    "disease_curie": item.get("disease_curie"),
                    "inheritance": item.get("inheritance_models"),
                    "evidence_level": item.get("evidence"),
                    "report_url": item.get("report_url"),
                    "submitted_run_date": item.get("submitted_run_date"),
                }
                groups["clingen"].append(row)
                flattened_items.append(row)

            for item in self._ensure_list(payload.get("gencc")):
                if not isinstance(item, dict):
                    continue
                row = {
                    "source_name": "gencc",
                    "disease_name": item.get("disease_name"),
                    "disease_curie": item.get("disease_curie"),
                    "disease_original_curie": item.get("disease_original_curie"),
                    "disease_cname": item.get("c_name"),
                    "inheritance": item.get("inheritance_models_name")
                    or item.get("inheritance_models_code"),
                    "classification_curie": item.get("classification_curie"),
                    "evidence_level": self._extract_best_gencc_evidence(item),
                }
                groups["gencc"].append(row)
                flattened_items.append(row)

        base["groups"] = groups
        base["items"] = self._deduplicate_dict_items(
            flattened_items,
            key_fields=["source_name", "disease_name", "source_id", "disease_curie", "panel_name"],
        )
        base["stats"] = {
            "source_counts": {k: len(v) for k, v in groups.items()},
        }
        base["highlights"] = [
            x.get("disease_name")
            for x in base["items"][:8]
            if x.get("disease_name")
        ]
        return base

    def _normalize_endpoint_gene_related_phenotypes(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload
        roots = self._ensure_list(payload if isinstance(payload, list) else None)

        if not roots and raw_result.records:
            roots = [r.payload for r in raw_result.records if isinstance(r.payload, dict)]

        groups: List[Dict[str, Any]] = []
        items: List[Dict[str, Any]] = []

        for root in roots:
            if not isinstance(root, dict):
                continue

            group_id = root.get("type")
            group_name = root.get("typename")
            group_cname = root.get("type_cname")
            children = self._ensure_list(root.get("data"))

            groups.append(
                {
                    "group_id": group_id,
                    "group_name": group_name,
                    "group_cname": group_cname,
                    "children_count": len(children),
                }
            )

            for child in children:
                if not isinstance(child, dict):
                    continue
                diseases = self._ensure_list(child.get("disease"))
                items.append(
                    {
                        "group_id": group_id,
                        "group_name": group_name,
                        "group_cname": group_cname,
                        "hpo_id": child.get("id"),
                        "name": child.get("name"),
                        "cname": child.get("cname"),
                        "disease_count": len(diseases),
                        "diseases": [
                            {
                                "database_id": d.get("database_id"),
                                "disease_name": d.get("disease_name"),
                                "evidence": d.get("evidence"),
                                "frequency": d.get("frequency"),
                                "aspect": d.get("aspect"),
                            }
                            for d in diseases
                            if isinstance(d, dict)
                        ],
                    }
                )

        base["groups"] = {"phenotype_groups": groups}
        base["items"] = items
        base["stats"] = {
            "group_count": len(groups),
            "phenotype_count": len(items),
        }
        base["highlights"] = [
            x.get("name") for x in items[:8] if x.get("name")
        ]
        return base

    def _normalize_endpoint_gene_lof_score(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload or {}
        groups = {
            "clingen": [],
            "decipher": [],
            "gnomad": [],
        }
        stats: Dict[str, Any] = {}

        if isinstance(payload, dict):
            groups["clingen"] = [x for x in self._ensure_list(payload.get("clingen")) if isinstance(x, dict)]
            groups["decipher"] = [x for x in self._ensure_list(payload.get("decipher")) if isinstance(x, dict)]
            groups["gnomad"] = [x for x in self._ensure_list(payload.get("gnomad")) if isinstance(x, dict)]

        if groups["clingen"]:
            c = groups["clingen"][0]
            stats["triplosensitivity_score"] = c.get("Triplosensitivity_Score")
            stats["haploinsufficiency_score"] = c.get("Haploinsufficiency_Score")
            stats["triplosensitivity_description"] = c.get("Triplosensitivity_Description")
            stats["haploinsufficiency_description"] = c.get("Haploinsufficiency_Description")

        if groups["decipher"]:
            d = groups["decipher"][0]
            stats["decipher_hi_score"] = d.get("HI_score")

        if groups["gnomad"]:
            g = groups["gnomad"][0]
            stats["gene"] = g.get("gene")
            stats["pLI"] = g.get("pLI")
            stats["oe_lof_upper"] = g.get("oe_lof_upper")
            stats["oe_lof_lower"] = g.get("oe_lof_lower")
            stats["lof_z"] = g.get("lof_z")
            stats["mis_z"] = g.get("mis_z")
            stats["syn_z"] = g.get("syn_z")

        base["groups"] = groups
        base["stats"] = stats
        base["items"] = [stats] if stats else []
        base["highlights"] = [
            f"pLI={stats.get('pLI')}" if stats.get("pLI") is not None else None,
            f"HI score={stats.get('haploinsufficiency_score')}" if stats.get("haploinsufficiency_score") is not None else None,
            f"LOF z={stats.get('lof_z')}" if stats.get("lof_z") is not None else None,
        ]
        return base

    def _normalize_endpoint_gene_drug_connection(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload
        rows = self._ensure_list(payload if isinstance(payload, list) else None)

        if not rows and raw_result.records:
            rows = [r.payload for r in raw_result.records if isinstance(r.payload, dict)]

        drug_items: List[Dict[str, Any]] = []
        connection_items: List[Dict[str, Any]] = []

        for row in rows:
            if not isinstance(row, dict):
                continue

            drug_item = {
                "drug_name": row.get("name"),
                "drug_cname": row.get("cname"),
                "connection_count": len(self._ensure_list(row.get("connections"))),
            }
            drug_items.append(drug_item)

            for conn in self._ensure_list(row.get("connections")):
                if not isinstance(conn, dict):
                    continue
                connection_items.append(
                    {
                        "drug_name": row.get("name"),
                        "drug_cname": row.get("cname"),
                        "gene": conn.get("gene"),
                        "variant_haplotypes": conn.get("variant_haplotypes"),
                        "evidence_level": conn.get("evidencelevel"),
                        "phenotype_category": conn.get("phenotypecategory"),
                        "phenotype": conn.get("phenotype"),
                        "pmid_count": conn.get("pmid_count"),
                        "evidence_count": conn.get("evidence_count"),
                        "date": conn.get("date"),
                        "url": conn.get("url"),
                        "connection_id": conn.get("id"),
                    }
                )

        base["items"] = drug_items
        base["groups"] = {"connections": connection_items}
        base["stats"] = {
            "drug_count": len(drug_items),
            "connection_count": len(connection_items),
        }
        base["highlights"] = [
            x.get("drug_name") for x in drug_items[:8] if x.get("drug_name")
        ]
        return base

    def _normalize_endpoint_gene_literature(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload or {}
        items: List[Dict[str, Any]] = []
        facets: Dict[str, Any] = {}

        if isinstance(payload, dict):
            count = payload.get("count")
            if count is not None:
                base["stats"]["total_count"] = count

            active_x = self._ensure_list(payload.get("active_x"))
            active_y = self._ensure_list(payload.get("active_y"))
            if active_x and active_y and len(active_x) == len(active_y):
                facets["activity_timeline"] = [
                    {"year": x, "count": y} for x, y in zip(active_x, active_y)
                ]

            disease_x = self._ensure_list(payload.get("disease_x"))
            disease_y = self._ensure_list(payload.get("disease_y"))
            if disease_x and disease_y and len(disease_x) == len(disease_y):
                facets["disease_distribution"] = [
                    {"disease": x, "count": y} for x, y in zip(disease_x, disease_y)
                ]

            diseaselist = self._ensure_list(payload.get("diseaselist"))
            facets["top_diseases"] = [
                {
                    "cname": x.get("cname"),
                    "name": x.get("name"),
                    "count": x.get("count"),
                }
                for x in diseaselist
                if isinstance(x, dict)
            ]

            raw_items = self._ensure_list(payload.get("items"))
            for idx, item in enumerate(raw_items, start=1):
                if not isinstance(item, dict):
                    continue
                flat_item = self._flatten_literature_item(item)
                if flat_item:
                    flat_item["rank"] = idx
                    items.append(flat_item)

        if not items and raw_result.records:
            for idx, record in enumerate(raw_result.records, start=1):
                if isinstance(record.payload, dict):
                    title = record.payload.get("title")
                    abstract = record.payload.get("abstract") or record.payload.get("snippet")
                    year = record.payload.get("year")
                    items.append(
                        {
                            "pmid": record.payload.get("pmid"),
                            "title": title,
                            "journal": record.payload.get("journal"),
                            "pub_year": year,
                            "pub_date": record.payload.get("pub_date"),
                            "abstract": abstract,
                            "authors": record.payload.get("authors") or [],
                            "rank": record.rank if record.rank is not None else idx,
                        }
                    )

        base["items"] = items
        base["groups"] = {"facets": facets}
        base["highlights"] = [
            x.get("title") for x in items[:5] if x.get("title")
        ]
        return base

    def _normalize_generic_result(
        self,
        raw_result: RawResult,
        base: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = raw_result.raw_payload

        if isinstance(payload, dict):
            base["items"] = [payload]
        elif isinstance(payload, list):
            base["items"] = payload
        else:
            base["items"] = []

        if not base["items"] and raw_result.records:
            base["items"] = [
                {
                    "payload": r.payload,
                    "score": r.score,
                    "rank": r.rank,
                }
                for r in raw_result.records
            ]

        return base

    # ------------------------------------------------------------------
    # LLM enhancement
    # ------------------------------------------------------------------

    def _llm_available(self) -> bool:
        return self.prompt_runner is not None or self.llm_client is not None

    def _llm_enhance_one_normalized_item(
        self,
        raw_result: RawResult,
        rule_item: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not self._llm_available():
            return None

        prompt = self._build_item_enhancement_prompt(raw_result=raw_result, rule_item=rule_item)

        llm_raw = None
        if self.prompt_runner is not None:
            llm_raw = self._call_prompt_runner(prompt)
        if llm_raw is None and self.llm_client is not None:
            llm_raw = self._call_llm_client(prompt)
        if llm_raw is None:
            return None

        payload = self._extract_json_from_llm_output(llm_raw)
        return self._sanitize_llm_item_enhancement(payload)

    def _build_item_enhancement_prompt(
        self,
        raw_result: RawResult,
        rule_item: Dict[str, Any],
    ) -> str:
        raw_result_dict = self._raw_result_to_dict(raw_result)

        return f"""
You are a biomedical result normalization assistant.

Given one raw result and one rule-normalized item, produce concise JSON only.

Return schema:
{{
  "summary": "Concise answer-ready summary.",
  "highlights": ["finding 1", "finding 2"],
  "key_items": [{{"label": "x", "value": "y"}}],
  "confidence": 0.90
}}

Raw result:
{json.dumps(raw_result_dict, ensure_ascii=False, indent=2)}

Rule normalized item:
{json.dumps(rule_item, ensure_ascii=False, indent=2)}

Rules:
- Use only the provided evidence.
- Do not invent facts.
- Keep it concise.
- Return JSON only.
""".strip()

    def _sanitize_llm_item_enhancement(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "summary": self._safe_str(payload.get("summary")),
            "highlights": self._ensure_string_list(payload.get("highlights")),
            "key_items": payload.get("key_items") if isinstance(payload.get("key_items"), list) else [],
            "confidence": self._safe_float(payload.get("confidence"), 0.80),
        }

    def _merge_rule_and_llm_item(
        self,
        rule_item: Dict[str, Any],
        llm_item: Dict[str, Any],
        prefer_llm: bool = False,
    ) -> Dict[str, Any]:
        merged = dict(rule_item)
        merged["llm_enhanced"] = True
        merged["llm_confidence"] = llm_item.get("confidence")
        merged["llm_key_items"] = llm_item.get("key_items") or []

        llm_highlights = llm_item.get("highlights") or []
        merged["highlights"] = self._dedupe_str_list((merged.get("highlights") or []) + llm_highlights)

        if prefer_llm and llm_item.get("summary"):
            merged["summary"] = llm_item.get("summary")
        elif not merged.get("summary") and llm_item.get("summary"):
            merged["summary"] = llm_item.get("summary")

        return merged

    def _llm_build_global_summary(
        self,
        normalized_results: List[Dict[str, Any]],
        merged_view: Dict[str, Any],
        state: GeneDataState,
    ) -> Optional[Dict[str, Any]]:
        if not self._llm_available():
            return None

        parsed_query_dict = None
        if getattr(state, "parsed_query", None) is not None:
            try:
                parsed_query_dict = state.parsed_query.to_dict()
            except Exception:
                parsed_query_dict = str(state.parsed_query)

        prompt = f"""
You are a biomedical aggregation assistant.

Return JSON only.

Schema:
{{
  "global_summary": "Compact cross-result summary.",
  "key_findings": ["finding 1", "finding 2"],
  "answer_outline": ["section 1", "section 2"],
  "entity_focus": ["TP53"],
  "confidence": 0.92
}}

Parsed query:
{json.dumps(parsed_query_dict, ensure_ascii=False, indent=2)}

Normalized results:
{json.dumps(normalized_results, ensure_ascii=False, indent=2)}

Merged view:
{json.dumps(merged_view, ensure_ascii=False, indent=2)}

Rules:
- Use only provided information.
- Do not invent facts.
- Return JSON only.
""".strip()

        llm_raw = None
        if self.prompt_runner is not None:
            llm_raw = self._call_prompt_runner(prompt)
        if llm_raw is None and self.llm_client is not None:
            llm_raw = self._call_llm_client(prompt)
        if llm_raw is None:
            return None

        payload = self._extract_json_from_llm_output(llm_raw)
        return self._sanitize_llm_global_summary(payload)

    def _sanitize_llm_global_summary(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "global_summary": self._safe_str(payload.get("global_summary")),
            "key_findings": self._ensure_string_list(payload.get("key_findings")),
            "answer_outline": self._ensure_string_list(payload.get("answer_outline")),
            "entity_focus": self._ensure_string_list(payload.get("entity_focus")),
            "confidence": self._safe_float(payload.get("confidence"), 0.85),
        }

    def _merge_global_summary(
        self,
        merged_view: Dict[str, Any],
        llm_global: Dict[str, Any],
    ) -> Dict[str, Any]:
        out = dict(merged_view)
        out["llm_global_summary"] = llm_global.get("global_summary")
        out["llm_key_findings"] = llm_global.get("key_findings") or []
        out["llm_answer_outline"] = llm_global.get("answer_outline") or []
        out["llm_entity_focus"] = llm_global.get("entity_focus") or []
        out["llm_confidence"] = llm_global.get("confidence")
        return out

    # ------------------------------------------------------------------
    # Merged view
    # ------------------------------------------------------------------

    def _build_merged_view(self, normalized_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        categories: List[str] = []
        endpoints: List[str] = []
        query_genes: List[str] = []
        successful_count = 0
        failed_count = 0
        summaries: List[str] = []

        category_previews: Dict[str, List[Dict[str, Any]]] = {}

        for item in normalized_results:
            category = item.get("category")
            endpoint = item.get("endpoint")
            query_gene = item.get("query_gene")

            if category:
                categories.append(category)
            if endpoint:
                endpoints.append(endpoint)
            if query_gene and query_gene not in query_genes:
                query_genes.append(query_gene)

            if item.get("success"):
                successful_count += 1
            else:
                failed_count += 1

            if item.get("summary"):
                summaries.append(str(item["summary"]))

            cat = category or "generic"
            category_previews.setdefault(cat, [])
            category_previews[cat].extend(item.get("items", [])[:3])

        return {
            "categories": categories,
            "endpoints": endpoints,
            "query_genes": query_genes,
            "successful_count": successful_count,
            "failed_count": failed_count,
            "merged_summary": " ".join(summaries[:5]) if summaries else None,
            "preview_by_category": {k: v[:5] for k, v in category_previews.items()},
        }

    # ------------------------------------------------------------------
    # Utility / parsing
    # ------------------------------------------------------------------

    def _extract_gene_symbol(self, raw_result: RawResult) -> Optional[str]:
        debug_info = raw_result.debug_info or {}
        if isinstance(debug_info, dict):
            for block_name in ("task_parameters", "tool_parameters"):
                block = debug_info.get(block_name) or {}
                if isinstance(block, dict):
                    for key in ("gene_symbol", "genename", "gene", "symbol"):
                        if block.get(key):
                            return block.get(key)

        metadata = raw_result.metadata or {}
        if isinstance(metadata, dict):
            for key in ("gene_symbol", "genename", "gene", "symbol"):
                if metadata.get(key):
                    return metadata.get(key)

        payload = raw_result.raw_payload or {}
        if isinstance(payload, dict):
            for key in ("name", "symbol", "gene_symbol", "gene"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value

        return None

    def _extract_endpoint_name(self, raw_result: RawResult) -> Optional[str]:
        if raw_result.source is not None and getattr(raw_result.source, "endpoint_name", None):
            return raw_result.source.endpoint_name

        metadata = raw_result.metadata or {}
        if isinstance(metadata, dict):
            return metadata.get("resolved_endpoint_name") or metadata.get("requested_endpoint_name")

        return None

    def _infer_category(self, raw_result: RawResult) -> str:
        result_type = (raw_result.result_type or "").lower()
        endpoint_name = (self._extract_endpoint_name(raw_result) or "").lower()

        text = f"{result_type} {endpoint_name}"
        if "alias" in text:
            return "alias_candidate"
        if "disease" in text:
            return "disease_association"
        if "literature" in text or "evidence" in text:
            return "literature"
        if "summary" in text:
            return "summary"
        if "position" in text:
            return "genomic_position"
        if "phenotype" in text or "hpo" in text:
            return "phenotype_association"
        if "drug" in text or "connection" in text:
            return "pharmacogenomics"
        if "lof" in text or "constraint" in text:
            return "constraint_score"
        return "generic"

    def _infer_shape(self, payload: Any) -> str:
        if isinstance(payload, dict):
            if any(isinstance(v, list) for v in payload.values()):
                return "grouped_buckets"
            return "single_object"
        if isinstance(payload, list):
            if payload and isinstance(payload[0], dict) and "data" in payload[0]:
                return "hierarchical_tree"
            return "flat_list"
        return "unknown"

    def _build_source_block(self, raw_result: RawResult) -> Dict[str, Any]:
        if raw_result.source is None:
            return {}
        return {
            "tool_name": raw_result.source.tool_name,
            "endpoint_name": raw_result.source.endpoint_name,
            "executor_name": raw_result.source.executor_name,
            "service_name": raw_result.source.service_name,
            "source_type": raw_result.source.source_type,
            "http_status": raw_result.http_status,
            "latency_ms": raw_result.latency_ms,
        }

    def _build_error_block(self, raw_result: RawResult) -> Optional[Dict[str, Any]]:
        if raw_result.success:
            return None
        return {
            "error_type": raw_result.error_type,
            "error_message": raw_result.error_message,
            "status": raw_result.status,
        }

    def _extract_best_gencc_evidence(self, item: Dict[str, Any]) -> Optional[str]:
        evidence = self._safe_str(item.get("evidence"))
        if evidence:
            return evidence
        nested = item.get("data")
        if isinstance(nested, list):
            for row in nested:
                if isinstance(row, dict):
                    ev = self._safe_str(row.get("evidence"))
                    if ev:
                        return ev
        return None

    def _flatten_literature_item(self, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        medline = item.get("MedlineCitation", {}) if isinstance(item, dict) else {}
        article = medline.get("Article", {}) if isinstance(medline, dict) else {}
        journal = article.get("Journal", {}) if isinstance(article, dict) else {}
        journal_issue = journal.get("JournalIssue", {}) if isinstance(journal, dict) else {}
        pub_date = journal_issue.get("PubDate", {}) if isinstance(journal_issue, dict) else {}

        pmid = medline.get("PMID")
        title = article.get("ArticleTitle") or article.get("Title")
        abstract_parts = self._ensure_list(article.get("AbstractText") or article.get("Abstract"))
        abstract = " ".join([str(x).strip() for x in abstract_parts if str(x).strip()]) if abstract_parts else None

        author_list = []
        for author in self._ensure_list(article.get("AuthorList")):
            if not isinstance(author, dict):
                continue
            parts = [author.get("ForeName"), author.get("LastName")]
            author_name = " ".join([p for p in parts if p])
            if author_name:
                author_list.append(author_name)

        year = None
        if isinstance(pub_date, dict):
            year = pub_date.get("Year")

        pub_date_text = None
        if isinstance(pub_date, dict):
            y = pub_date.get("Year")
            m = pub_date.get("Month")
            d = pub_date.get("Day")
            pub_date_text = "-".join([str(x) for x in [y, m, d] if x]) if any([y, m, d]) else None

        flat = {
            "pmid": pmid,
            "title": title,
            "journal": journal.get("Title"),
            "journal_iso": journal.get("ISOAbbreviation"),
            "pub_year": year,
            "pub_date": pub_date_text,
            "abstract": abstract,
            "authors": author_list,
        }

        if not any(v for v in flat.values() if v not in (None, [], "")):
            return None
        return flat

    def _infer_count_from_normalized(self, item: Dict[str, Any]) -> int:
        items = item.get("items")
        if isinstance(items, list) and items:
            return len(items)

        stats = item.get("stats") or {}
        if isinstance(stats, dict) and stats.get("total_count") is not None:
            try:
                return int(stats["total_count"])
            except Exception:
                pass

        groups = item.get("groups") or {}
        if isinstance(groups, dict):
            total = 0
            for v in groups.values():
                if isinstance(v, list):
                    total += len(v)
                elif isinstance(v, dict):
                    for vv in v.values():
                        if isinstance(vv, list):
                            total += len(vv)
            if total > 0:
                return total

        return 0

    def _build_summary_from_normalized(self, item: Dict[str, Any]) -> Optional[str]:
        endpoint = item.get("endpoint")
        query_gene = item.get("query_gene")
        count = item.get("count", 0)
        highlights = item.get("highlights") or []

        if endpoint == "gene_summary" and item.get("items"):
            text = item["items"][0].get("summary")
            return text

        if endpoint == "gene_position" and item.get("items"):
            preview = ", ".join(
                [
                    f"{x.get('assembly')}={x.get('location')}"
                    for x in item["items"][:2]
                    if x.get("assembly") and x.get("location")
                ]
            )
            return f"{query_gene or 'Gene'} position info: {preview}" if preview else None

        if endpoint == "gene_literature":
            total = (item.get("stats") or {}).get("total_count")
            if total is not None:
                return f"Found {total} literature records for {query_gene or 'the queried gene'}."

        if endpoint == "gene_associated_diseases":
            if highlights:
                return f"{query_gene or 'Gene'} is associated with diseases such as {highlights[0]}."
            return f"Found {count} disease association item(s)." if count else None

        if endpoint == "gene_related_phenotypes":
            if highlights:
                return f"{query_gene or 'Gene'} is linked to phenotypes such as {highlights[0]}."
            return f"Found {count} phenotype item(s)." if count else None

        if endpoint == "gene_alias_search":
            return f"Found {count} alias candidate item(s)." if count else None

        if endpoint == "gene_obscure_search":
            return f"Found {count} search hit item(s)." if count else None

        if endpoint == "gene_lof_score":
            return f"Found constraint / LOF score data for {query_gene or 'the queried gene'}." if count else None

        if endpoint == "gene_drug_connection":
            return f"Found {count} pharmacogenomic drug item(s)." if count else None

        return f"Found {count} item(s)." if count else None

    def _deduplicate_dict_items(
        self,
        items: List[Dict[str, Any]],
        key_fields: List[str],
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen = set()

        for item in items:
            if not isinstance(item, dict):
                continue
            key = tuple(self._normalize_text_key(item.get(k)) for k in key_fields)
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
        return out

    def _dedupe_str_list(self, values: List[Any]) -> List[str]:
        out: List[str] = []
        seen = set()
        for v in values:
            text = self._safe_str(v)
            if not text:
                continue
            if text in seen:
                continue
            seen.add(text)
            out.append(text)
        return out

    def _normalize_text_key(self, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip().lower()

    def _call_prompt_runner(self, prompt: str) -> Any:
        runner = self.prompt_runner
        if runner is None:
            return None

        if hasattr(runner, "run"):
            for args in (
                {"prompt": prompt},
                {"user_prompt": prompt},
            ):
                try:
                    return runner.run(**args)
                except TypeError:
                    pass
            try:
                return runner.run(prompt)
            except TypeError:
                pass

        if hasattr(runner, "invoke"):
            for args in (
                {"prompt": prompt},
                {"user_prompt": prompt},
            ):
                try:
                    return runner.invoke(**args)
                except TypeError:
                    pass
            try:
                return runner.invoke(prompt)
            except TypeError:
                pass

        raise RuntimeError("prompt_runner exists but no compatible signature succeeded.")

    def _call_llm_client(self, prompt: str) -> Any:
        client = self.llm_client
        if client is None:
            return None

        if hasattr(client, "generate"):
            try:
                return client.generate(prompt=prompt)
            except TypeError:
                pass
            try:
                return client.generate(prompt)
            except TypeError:
                pass

        if hasattr(client, "complete"):
            try:
                return client.complete(prompt=prompt)
            except TypeError:
                pass
            try:
                return client.complete(prompt)
            except TypeError:
                pass

        if hasattr(client, "invoke"):
            try:
                return client.invoke(prompt=prompt)
            except TypeError:
                pass
            try:
                return client.invoke(prompt)
            except TypeError:
                pass

        if hasattr(client, "chat"):
            try:
                return client.chat(
                    messages=[
                        {"role": "system", "content": "Return JSON only."},
                        {"role": "user", "content": prompt},
                    ]
                )
            except TypeError:
                pass

        raise RuntimeError("llm_client exists but no compatible signature succeeded.")

    def _extract_json_from_llm_output(self, llm_output: Any) -> Dict[str, Any]:
        if llm_output is None:
            raise ValueError("LLM output is empty.")

        if isinstance(llm_output, dict):
            if any(k in llm_output for k in ("summary", "global_summary", "highlights")):
                return llm_output

            for key in ("text", "content", "response", "output", "answer", "result"):
                if key in llm_output and isinstance(llm_output[key], str):
                    return self._parse_json_text(llm_output[key])

            nested_text = self._extract_text_from_nested_payload(llm_output)
            if nested_text:
                return self._parse_json_text(nested_text)

            raise ValueError("Unable to extract JSON from dict-like LLM output.")

        if isinstance(llm_output, str):
            return self._parse_json_text(llm_output)

        return self._parse_json_text(str(llm_output))

    def _parse_json_text(self, text: str) -> Dict[str, Any]:
        if not text or not text.strip():
            raise ValueError("Empty LLM text output.")

        cleaned = text.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.lstrip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = cleaned[start : end + 1]
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed

        raise ValueError("Failed to parse JSON from LLM output.")

    def _extract_text_from_nested_payload(self, payload: Dict[str, Any]) -> Optional[str]:
        for key in ("text", "content", "message", "output", "response", "answer", "result"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value

        if isinstance(payload.get("message"), dict):
            content = payload["message"].get("content")
            if isinstance(content, str) and content.strip():
                return content

        if isinstance(payload.get("choices"), list) and payload["choices"]:
            first = payload["choices"][0]
            if isinstance(first, dict):
                if isinstance(first.get("text"), str):
                    return first["text"]
                message = first.get("message")
                if isinstance(message, dict):
                    content = message.get("content")
                    if isinstance(content, str):
                        return content

        if isinstance(payload.get("data"), dict):
            return self._extract_text_from_nested_payload(payload["data"])

        return None

    def _raw_result_to_dict(self, raw_result: RawResult) -> Dict[str, Any]:
        if hasattr(raw_result, "to_dict") and callable(raw_result.to_dict):
            try:
                return raw_result.to_dict()
            except Exception:
                pass

        return {
            "result_id": getattr(raw_result, "result_id", None),
            "call_id": getattr(raw_result, "call_id", None),
            "task_id": getattr(raw_result, "task_id", None),
            "request_id": getattr(raw_result, "request_id", None),
            "result_type": getattr(raw_result, "result_type", None),
            "status": getattr(raw_result, "status", None),
            "success": getattr(raw_result, "success", None),
            "raw_payload": getattr(raw_result, "raw_payload", None),
            "records": [self._record_to_dict(r) for r in getattr(raw_result, "records", []) or []],
            "total_count": getattr(raw_result, "total_count", None),
            "latency_ms": getattr(raw_result, "latency_ms", None),
            "http_status": getattr(raw_result, "http_status", None),
            "error_type": getattr(raw_result, "error_type", None),
            "error_message": getattr(raw_result, "error_message", None),
            "debug_info": getattr(raw_result, "debug_info", None),
            "metadata": getattr(raw_result, "metadata", None),
        }

    def _record_to_dict(self, record: Any) -> Dict[str, Any]:
        if hasattr(record, "to_dict") and callable(record.to_dict):
            try:
                return record.to_dict()
            except Exception:
                pass

        return {
            "record_id": getattr(record, "record_id", None),
            "category": getattr(record, "category", None),
            "payload": getattr(record, "payload", None),
            "score": getattr(record, "score", None),
            "rank": getattr(record, "rank", None),
            "metadata": getattr(record, "metadata", None),
        }

    def _safe_str(self, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _safe_float(self, value: Any, fallback: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return float(fallback)

    def _ensure_string_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        return self._dedupe_str_list(value)

    def _ensure_list(self, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]